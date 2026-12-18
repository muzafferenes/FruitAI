"""World Model egitimi. Yalnizca train ve val bolumlerini okur.

    python -m worldmodel.train_wm --data worldmodel/data/full1m --run-name wm1
"""

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from worldmodel.dataset import Split, load_manifest, FRAMES, ALIVE
from worldmodel.model import WorldModel, WIDTH, X_BINS
from worldmodel import metrics

ROOT = Path(__file__).resolve().parents[1]


def masked_mean(value, mask):
    return (value * mask).sum() / mask.sum().clamp(min=1)


def huber(prediction, target, scale):
    # beta 0.02: olcek 50 px iken 1 px altinda karesel
    return F.smooth_l1_loss(
        prediction.float() / scale, target / scale,
        reduction="none", beta=0.02
    )


def dynamics_loss(model, batch, class_weight, boundary_weight):

    out = model.rollout(batch)
    horizon = batch["action"].shape[1]

    player = masked_mean(
        huber(out["player_x"], batch["next_player_x"], 24),
        batch["player_full"].float()
    )

    full = batch["full"].float()
    motion = (
        masked_mean(huber(out["y"], batch["next_y"], 50), full)
        + masked_mean(huber(out["x"], batch["next_x"], 10), full)
        + masked_mean(huber(out["speed"], batch["next_speed"], 1), full)
    )

    weight = 1 + (boundary_weight - 1) * (batch["margin"].abs() <= 12).float()

    # Ilk adim: gercek durumdan tek adim tahmini
    first = F.cross_entropy(
        out["logits"][:, 0].float().flatten(0, 1),
        batch["event"][:, 0].flatten(),
        weight=class_weight, reduction="none"
    )
    first_mask = (batch["known"][:, 0] & batch["present"][:, 0]).float()
    event = masked_mean(first * weight[:, 0].flatten(), first_mask.flatten())

    multi = torch.zeros((), device=player.device)

    if horizon > 1:
        # Birikimli dagilim uzerinde cok adimli negatif log-olabilirlik
        log_p = out["cum"].clamp(min=1e-6).log()
        nll = F.nll_loss(
            log_p.flatten(0, 2), batch["cum"].flatten(),
            weight=class_weight, reduction="none"
        )
        mask = batch["known"] & batch["valid0"][:, None]
        multi = masked_mean(nll * weight.flatten(), mask.flatten().float())

    total = 2 * player + 2 * motion + 2 * event + 2 * multi

    return total, {
        "player": player.item(), "motion": motion.item(),
        "event": event.item(), "multi": multi.item()
    }


def spawn_loss(model, data, rows, device):

    def get(name):
        return getattr(data, name)[rows].to(device)

    level, cls = get("level"), get("spawn_class")
    context = model.context(level, get("phase"), get("ratio"))
    loss = F.cross_entropy(model.spawn_class(context), cls)
    loss = loss + 2 * huber(
        model.next_ratio(context, cls), get("next_ratio"), 1
    ).mean()

    spawned = cls > 0

    if not spawned.any():
        return loss

    level, cls = level[spawned], cls[spawned]
    kind, speed = get("spawn_kind")[spawned], get("spawn_speed")[spawned]
    level_hot = F.one_hot(level - 1, 20).float()
    x_bin = (get("spawn_x")[spawned] / WIDTH * X_BINS).long().clamp(0, X_BINS-1)

    log_weight, mean, scale = model.speed_distribution(kind, level)
    log_p = (
        log_weight - scale.log() - 0.5 * math.log(2 * math.pi)
        - 0.5 * ((speed[:, None] - mean) / scale) ** 2
    ).logsumexp(-1)

    return (
        loss
        + F.cross_entropy(model.spawn_kind(level_hot), kind)
        + F.cross_entropy(model.spawn_x(F.one_hot(kind, 8).float()), x_bin)
        - log_p.mean()
        + 2 * huber(
            model.predict_spawn_y(cls, speed), get("spawn_y")[spawned], 50
        ).mean()
    )


def event_class_weights(data):

    known = data.valid & ((data.event != ALIVE) | (data.obj_frames == FRAMES))
    count = torch.bincount(data.event[known].long(), minlength=3).float()

    if (count == 0).any():
        raise RuntimeError(f"Egitim verisinde eksik olay sinifi: {count}")

    weight = (count.max() / count).sqrt().clamp(max=20)

    return weight, count


def build_parser():

    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--run-name", required=True)
    p.add_argument("--output-root", type=Path,
                   default=ROOT / "results" / "wm_mpc")
    p.add_argument("--stages", default="1:8000,4:4000,8:4000,16:4000",
                   help="ufuk:iterasyon listesi")
    p.add_argument("--batch-size", type=int, default=1024,
                   help="tek adimda pencere sayisi")
    p.add_argument("--multi-batch-size", type=int, default=512,
                   help="cok adimli asamalarda pencere sayisi")
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--boundary-weight", type=float, default=2.0)
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--eval-every", type=int, default=1000)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--eval-windows", type=int, default=4000)
    p.add_argument("--seed", type=int, default=1)

    return p


def main(argv=None):

    args = build_parser().parse_args(argv)
    torch.manual_seed(args.seed)

    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"

    device = torch.device(args.device)

    if device.type == "cuda" and not torch.cuda.is_available():
        sys.exit("HATA: CUDA kullanilamiyor")

    stages = [tuple(map(int, s.split(":"))) for s in args.stages.split(",")]
    run_dir = args.output_root / args.run_name

    if run_dir.exists():
        sys.exit(f"HATA: {run_dir} zaten var; baska --run-name secin")

    manifest = load_manifest(args.data)
    print("Veri yukleniyor (train, val)...", flush=True)
    train = Split(args.data, "train")
    val = Split(args.data, "val")
    run_dir.mkdir(parents=True)

    # val oyunlari ikiye ayrilir: kalibrasyon/esik ve olcum
    g = torch.Generator().manual_seed(args.seed)
    rows = torch.randperm(val.n, generator=g)
    even = val.episode_id[rows] % 2 == 0
    calibration = rows[even][:args.eval_windows]
    measure = rows[~even][:args.eval_windows]

    if len(calibration) == 0 or len(measure) == 0:
        sys.exit("HATA: val bolumunde en az 2 oyun gerekli")

    model = WorldModel(args.hidden)
    model.kind_radius.copy_(train.kind_radius)
    model.to(device)

    class_weight, counts = event_class_weights(train)
    class_weight = class_weight.to(device)

    total = sum(n for _, n in stages)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, total, eta_min=args.lr * 0.05
    )
    amp = device.type == "cuda" and not args.no_amp
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    config = {
        **{k: str(v) if isinstance(v, Path) else v
           for k, v in vars(args).items()},
        "scenario": manifest["arguments"]["scenario"],
        "train_rows": train.n,
        "val_rows": val.n,
        "event_counts": counts.tolist(),
        "class_weight": class_weight.tolist()
    }

    with open(run_dir / "config.json", "w", encoding="utf-8") as file:
        json.dump(config, file, indent=2)

    print(f"Cihaz: {device} | AMP: {amp} | train {train.n}, val {val.n}")
    print(f"Olay sayilari (hayatta, yakalandi, cikti): {counts.tolist()}")

    log_file = open(run_dir / "train_log.csv", "w", newline="")
    log = csv.writer(log_file)
    log.writerow(["iteration", "horizon", "seconds", "lr", "player",
                  "motion", "event", "multi", "spawn"])
    val_file = open(run_dir / "val_metrics.jsonl", "w", encoding="utf-8")

    best = {"dynamics": -1e9, "spawn": -1e9}
    best_state = {}
    start = time.time()
    iteration = 0

    def evaluate():

        model.eval()
        metrics.fit_calibration(model, val, calibration, device)
        thresholds = metrics.fit_thresholds(model, val, calibration, device)
        dynamics, _, _ = metrics.rollout_metrics(
            model, val, measure, device, thresholds
        )
        spawn = metrics.spawn_metrics(model, val, device)
        scores = {
            "dynamics": metrics.dynamics_score(dynamics),
            "spawn": -spawn["spawn_nll_total"]
        }
        state = {k: v.detach().cpu().clone()
                 for k, v in model.state_dict().items()}

        # Dinamik ve dogma parametreleri bagimsiz: ayri ayri en iyisi
        if scores["dynamics"] > best["dynamics"]:
            best["dynamics"] = scores["dynamics"]
            best_state.update({
                k: v for k, v in state.items()
                if k.split(".")[0] in ("player", "objects", "event",
                                       "event_temperature", "event_bias")
            })
            best_state["thresholds"] = thresholds
            best_state["dynamics_iteration"] = iteration

        if scores["spawn"] > best["spawn"]:
            best["spawn"] = scores["spawn"]
            best_state.update({
                k: v for k, v in state.items()
                if k.startswith(("spawn_", "timer."))
            })

        weights = {
            k: best_state.get(k, v) for k, v in state.items()
        }
        common = {"hidden": args.hidden, "config": config}

        torch.save({
            **common, "model": state, "thresholds": thresholds,
            "iteration": iteration,
            "optimizer": optimizer.state_dict()
        }, run_dir / "last.pt")

        torch.save({
            **common, "model": weights,
            "thresholds": best_state["thresholds"],
            "iteration": best_state["dynamics_iteration"],
            "val_scores": dict(best)
        }, run_dir / "best.pt")

        val_file.write(json.dumps({
            "iteration": iteration, "seconds": time.time() - start,
            "scores": scores, "dynamics": dynamics, "spawn": spawn
        }) + "\n")
        val_file.flush()

        short = " | ".join(
            f"k={k}: trashAP {dynamics[str(k)]['trash_caught']['pr_auc']:.3f}"
            f" yMAE {dynamics[str(k)]['object_y_mae']:.2f}"
            for k in metrics.HORIZONS
        )
        print(f"[val {iteration}] skor {scores['dynamics']:.4f} | {short} | "
              f"dogma NLL {spawn['spawn_nll_total']:.3f}", flush=True)
        model.train()

    for horizon, count in stages:

        batch_size = args.batch_size if horizon == 1 else args.multi_batch_size

        for _ in range(count):

            iteration += 1
            rows = torch.randint(train.n, (batch_size,), generator=g)
            batch = metrics.to_device(train.windows(rows, horizon), device)
            spawn_rows = torch.randint(
                train.n, (args.batch_size,), generator=g
            )
            spawn_rows = spawn_rows[train.n_frames[spawn_rows] == FRAMES]

            # Egitim sirasinda kalibrasyon notr
            model.event_temperature.fill_(1)
            model.event_bias.zero_()
            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(device.type, enabled=amp):
                loss, parts = dynamics_loss(
                    model, batch, class_weight, args.boundary_weight
                )
                spawn = spawn_loss(model, train, spawn_rows, device)

            if not torch.isfinite(loss + spawn):
                sys.exit(f"HATA: kayip sonlu degil (iterasyon {iteration}); "
                         f"--no-amp veya daha kucuk --lr deneyin")

            scaler.scale(loss + spawn).backward()
            scaler.unscale_(optimizer)

            for group in (model.dynamics_parts(), model.spawn_parts()):
                torch.nn.utils.clip_grad_norm_(
                    [p for m in group for p in m.parameters()], 5.0
                )

            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            if iteration % args.log_every == 0 or iteration == 1:
                elapsed = time.time() - start
                lr = scheduler.get_last_lr()[0]
                log.writerow([iteration, horizon, round(elapsed, 1), lr,
                              *parts.values(), spawn.item()])
                log_file.flush()
                memory = (
                    f" | VRAM {torch.cuda.max_memory_allocated() / 2**20:.0f}"
                    f" MB" if device.type == "cuda" else ""
                )
                print(
                    f"%{100 * iteration / total:5.1f} ufuk={horizon:2d} "
                    f"kayip {loss.item():.4f} dogma {spawn.item():.3f} | "
                    f"kalan {(total - iteration) * elapsed / iteration / 60:.1f}"
                    f" dk{memory}", flush=True
                )

            if iteration % args.eval_every == 0:
                evaluate()

        if iteration % args.eval_every:
            evaluate()

    log_file.close()
    val_file.close()
    print(f"TAMAMLANDI: {(time.time() - start) / 60:.1f} dk | {run_dir}")


if __name__ == "__main__":
    main()
