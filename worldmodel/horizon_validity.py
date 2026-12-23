"""Ufuk gecerlilik kontrolu: model egitimde gormedigi uzunluklarda guvenilir mi?

    python -m worldmodel.horizon_validity --data worldmodel/data/full1m \
        --checkpoint results/wm_mpc/wm_full1m/best.pt

Yalnizca val bolumunun OLCUM yarisini (tek numarali oyunlar) kullanir.
Esikler mühendislik tercihidir (komut satirindan degistirilir), kanit degil.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from worldmodel import metrics
from worldmodel.dataset import Split, EXITED, FRAMES
from worldmodel.model import WorldModel

ROOT = Path(__file__).resolve().parents[1]
FOLLOW = "trash_caught"


def trained_horizon(checkpoint):

    stages = checkpoint.get("config", {}).get("stages", "1:1")

    return max(int(s.split(":")[0]) for s in stages.split(","))


def load_model(path, device):

    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = WorldModel(checkpoint["hidden"])
    model.load_state_dict(checkpoint["model"])

    return model.to(device).eval(), checkpoint


@torch.no_grad()
def spawn_counts(model, data, starts, horizons, device, samples, seed):
    """Modelin kendi sayaciyla k adimda dogan nesne sayisi (acik dongu)."""

    horizon = max(horizons)
    g = torch.Generator(device=device).manual_seed(seed)
    level = data.level[starts].repeat(samples).to(device)
    phase = data.phase[starts].repeat(samples).to(device)
    ratio = data.ratio[starts].repeat(samples).to(device)
    count = torch.zeros_like(ratio)
    truth = torch.zeros(len(starts))
    result = {}

    for k in range(horizon):

        spawn = model.sample_spawn(level, phase, ratio, g)
        count += spawn["spawned"].float()
        truth += (data.spawn_class[starts + k] > 0).float()
        ratio = spawn["next_ratio"].clamp(0, 1)
        phase = phase + FRAMES / 900
        wrapped = phase >= 1 - 1e-6
        phase = torch.where(wrapped, phase - 1, phase).clamp(min=0)
        level = (level + wrapped.long()).clamp(max=20)

        if k + 1 in horizons:
            mean = count.view(samples, -1).mean(0).cpu()
            result[k + 1] = {
                "spawn_count_mae": float((mean - truth).abs().mean()),
                "spawn_count_bias": float((mean - truth).mean())
            }

    return result


def clean(value):
    """NaN -> None: gecerli (katı) JSON icin."""

    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, float) and value != value:
        return None

    return value


def evaluate(model, data, starts, horizons, device, samples=16):

    horizon = max(horizons)
    batch, out = metrics.predict(model, data, starts, horizon, device)
    spawn = spawn_counts(model, data, starts, set(horizons), device, samples, 0)
    report = {}

    for k in horizons:

        entry = {}
        alive = (
            batch["known"][:, k - 1] & batch["present"][:, k - 1]
            & (batch["event"][:, k - 1] == 0)
        )
        truth = batch["next_y"][:, k - 1][alive]
        constant = (batch["y0"] + batch["speed0"] * FRAMES * k)[alive]
        # Hayatta nesne kalmadiysa konum hatasi olculemez (None)
        measurable = bool(alive.any())
        entry["alive_objects"] = int(alive.sum())
        entry["object_y_mae"] = float(
            (out["y"][:, k - 1][alive] - truth).abs().mean()
        ) if measurable else None
        entry["object_y_mae_constant_velocity"] = float(
            (constant - truth).abs().mean()
        ) if measurable else None

        players = batch["player_full"][:, k - 1]
        entry["player_x_mae"] = float((
            out["player_x"][:, k - 1][players]
            - batch["next_player_x"][:, k - 1][players]
        ).abs().mean())

        for name in metrics.EVENT_TYPES:
            p, t, _ = metrics.event_arrays(batch, out, k, name)
            ece, _ = metrics.expected_calibration_error(p, t)
            entry[name] = {
                "positives": int(t.sum()),
                "pr_auc": metrics.average_precision(p, t),
                "ece": ece,
                "brier": float(np.mean((p - t) ** 2))
            }

        # Gercekte cikmis nesnelere sonradan "yakalandi/hayatta" olasiligi
        # veriliyor mu? (egitim araliginin disinda gorulebilecek hayalet olay)
        resolved = (
            batch["known"][:, k - 1] & batch["valid0"]
            & (batch["cum"][:, k - 1] == EXITED)
        )
        entry["phantom_catch_mass"] = float(
            out["cum"][:, k - 1, :, 1][resolved].mean()
        ) if resolved.any() else float("nan")
        entry["phantom_alive_mass"] = float(
            out["cum"][:, k - 1, :, 0][resolved].mean()
        ) if resolved.any() else float("nan")

        known = batch["known"][:, k - 1] & batch["valid0"]
        entry["resolved_fraction"] = float(
            (batch["cum"][:, k - 1][known] != 0).float().mean()
        )
        entry.update(spawn[k])
        report[k] = entry

    return report


def verdicts(report, trained, args):

    checks, valid_up_to = {}, 0
    running = True

    for k, entry in report.items():

        failed, unmeasurable = [], []

        if entry["object_y_mae"] is None:
            unmeasurable.append("y_mae")
        elif entry["object_y_mae"] > args.max_y_mae:
            failed.append("y_mae")
        pr = entry[FOLLOW]["pr_auc"]
        if not pr >= args.min_pr_auc:
            failed.append("pr_auc")
        if entry[FOLLOW]["ece"] > args.max_ece:
            failed.append("ece")
        if not entry["phantom_catch_mass"] <= args.max_phantom:
            failed.append("phantom")
        if entry["spawn_count_mae"] > args.max_spawn_mae:
            failed.append("spawn_count")

        checks[k] = {
            "beyond_training": k > trained,
            "failed_checks": failed,
            "not_measurable": unmeasurable,
            "status": "ok" if not failed else "warn"
        }

        running = running and not failed

        if running:
            valid_up_to = k

    return checks, valid_up_to


def main(argv=None):

    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--horizons", default="1,2,4,8,16,24,32")
    p.add_argument("--windows", type=int, default=6000)
    p.add_argument("--samples", type=int, default=16)
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--max-y-mae", type=float, default=6.0)
    p.add_argument("--min-pr-auc", type=float, default=0.90)
    p.add_argument("--max-ece", type=float, default=0.05)
    p.add_argument("--max-phantom", type=float, default=0.02)
    p.add_argument("--max-spawn-mae", type=float, default=1.0)
    p.add_argument("--output", type=Path)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args(argv)

    horizons = sorted({int(h) for h in args.horizons.split(",")})

    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"

    device = torch.device(args.device)
    output = args.output or (
        args.checkpoint.parent / "horizon_validity.json"
    )

    if output.exists() and not args.overwrite:
        sys.exit(f"{output} zaten var; --overwrite veya --output kullanin")

    model, checkpoint = load_model(args.checkpoint, device)
    trained = trained_horizon(checkpoint)
    data = Split(args.data, "val")

    g = torch.Generator().manual_seed(0)
    rows = torch.randperm(data.n, generator=g)
    rows = rows[
        (data.episode_id[rows] % 2 == 1)           # olcum yarisi
        & (data.remaining[rows] >= max(horizons))  # her ufuk ayni pencereler
    ][:args.windows]

    if len(rows) < 100:
        sys.exit("HATA: yeterli uzunlukta val penceresi yok")

    report = evaluate(model, data, rows, horizons, device, args.samples)
    checks, valid_up_to = verdicts(report, trained, args)

    result = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_iteration": checkpoint["iteration"],
        "trained_max_horizon": trained,
        "windows": len(rows),
        "thresholds": {
            k: v for k, v in vars(args).items()
            if k.startswith(("max_", "min_"))
        },
        "report": {
            str(k): clean({**v, **checks[k]}) for k, v in report.items()
        },
        "max_valid_horizon": valid_up_to,
        "note": (
            "Pencereler en az max(horizons) adim kalan oyunlardan secilir; "
            "bu, oyunun erken bittigi durumlari disarida birakir."
        )
    }

    output.parent.mkdir(parents=True, exist_ok=True)

    with open(output, "w", encoding="utf-8") as file:
        json.dump(result, file, indent=2)

    print(f"Egitimde gorulen en uzun ufuk: {trained} | pencere: {len(rows)}")
    print(f"{'k':>3s} {'y MAE':>7s} {'sabit':>7s} {'oyn.x':>6s} "
          f"{'cop AP':>7s} {'cop ECE':>8s} {'hayalet':>8s} {'cozulen':>8s} "
          f"{'dogma MAE':>9s}  durum")

    for k, e in report.items():
        c = checks[k]
        y_mae = e["object_y_mae"]
        y_ref = e["object_y_mae_constant_velocity"]
        print(
            f"{k:3d} {'  yok' if y_mae is None else format(y_mae, '7.2f'):>7s} "
            f"{'  yok' if y_ref is None else format(y_ref, '7.2f'):>7s} "
            f"{e['player_x_mae']:6.2f} {e[FOLLOW]['pr_auc']:7.3f} "
            f"{e[FOLLOW]['ece']:8.4f} {e['phantom_catch_mass']:8.4f} "
            f"{e['resolved_fraction']:8.2f} {e['spawn_count_mae']:9.2f}  "
            f"{c['status']}{' (egitim disi)' if c['beyond_training'] else ''}"
            f"{' ' + ','.join(c['failed_checks']) if c['failed_checks'] else ''}"
            f"{' [olculemedi: ' + ','.join(c['not_measurable']) + ']' if c['not_measurable'] else ''}"
        )

    print(f"\nTum kontrolleri gecen en uzun ardisik ufuk: {valid_up_to}")
    print("Kaydedildi:", output)


if __name__ == "__main__":
    main()
