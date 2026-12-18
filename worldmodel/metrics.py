"""Siniflandirma, kalibrasyon ve dogrulama metrikleri."""

import math

import numpy as np
import torch
from torch.nn import functional as F

from worldmodel.dataset import CAUGHT, EXITED, FRAMES
from worldmodel.model import WIDTH, X_BINS

HORIZONS = (1, 4, 8, 16)
EVENT_TYPES = ["fruit_caught", "trash_caught", "exited"]


def average_precision(probability, target):

    positives = int(target.sum())

    if positives == 0:
        return float("nan")

    order = np.argsort(-probability, kind="stable")
    p, t = probability[order], target[order]
    last = np.append(p[1:] != p[:-1], True)  # esit skorlar tek esik
    true_positive = np.cumsum(t)[last]
    predicted = np.arange(1, len(p) + 1)[last]
    recall = true_positive / positives
    precision = true_positive / predicted

    return float(np.sum(np.diff(np.concatenate([[0.0], recall])) * precision))


def precision_recall_f1(prediction, target):

    tp = int((prediction & target).sum())
    precision = tp / max(1, int(prediction.sum()))
    recall = tp / max(1, int(target.sum()))
    f1 = 2 * precision * recall / max(1e-12, precision + recall)

    return {"precision": precision, "recall": recall, "f1": f1}


def best_threshold(probability, target):

    candidates = np.linspace(0.02, 0.98, 49)
    scores = [
        precision_recall_f1(probability >= c, target)["f1"]
        for c in candidates
    ]

    return float(candidates[int(np.argmax(scores))])


def expected_calibration_error(probability, target, bins=15):

    index = np.minimum((probability * bins).astype(int), bins - 1)
    error, table = 0.0, []

    for b in range(bins):
        inside = index == b
        count = int(inside.sum())
        if count:
            predicted = float(probability[inside].mean())
            observed = float(target[inside].mean())
            error += count / len(probability) * abs(predicted - observed)
            table.append([count, predicted, observed])

    return float(error), table


def to_device(batch, device):
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


@torch.no_grad()
def predict(model, data, starts, horizon, device, chunk=2048):

    batches, outputs = [], []

    for part in starts.split(chunk):
        batch = data.windows(part, horizon)
        out = model.rollout(to_device(batch, device))
        batches.append(batch)
        outputs.append({k: v.cpu() for k, v in out.items()})

    def join(items):
        return {k: torch.cat([i[k] for i in items]) for k in items[0]}

    return join(batches), join(outputs)


def fit_calibration(model, data, starts, device):
    """Tek adim logitlerine sicaklik + sinif yanliligi uydurur."""

    model.event_temperature.fill_(1)
    model.event_bias.zero_()

    batch, out = predict(model, data, starts, 1, device)
    mask = batch["known"] & batch["present"]
    logits = out["logits"][mask].float()
    target = batch["event"][mask]

    log_t = torch.zeros(1, requires_grad=True)
    bias = torch.zeros(3, requires_grad=True)
    optimizer = torch.optim.LBFGS(
        [log_t, bias], lr=0.5, max_iter=100, line_search_fn="strong_wolfe"
    )

    def closure():
        optimizer.zero_grad()
        loss = F.cross_entropy(logits / log_t.exp() + bias, target)
        loss.backward()
        return loss

    optimizer.step(closure)

    model.event_temperature.copy_(log_t.detach().exp())
    model.event_bias.copy_(bias.detach())


def event_arrays(batch, out, k, event_type):
    """k adim sonundaki birikimli olay icin (olasilik, hedef, secim)."""

    mask = batch["known"][:, k - 1] & batch["valid0"]
    trash = batch["trash0"]

    if event_type == "fruit_caught":
        mask = mask & ~trash
    elif event_type == "trash_caught":
        mask = mask & trash

    column = EXITED if event_type == "exited" else CAUGHT

    return (
        out["cum"][:, k - 1, :, column][mask].numpy(),
        (batch["cum"][:, k - 1][mask] == column).numpy(),
        mask
    )


def rollout_metrics(model, data, starts, device, thresholds=None):
    """thresholds None ise F1 esigi 0.5'tir."""

    horizon = max(HORIZONS)
    batch, out = predict(model, data, starts, horizon, device)
    result = {}

    for k in HORIZONS:

        entry = {}
        alive = (
            batch["known"][:, k - 1] & batch["present"][:, k - 1]
            & (batch["event"][:, k - 1] == 0)
        )
        true_y = batch["next_y"][:, k - 1][alive]
        constant_y = batch["y0"] + batch["speed0"] * FRAMES * k

        entry["object_y_mae"] = float(
            (out["y"][:, k - 1][alive] - true_y).abs().mean()
        )
        entry["object_y_mae_constant_velocity"] = float(
            (constant_y[alive] - true_y).abs().mean()
        )

        players = batch["player_full"][:, k - 1]
        truth = batch["next_player_x"][:, k - 1][players]
        entry["player_x_mae"] = float(
            (out["player_x"][:, k - 1][players] - truth).abs().mean()
        )
        entry["player_x_mae_stays"] = float(
            (batch["player_x0"][players] - truth).abs().mean()
        )

        for name in EVENT_TYPES:

            p, t, mask = event_arrays(batch, out, k, name)
            threshold = (thresholds or {}).get(f"{name}@{k}", 0.5)
            ece, table = expected_calibration_error(p, t)

            values = {
                "objects": len(t),
                "positives": int(t.sum()),
                "prevalence": float(t.mean()),
                "pr_auc": average_precision(p, t),
                **precision_recall_f1(p >= threshold, t),
                "threshold": threshold,
                "brier": float(np.mean((p - t) ** 2)),
                "ece": ece,
                "reliability": table
            }

            # Sepet sinirina yakin temas eden nesneler (zor ornekler)
            near = (batch["margin"][:, :k].abs() <= 12).any(1)[mask].numpy()

            if near.any():
                values["boundary_pr_auc"] = average_precision(p[near], t[near])
                values["boundary_ece"] = expected_calibration_error(
                    p[near], t[near]
                )[0]

            entry[name] = values

        result[str(k)] = entry

    return result, batch, out


def fit_thresholds(model, data, starts, device):

    batch, out = predict(model, data, starts, max(HORIZONS), device)
    thresholds = {}

    for k in HORIZONS:
        for name in EVENT_TYPES:
            p, t, _ = event_arrays(batch, out, k, name)
            thresholds[f"{name}@{k}"] = best_threshold(p, t) if t.any() else 0.5

    return thresholds


def dynamics_score(result):
    """Model secimi icin tek sayi (buyuk daha iyi)."""

    auc = np.nanmean([
        result[str(k)][name]["pr_auc"]
        for k in HORIZONS for name in EVENT_TYPES
    ])
    error = np.mean([
        result[str(k)]["object_y_mae"] + result[str(k)]["player_x_mae"]
        for k in HORIZONS
    ])

    return float(auc - error / 200)


@torch.no_grad()
def spawn_metrics(model, data, device, limit=50_000, seed=0):

    rows = torch.arange(data.n)[data.n_frames == FRAMES]
    g = torch.Generator().manual_seed(seed)
    rows = rows[torch.randperm(len(rows), generator=g)[:limit]]

    def get(name):
        return getattr(data, name)[rows].to(device)

    level, cls = get("level"), get("spawn_class")
    context = model.context(level, get("phase"), get("ratio"))
    logits = model.spawn_class(context)
    result = {
        "spawn_class_nll": F.cross_entropy(logits, cls).item(),
        "spawn_class_accuracy": (logits.argmax(1) == cls).float().mean().item(),
        "next_ratio_mae": (
            model.next_ratio(context, cls) - get("next_ratio")
        ).abs().mean().item()
    }

    spawned = cls > 0
    level, kind = level[spawned], get("spawn_kind")[spawned]
    speed = get("spawn_speed")[spawned]
    level_hot = F.one_hot(level - 1, 20).float()
    kind_logits = model.spawn_kind(level_hot)
    result["kind_nll"] = F.cross_entropy(kind_logits, kind).item()

    frequency = torch.bincount(kind, minlength=8).float() / len(kind)
    result["kind_nll_marginal_baseline"] = float(
        -(frequency * frequency.clamp(min=1e-9).log()).sum()
    )

    x_bin = (get("spawn_x")[spawned] / WIDTH * X_BINS).long().clamp(0, X_BINS-1)
    x_logits = model.spawn_x(F.one_hot(kind, 8).float())
    result["x_nll_bins"] = F.cross_entropy(x_logits, x_bin).item()
    result["x_nll_uniform_baseline"] = math.log(X_BINS)

    log_weight, mean, scale = model.speed_distribution(kind, level)
    log_p = (
        log_weight - scale.log() - 0.5 * math.log(2 * math.pi)
        - 0.5 * ((speed[:, None] - mean) / scale) ** 2
    ).logsumexp(-1)
    result["speed_nll"] = -log_p.mean().item()
    result["spawn_y_mae"] = (
        model.predict_spawn_y(cls[spawned], speed) - get("spawn_y")[spawned]
    ).abs().mean().item()

    # Seviye grubuna gore cop orani: tahmin / gercek
    trash_probability = kind_logits.softmax(-1)[:, 4:].sum(-1)

    for low in (1, 6, 11, 16):
        inside = (level >= low) & (level < low + 5)
        if inside.any():
            result[f"trash_fraction_L{low}-{low + 4}"] = [
                trash_probability[inside].mean().item(),
                (kind[inside] >= 4).float().mean().item()
            ]

    result["spawn_nll_total"] = (
        result["spawn_class_nll"] + result["kind_nll"]
        + result["x_nll_bins"] + result["speed_nll"]
    )

    return result


@torch.no_grad()
def spawn_rollout(model, data, starts, device, samples=16, seed=0):
    """k adimda dogan nesne sayisi: modelin kendi sayaciyla acik dongu."""

    horizon = max(HORIZONS)
    starts = starts[data.remaining[starts] >= horizon]

    if len(starts) == 0:
        return {}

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

        phase = phase + FRAMES / 900  # saat: defter tutma
        wrapped = phase >= 1 - 1e-6
        phase = torch.where(wrapped, phase - 1, phase).clamp(min=0)
        level = (level + wrapped.long()).clamp(max=20)

        if k + 1 in HORIZONS:
            mean = count.view(samples, -1).mean(0).cpu()
            result[str(k + 1)] = {
                "expected_count_mae": float((mean - truth).abs().mean()),
                "predicted_mean": float(mean.mean()),
                "true_mean": float(truth.mean())
            }

    return result
