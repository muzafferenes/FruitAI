"""Secilmis checkpoint'in ayrintili dogrulamasi ve referans karsilastirmasi.

    python -m worldmodel.evaluate_wm --data ... --checkpoint .../best.pt
    (test bolumu icin: --split test --final)
"""

import argparse
import json
import sys
from pathlib import Path

import torch

from worldmodel.dataset import Split, load_manifest
from worldmodel.model import WorldModel
from worldmodel import metrics
from worldmodel.references import physics_reference


def load_checkpoint(path, device="cpu"):

    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model = WorldModel(checkpoint["hidden"])
    model.load_state_dict(checkpoint["model"])

    return model.to(device).eval(), checkpoint


def main(argv=None):

    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--split", default="val", choices=["val", "test"])
    p.add_argument("--final", action="store_true",
                   help="test bolumunu acmak icin gerekli")
    p.add_argument("--windows", type=int, default=20_000)
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    args = p.parse_args(argv)

    if args.split == "test" and not args.final:
        sys.exit("Test bolumu yalnizca model secimi bittikten sonra: --final")

    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"

    device = torch.device(args.device)
    output = args.checkpoint.parent / f"eval_{args.split}.json"

    if args.split == "test" and output.exists():
        sys.exit(f"Test sonucu zaten var, yeniden yazilmaz: {output}")

    model, checkpoint = load_checkpoint(args.checkpoint, device)
    data = Split(args.data, args.split)
    scenario = load_manifest(args.data)["arguments"]["scenario"]

    g = torch.Generator().manual_seed(0)
    rows = torch.randperm(data.n, generator=g)

    if args.split == "val":
        rows = rows[data.episode_id[rows] % 2 == 1]  # olcum yarisi

    rows = rows[:args.windows]

    dynamics, batch, _ = metrics.rollout_metrics(
        model, data, rows, device, checkpoint["thresholds"]
    )

    if scenario != "chaos":
        reference = physics_reference(batch, scenario)

        for k in metrics.HORIZONS:
            for name in metrics.EVENT_TYPES:
                mask = batch["known"][:, k - 1] & batch["valid0"]
                if name != "exited":
                    mask &= batch["trash0"] == (name == "trash_caught")
                column = 2 if name == "exited" else 1
                dynamics[str(k)][name]["physics_reference"] = (
                    metrics.precision_recall_f1(
                        (reference[:, k - 1][mask] == column).numpy(),
                        (batch["cum"][:, k - 1][mask] == column).numpy()
                    )
                )

    result = {
        "split": args.split,
        "checkpoint_iteration": checkpoint["iteration"],
        "windows": len(rows),
        "dynamics": dynamics,
        "spawn": metrics.spawn_metrics(model, data, device),
        "spawn_count_rollout": metrics.spawn_rollout(
            model, data, rows[:4000], device
        )
    }

    with open(output, "w", encoding="utf-8") as file:
        json.dump(result, file, indent=2)

    print(f"\n{args.split} | {len(rows)} pencere")

    for k in metrics.HORIZONS:
        d = dynamics[str(k)]
        print(
            f"\nk={k}: nesne y MAE {d['object_y_mae']:.2f} px "
            f"(sabit hiz {d['object_y_mae_constant_velocity']:.2f}) | "
            f"oyuncu x MAE {d['player_x_mae']:.2f} px "
            f"(yerinde kalir {d['player_x_mae_stays']:.2f})"
        )
        for name in metrics.EVENT_TYPES:
            m = d[name]
            reference = m.get("physics_reference", {}).get("f1", float("nan"))
            print(
                f"  {name:13s} P {m['precision']:.3f} R {m['recall']:.3f} "
                f"F1 {m['f1']:.3f} PR-AUC {m['pr_auc']:.3f} "
                f"(oran {m['prevalence']:.3f}) ECE {m['ece']:.4f} | "
                f"fizik F1 {reference:.3f}"
            )

    print("\nDogma:", json.dumps(result["spawn"], indent=1))
    print("Dogma sayisi:", result["spawn_count_rollout"])
    print("Kaydedildi:", output)


if __name__ == "__main__":
    main()
