"""MPC ve DQN modellerini ayni validation seed'lerinde karsilastirir.

    python -m worldmodel.evaluate_mpc --checkpoint .../best.pt --run-name p1

Final test seed'leri (20000+, 50000+) reddedilir.
"""

import argparse
import csv
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from environment import FruitEnv
from scenarios import SCENARIOS

from worldmodel.collect_data import RESERVED_SEEDS, SPLIT_SEEDS, load_models
from worldmodel.planner import (
    CEMPlanner, LearnedPredictor, MPCConfig, RewardWeights
)

ROOT = Path(__file__).resolve().parents[1]

# Model egitiminde kullanilan hicbir aralikla cakismayan oyun seed'leri
PLANNER_VAL_SEEDS = range(4_000_000, 5_000_000)

METRICS = [
    "score", "survival_seconds", "fruit_catch_rate", "trash_avoid_rate",
    "trash_caught", "total_reward", "completed"
]


def check_seeds(seeds):

    for seed in seeds:
        if any(seed in r for r in RESERVED_SEEDS + [SPLIT_SEEDS["test"]]):
            raise ValueError(f"Test icin ayrilmis seed kullanilamaz: {seed}")
        if seed not in PLANNER_VAL_SEEDS:
            raise ValueError(
                f"Planlayici pilotu yalnizca {PLANNER_VAL_SEEDS} seed'lerini "
                f"kullanir: {seed}"
            )


def add_planner_arguments(p):

    defaults = MPCConfig()
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--planner", default="learned",
                   choices=["learned", "physics"])
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--scenario", default="normal", choices=list(SCENARIOS))
    p.add_argument("--horizon", type=int, default=defaults.horizon)
    p.add_argument("--candidates", type=int, default=defaults.candidates)
    p.add_argument("--iterations", type=int, default=defaults.cem_iterations)
    p.add_argument("--futures", type=int, default=defaults.futures)
    p.add_argument("--gamma", type=float, default=defaults.gamma)
    p.add_argument("--no-spawns", action="store_true")
    p.add_argument("--profile", default="common",
                   choices=["common", "optimized"])
    p.add_argument("--trash-penalty", type=float)
    p.add_argument("--game-over-penalty", type=float)
    p.add_argument("--reward-group", choices=list("ABCDE"))


def build_planner(args):

    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"

    device = torch.device(args.device)

    if device.type == "cuda" and not torch.cuda.is_available():
        sys.exit("HATA: CUDA kullanilamiyor")

    overrides = (
        args.trash_penalty, args.game_over_penalty, args.reward_group
    )

    if args.profile == "common" and any(v is not None for v in overrides):
        sys.exit("Odul degistiren secenekler yalnizca --profile optimized ile")

    defaults = RewardWeights()
    weights = RewardWeights(
        trash=(defaults.trash if args.trash_penalty is None
               else args.trash_penalty),
        game_over=(defaults.game_over if args.game_over_penalty is None
                   else args.game_over_penalty),
        group=args.reward_group
    )

    config = MPCConfig(
        horizon=args.horizon,
        candidates=args.candidates,
        cem_iterations=args.iterations,
        futures=args.futures,
        gamma=args.gamma,
        spawns=not args.no_spawns
    )

    if args.planner == "physics":
        from worldmodel.physics_mpc import PhysicsPredictor
        predictor = PhysicsPredictor(device, args.scenario)

    else:
        if args.checkpoint is None:
            sys.exit("HATA: --checkpoint gerekli")
        predictor = LearnedPredictor(args.checkpoint, device)
        if predictor.scenario != args.scenario:
            print(f"UYARI: model '{predictor.scenario}' senaryosunda egitildi")

    return CEMPlanner(predictor, config, weights)


def play(env, seed, act):

    observation, info = env.reset(seed=seed)
    terminated = truncated = False

    while not (terminated or truncated):
        observation, _, terminated, truncated, info = env.step(
            act(observation)
        )

    return {**info, "completed": int(truncated)}


def paired_difference(a, b, samples=10_000):
    """Ayni seed'lerde ortalama fark ve %95 bootstrap araligi."""

    difference = np.asarray(a, float) - np.asarray(b, float)
    rng = np.random.default_rng(0)
    index = rng.integers(len(difference), size=(samples, len(difference)))
    low, high = np.percentile(difference[index].mean(1), [2.5, 97.5])

    return {
        "mean_difference": float(difference.mean()),
        "ci95": [float(low), float(high)]
    }


def main(argv=None):

    p = argparse.ArgumentParser()
    add_planner_arguments(p)
    p.add_argument("--run-name", required=True)
    p.add_argument("--output-root", type=Path,
                   default=ROOT / "results" / "wm_mpc" / "planner")
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--seed-start", type=int, default=PLANNER_VAL_SEEDS.start)
    p.add_argument("--max-seconds", type=int, default=300)
    p.add_argument("--models-dir", type=Path, default=ROOT / "models")
    p.add_argument("--model-steps", type=int, default=2_000_000)
    p.add_argument("--no-dqn", action="store_true")
    args = p.parse_args(argv)

    seeds = list(range(args.seed_start, args.seed_start + args.episodes))

    if not seeds:
        sys.exit("HATA: --episodes en az 1 olmali")

    check_seeds(seeds)

    run_dir = args.output_root / args.run_name

    if run_dir.exists():
        sys.exit(f"HATA: {run_dir} zaten var; baska --run-name secin")

    models = [] if args.no_dqn else load_models(
        args.models_dir, args.model_steps
    )
    planner = build_planner(args)
    device = planner.device

    # Tum oyuncular ayni ortam odulu ile olculur (group=None)
    env = FruitEnv(
        scenario=args.scenario,
        max_seconds=args.max_seconds,
        frame_skip=4
    )

    run_dir.mkdir(parents=True)
    name = f"MPC_{args.planner}_{args.profile}"
    latency = []
    rows = []

    # Isinma: ilk CUDA cagrisi olcume katilmaz
    observation, _ = env.reset(seed=seeds[0])
    planner.act(observation)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    def timed_act(observation):
        if device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        action = planner.act(observation)
        if device.type == "cuda":
            torch.cuda.synchronize()
        latency.append(1000 * (time.perf_counter() - start))
        return action

    with open(run_dir / "episodes.csv", "w", newline="") as file:

        writer = None

        def record(player, seed, info):
            nonlocal writer
            row = {"player": player, "seed": seed, **info}
            if writer is None:
                writer = csv.DictWriter(file, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            file.flush()
            rows.append(row)

        for i, seed in enumerate(seeds):
            planner.reset(seed)
            start = time.time()
            info = play(env, seed, timed_act)
            record(name, seed, info)
            print(
                f"{name} {i + 1}/{len(seeds)} | skor {info['score']} | "
                f"sure {info['survival_seconds']:.1f}s | "
                f"karar {np.mean(latency):.1f} ms | "
                f"gecen {time.time() - start:.0f}s", flush=True
            )

        for model_name, model in models:

            def act(observation, model=model):
                return int(
                    model.predict(observation, deterministic=True)[0]
                )

            for seed in seeds:
                record(model_name, seed, play(env, seed, act))

            print(f"{model_name} tamamlandi", flush=True)

    env.close()

    players = list(dict.fromkeys(r["player"] for r in rows))
    table = {
        player: {
            m: np.array([r[m] for r in rows if r["player"] == player], float)
            for m in METRICS
        }
        for player in players
    }

    # DQN gruplari: her seed icin o gruptaki egitim seed'lerinin ortalamasi
    groups = {}

    for player in players[1:]:
        groups.setdefault(player.split("_")[1], []).append(player)

    if groups:
        groups["ALL"] = players[1:]

    comparisons = {
        f"{name} - DQN_{group}": {
            m: paired_difference(
                table[name][m],
                np.mean([table[x][m] for x in members], axis=0)
            )
            for m in ("score", "survival_seconds", "total_reward")
        }
        for group, members in groups.items()
    }

    summary = {
        "profile": args.profile,
        "planner": args.planner,
        "scenario": args.scenario,
        "seeds": seeds,
        "max_seconds": args.max_seconds,
        "planner_config": asdict(planner.config),
        "reward_weights": asdict(planner.weights),
        "checkpoint": str(args.checkpoint),
        "checkpoint_iteration": planner.predictor.iteration,
        "device": str(device),
        "latency_ms": {
            "mean": float(np.mean(latency)),
            "p50": float(np.percentile(latency, 50)),
            "p95": float(np.percentile(latency, 95)),
            "realtime_budget": 1000 * 4 / 60
        },
        "peak_vram_mb": (
            torch.cuda.max_memory_allocated() / 2**20
            if device.type == "cuda" else None
        ),
        "players": {
            player: {m: float(v.mean()) for m, v in values.items()}
            for player, values in table.items()
        },
        "paired_comparisons": comparisons
    }

    with open(run_dir / "summary.json", "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)

    print(f"\n{'oyuncu':28s} {'skor':>8s} {'sure':>7s} {'cop kac.':>8s}")

    for player, values in summary["players"].items():
        print(
            f"{player:28s} {values['score']:8.1f} "
            f"{values['survival_seconds']:6.1f}s "
            f"{100 * values['trash_avoid_rate']:7.1f}%"
        )

    print("\nKarar suresi (ms):", summary["latency_ms"])
    print("Tepe VRAM (MB):", summary["peak_vram_mb"])

    for key, value in comparisons.items():
        if key.endswith("ALL"):
            print(key, json.dumps(value))

    print("Kaydedildi:", run_dir)


if __name__ == "__main__":
    main()
