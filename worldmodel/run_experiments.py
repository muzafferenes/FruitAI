"""Ufuk ablasyonu, tahmin gurultusu ve reaktif referans deneyleri.

    # Maliyet tahmini (hicbir sey yazmaz)
    python -m worldmodel.run_experiments --checkpoint .../best.pt --estimate

    # Calistir / kesilirse ayni komutla devam et
    python -m worldmodel.run_experiments --checkpoint .../best.pt --name abl1

Sonuclar: results/wm_mpc/experiments/<name>/
  episodes.jsonl (gunluk, her oyundan sonra yazilir), episodes.csv,
  summary.csv, summary.json, manifest.json
"""

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import torch

from environment import FruitEnv
from scenarios import SCENARIOS

from worldmodel.evaluate_mpc import check_seeds, paired_difference
from worldmodel.planner import (
    CEMPlanner, LearnedPredictor, MPCConfig, RewardWeights
)
from worldmodel.prediction_noise import NoisyPredictor, MODES, AXES
from worldmodel.reactive_agent import ReactiveAgent, ReactiveConfig

ROOT = Path(__file__).resolve().parents[1]

# dev: pilot ve ayar icin. main: raporlanan sonuc (val_common ile ayni seed'ler)
SEED_SETS = {"dev": 4_900_000, "main": 4_000_000}

HORIZONS = (1, 4, 8, 16, 24, 32)
SIGMAS = (0, 2, 5, 10, 20)

METRICS = [
    "score", "survival_seconds", "fruit_catch_rate", "trash_avoid_rate",
    "completed", "trash_caught", "total_reward"
]
PAIRED = ["score", "survival_seconds", "fruit_catch_rate", "trash_avoid_rate"]


@dataclass(frozen=True)
class RunConfig:
    id: str
    kind: str            # "mpc" | "reactive"
    horizon: int = 0
    sigma: float = 0.0


def parse_numbers(text, cast):
    return tuple(cast(v) for v in text.split(",") if v.strip())


def build_configs(experiments, horizons, sigmas, noise_horizon):
    """Ayni yapilandirma iki deneyde gecerse bir kez calistirilir."""

    configs = {}

    def add(config):
        configs.setdefault(config.id, config)

    if "horizon" in experiments:
        for h in horizons:
            add(RunConfig(f"mpc_H{h}_noise0", "mpc", h, 0.0))

    if "noise" in experiments:
        for s in sigmas:
            add(RunConfig(f"mpc_H{noise_horizon}_noise{s:g}", "mpc",
                          noise_horizon, float(s)))

    if "reactive" in experiments:
        add(RunConfig("reactive", "reactive"))

    return list(configs.values())


class MPCAgent:

    def __init__(self, planner, noisy=None):
        self.planner = planner
        self.noisy = noisy
        self.device = planner.device

    def reset(self, seed):
        self.planner.reset(seed)
        if self.noisy is not None:
            self.noisy.reset_noise(seed)

    def act(self, observation):
        return self.planner.act(observation)


def make_agent(config, base, fixed):

    if config.kind == "reactive":
        return ReactiveAgent(ReactiveConfig(**fixed["reactive"]))

    predictor = base
    noisy = None

    if config.sigma > 0:
        noisy = predictor = NoisyPredictor(
            base, config.sigma, fixed["noise_mode"], fixed["noise_axes"]
        )

    planner = CEMPlanner(
        predictor,
        MPCConfig(horizon=config.horizon, **fixed["planner"]),
        RewardWeights()
    )

    return MPCAgent(planner, noisy)


def run_episode(env, agent, seed):
    """Tek oyun. Karar suresi yalnizca agent.act() icin olculur."""

    cuda = agent.device.type == "cuda"
    agent.reset(seed)
    observation, info = env.reset(seed=seed)

    # Isinma: olcume katilmaz; sonra rastgelelik ayni baslangica doner
    agent.act(observation)
    agent.reset(seed)

    if cuda:
        torch.cuda.reset_peak_memory_stats()

    latency = []
    terminated = truncated = False
    start = time.time()

    while not (terminated or truncated):

        if cuda:
            torch.cuda.synchronize()

        t0 = time.perf_counter()
        action = agent.act(observation)

        if cuda:
            torch.cuda.synchronize()

        latency.append(1000 * (time.perf_counter() - t0))
        observation, _, terminated, truncated, info = env.step(action)

    return {
        **info,
        "completed": int(truncated),
        "decisions": len(latency),
        "latency_mean_ms": float(np.mean(latency)),
        "latency_p50_ms": float(np.percentile(latency, 50)),
        "latency_p95_ms": float(np.percentile(latency, 95)),
        "peak_vram_mb": (
            torch.cuda.max_memory_allocated() / 2**20 if cuda else None
        ),
        "wall_seconds": time.time() - start
    }


# ---- gunluk (devam etme) ----

def read_journal(path):
    """Bozuk (yarim yazilmis) son satiri atar ve dosyayi onarir."""

    if not path.exists():
        return []

    with open(path, encoding="utf-8") as file:
        lines = [l for l in file.read().splitlines() if l.strip()]

    rows, damaged = [], False

    for i, line in enumerate(lines):
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if i != len(lines) - 1:
                raise RuntimeError(f"{path} satir {i + 1} bozuk")
            damaged = True

    if damaged:
        atomic_write(path, "".join(json.dumps(r) + "\n" for r in rows))

    return rows


def append_row(path, row):

    with open(path, "a", encoding="utf-8", newline="\n") as file:
        file.write(json.dumps(row) + "\n")
        file.flush()
        os.fsync(file.fileno())


def atomic_write(path, text):

    temporary = path.with_suffix(path.suffix + ".tmp")

    with open(temporary, "w", encoding="utf-8", newline="") as file:
        file.write(text)

    os.replace(temporary, path)


def csv_text(rows, fields=None):

    import io

    fields = fields or list(dict.fromkeys(k for r in rows for k in r))
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)

    return buffer.getvalue()


# ---- ozet ----

def bootstrap_ci(values, samples=5000):

    values = np.asarray(values, float)

    if len(values) < 2:
        return None

    rng = np.random.default_rng(0)
    means = values[rng.integers(len(values), size=(samples, len(values)))]
    low, high = np.percentile(means.mean(1), [2.5, 97.5])

    return [float(low), float(high)]


def summarize(rows, configs, reference_id):

    by_config = {c.id: [r for r in rows if r["config_id"] == c.id]
                 for c in configs}
    summary = {}

    for config in configs:

        part = by_config[config.id]

        if not part:
            continue

        entry = {
            "kind": config.kind, "horizon": config.horizon,
            "sigma": config.sigma, "episodes": len(part)
        }

        for metric in METRICS:
            values = [float(r[metric]) for r in part]
            entry[metric] = {
                "mean": float(np.mean(values)),
                "std": float(np.std(values, ddof=1)) if len(values) > 1
                else None,
                "ci95": bootstrap_ci(values)
            }

        decisions = sum(r["decisions"] for r in part)
        entry["latency_ms_mean"] = float(
            sum(r["latency_mean_ms"] * r["decisions"] for r in part)
            / decisions
        )
        entry["latency_ms_p95_mean"] = float(
            np.mean([r["latency_p95_ms"] for r in part])
        )
        vram = [r["peak_vram_mb"] for r in part if r["peak_vram_mb"]]
        entry["peak_vram_mb"] = max(vram) if vram else None

        if reference_id in by_config and config.id != reference_id:
            ref = {r["seed"]: r for r in by_config[reference_id]}
            shared = [r for r in part if r["seed"] in ref]

            if len(shared) >= 2:
                entry["paired_vs_reference"] = {
                    m: paired_difference(
                        [r[m] for r in shared],
                        [ref[r["seed"]][m] for r in shared]
                    )
                    for m in PAIRED
                }

        summary[config.id] = entry

    return summary


def export(directory, rows, configs, reference_id, manifest):

    order = {c.id: i for i, c in enumerate(configs)}
    rows = sorted(rows, key=lambda r: (order.get(r["config_id"], 99),
                                       r["seed"]))
    summary = summarize(rows, configs, reference_id)

    atomic_write(directory / "episodes.csv", csv_text(rows))
    atomic_write(
        directory / "summary.json",
        json.dumps({"fixed": manifest["fixed"], "reference": reference_id,
                    "configs": summary}, indent=2)
    )

    flat = []

    for config_id, e in summary.items():
        row = {"config_id": config_id, "kind": e["kind"],
               "horizon": e["horizon"], "sigma": e["sigma"],
               "episodes": e["episodes"]}
        for m in METRICS:
            row[f"{m}_mean"] = e[m]["mean"]
            row[f"{m}_std"] = e[m]["std"]
        row["latency_ms_mean"] = e["latency_ms_mean"]
        row["peak_vram_mb"] = e["peak_vram_mb"]
        for m, d in e.get("paired_vs_reference", {}).items():
            row[f"{m}_diff_vs_ref"] = d["mean_difference"]
            row[f"{m}_diff_ci_low"] = d["ci95"][0]
            row[f"{m}_diff_ci_high"] = d["ci95"][1]
        flat.append(row)

    atomic_write(directory / "summary.csv", csv_text(flat))

    return summary


# ---- yardimcilar ----

def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def lower_priority():

    try:
        if os.name == "nt":
            import ctypes
            kernel = ctypes.windll.kernel32
            kernel.SetPriorityClass(kernel.GetCurrentProcess(), 0x4000)
        else:
            os.nice(10)
    except Exception:
        pass


def build_parser():

    defaults = MPCConfig()
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--name")
    p.add_argument("--output-root", type=Path,
                   default=ROOT / "results" / "wm_mpc" / "experiments")
    p.add_argument("--experiments", default="horizon,noise,reactive")
    p.add_argument("--horizons", default=",".join(map(str, HORIZONS)))
    p.add_argument("--sigmas", default=",".join(map(str, SIGMAS)))
    p.add_argument("--noise-horizon", type=int, default=16)
    p.add_argument("--noise-mode", default="persistent", choices=MODES)
    p.add_argument("--noise-axes", default="xy", choices=AXES)
    p.add_argument("--seed-set", default="dev", choices=list(SEED_SETS))
    p.add_argument("--seed-start", type=int)
    p.add_argument("--episodes", type=int, default=3)
    p.add_argument("--max-seconds", type=int, default=60)
    p.add_argument("--scenario", default="normal", choices=list(SCENARIOS))
    p.add_argument("--candidates", type=int, default=defaults.candidates)
    p.add_argument("--iterations", type=int, default=defaults.cem_iterations)
    p.add_argument("--futures", type=int, default=defaults.futures)
    p.add_argument("--gamma", type=float, default=defaults.gamma)
    p.add_argument("--no-spawns", action="store_true")
    p.add_argument("--reactive-danger-frames", type=float,
                   default=ReactiveConfig().danger_frames)
    p.add_argument("--reactive-margin", type=float,
                   default=ReactiveConfig().margin)
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--threads", type=int)
    p.add_argument("--low-priority", action="store_true")
    p.add_argument("--time-budget-minutes", type=float)
    p.add_argument("--max-episodes-this-run", type=int)
    p.add_argument("--validity-report", type=Path)
    p.add_argument("--estimate", action="store_true")
    p.add_argument("--assumed-survival", type=float, default=0.75,
                   help="tahminde max-seconds'in hangi kesri oynanir")

    return p


def fixed_parameters(args, iteration):

    return {
        "checkpoint_sha256": file_hash(args.checkpoint),
        "checkpoint_iteration": iteration,
        "scenario": args.scenario,
        "max_seconds": args.max_seconds,
        "seed_start": args.seed_start,
        "planner": {
            "candidates": args.candidates,
            "cem_iterations": args.iterations,
            "futures": args.futures,
            "gamma": args.gamma,
            "spawns": not args.no_spawns
        },
        "noise_mode": args.noise_mode,
        "noise_axes": args.noise_axes,
        "reactive": {
            "danger_frames": args.reactive_danger_frames,
            "margin": args.reactive_margin,
            "scenario": args.scenario
        }
    }


def estimate(args, configs, base, fixed):
    """Kisa bir kiyaslama ile toplam sure tahmini (dosya yazmaz)."""

    env = FruitEnv(scenario=args.scenario, max_seconds=90, frame_skip=4)
    reactive = ReactiveAgent(ReactiveConfig(**fixed["reactive"]))
    seed = args.seed_start
    observation, _ = env.reset(seed=seed)
    states, done, step = [], False, 0

    while not done:
        if step % 45 == 0:
            states.append(observation)
        observation, _, terminated, truncated, _ = env.step(
            reactive.act(observation)
        )
        done = terminated or truncated
        step += 1

    cuda = base.device.type == "cuda"
    decisions = args.max_seconds * 15 * args.assumed_survival
    episodes = args.episodes
    total = 0.0

    print(f"Kiyaslama durumlari: {len(states)} (reaktif ajanla ilk "
          f"{step / 15:.0f} sn; ileri seviyeler temsil edilmez)")
    print(f"{'yapilandirma':22s} {'ms/karar':>9s} {'p95':>7s} "
          f"{'oyun (dk)':>10s} {'toplam (sa)':>12s}")

    for config in configs:

        if config.kind == "reactive":
            continue

        agent = make_agent(config, base, fixed)
        agent.reset(seed)
        times = []

        for i, state in enumerate(states):
            if cuda:
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            agent.act(state)
            if cuda:
                torch.cuda.synchronize()
            if i >= 2:
                times.append(1000 * (time.perf_counter() - t0))

        mean = float(np.mean(times))
        game_minutes = decisions * mean / 60_000
        hours = game_minutes * episodes / 60
        total += hours
        print(f"{config.id:22s} {mean:9.1f} "
              f"{np.percentile(times, 95):7.1f} {game_minutes:10.1f} "
              f"{hours:12.2f}")

    print(f"\nToplam (MPC): {total:.1f} saat | {episodes} oyun x "
          f"{args.max_seconds} sn x %{100 * args.assumed_survival:.0f} "
          f"hayatta kalma varsayimi")
    print("Ustu: tum oyunlar sureyi doldurursa "
          f"{total / args.assumed_survival:.1f} saat.")


def main(argv=None):

    args = build_parser().parse_args(argv)

    if args.low_priority:
        lower_priority()

    if args.threads:
        torch.set_num_threads(args.threads)

    experiments = set(args.experiments.split(","))

    if not experiments <= {"horizon", "noise", "reactive"}:
        sys.exit("--experiments: horizon, noise, reactive")

    if args.seed_start is None:
        args.seed_start = SEED_SETS[args.seed_set]

    seeds = list(range(args.seed_start, args.seed_start + args.episodes))

    if not seeds:
        sys.exit("HATA: --episodes en az 1 olmali")

    check_seeds(seeds)

    configs = build_configs(
        experiments, parse_numbers(args.horizons, int),
        parse_numbers(args.sigmas, float), args.noise_horizon
    )

    if not configs:
        sys.exit("HATA: calistirilacak yapilandirma yok")

    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"

    device = torch.device(args.device)
    base = LearnedPredictor(args.checkpoint, device)

    if base.scenario != args.scenario:
        print(f"UYARI: model '{base.scenario}' senaryosunda egitildi")

    fixed = fixed_parameters(args, base.iteration)

    if args.estimate:
        estimate(args, configs, base, fixed)
        return

    if not args.name:
        sys.exit("HATA: --name gerekli")

    directory = args.output_root / args.name
    manifest_path = directory / "manifest.json"
    journal = directory / "episodes.jsonl"

    if manifest_path.exists():

        with open(manifest_path, encoding="utf-8") as file:
            old = json.load(file)

        # seed_start ve episodes degisemez/artirilabilir; digerleri sabit
        different = [
            k for k in fixed
            if old["fixed"].get(k) != fixed[k]
        ]

        if different:
            sys.exit(f"HATA: mevcut deneyle uyusmuyor: {different}. "
                     f"Baska bir --name secin.")

        print(f"Mevcut deney bulundu, kaldigi yerden devam ediliyor: "
              f"{directory}")

    else:
        directory.mkdir(parents=True)
        manifest = {
            "fixed": fixed,
            "experiments": sorted(experiments),
            "horizons": args.horizons, "sigmas": args.sigmas,
            "noise_horizon": args.noise_horizon,
            "device": str(device),
            "validity_report": None
        }
        with open(manifest_path, "w", encoding="utf-8") as file:
            json.dump(manifest, file, indent=2)

    with open(manifest_path, encoding="utf-8") as file:
        manifest = json.load(file)

    if args.validity_report:
        with open(args.validity_report, encoding="utf-8") as file:
            manifest["validity_report"] = json.load(file)

    rows = read_journal(journal)
    done = {(r["config_id"], r["seed"]) for r in rows}
    pending = [(c, s) for s in seeds for c in configs
               if (c.id, s) not in done]

    print(f"Yapilandirma: {len(configs)} | oyun/yapilandirma: {len(seeds)} | "
          f"tamamlanmis: {len(done)} | kalan: {len(pending)}")

    reference = "mpc_H16_noise0"
    env = FruitEnv(scenario=args.scenario, max_seconds=args.max_seconds,
                   frame_skip=4)
    agents = {}
    started = time.time()
    this_run = 0

    try:
        for config, seed in pending:

            if (
                args.max_episodes_this_run is not None
                and this_run >= args.max_episodes_this_run
            ):
                print("Bu calistirma icin oyun siniri doldu.")
                break

            if (
                args.time_budget_minutes is not None
                and time.time() - started > 60 * args.time_budget_minutes
            ):
                print("Zaman butcesi doldu; ayni komutla devam edebilirsiniz.")
                break

            if config.id not in agents:
                agents[config.id] = make_agent(config, base, fixed)

            info = run_episode(env, agents[config.id], seed)
            row = {
                "config_id": config.id, "kind": config.kind,
                "horizon": config.horizon, "sigma": config.sigma,
                "seed": seed, "scenario": args.scenario, **info,
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
            }
            append_row(journal, row)
            rows.append(row)
            this_run += 1
            left = len(pending) - this_run
            per_episode = (time.time() - started) / this_run

            print(
                f"{config.id:22s} seed {seed} | skor {info['score']:5d} | "
                f"sure {info['survival_seconds']:6.1f}s | "
                f"meyve %{100 * info['fruit_catch_rate']:4.1f} | "
                f"cop kac. %{100 * info['trash_avoid_rate']:4.1f} | "
                f"{info['latency_mean_ms']:6.1f} ms | kalan {left} oyun "
                f"(~{left * per_episode / 60:.0f} dk)", flush=True
            )

    except KeyboardInterrupt:
        print("\nKesildi; tamamlanan oyunlar kayitli. Ayni komutla devam edin.")

    env.close()
    atomic_write(manifest_path, json.dumps(manifest, indent=2))

    if rows:
        summary = export(directory, rows, configs, reference, manifest)
        print(f"\n{'yapilandirma':22s} {'n':>3s} {'skor':>8s} {'sure':>7s} "
              f"{'meyve':>6s} {'cop kac.':>8s} {'ms':>7s}")
        for config_id, e in summary.items():
            print(f"{config_id:22s} {e['episodes']:3d} "
                  f"{e['score']['mean']:8.1f} "
                  f"{e['survival_seconds']['mean']:6.1f}s "
                  f"{100 * e['fruit_catch_rate']['mean']:5.1f}% "
                  f"{100 * e['trash_avoid_rate']['mean']:7.1f}% "
                  f"{e['latency_ms_mean']:7.1f}")

    print("Kayit:", directory)


if __name__ == "__main__":
    main()
