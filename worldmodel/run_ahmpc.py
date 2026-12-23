"""AH-MPC ve sabit ufuklu ajanlarin karsilastirmali deneyi.

    python -m worldmodel.run_ahmpc --checkpoint .../best.pt --estimate
    python -m worldmodel.run_ahmpc --checkpoint .../best.pt --name tune1 \
        --seed-set tune --episodes 5
    python -m worldmodel.run_ahmpc --make-final-seeds 30

Seed kumeleri:
  tune   4.910.000+  parametre ayari
  dev    4.900.000+  gelistirme karsilastirmasi (onceki ortak dev seed'ler)
  final  6.000.000+  muhurlu, bir kez kullanilan taze kume
main (4.000.000+), val/test ve 20000/50000 seed'leri reddedilir.
Sonuclar: results/wm_mpc/ahmpc/<name>/
"""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from environment import FruitEnv
from scenarios import SCENARIOS

from worldmodel.adaptive_horizon import (
    ABLATIONS, AdaptivePlanner, AHConfig, BUDGET_MS, REASON_NAMES,
    make_config
)
from worldmodel.evaluate_mpc import paired_difference
from worldmodel.planner import (
    CEMPlanner, LearnedPredictor, MPCConfig, RewardWeights
)
from worldmodel.run_experiments import (
    append_row, atomic_write, bootstrap_ci, csv_text, file_hash,
    lower_priority, read_journal
)

ROOT = Path(__file__).resolve().parents[1]

DEV_RANGE = range(4_900_000, 5_000_000)
FINAL_RANGE = range(6_000_000, 7_000_000)
SEED_STARTS = {"tune": 4_910_000, "dev": 4_900_000}
FIXED_AGENTS = {"h4": 4, "h6": 6, "h8": 8, "h10": 10, "h16": 16}
DEFAULT_AGENTS = "h4,h6,h8,h10,h16,ahmpc"
MIN_N_FOR_VERDICT = 8        # bundan az eslesmis oyunda hukum verilmez
NONINFERIORITY_MARGIN = 0.03  # skorda goreli tolerans (ornek: %3)

METRICS = [
    "score", "survival_seconds", "fruit_catch_rate", "trash_avoid_rate",
    "completed", "trash_caught", "total_reward", "over_budget_rate"
]
PAIRED = [
    "score", "survival_seconds", "fruit_catch_rate", "trash_avoid_rate",
    "latency_mean_ms", "over_budget_rate"
]


# ---- seed kumeleri ----

def check_seeds(seeds, final=False):

    allowed = FINAL_RANGE if final else DEV_RANGE

    for seed in seeds:
        if seed not in allowed:
            raise ValueError(
                f"Seed {seed} izinli aralikta degil: {allowed}. main, val, "
                f"test ve onceki final seed'leri AH-MPC icin kullanilamaz."
            )


def seeds_hash(seeds):
    return hashlib.sha256(json.dumps(list(seeds)).encode()).hexdigest()


def make_final_seeds(root, count):
    """Daha once hic ayrilmamis, muhurlu bir final seed kumesi olusturur."""

    root.mkdir(parents=True, exist_ok=True)
    path, registry = root / "final_seeds.json", root / "seed_registry.json"

    if path.exists():
        raise FileExistsError(
            f"{path} zaten var. Yeni kume ayirmak seed secimini "
            f"sonuca gore degistirmeye yol acar; mevcut kumeyi kullanin."
        )

    state = (
        json.loads(registry.read_text(encoding="utf-8"))
        if registry.exists() else {"next_start": FINAL_RANGE.start}
    )
    start = state["next_start"]
    seeds = list(range(start, start + count))
    check_seeds(seeds, final=True)
    state["next_start"] = start + ((count + 999) // 1000) * 1000

    atomic_write(registry, json.dumps(state, indent=2))
    atomic_write(path, json.dumps({
        "seeds": seeds, "sha256": seeds_hash(seeds), "consumed_by": None,
        "created": time.strftime("%Y-%m-%d %H:%M:%S")
    }, indent=2))

    return path, seeds


def load_final_seeds(path, name):
    """Muhru dogrular; kume yalnizca tek bir deneye atanabilir."""

    data = json.loads(Path(path).read_text(encoding="utf-8"))

    if seeds_hash(data["seeds"]) != data["sha256"]:
        raise ValueError("Final seed dosyasi degistirilmis (hash uyusmuyor)")

    check_seeds(data["seeds"], final=True)

    if data["consumed_by"] not in (None, name):
        raise ValueError(
            f"Final seed'leri zaten '{data['consumed_by']}' deneyine "
            f"atanmis; tekrar kullanilamaz."
        )

    if data["consumed_by"] is None:
        data["consumed_by"] = name
        data["consumed_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        atomic_write(Path(path), json.dumps(data, indent=2))

    return data["seeds"], data["sha256"]


# ---- ajanlar ----

def parse_variant(text):

    name, _, rest = text.partition(":")
    values = {}

    for pair in filter(None, rest.split(",")):
        key, _, value = pair.partition("=")
        try:
            values[key] = json.loads(value)
        except json.JSONDecodeError:
            values[key] = value

    AHConfig(**{k: (tuple(v) if k == "horizons" else v)
                for k, v in values.items()})   # gecersiz anahtari erken yakala

    return name, values


def build_specs(names, variants, base_overrides, latency_mode):

    specs = {}

    for name in names:
        if name in FIXED_AGENTS:
            specs[name] = {"kind": "fixed", "horizon": FIXED_AGENTS[name]}
        elif name in ABLATIONS:
            specs[name] = {"kind": "ah", "overrides": {
                "latency_mode": latency_mode, **base_overrides,
                **ABLATIONS[name]
            }}
        else:
            raise ValueError(
                f"Bilinmeyen ajan: {name}. Gecerli: "
                f"{sorted(FIXED_AGENTS) + sorted(ABLATIONS)}"
            )

    for text in variants:
        name, values = parse_variant(text)
        specs[name] = {"kind": "ah", "overrides": {
            "latency_mode": latency_mode, **base_overrides, **values
        }}

    return specs


class FixedAgent:

    def __init__(self, base, horizon, planner, scenario):
        self.horizon = horizon
        self.planner = CEMPlanner(
            base, MPCConfig(horizon=horizon, **planner), RewardWeights()
        )
        self.device = base.device
        self.last = {}

    def reset(self, seed):
        self.planner.reset(seed)

    def warmup(self, observation):
        self.planner.plan(observation)

    def act(self, observation):
        self.last = {"horizon": self.horizon}
        return self.planner.act(observation)


class AHAgent:

    def __init__(self, base, overrides, planner, scenario):
        self.config = make_config(overrides)
        self.planner = AdaptivePlanner(
            base, self.config, MPCConfig(horizon=1, **planner),
            RewardWeights(), scenario
        )
        self.device = base.device
        self.last = {}

    def reset(self, seed):
        self.planner.reset(seed, keep_latency=True)

    def warmup(self, observation):
        self.planner.warmup(observation)

    def act(self, observation):

        action, info = self.planner.plan(observation)
        d = info["ah"]
        h = d.horizon
        self.last = {
            "horizon": h, "raw_horizon": d.raw_horizon, "reason": d.reason,
            "risk": d.risk[h], "complexity": d.complexity[h],
            "latency_cost": d.latency[h], "predicted_ms": d.predicted_ms[h],
            "n_trash": d.n_trash_in_range, "decision": d
        }

        return action


def make_agent(spec, base, planner, scenario):

    if spec["kind"] == "fixed":
        return FixedAgent(base, spec["horizon"], planner, scenario)

    return AHAgent(base, spec["overrides"], planner, scenario)


# ---- bir oyun ----

COLUMNS = [
    "latency_ms", "horizon", "raw_horizon", "reason", "risk", "complexity",
    "latency_cost", "predicted_ms", "n_trash", "level", "lives"
]


def run_episode(env, agent, seed, budget_ms, trace_file=None):

    cuda = agent.device.type == "cuda"
    agent.reset(seed)
    observation, info = env.reset(seed=seed)
    agent.warmup(observation)   # isinma; gecikme modeline girmez
    agent.reset(seed)           # (gecikme modeli korunur)

    if cuda:
        torch.cuda.reset_peak_memory_stats()

    columns = {name: [] for name in COLUMNS}
    terminated = truncated = False
    started, step = time.time(), 0

    while not (terminated or truncated):

        level, lives = env.game.level, env.game.lives

        if cuda:
            torch.cuda.synchronize()

        t0 = time.perf_counter()
        action = agent.act(observation)

        if cuda:
            torch.cuda.synchronize()

        last = agent.last
        columns["latency_ms"].append(1000 * (time.perf_counter() - t0))
        h = last["horizon"]
        columns["horizon"].append(h)
        columns["raw_horizon"].append(last.get("raw_horizon", h))
        columns["reason"].append(last.get("reason", 6))
        columns["risk"].append(last.get("risk", np.nan))
        columns["complexity"].append(last.get("complexity", np.nan))
        columns["latency_cost"].append(last.get("latency_cost", np.nan))
        columns["predicted_ms"].append(last.get("predicted_ms", np.nan))
        columns["n_trash"].append(last.get("n_trash", -1))
        columns["level"].append(level)
        columns["lives"].append(lives)

        if trace_file is not None and "decision" in last:
            trace_file.write(json.dumps({
                "step": step, "level": level, "lives": lives,
                **last["decision"].as_dict()
            }) + "\n")

        observation, _, terminated, truncated, info = env.step(action)
        step += 1

    arrays = {
        "latency_ms": np.array(columns["latency_ms"], np.float32),
        "horizon": np.array(columns["horizon"], np.int16),
        "raw_horizon": np.array(columns["raw_horizon"], np.int16),
        "reason": np.array(columns["reason"], np.int8),
        "risk": np.array(columns["risk"], np.float32),
        "complexity": np.array(columns["complexity"], np.float32),
        "latency_cost": np.array(columns["latency_cost"], np.float32),
        "predicted_ms": np.array(columns["predicted_ms"], np.float32),
        "n_trash": np.array(columns["n_trash"], np.int16),
        "level": np.array(columns["level"], np.int8),
        "lives": np.array(columns["lives"], np.int8)
    }
    latency = arrays["latency_ms"]
    horizons = arrays["horizon"]

    row = {
        **info,
        "completed": int(truncated),
        "decisions": len(latency),
        "latency_mean_ms": float(latency.mean()),
        "latency_p50_ms": float(np.percentile(latency, 50)),
        "latency_p95_ms": float(np.percentile(latency, 95)),
        "latency_p99_ms": float(np.percentile(latency, 99)),
        "over_budget_rate": float((latency > budget_ms).mean()),
        "mean_horizon": float(horizons.mean()),
        "switch_rate": float((horizons[1:] != horizons[:-1]).mean())
        if len(horizons) > 1 else 0.0,
        "peak_vram_mb": (
            torch.cuda.max_memory_allocated() / 2**20 if cuda else None
        ),
        "wall_seconds": time.time() - started
    }

    return row, arrays


# ---- ozet ----

def pooled(rows, directory, budget_ms):
    """Tum kararlar uzerinden gecikme yuzdelikleri ve ufuk dagilimi."""

    latency, horizons, reasons = [], [], []

    for row in rows:
        path = directory / "decisions" / (
            f"{row['agent']}__{row['scenario']}__{row['seed']}.npz"
        )
        with np.load(path) as data:
            latency.append(data["latency_ms"])
            horizons.append(data["horizon"])
            reasons.append(data["reason"])

    latency = np.concatenate(latency)
    horizons = np.concatenate(horizons)
    reasons = np.concatenate(reasons)
    values, counts = np.unique(horizons, return_counts=True)

    return {
        "decisions": int(len(latency)),
        "latency_ms": {
            "mean": float(latency.mean()),
            "p50": float(np.percentile(latency, 50)),
            "p95": float(np.percentile(latency, 95)),
            "p99": float(np.percentile(latency, 99)),
            "over_budget_rate": float((latency > budget_ms).mean())
        },
        "horizon_distribution": {
            int(v): float(c / len(horizons)) for v, c in zip(values, counts)
        },
        "reason_distribution": {
            REASON_NAMES[int(r)]: float((reasons == r).mean())
            for r in np.unique(reasons)
        }
    }


def verdict(ci, n=MIN_N_FOR_VERDICT):

    if n < MIN_N_FOR_VERDICT:
        return "insufficient_n"
    if ci[0] > 0:
        return "better"
    if ci[1] < 0:
        return "worse"

    return "inconclusive"


def summarize(rows, directory, budget_ms, specs):

    cells, comparisons = {}, []
    scenarios = list(dict.fromkeys(r["scenario"] for r in rows))

    for scenario in scenarios:

        by_agent = {
            a: [r for r in rows if r["agent"] == a and r["scenario"] == scenario]
            for a in specs
        }
        by_agent = {a: v for a, v in by_agent.items() if v}
        cells[scenario] = {}

        for agent, part in by_agent.items():

            entry = {"episodes": len(part), **pooled(part, directory, budget_ms)}

            for metric in METRICS + ["latency_mean_ms", "mean_horizon",
                                     "switch_rate"]:
                values = [float(r[metric]) for r in part]
                entry[metric] = {
                    "mean": float(np.mean(values)),
                    "std": float(np.std(values, ddof=1))
                    if len(values) > 1 else None,
                    "ci95": bootstrap_ci(values) if metric in METRICS
                    else None
                }

            vram = [r["peak_vram_mb"] for r in part if r["peak_vram_mb"]]
            entry["peak_vram_mb"] = max(vram) if vram else None
            cells[scenario][agent] = entry

        def pair(a, b):

            if a not in by_agent or b not in by_agent:
                return

            other = {r["seed"]: r for r in by_agent[b]}
            shared = [r for r in by_agent[a] if r["seed"] in other]

            if len(shared) < 2:
                return

            row = {"scenario": scenario, "a": a, "b": b, "n": len(shared)}

            for m in PAIRED:
                diff = paired_difference(
                    [r[m] for r in shared], [other[r["seed"]][m] for r in shared]
                )
                row[m] = {**diff,
                          "verdict_uncorrected": verdict(diff["ci95"], len(shared))}

            # Esdegerlik-alti olmama: skor farkinin GA alt siniri > -tolerans
            reference = float(np.mean([r["score"] for r in by_agent[b]]))
            row["score"]["non_inferior"] = (
                None if len(shared) < MIN_N_FOR_VERDICT else
                bool(row["score"]["ci95"][0] > -NONINFERIORITY_MARGIN * reference)
            )
            row["score"]["non_inferiority_margin"] = (
                NONINFERIORITY_MARGIN * reference
            )

            comparisons.append(row)

        for name, spec in specs.items():
            if name == "ahmpc":
                for other in specs:
                    if other in FIXED_AGENTS:
                        pair("ahmpc", other)
            elif spec["kind"] == "ah":
                pair(name, "ahmpc")

    return cells, comparisons


def export(directory, rows, specs, manifest, budget_ms):

    cells, comparisons = summarize(rows, directory, budget_ms, specs)
    order = {a: i for i, a in enumerate(specs)}
    rows = sorted(rows, key=lambda r: (
        r["scenario"], order.get(r["agent"], 99), r["seed"]
    ))

    atomic_write(directory / "episodes.csv", csv_text(rows))
    atomic_write(directory / "summary.json", json.dumps({
        "fixed": manifest["fixed"], "agents": specs,
        "budget_ms": budget_ms, "cells": cells, "comparisons": comparisons,
        "note": (
            "Dogrulanmamis farklar 'inconclusive'tir; basarisiz sonuclar da "
            "kaydedilir. Karsilastirmalar coklu test icin duzeltilmemistir."
        )
    }, indent=2))

    flat = []

    for scenario, agents in cells.items():
        for agent, e in agents.items():
            row = {"scenario": scenario, "agent": agent,
                   "episodes": e["episodes"], "decisions": e["decisions"]}
            for m in METRICS + ["mean_horizon", "switch_rate"]:
                row[f"{m}_mean"] = e[m]["mean"]
                row[f"{m}_std"] = e[m]["std"]
            for q, v in e["latency_ms"].items():
                row[f"latency_{q}"] = v
            row["peak_vram_mb"] = e["peak_vram_mb"]
            for h in (4, 6, 8, 10, 16):
                row[f"frac_H{h}"] = e["horizon_distribution"].get(h, 0.0)
            flat.append(row)

    atomic_write(directory / "summary.csv", csv_text(flat))

    table = []

    for c in comparisons:
        row = {"scenario": c["scenario"], "a": c["a"], "b": c["b"],
               "n": c["n"]}
        for m in PAIRED:
            row[f"{m}_diff"] = c[m]["mean_difference"]
            row[f"{m}_ci_low"] = c[m]["ci95"][0]
            row[f"{m}_ci_high"] = c[m]["ci95"][1]
            row[f"{m}_verdict"] = c[m]["verdict_uncorrected"]
        row["score_non_inferior"] = c["score"]["non_inferior"]
        table.append(row)

    atomic_write(directory / "comparisons.csv", csv_text(table) if table else "")

    return cells, comparisons


# ---- maliyet tahmini ----

def estimate(args, specs, base, planner):

    from worldmodel.data_wrapper import RecordingEnv
    from worldmodel.reactive_agent import ReactiveAgent

    sequences = []

    for level in (1, 10, 20):
        env = RecordingEnv(FruitEnv(scenario=args.scenarios[0], max_seconds=300))
        reactive = ReactiveAgent()
        observation, _ = env.reset(seed=SEED_STARTS["tune"], start_level=level)
        states = []

        for _ in range(60):
            states.append(observation)
            observation, _, t, tr, _ = env.step(reactive.act(observation))
            if t or tr:
                break

        sequences.append(states)

    cuda = base.device.type == "cuda"
    decisions = args.max_seconds * 15 * args.assumed_survival
    total = 0.0

    print(f"Kiyaslama: seviye 1/10/20 baslangicli {len(sequences)} dizi "
          f"(reaktif ajan durumlari)")
    print(f"{'ajan':22s} {'ms/karar':>9s} {'p95':>7s} {'oyun (dk)':>10s} "
          f"{'tum seed (sa)':>14s}")

    for name, spec in specs.items():

        agent = make_agent(spec, base, planner, args.scenarios[0])
        times = []

        for states in sequences:
            agent.reset(0)
            agent.warmup(states[0])
            agent.reset(0)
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
        minutes = decisions * mean / 60_000
        hours = minutes * args.episodes * len(args.scenarios) / 60
        total += hours
        print(f"{name:22s} {mean:9.1f} {np.percentile(times, 95):7.1f} "
              f"{minutes:10.1f} {hours:14.2f}")

    print(f"\nToplam: {total:.1f} saat ({args.episodes} seed x "
          f"{len(args.scenarios)} senaryo x {args.max_seconds} sn x "
          f"%{100 * args.assumed_survival:.0f} hayatta kalma varsayimi)")
    print(f"Ust sinir (tum oyunlar sureyi doldurursa): "
          f"{total / args.assumed_survival:.1f} saat.")


# ---- ana akis ----

def build_parser():

    defaults = MPCConfig()
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--name")
    p.add_argument("--output-root", type=Path,
                   default=ROOT / "results" / "wm_mpc" / "ahmpc")
    p.add_argument("--agents", default=DEFAULT_AGENTS)
    p.add_argument("--variant", action="append", default=[],
                   help='ornek: "tuneA:latency_weight=12,lead_steps=2"')
    p.add_argument("--ah-config", type=Path,
                   help="dondurulmus AH-MPC parametreleri (JSON)")
    p.add_argument("--latency-mode", default="measured",
                   choices=["measured", "fixed"])
    p.add_argument("--scenarios", default="normal")
    p.add_argument("--seed-set", default="tune",
                   choices=["tune", "dev", "final"])
    p.add_argument("--final-seeds", type=Path)
    p.add_argument("--confirm-final", action="store_true")
    p.add_argument("--make-final-seeds", type=int, metavar="N")
    p.add_argument("--episodes", type=int, default=3)
    p.add_argument("--max-seconds", type=int, default=60)
    p.add_argument("--candidates", type=int, default=defaults.candidates)
    p.add_argument("--iterations", type=int, default=defaults.cem_iterations)
    p.add_argument("--futures", type=int, default=defaults.futures)
    p.add_argument("--gamma", type=float, default=defaults.gamma)
    p.add_argument("--no-spawns", action="store_true")
    p.add_argument("--budget-ms", type=float, default=BUDGET_MS)
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--threads", type=int)
    p.add_argument("--low-priority", action="store_true")
    p.add_argument("--time-budget-minutes", type=float)
    p.add_argument("--max-episodes-this-run", type=int)
    p.add_argument("--trace-episodes", type=int, default=0)
    p.add_argument("--estimate", action="store_true")
    p.add_argument("--assumed-survival", type=float, default=0.75)

    return p


def main(argv=None):

    args = build_parser().parse_args(argv)

    if args.make_final_seeds:
        path, seeds = make_final_seeds(args.output_root, args.make_final_seeds)
        print(f"Muhurlu final seed kumesi: {path}\n{seeds[0]}..{seeds[-1]} "
              f"({len(seeds)} seed). Gelistirme sirasinda kullanmayin.")
        return

    if args.checkpoint is None:
        sys.exit("HATA: --checkpoint gerekli")

    if args.low_priority:
        lower_priority()

    if args.threads:
        torch.set_num_threads(args.threads)

    final = args.seed_set == "final"
    args.scenarios = [s for s in args.scenarios.split(",") if s]

    for scenario in args.scenarios:
        if scenario not in SCENARIOS:
            sys.exit(f"Bilinmeyen senaryo: {scenario}")

    base_overrides = {}

    if args.ah_config:
        base_overrides = json.loads(args.ah_config.read_text("utf-8"))
        make_config(base_overrides)

    if final and (args.variant or not args.ah_config or
                  not args.confirm_final or not args.name):
        sys.exit("Final degerlendirme: --ah-config (dondurulmus), "
                 "--confirm-final ve --name gerekir; --variant kullanilamaz.")

    try:
        specs = build_specs(
            [a for a in args.agents.split(",") if a], args.variant,
            base_overrides, args.latency_mode
        )
    except (ValueError, TypeError) as error:
        sys.exit(f"HATA: {error}")

    try:
        if args.seed_set == "final":
            path = args.final_seeds or (args.output_root / "final_seeds.json")
            seeds, seeds_id = load_final_seeds(path, args.name)
            seeds = seeds[:args.episodes] if args.episodes else seeds
        else:
            start = SEED_STARTS[args.seed_set]
            seeds = list(range(start, start + args.episodes))
            seeds_id = f"{args.seed_set}:{start}"
            check_seeds(seeds)
    except (ValueError, FileNotFoundError) as error:
        sys.exit(f"HATA: {error}")

    if not seeds:
        sys.exit("HATA: --episodes en az 1 olmali")

    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"

    device = torch.device(args.device)
    base = LearnedPredictor(args.checkpoint, device)
    planner = {
        "candidates": args.candidates, "cem_iterations": args.iterations,
        "futures": args.futures, "gamma": args.gamma,
        "spawns": not args.no_spawns
    }

    if any(s != "normal" for s in args.scenarios):
        print("UYARI: World Model yalnizca 'normal' senaryosunda egitildi; "
              "diger senaryolar dagilim disidir.")

    if args.estimate:
        estimate(args, specs, base, planner)
        return

    if not args.name:
        sys.exit("HATA: --name gerekli")

    fixed = {
        "checkpoint_sha256": file_hash(args.checkpoint),
        "checkpoint_iteration": base.iteration,
        "max_seconds": args.max_seconds,
        "seed_set": args.seed_set, "seeds_id": seeds_id,
        "planner": planner, "budget_ms": args.budget_ms,
        "latency_mode": args.latency_mode,
        "ah_config_sha256": (
            file_hash(args.ah_config) if args.ah_config else None
        )
    }
    directory = args.output_root / args.name
    manifest_path = directory / "manifest.json"
    journal = directory / "episodes.jsonl"

    if manifest_path.exists():

        old = json.loads(manifest_path.read_text(encoding="utf-8"))
        different = [k for k in fixed if old["fixed"].get(k) != fixed[k]]
        different += [
            f"agent:{a}" for a in specs
            if a in old["agents"] and old["agents"][a] != specs[a]
        ]

        if different:
            sys.exit(f"HATA: mevcut deneyle uyusmuyor: {different}. "
                     f"Baska bir --name secin.")

        print(f"Mevcut deney bulundu, kaldigi yerden devam ediliyor: {directory}")
        manifest = old
        manifest["agents"].update(specs)

    else:
        (directory / "decisions").mkdir(parents=True)
        manifest = {"fixed": fixed, "agents": specs, "device": str(device)}

    atomic_write(manifest_path, json.dumps(manifest, indent=2))
    (directory / "decisions").mkdir(exist_ok=True)

    rows = read_journal(journal)
    done = {(r["agent"], r["scenario"], r["seed"]) for r in rows}
    pending = [
        (a, sc, s) for s in seeds for sc in args.scenarios for a in specs
        if (a, sc, s) not in done
    ]
    print(f"Ajan: {len(specs)} | senaryo: {len(args.scenarios)} | seed: "
          f"{len(seeds)} | tamamlanmis: {len(done)} | kalan: {len(pending)}")

    envs, agents = {}, {}
    started, this_run = time.time(), 0
    traced = {}

    try:
        for agent_id, scenario, seed in pending:

            if (args.max_episodes_this_run is not None
                    and this_run >= args.max_episodes_this_run):
                print("Bu calistirma icin oyun siniri doldu.")
                break

            if (args.time_budget_minutes is not None and
                    time.time() - started > 60 * args.time_budget_minutes):
                print("Zaman butcesi doldu; ayni komutla devam edebilirsiniz.")
                break

            if scenario not in envs:
                envs[scenario] = FruitEnv(
                    scenario=scenario, max_seconds=args.max_seconds,
                    frame_skip=4
                )

            if (agent_id, scenario) not in agents:
                agents[(agent_id, scenario)] = make_agent(
                    specs[agent_id], base, planner, scenario
                )

            trace = None
            key = (agent_id, scenario)

            if (args.trace_episodes and specs[agent_id]["kind"] == "ah"
                    and traced.get(key, 0) < args.trace_episodes):
                (directory / "traces").mkdir(exist_ok=True)
                trace = open(
                    directory / "traces" /
                    f"{agent_id}__{scenario}__{seed}.jsonl", "w",
                    encoding="utf-8"
                )
                traced[key] = traced.get(key, 0) + 1

            row, arrays = run_episode(
                envs[scenario], agents[key], seed, args.budget_ms, trace
            )

            if trace:
                trace.close()

            np.savez_compressed(
                directory / "decisions" /
                f"{agent_id}__{scenario}__{seed}.npz", **arrays
            )
            row = {"agent": agent_id, "scenario": scenario, "seed": seed,
                   **row, "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}
            append_row(journal, row)  # npz yazildiktan sonra: satir = tamam
            rows.append(row)
            this_run += 1
            left = len(pending) - this_run

            print(
                f"{agent_id:20s} {scenario:12s} seed {seed} | "
                f"skor {row['score']:5d} | sure {row['survival_seconds']:6.1f}s"
                f" | H~{row['mean_horizon']:4.1f} | "
                f"{row['latency_mean_ms']:6.1f} ms | "
                f"butce asimi %{100 * row['over_budget_rate']:4.1f} | "
                f"kalan {left} oyun "
                f"(~{left * (time.time() - started) / this_run / 60:.0f} dk)",
                flush=True
            )

    except KeyboardInterrupt:
        print("\nKesildi; tamamlanan oyunlar kayitli. Ayni komutla devam edin.")

    for env in envs.values():
        env.close()

    if rows:
        cells, comparisons = export(
            directory, rows, manifest["agents"], manifest, args.budget_ms
        )
        print_summary(cells, comparisons)

    print("Kayit:", directory)


def print_summary(cells, comparisons):

    for scenario, agents in cells.items():

        print(f"\n[{scenario}]")
        print(f"{'ajan':20s} {'n':>3s} {'skor':>14s} {'sure':>7s} "
              f"{'meyve':>6s} {'cop kac.':>8s} {'ms ort/p95/p99':>16s} "
              f"{'butce>':>7s}  ufuk dagilimi")

        for agent, e in agents.items():
            std = e["score"]["std"]
            lat = e["latency_ms"]
            share = " ".join(
                f"H{h}:{100 * f:.0f}%"
                for h, f in e["horizon_distribution"].items()
            )
            print(
                f"{agent:20s} {e['episodes']:3d} "
                f"{e['score']['mean']:8.0f}±{(std or 0):4.0f} "
                f"{e['survival_seconds']['mean']:6.1f}s "
                f"{100 * e['fruit_catch_rate']['mean']:5.1f}% "
                f"{100 * e['trash_avoid_rate']['mean']:7.1f}% "
                f"{lat['mean']:5.0f}/{lat['p95']:4.0f}/{lat['p99']:4.0f} "
                f"{100 * lat['over_budget_rate']:6.1f}%  {share}"
            )

    if comparisons:
        print("\nEslestirilmis fark (a - b), skor [%95 GA], duzeltilmemis:")
        for c in comparisons:
            d = c["score"]
            print(f"  {c['scenario']:12s} {c['a']:20s} - {c['b']:12s} "
                  f"{d['mean_difference']:+8.1f} "
                  f"[{d['ci95'][0]:+.1f}, {d['ci95'][1]:+.1f}] "
                  f"{d['verdict_uncorrected']} (n={c['n']}) "
                  f"non_inferior={d['non_inferior']}")


if __name__ == "__main__":
    main()
