"""World Model egitim verisi toplayici.

Proje kokunden:
    python -m worldmodel.collect_data --steps 50000 --run-name pilot
"""

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

from environment import FruitEnv
from scenarios import SCENARIOS
from game import MAX_LEVEL, MAX_OBJECTS, PLAYER_Y

from worldmodel.data_wrapper import (
    RecordingEnv,
    GLOBAL_FIELDS,
    KINDS,
    OUTCOME_NAMES,
    FRUIT_CAUGHT,
    TRASH_CAUGHT,
    CATCH_DEPTH
)


ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(__file__).resolve().parent / "data"

# Her bolum icin env.reset() seed araliklari (birbirinden ayrik)
SPLIT_SEEDS = {
    "train": range(1_000_000, 2_000_000),
    "val": range(2_000_000, 3_000_000),
    "test": range(3_000_000, 4_000_000)
}

# Final degerlendirme: evaluate.py 20000+, compare.py 50000+
RESERVED_SEEDS = [range(20_000, 21_000), range(50_000, 51_000)]

POLICIES = ["dqn", "dqn_noisy", "sticky", "boundary"]
DEFAULT_MIX = "dqn=0.4,dqn_noisy=0.2,sticky=0.2,boundary=0.2"

MODEL_PATTERN = re.compile(r"DQN_([A-E])_seed(\d+)_(\d+)")

STEP_FIELDS = {
    "episode_id": np.int32,
    "env_seed": np.int64,
    "step_idx": np.int32,
    "policy": np.int8,
    "model": np.int16,
    "action": np.int8,
    "n_frames": np.int8,
    "reward": np.float32,
    "terminated": np.bool_,
    "truncated": np.bool_,
    **GLOBAL_FIELDS,
    **{f"next_{k}": v for k, v in GLOBAL_FIELDS.items()}
}

SPAWN_FIELDS = {
    "uid": np.int32,
    "frame_offset": np.int8,
    "kind": np.int8,
    "radius": np.int8,
    "x": np.float32,
    "speed": np.float32,
    "y_end": np.float32,
    "frames": np.int8
}


class ShardWriter:
    """Sabit boyutlu tamponu sikistirilmis .npz parcalarina yazar."""

    def __init__(self, directory, shard_size):

        directory.mkdir(parents=True, exist_ok=True)

        self.directory = directory
        self.shard_size = shard_size
        self.shard_index = 0
        self.count = 0
        self.buffer = None
        self.spawns = []

    def _allocate(self, record):

        self.buffer = {
            name: np.zeros(self.shard_size, dtype=dtype)
            for name, dtype in STEP_FIELDS.items()
        }

        for name, value in record.items():
            if isinstance(value, np.ndarray):
                self.buffer[name] = np.zeros(
                    (self.shard_size, MAX_OBJECTS),
                    dtype=value.dtype
                )

    def add(self, record):

        if self.buffer is None:
            self._allocate(record)

        for name, array in self.buffer.items():
            array[self.count] = record[name]

        for spawn in record["spawns"]:
            self.spawns.append((self.count, spawn))

        self.count += 1

        if self.count == self.shard_size:
            self.flush()

    def flush(self):

        if self.count == 0:
            return

        arrays = {
            name: array[:self.count]
            for name, array in self.buffer.items()
        }

        # spawn_step: ayni parca icindeki gecis satirinin indeksi
        arrays["spawn_step"] = np.array(
            [row for row, _ in self.spawns],
            dtype=np.int32
        )

        for name, dtype in SPAWN_FIELDS.items():
            arrays[f"spawn_{name}"] = np.array(
                [spawn[name] for _, spawn in self.spawns],
                dtype=dtype
            )

        path = self.directory / f"shard_{self.shard_index:05d}.npz"

        np.savez_compressed(path, **arrays)

        self.shard_index += 1
        self.count = 0
        self.spawns = []


class Statistics:

    def __init__(self, boundary_px):

        self.boundary_px = boundary_px
        self.steps = 0
        self.episodes = 0
        self.levels = np.zeros(MAX_LEVEL, dtype=np.int64)
        self.actions = np.zeros(3, dtype=np.int64)
        self.policies = np.zeros(len(POLICIES), dtype=np.int64)
        self.outcomes = np.zeros(len(OUTCOME_NAMES), dtype=np.int64)
        self.spawn_kinds = np.zeros(len(KINDS), dtype=np.int64)
        self.boundary_hit = 0
        self.boundary_miss = 0

    def add(self, record):

        self.steps += 1
        self.levels[record["level"] - 1] += 1
        self.actions[record["action"]] += 1
        self.policies[record["policy"]] += 1

        valid = record["obj_uid"] >= 0
        outcome = record["outcome"][valid]

        self.outcomes += np.bincount(
            outcome,
            minlength=len(OUTCOME_NAMES)
        )

        for spawn in record["spawns"]:
            self.spawn_kinds[spawn["kind"]] += 1

        # Her nesne gecisi icin sepet sinirina yakin temaslar
        near = (
            np.abs(record["contact_margin"][valid]) <= self.boundary_px
        )
        caught = np.isin(outcome, [FRUIT_CAUGHT, TRASH_CAUGHT])

        self.boundary_hit += int((near & caught).sum())
        self.boundary_miss += int((near & ~caught).sum())

    def as_dict(self):

        return {
            "steps": self.steps,
            "episodes": self.episodes,
            "steps_per_level": self.levels.tolist(),
            "actions": self.actions.tolist(),
            "steps_per_policy": dict(
                zip(POLICIES, self.policies.tolist())
            ),
            "outcomes": dict(
                zip(OUTCOME_NAMES[1:], self.outcomes[1:].tolist())
            ),
            "spawns_per_kind": dict(
                zip(KINDS, self.spawn_kinds.tolist())
            ),
            "boundary_px": self.boundary_px,
            "boundary_object_steps_caught": self.boundary_hit,
            "boundary_object_steps_not_caught": self.boundary_miss
        }

    def short_line(self):

        o = self.outcomes
        groups = [
            int(self.levels[i:i + 5].sum()) for i in range(0, MAX_LEVEL, 5)
        ]

        return (
            f"meyve +{o[1]}/-{o[3]} | cop yakalanan {o[2]}, "
            f"kacinilan {o[4]} | sinir {self.boundary_hit}/"
            f"{self.boundary_miss} | seviye[1-5,6-10,11-15,16-20]={groups}"
        )


class Behaviour:
    """Veri toplama davranislari. MPC planlayicisi DEGILDIR."""

    def __init__(self, models):

        self.models = models

    def start_episode(self, policy, rng):

        self.policy = policy
        self.rng = rng
        self.model_index = -1
        self.sticky_action = 0
        self.sticky_left = 0

        if policy.startswith("dqn"):
            self.model_index = int(rng.integers(len(self.models)))

        self.epsilon = 0.35 if policy == "dqn_noisy" else 0.02
        self.offsets = {}

    def act(self, observation, env):

        if self.policy.startswith("dqn"):

            if self.rng.random() < self.epsilon:
                return int(self.rng.integers(3))

            action, _ = self.models[self.model_index][1].predict(
                observation,
                deterministic=True
            )

            return int(action)

        if self.policy == "sticky":
            return self._sticky()

        return self._boundary(env.game)

    def _sticky(self):

        if self.sticky_left == 0:
            self.sticky_action = int(self.rng.integers(3))
            self.sticky_left = int(self.rng.integers(2, 9))

        self.sticky_left -= 1

        return self.sticky_action

    def _boundary(self, game):
        """Sepet kenarini yaklasan nesnenin yakalama sinirina goturur."""

        coming = [o for o in game.objects if o.y - o.radius <= PLAYER_Y + CATCH_DEPTH]

        if not coming or self.rng.random() < 0.10:
            return self._sticky()

        target = min(coming, key=lambda o: (PLAYER_Y - o.y - o.radius) / o.speed)
        key = id(target), target.x

        if key not in self.offsets:
            edge = game.player_width / 2 + target.radius
            side = 1 if self.rng.random() < 0.5 else -1
            self.offsets[key] = side * (edge + self.rng.uniform(-8, 8))

        difference = target.x + self.offsets[key] - game.player_x

        if abs(difference) <= game.player_speed * 2:
            return 0

        return 1 if difference < 0 else 2


def load_models(models_dir, train_steps):

    paths = []

    for path in sorted(models_dir.glob("*/final_model.zip")):
        match = MODEL_PATTERN.fullmatch(path.parent.name)
        if match and int(match.group(3)) == train_steps:
            paths.append(path)

    if not paths:
        raise FileNotFoundError(
            f"{models_dir} altinda {train_steps} adimlik DQN modeli yok. "
            f"--models-dir / --model-steps kontrol edin ya da --no-dqn "
            f"kullanin."
        )

    from stable_baselines3 import DQN
    import torch

    torch.set_num_threads(1)

    return [
        (p.parent.name, DQN.load(str(p), device="cpu"))
        for p in paths
    ]


def parse_mix(text, use_dqn):

    mix = dict.fromkeys(POLICIES, 0.0)

    for part in text.split(","):
        name, value = part.split("=")
        if name.strip() not in mix:
            raise ValueError(f"Bilinmeyen davranis: {name}")
        mix[name.strip()] = float(value)

    if not use_dqn:
        mix["dqn"] = mix["dqn_noisy"] = 0.0

    weights = np.array([mix[p] for p in POLICIES])

    if (weights < 0).any() or weights.sum() <= 0:
        raise ValueError("Gecersiz --mix")

    return weights / weights.sum()


def split_sizes(total, val_fraction, test_fraction):

    val = int(round(total * val_fraction))
    test = int(round(total * test_fraction))
    train = total - val - test

    if min(train, val, test) <= 0:
        raise ValueError("Her bolum en az 1 adim icermeli")

    return {"train": train, "val": val, "test": test}


def check_seed_separation():

    ranges = list(SPLIT_SEEDS.values()) + RESERVED_SEEDS

    for i, a in enumerate(ranges):
        for b in ranges[i + 1:]:
            if max(a.start, b.start) < min(a.stop, b.stop):
                raise RuntimeError(f"Seed araliklari cakisiyor: {a}, {b}")


def format_time(seconds):

    seconds = int(seconds)

    return (
        f"{seconds // 3600:02d}:{seconds % 3600 // 60:02d}:"
        f"{seconds % 60:02d}"
    )


def build_parser():

    parser = argparse.ArgumentParser()

    parser.add_argument("--steps", type=int, default=50_000)
    parser.add_argument("--run-name", default="pilot")
    parser.add_argument("--output-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--models-dir", type=Path, default=ROOT / "models")
    parser.add_argument("--model-steps", type=int, default=2_000_000)
    parser.add_argument("--no-dqn", action="store_true")
    parser.add_argument("--mix", default=DEFAULT_MIX)
    parser.add_argument(
        "--scenario",
        default="normal",
        choices=list(SCENARIOS)
    )
    parser.add_argument("--val-fraction", type=float, default=0.10)
    parser.add_argument("--test-fraction", type=float, default=0.10)
    parser.add_argument("--min-episode", type=int, default=150)
    parser.add_argument("--max-episode", type=int, default=450)
    parser.add_argument("--shard-size", type=int, default=10_000)
    parser.add_argument("--boundary-px", type=float, default=12.0)
    parser.add_argument("--log-every", type=float, default=5.0)
    parser.add_argument("--master-seed", type=int, default=7)

    return parser


def main(argv=None):

    args = build_parser().parse_args(argv)

    check_seed_separation()

    sizes = split_sizes(
        args.steps,
        args.val_fraction,
        args.test_fraction
    )

    weights = parse_mix(args.mix, use_dqn=not args.no_dqn)

    models = []

    if weights[:2].sum() > 0:
        models = load_models(args.models_dir, args.model_steps)

    run_dir = args.output_root / args.run_name

    if run_dir.exists():
        sys.exit(
            f"HATA: {run_dir} zaten var. Uzerine yazilmaz; "
            f"farkli bir --run-name secin."
        )

    run_dir.mkdir(parents=True)

    print(f"Cikti: {run_dir}")
    print(f"DQN modeli: {len(models)} | Bolumler: {sizes}")

    env = RecordingEnv(
        FruitEnv(
            scenario=args.scenario,
            max_seconds=300,
            frame_skip=4
        )
    )

    behaviour = Behaviour(models)

    manifest = {
        "arguments": {
            k: str(v) if isinstance(v, Path) else v
            for k, v in vars(args).items()
        },
        "completed": False,
        "models": [name for name, _ in models],
        "policies": POLICIES,
        "kinds": KINDS,
        "outcomes": OUTCOME_NAMES,
        "splits": {}
    }

    def save_manifest():
        with open(run_dir / "manifest.json", "w", encoding="utf-8") as file:
            json.dump(manifest, file, indent=2)

    save_manifest()

    start_time = time.time()
    last_log = start_time
    total_done = 0
    episode_id = 0

    for split_index, (split, target) in enumerate(sizes.items()):

        rng = np.random.default_rng([args.master_seed, split_index])
        writer = ShardWriter(run_dir / split, args.shard_size)
        stats = Statistics(args.boundary_px)
        seeds = iter(SPLIT_SEEDS[split])

        while stats.steps < target:

            env_seed = next(seeds)
            episode_rng = np.random.default_rng([args.master_seed, env_seed])

            # En az veri toplanan 3 seviyeden biri
            level_order = np.lexsort((rng.random(MAX_LEVEL), stats.levels))
            start_level = int(rng.choice(level_order[:3])) + 1

            # Hedef orana gore en geride kalan davranis
            deficit = weights * (stats.steps + 1) - stats.policies
            deficit[weights == 0] = -np.inf
            policy_index = int(np.argmax(deficit))

            behaviour.start_episode(POLICIES[policy_index], episode_rng)

            observation, _ = env.reset(
                seed=env_seed,
                start_level=start_level
            )

            length = int(
                episode_rng.integers(
                    args.min_episode,
                    args.max_episode + 1
                )
            )

            for step_idx in range(min(length, target - stats.steps)):

                action = behaviour.act(observation, env)

                observation, _, terminated, truncated, _ = env.step(action)

                record = env.last_record
                record.update({
                    "episode_id": episode_id,
                    "env_seed": env_seed,
                    "step_idx": step_idx,
                    "policy": policy_index,
                    "model": behaviour.model_index
                })

                writer.add(record)
                stats.add(record)
                total_done += 1

                now = time.time()

                if now - last_log >= args.log_every:

                    last_log = now
                    speed = total_done / (now - start_time)

                    print(
                        f"%{100 * total_done / args.steps:5.1f} | {split} | "
                        f"{speed:6.0f} adim/sn | kalan "
                        f"{format_time((args.steps - total_done) / speed)} | "
                        f"{stats.short_line()}",
                        flush=True
                    )

                if terminated or truncated:
                    break

            stats.episodes += 1
            episode_id += 1

        writer.flush()

        manifest["splits"][split] = {
            **stats.as_dict(),
            "first_env_seed": SPLIT_SEEDS[split].start,
            "last_env_seed": env_seed
        }

        save_manifest()
        print_summary(split, stats)

    env.close()

    manifest["completed"] = True
    manifest["seconds"] = time.time() - start_time
    save_manifest()

    print(
        f"\nTAMAMLANDI: {total_done} adim, "
        f"{format_time(manifest['seconds'])}"
    )


def print_summary(split, stats):

    print(f"\n--- {split}: {stats.steps} adim, {stats.episodes} oyun ---")

    for key, value in stats.as_dict().items():
        if key not in ("steps", "episodes"):
            print(f"  {key}: {value}")

    rare = [
        i + 1 for i, n in enumerate(stats.levels)
        if n < 0.02 * stats.steps
    ]

    if rare:
        print(f"  UYARI: %2'den az temsil edilen seviyeler: {rare}")

    print()


if __name__ == "__main__":
    main()
