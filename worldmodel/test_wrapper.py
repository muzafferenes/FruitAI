"""Veri altyapisi testleri.

Proje kokunden:
    python -m unittest worldmodel.test_wrapper -v
"""

import contextlib
import io
import json
import tempfile
import unittest
from dataclasses import astuple
from pathlib import Path

import numpy as np

from environment import FruitEnv
from game import FruitGame, MAX_OBJECTS
from scenarios import SCENARIOS

from worldmodel import collect_data
from worldmodel.data_wrapper import (
    RecordingEnv,
    ALIVE,
    FRUIT_CAUGHT,
    TRASH_CAUGHT,
    FRUIT_MISSED,
    TRASH_AVOIDED,
    LEVEL_FRAMES,
    SPAWN_Y,
    COUNTER_NAMES
)


GAME_STATE = [
    "player_x", "score", "lives", "frame", "level", "done",
    "spawn_timer", "total_reward", "fruits_spawned", "trash_spawned",
    *COUNTER_NAMES
]


def follow_action(game, rng):
    """Testte olay cesitliligi saglamak icin: nesneye git veya rastgele."""

    if not game.objects or rng.random() < 0.35:
        return int(rng.integers(3))

    target = max(game.objects, key=lambda o: o.y)

    return 1 if target.x < game.player_x else 2


class EquivalenceTest(unittest.TestCase):

    def assert_same(self, original, wrapped):

        for name in GAME_STATE:
            self.assertEqual(
                getattr(original.game, name),
                getattr(wrapped.game, name),
                name
            )

        self.assertEqual(
            [astuple(o) for o in original.game.objects],
            [astuple(o) for o in wrapped.game.objects]
        )

        self.assertEqual(
            original.game.rng.getstate(),
            wrapped.game.rng.getstate()
        )

    def run_pair(self, scenario, group, seed, start_level=1,
                 max_seconds=300, steps=400):

        kwargs = dict(
            scenario=scenario,
            group=group,
            max_seconds=max_seconds,
            frame_skip=4
        )

        original = FruitEnv(**kwargs)
        wrapped = RecordingEnv(FruitEnv(**kwargs))

        obs_a, info_a = original.reset(seed=seed)
        obs_b, info_b = wrapped.reset(seed=seed, start_level=start_level)

        if start_level > 1:
            original.game.frame = (start_level - 1) * LEVEL_FRAMES
            original.game.level = start_level
            obs_a = original._get_obs()
            info_a = original.game.get_stats()

        np.testing.assert_array_equal(obs_a, obs_b)
        self.assertEqual(info_a, info_b)
        self.assert_same(original, wrapped)

        rng = np.random.default_rng(seed)
        terminated = truncated = False

        for _ in range(steps):

            action = follow_action(original.game, rng)

            a = original.step(action)
            b = wrapped.step(action)

            np.testing.assert_array_equal(a[0], b[0])
            self.assertEqual(a[1:], b[1:])  # odul, bitis, info
            self.assert_same(original, wrapped)

            terminated, truncated = a[2], a[3]

            if terminated or truncated:
                break

        wrapped.close()
        original.close()

        return terminated, truncated

    def test_all_scenarios_and_groups(self):

        terminated_count = 0

        for scenario in SCENARIOS:
            for group in (None, "A", "E"):
                for seed in (1, 2):
                    terminated, _ = self.run_pair(scenario, group, seed)
                    terminated_count += terminated

        self.assertGreater(terminated_count, 0)

    def test_high_levels(self):

        for level in (5, 10, 15, 20):
            for seed in (3, 4, 5):
                self.run_pair("chaos", "E", seed, start_level=level)

    def test_truncation(self):

        results = [
            self.run_pair("normal", None, seed, max_seconds=2)
            for seed in range(5)
        ]

        self.assertTrue(any(truncated for _, truncated in results))

    def test_close_restores_original_step(self):

        env = FruitEnv()
        wrapped = RecordingEnv(env)

        with self.assertRaises(RuntimeError):
            RecordingEnv(env)

        wrapped.close()

        self.assertIs(env.game.step.__func__, FruitGame.step)


class TrackingTest(unittest.TestCase):

    def test_identity_and_events(self):

        env = RecordingEnv(FruitEnv(group="E"))
        rng = np.random.default_rng(0)
        seen = set()

        for episode in range(30):

            env.reset(seed=100 + episode, start_level=1 + episode % 20)
            previous = None

            for _ in range(300):

                action = follow_action(env.game, rng)
                *_, terminated, truncated, _ = env.step(action)
                r = env.last_record
                valid = r["obj_uid"] >= 0
                uids = r["obj_uid"][valid]

                self.assertEqual(len(set(uids)), len(uids))
                self.assertLessEqual(int(valid.sum()), MAX_OBJECTS)

                # Bir adimin sonu, sonraki adimin basi ile ayni nesnelerdir
                if previous is not None:
                    self.check_continuity(previous, r)

                # Konum degisimi = hiz * islenen kare sayisi
                np.testing.assert_allclose(
                    r["next_y"][valid] - r["obj_y"][valid],
                    r["obj_speed"][valid] * r["obj_frames"][valid],
                    atol=1e-3
                )
                np.testing.assert_array_equal(
                    r["next_x"][valid], r["obj_x"][valid]
                )

                if not terminated:
                    alive = valid & (r["outcome"] == ALIVE)
                    self.assertTrue(
                        (r["obj_frames"][alive] == r["n_frames"]).all()
                    )

                for spawn in r["spawns"]:
                    self.assertAlmostEqual(
                        spawn["y_end"] - spawn["speed"] * spawn["frames"],
                        SPAWN_Y,
                        places=6
                    )

                seen.update(r["outcome"][valid].tolist())
                previous = r

                if terminated or truncated:
                    break

        env.close()

        for outcome in (FRUIT_CAUGHT, TRASH_CAUGHT,
                        FRUIT_MISSED, TRASH_AVOIDED):
            self.assertIn(outcome, seen)

    def check_continuity(self, previous, current):

        expected = {}

        for i, uid in enumerate(previous["obj_uid"]):
            if uid >= 0 and previous["outcome"][i] == ALIVE:
                expected[int(uid)] = previous["next_y"][i]

        for spawn in previous["spawns"]:
            expected[spawn["uid"]] = np.float32(spawn["y_end"])

        actual = {
            int(uid): current["obj_y"][i]
            for i, uid in enumerate(current["obj_uid"])
            if uid >= 0
        }

        self.assertEqual(expected, actual)


class CollectorTest(unittest.TestCase):

    def test_seed_ranges_are_separate(self):

        collect_data.check_seed_separation()

        for seed in (20000, 20099, 50000):
            for split in collect_data.SPLIT_SEEDS.values():
                self.assertNotIn(seed, split)

    def test_small_collection(self):

        with tempfile.TemporaryDirectory() as directory:

            with contextlib.redirect_stdout(io.StringIO()):
                collect_data.main([
                    "--no-dqn",
                    "--steps", "1500",
                    "--shard-size", "400",
                    "--output-root", directory,
                    "--run-name", "smoke"
                ])

            run = Path(directory) / "smoke"

            with open(run / "manifest.json", encoding="utf-8") as file:
                manifest = json.load(file)

            self.assertTrue(manifest["completed"])

            totals = {}
            seeds = {}

            for split in ("train", "val", "test"):

                totals[split] = 0
                seeds[split] = set()

                for path in sorted((run / split).glob("*.npz")):
                    with np.load(path) as data:
                        rows = len(data["action"])
                        totals[split] += rows
                        seeds[split].update(data["env_seed"].tolist())
                        self.assertEqual(
                            data["obj_uid"].shape, (rows, MAX_OBJECTS)
                        )
                        if len(data["spawn_step"]):
                            self.assertLess(data["spawn_step"].max(), rows)

            self.assertEqual(
                totals, {"train": 1200, "val": 150, "test": 150}
            )
            self.assertFalse(seeds["train"] & seeds["val"])
            self.assertFalse(seeds["train"] & seeds["test"])
            self.assertFalse(seeds["val"] & seeds["test"])


if __name__ == "__main__":
    unittest.main()
