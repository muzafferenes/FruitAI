"""Ablasyon altyapisi testleri (egitilmis checkpoint gerektirmez).

    python -m unittest worldmodel.test_experiments -v
"""

import contextlib
import dataclasses
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from environment import FruitEnv
from game import FallingObject

from worldmodel import collect_data, horizon_validity, run_experiments
from worldmodel.planner import (
    CEMPlanner, LearnedPredictor, MPCConfig, decode_observation
)
from worldmodel.prediction_noise import NoisyPredictor
from worldmodel.reactive_agent import ReactiveAgent
from worldmodel.test_planner import random_checkpoint

CPU = torch.device("cpu")


def quiet(function, argv):
    with contextlib.redirect_stdout(io.StringIO()):
        return function(argv)


def observation_with(objects, seed=4_900_000):

    env = FruitEnv()
    env.reset(seed=seed)
    env.game.objects = objects

    return env, env._get_obs()


class NoiseTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        cls.path = Path(cls.directory.name) / "model.pt"
        random_checkpoint(cls.path)
        cls.base = LearnedPredictor(cls.path, CPU)

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def prepared(self, sigma, seed=1, mode="persistent", axes="xy"):

        _, obs = observation_with([
            FallingObject(100.0, 200.0, 6.0, "apple", 13, False),
            FallingObject(200.0, 300.0, 7.0, "brick", 19, True)
        ])
        predictor = NoisyPredictor(self.base, sigma, mode, axes, seed)
        planner = CEMPlanner(predictor, MPCConfig(horizon=8))
        planner.reset(5)
        state = decode_observation(obs, CPU)
        prepared = predictor.prepare(state, planner.config, planner.generator)

        return prepared, state

    def test_sigma_zero_equals_baseline_planner(self):

        env = FruitEnv()
        observation, _ = env.reset(seed=4_900_001)
        plain = CEMPlanner(self.base, MPCConfig(horizon=8))
        noisy = CEMPlanner(
            NoisyPredictor(self.base, 0.0), MPCConfig(horizon=8)
        )

        for _ in range(25):
            plain.reset(3)
            noisy.reset(3)
            action = plain.act(observation)
            self.assertEqual(action, noisy.act(observation))
            observation, *_ = env.step(action)

    def test_reproducible_and_common_random_numbers(self):

        a, _ = self.prepared(2.0, seed=1)
        b, _ = self.prepared(2.0, seed=1)
        c, _ = self.prepared(2.0, seed=2)
        base, _ = self.prepared(0.0, seed=1)
        big, _ = self.prepared(10.0, seed=1)

        self.assertTrue(torch.equal(a["y"], b["y"]))
        self.assertFalse(torch.equal(a["y"], c["y"]))
        # ayni birim gurultu: sigma 5 kat -> sapma 5 kat
        small = a["next_y"] - base["next_y"]
        large = big["next_y"] - base["next_y"]
        self.assertGreater(float(small.abs().max()), 0)
        self.assertTrue(torch.allclose(5 * small, large, atol=1e-3))

    def test_noise_only_affects_predictions(self):

        base, state = self.prepared(0.0)
        noisy, _ = self.prepared(5.0)
        present = len(state.x)

        # gozlenen baslangic konumu (adim 0) bozulmaz
        self.assertTrue(torch.equal(noisy["x"][:, 0, :present],
                                    base["x"][:, 0, :present]))
        self.assertTrue(torch.equal(noisy["y"][:, 0, :present],
                                    base["y"][:, 0, :present]))
        # tahminler bozulur
        self.assertFalse(torch.equal(noisy["next_y"], base["next_y"]))
        self.assertFalse(torch.equal(noisy["x"][:, 1:], base["x"][:, 1:]))
        # hiz, yaricap, tur, varlik degismez
        for key in ("speed", "radius", "exists", "trash"):
            self.assertTrue(torch.equal(noisy[key], base[key]))

    def test_modes_and_axes(self):

        base, _ = self.prepared(0.0)
        x_only, _ = self.prepared(5.0, axes="x")
        self.assertTrue(torch.equal(x_only["y"], base["y"]))
        self.assertFalse(torch.equal(x_only["x"], base["x"]))

        persistent, _ = self.prepared(5.0, mode="persistent")
        jitter, _ = self.prepared(5.0, mode="jitter")
        shift = (persistent["x"] - base["x"])[:, 1:]
        self.assertTrue(torch.allclose(
            shift, shift[:, :1].expand_as(shift), atol=1e-3
        ))
        shift = (jitter["x"] - base["x"])[:, 1:]
        self.assertFalse(torch.allclose(
            shift, shift[:, :1].expand_as(shift), atol=1e-3
        ))

    def test_candidates_share_noise_and_game_is_untouched(self):

        env, obs = observation_with([
            FallingObject(100.0, 200.0, 6.0, "apple", 13, False)
        ])
        before = [dataclasses.astuple(o) for o in env.game.objects]
        position = env.game.player_x

        predictor = NoisyPredictor(self.base, 10.0, seed=3)
        planner = CEMPlanner(predictor, MPCConfig(horizon=8))
        planner.reset(1)
        _, info = planner.plan(obs)

        actions = torch.zeros(3, 8, dtype=torch.long)
        catch, _, _ = predictor.events(info["prepared"], actions)
        self.assertTrue(torch.equal(catch[0], catch[1]))
        self.assertEqual(
            before, [dataclasses.astuple(o) for o in env.game.objects]
        )
        self.assertEqual(position, env.game.player_x)

    def test_extreme_horizons_run(self):

        env = FruitEnv()
        observation, _ = env.reset(seed=4_900_002)

        for h in (1, 32):
            planner = CEMPlanner(
                NoisyPredictor(self.base, 5.0), MPCConfig(horizon=h)
            )
            planner.reset(0)
            self.assertIn(planner.act(observation), (0, 1, 2))


class ReactiveTest(unittest.TestCase):

    def test_dodges_trash_above_basket(self):

        env, obs = observation_with([
            FallingObject(env_x := 150.0, 380.0, 8.0, "brick", 19, True)
        ])
        action = ReactiveAgent().act(obs)
        self.assertIn(action, (1, 2))

    def test_chases_fruit(self):

        env, obs = observation_with([
            FallingObject(40.0, 200.0, 5.0, "apple", 13, False)
        ])
        self.assertEqual(ReactiveAgent().act(obs), 1)
        env, obs = observation_with([
            FallingObject(260.0, 200.0, 5.0, "apple", 13, False)
        ])
        self.assertEqual(ReactiveAgent().act(obs), 2)

    def test_does_not_walk_under_trash_for_fruit(self):

        env, obs = observation_with([
            FallingObject(60.0, 200.0, 5.0, "apple", 13, False),
            FallingObject(80.0, 330.0, 6.0, "brick", 19, True)
        ])
        self.assertEqual(ReactiveAgent().act(obs), 0)

    def test_plays_full_game_deterministically(self):

        def play():
            env = FruitEnv(max_seconds=20)
            observation, _ = env.reset(seed=4_900_003)
            agent, done = ReactiveAgent(), False
            while not done:
                observation, _, t, tr, info = env.step(agent.act(observation))
                done = t or tr
            return info["score"], info["frame"] if "frame" in info else 0

        self.assertEqual(play(), play())

    def test_has_no_model(self):

        self.assertFalse(hasattr(ReactiveAgent(), "model"))


class RunnerTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        cls.root = Path(cls.directory.name)
        cls.checkpoint = cls.root / "model.pt"
        random_checkpoint(cls.checkpoint)

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def arguments(self, name, *extra):
        return [
            "--checkpoint", str(self.checkpoint), "--name", name,
            "--output-root", str(self.root / "out"),
            "--horizons", "1,4", "--sigmas", "0,5", "--noise-horizon", "4",
            "--episodes", "2", "--max-seconds", "2", "--device", "cpu",
            *extra
        ]

    def test_config_deduplication(self):

        configs = run_experiments.build_configs(
            {"horizon", "noise", "reactive"}, (1, 4, 8, 16, 24, 32),
            (0, 2, 5, 10, 20), 16
        )
        ids = [c.id for c in configs]
        self.assertEqual(len(ids), 6 + 4 + 1)
        self.assertEqual(len(set(ids)), len(ids))
        self.assertIn("mpc_H16_noise0", ids)

    def test_resume_matches_uninterrupted_run(self):

        quiet(run_experiments.main, self.arguments("full"))
        quiet(run_experiments.main, self.arguments(
            "cut", "--max-episodes-this-run", "3"
        ))

        cut = self.root / "out" / "cut"
        rows = run_experiments.read_journal(cut / "episodes.jsonl")
        self.assertEqual(len(rows), 3)

        # Yarim yazilmis satir devami bozmaz
        with open(cut / "episodes.jsonl", "a", encoding="utf-8") as file:
            file.write('{"config_id": "mpc_H1_no')

        quiet(run_experiments.main, self.arguments("cut"))

        def scores(name):
            rows = run_experiments.read_journal(
                self.root / "out" / name / "episodes.jsonl"
            )
            keys = [(r["config_id"], r["seed"]) for r in rows]
            self.assertEqual(len(keys), len(set(keys)))
            return {k: r["score"] for k, r in zip(keys, rows)}

        self.assertEqual(scores("full"), scores("cut"))
        self.assertEqual(len(scores("cut")), 3 * 2 + 1 * 2 + 0)  # H1,H4,H4s5,+r

        for name in ("episodes.csv", "summary.csv", "summary.json",
                     "manifest.json"):
            self.assertTrue((self.root / "out" / "cut" / name).exists())

    def test_resume_rejects_changed_settings(self):

        quiet(run_experiments.main, self.arguments(
            "guard", "--max-episodes-this-run", "1"
        ))

        with self.assertRaises(SystemExit):
            run_experiments.main(self.arguments("guard", "--gamma", "0.9"))

    def test_main_and_dev_seeds_but_never_test_seeds(self):

        for seed_set, start in run_experiments.SEED_SETS.items():
            self.assertEqual(
                start, 4_900_000 if seed_set == "dev" else 4_000_000
            )

        with self.assertRaises(ValueError):
            run_experiments.main(self.arguments(
                "bad", "--seed-start", "20000"
            ))

    def test_estimate_writes_nothing(self):

        before = set((self.root / "out").glob("*")) if (
            self.root / "out").exists() else set()
        quiet(run_experiments.main, self.arguments("est", "--estimate"))
        after = set((self.root / "out").glob("*")) if (
            self.root / "out").exists() else set()
        self.assertEqual(before, after)


class ValidityTest(unittest.TestCase):

    def test_unmeasurable_check_is_flagged_not_passed(self):

        entry = {
            "object_y_mae": None, "phantom_catch_mass": 0.0,
            "spawn_count_mae": 0.0,
            "trash_caught": {"pr_auc": 1.0, "ece": 0.0}
        }
        args = type("A", (), dict(
            max_y_mae=6.0, min_pr_auc=0.9, max_ece=0.05,
            max_phantom=0.02, max_spawn_mae=1.0
        ))
        checks, _ = horizon_validity.verdicts({32: entry}, 16, args)
        self.assertEqual(checks[32]["not_measurable"], ["y_mae"])
        self.assertEqual(checks[32]["failed_checks"], [])

    def test_runs_beyond_training_horizon_and_blocks_test_split(self):

        with tempfile.TemporaryDirectory() as directory:

            root = Path(directory)
            quiet(collect_data.main, [
                "--no-dqn", "--steps", "20000", "--shard-size", "2000",
                "--output-root", str(root), "--run-name", "data",
                "--min-episode", "150", "--max-episode", "300"
            ])
            random_checkpoint(root / "model.pt")
            checkpoint = torch.load(root / "model.pt", weights_only=True)
            checkpoint["config"]["stages"] = "1:10,16:10"
            torch.save(checkpoint, root / "model.pt")

            quiet(horizon_validity.main, [
                "--data", str(root / "data"),
                "--checkpoint", str(root / "model.pt"),
                "--windows", "200", "--device", "cpu", "--samples", "4"
            ])

            with open(root / "horizon_validity.json", encoding="utf-8") as f:
                report = json.load(f)

            self.assertEqual(report["trained_max_horizon"], 16)
            self.assertTrue(report["report"]["32"]["beyond_training"])
            self.assertFalse(report["report"]["16"]["beyond_training"])
            json.loads(json.dumps(report), parse_constant=self.fail)  # NaN yok

            with self.assertRaises(SystemExit):
                horizon_validity.main([
                    "--data", str(root / "data"),
                    "--checkpoint", str(root / "model.pt"),
                    "--windows", "50", "--device", "cpu"
                ])  # cikti var: --overwrite gerekir


if __name__ == "__main__":
    unittest.main()
