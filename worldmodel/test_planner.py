"""CEM-MPC testleri (egitilmis checkpoint veya DQN gerektirmez).

    python -m unittest worldmodel.test_planner -v
"""

import contextlib
import io
import itertools
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from environment import FruitEnv
from game import FallingObject
from reward_system import get_trash_penalty

from worldmodel import evaluate_mpc
from worldmodel.model import WorldModel
from worldmodel.physics_mpc import PhysicsPredictor
from worldmodel.planner import (
    CEMPlanner, LearnedPredictor, MPCConfig, RewardWeights,
    decode_observation, hit_distribution, score_events
)

CPU = torch.device("cpu")


def random_checkpoint(path):
    torch.manual_seed(0)
    model = WorldModel(32)
    model.kind_radius.fill_(14)
    torch.save({
        "hidden": 32, "model": model.state_dict(), "iteration": 0,
        "config": {"scenario": "normal"}
    }, path)


def brute_force(catch, exited, trash, lives, levels, weights, gamma):
    """Tum olay kombinasyonlarini tek tek sayan bagimsiz hesap."""

    horizon, size = catch.shape
    zero = np.zeros((1, size))
    dc = np.diff(np.vstack([zero, catch]), axis=0)
    de = np.diff(np.vstack([zero, exited]), axis=0)
    options = []

    for j in range(size):
        items = [(None, None, 1 - catch[-1, j] - exited[-1, j])]
        items += [(k, "c", dc[k, j]) for k in range(horizon)]
        items += [(k, "e", de[k, j]) for k in range(horizon)]
        options.append(items)

    total = 0.0

    for combo in itertools.product(*options):

        probability = np.prod([c[2] for c in combo])
        left, reward = lives, 0.0

        for k in range(horizon):

            if left <= 0:
                break

            now = [(j, kind) for j, (step, kind, _) in enumerate(combo)
                   if step == k]

            for j, kind in now:
                if not trash[j]:
                    value = (weights.fruit if kind == "c"
                             else weights.missed_fruit)
                    reward += gamma ** k * value

            for j, kind in now:
                if trash[j] and kind == "c" and left > 0:
                    value = (get_trash_penalty(weights.group, left, levels[k])
                             if weights.group else weights.trash)
                    left -= 1
                    if left == 0:
                        value += weights.game_over
                    reward += gamma ** k * value

        total += probability * reward

    return total


class ScoringTest(unittest.TestCase):

    def test_matches_brute_force(self):

        rng = np.random.default_rng(0)
        trash = np.array([True, True, True, False])

        for group in (None, "E"):
            for lives in (1, 2, 3):

                p = rng.dirichlet(np.ones(7), size=4).T  # 3 yakala, 3 cik
                catch = np.cumsum(p[:3], axis=0)
                exited = np.cumsum(p[3:6], axis=0)
                weights = RewardWeights(group=group)
                score, _, _ = score_events(
                    torch.tensor(catch)[None, None],
                    torch.tensor(exited)[None, None],
                    torch.tensor(trash)[None], lives, [3, 4, 4], weights, 0.9
                )
                self.assertAlmostEqual(
                    float(score[0]),
                    brute_force(catch, exited, trash, lives, [3, 4, 4],
                                weights, 0.9),
                    places=5
                )

    def test_object_is_counted_once(self):

        catch = torch.ones(1, 1, 8, 1)  # ilk adimda yakalandi, sonra ayni
        score, _, _ = score_events(
            catch, torch.zeros_like(catch), torch.tensor([[False]]), 3,
            [1] * 8, RewardWeights(), 1.0
        )
        self.assertAlmostEqual(float(score[0]), 10.0, places=5)

    def test_terminal_penalty_stops_rewards(self):

        catch = torch.zeros(1, 1, 3, 2)
        catch[..., 0, 0] = 0
        catch[:, :, :, 0] = 1      # cop: adim 0
        catch[:, :, 2, 1] = 1      # meyve: adim 2 (oyun bitmis)
        score, _, death = score_events(
            catch, torch.zeros_like(catch), torch.tensor([[True, False]]), 1,
            [1] * 3, RewardWeights(), 1.0
        )
        self.assertAlmostEqual(float(score[0]), -50.0, places=5)
        self.assertEqual(float(death[0]), 1.0)

    def test_hit_distribution(self):

        dist = hit_distribution(torch.full((5,), 0.5))
        np.testing.assert_allclose(
            dist.numpy(), [1 / 32, 5 / 32, 10 / 32, 16 / 32], atol=1e-6
        )


class PlannerTest(unittest.TestCase):

    def test_observation_decoding(self):

        env = FruitEnv()
        observation, _ = env.reset(seed=4_000_000)

        for _ in range(40):
            observation, *_ = env.step(0)

        game = env.game
        state = decode_observation(observation, CPU)
        self.assertAlmostEqual(state.player_x, game.player_x, places=3)
        self.assertEqual((state.lives, state.level), (game.lives, game.level))
        self.assertEqual(len(state.x), len(game.objects))
        np.testing.assert_allclose(
            sorted(state.y.tolist()),
            sorted(min(o.y, 550) for o in game.objects), atol=1e-3
        )

    def test_physics_reference_dodges_trash(self):

        env = FruitEnv()
        env.reset(seed=4_000_001)
        env.game.objects = [
            FallingObject(150.0, 300.0, 6.0, "brick", 19, True)
        ]
        planner = CEMPlanner(PhysicsPredictor(CPU), MPCConfig())
        action, info = planner.plan(env._get_obs())
        self.assertIn(action, (1, 2))
        self.assertEqual(info["best"]["risk"], 0.0)

    def test_learned_planner_shares_futures_and_is_reproducible(self):

        with tempfile.TemporaryDirectory() as directory:

            path = Path(directory) / "model.pt"
            random_checkpoint(path)
            planner = CEMPlanner(LearnedPredictor(path, CPU), MPCConfig())
            env = FruitEnv()
            observation, _ = env.reset(seed=4_000_002)

            for _ in range(20):
                observation, *_ = env.step(0)

            planner.reset(1)
            first, info = planner.plan(observation)
            planner.reset(1)
            self.assertEqual(first, planner.act(observation))

            # Ayni hareket dizisi ayni gelecekte ayni puani alir
            actions = torch.zeros(3, 16, dtype=torch.long)
            catch, exited, _ = planner.predictor.events(
                info["prepared"], actions
            )
            self.assertTrue(torch.allclose(catch[0], catch[1]))
            self.assertEqual(catch.shape[1], 4)
            self.assertLessEqual(float((catch + exited).max()), 1 + 1e-5)

    def test_learned_planner_does_not_import_physics(self):

        code = (
            "import sys, worldmodel.planner;"
            "assert 'worldmodel.physics_mpc' not in sys.modules;"
            "assert 'worldmodel.references' not in sys.modules"
        )
        subprocess.run([sys.executable, "-c", code], check=True)

    def test_reserved_seeds_are_rejected(self):

        for seed in (20000, 20099, 50000, 3_000_000, 1_000_000):
            with self.assertRaises(ValueError):
                evaluate_mpc.check_seeds([seed])

    def test_evaluation_smoke(self):

        with tempfile.TemporaryDirectory() as directory:

            path = Path(directory) / "model.pt"
            random_checkpoint(path)

            with contextlib.redirect_stdout(io.StringIO()):
                evaluate_mpc.main([
                    "--checkpoint", str(path), "--run-name", "smoke",
                    "--output-root", directory, "--episodes", "2",
                    "--max-seconds", "2", "--device", "cpu", "--no-dqn"
                ])

            run = Path(directory) / "smoke"

            with open(run / "summary.json", encoding="utf-8") as file:
                summary = json.load(file)

            self.assertEqual(summary["seeds"], [4_000_000, 4_000_001])
            self.assertTrue((run / "episodes.csv").exists())


if __name__ == "__main__":
    unittest.main()
