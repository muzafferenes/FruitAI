"""AH-MPC testleri (egitilmis checkpoint gerektirmez).

    python -m unittest worldmodel.test_ahmpc -v
"""

import contextlib
import io
import json
import math
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from environment import FruitEnv
from game import FallingObject
from reward_system import get_trash_penalty

from worldmodel import run_ahmpc
from worldmodel.adaptive_horizon import (
    ABLATIONS, AdaptivePlanner, AHConfig, HOLD, LATENCY_BOUND, NO_GAIN,
    HorizonSelector, LatencyModel, REASON_NAMES, conflict_fraction,
    make_config
)
from worldmodel.planner import (
    CEMPlanner, LearnedPredictor, MPCConfig, RewardWeights, decode_observation
)
from worldmodel.test_planner import random_checkpoint

CPU = torch.device("cpu")
FIXED = {"latency_mode": "fixed"}


def quiet(function, argv):
    with contextlib.redirect_stdout(io.StringIO()):
        return function(argv)


def state_with(objects, player_x=150.0, lives=3, level=1):

    env = FruitEnv()
    env.reset(seed=4_900_000)
    env.game.objects = objects
    env.game.player_x = player_x
    env.game.lives = lives
    env.game.level = level

    return decode_observation(env._get_obs(), CPU)


def trash(x, y, speed=8.0, radius=19):
    return FallingObject(x, y, speed, "brick", radius, True)


def fruit(x, y, speed=6.0, radius=13):
    return FallingObject(x, y, speed, "apple", radius, False)


def selector(**overrides):
    return HorizonSelector(make_config({**FIXED, **overrides}))


class FeatureTest(unittest.TestCase):

    def test_contact_step_and_passed_objects(self):

        items = selector().features(state_with([
            fruit(100.0, 300.0), fruit(100.0, 520.0)
        ]))
        self.assertEqual(len(items), 1)        # gecen nesne yok sayilir
        self.assertEqual(items[0].k, 6)        # ceil(27.83) = 28 kare -> adim 6

    def test_avoid_distance(self):

        s = selector()
        self.assertEqual(s.avoid_distance(150, 150, 19), 59.0)
        self.assertEqual(s.avoid_distance(150, 260, 19), 0.0)    # zaten guvenli
        self.assertTrue(math.isinf(s.avoid_distance(150, 150, 500)))
        # duvara yakin: sadece bir taraf mumkun
        self.assertEqual(s.avoid_distance(40, 30, 19), 30 + 59 - 40)

    def test_unavoidable_trash_has_no_weight(self):

        items = selector().features(state_with([
            trash(150.0, 470.0, speed=8.0)       # temas var, kacis imkansiz
        ]))
        self.assertLess(items[0].kappa, 0.05)
        self.assertLess(items[0].weight, 1.0)

    def test_conflict_fraction(self):

        shadow = [(10.0, 100.0, 200.0)]
        self.assertEqual(conflict_fraction(10.0, 120, 180, shadow, 12), 1.0)
        self.assertEqual(conflict_fraction(10.0, 220, 280, shadow, 12), 0.0)
        self.assertAlmostEqual(
            conflict_fraction(10.0, 150, 250, shadow, 12), 0.5
        )
        # zamanda uzak cop catismaz
        self.assertEqual(conflict_fraction(60.0, 120, 180, shadow, 12), 0.0)
        # ust uste binen golgeler iki kez sayilmaz
        two = [(10.0, 100.0, 180.0), (10.0, 120.0, 200.0)]
        self.assertAlmostEqual(conflict_fraction(10.0, 100, 200, two, 12), 1.0)

    def test_conflict_raises_fruit_weight(self):

        lone = selector().features(state_with([fruit(60.0, 250.0)]))[0]
        crowded = selector().features(state_with([
            fruit(60.0, 250.0), trash(60.0, 250.0)
        ]))
        fruit_item = [i for i in crowded if i.kind == "fruit"][0]
        self.assertEqual(lone.phi, 0.0)
        self.assertGreater(fruit_item.phi, 0.9)
        self.assertGreater(fruit_item.weight, lone.weight)

    def test_stake_scales_with_lives_and_reward_group(self):

        s = selector()
        stakes = [s.trash_stake(lives, 1) for lives in (3, 2, 1)]
        self.assertEqual(stakes[0], 20.0)
        self.assertGreater(stakes[1], stakes[0])
        self.assertGreater(stakes[2], stakes[1] + 29)   # oyun sonu dahil

        group = HorizonSelector(
            make_config(FIXED), RewardWeights(group="E")
        )
        self.assertEqual(
            group.trash_stake(2, 5),
            abs(get_trash_penalty("E", 2, 5)) * 1.5
        )


class SelectorTest(unittest.TestCase):

    def test_risk_and_complexity_are_non_increasing_in_horizon(self):

        s = selector()
        env = FruitEnv()
        observation, _ = env.reset(seed=4_900_001)
        rng = np.random.default_rng(0)

        for _ in range(250):
            observation, *_ = env.step(int(rng.integers(3)))
            if env.game.done:
                break
            risk, complexity, *_ = s.terms(
                s.features(decode_observation(observation, CPU))
            )
            hs = sorted(risk)
            for a, b in zip(hs, hs[1:]):
                self.assertGreaterEqual(risk[a] + 1e-9, risk[b])
                self.assertGreaterEqual(complexity[a] + 1e-9, complexity[b])

    def test_empty_screen_selects_smallest_horizon(self):

        decision = selector().select(state_with([]))
        self.assertEqual(decision.horizon, 4)
        self.assertEqual(decision.reason, NO_GAIN)

    def test_urgent_trash_needs_longer_horizon_than_far_trash(self):

        urgent = selector().select(state_with([trash(150.0, 285.0)]))
        far = selector().select(state_with([trash(150.0, 60.0)]))
        self.assertGreaterEqual(urgent.horizon, 6)
        self.assertEqual(far.horizon, 4)
        self.assertIn("H=", urgent.explanation)

    def test_last_life_raises_risk(self):

        a = selector().select(state_with([trash(150.0, 285.0)], lives=3))
        b = selector().select(state_with([trash(150.0, 285.0)], lives=1))
        self.assertGreater(b.risk[4], a.risk[4])

    def test_latency_pressure_limits_horizon(self):

        scene = [trash(150.0, 285.0), trash(100.0, 270.0)]
        free = selector().select(state_with(scene))
        slow = selector(prior_slope_ms=40.0, prior_intercept_ms=10.0).select(
            state_with(scene)
        )
        self.assertGreater(free.horizon, 4)
        self.assertLess(slow.horizon, free.horizon)
        self.assertEqual(slow.reason, LATENCY_BOUND)

    def test_asymmetric_hysteresis(self):

        s = selector()
        urgent = state_with([trash(150.0, 285.0)])
        calm = state_with([])

        first = s.select(urgent)
        self.assertGreaterEqual(first.horizon, 6)
        held = s.select(calm)                 # 1. sakin karar: bekle
        self.assertEqual(held.horizon, first.horizon)
        self.assertEqual(held.reason, HOLD)
        self.assertEqual(s.select(calm).horizon, 4)   # 2.: duser
        self.assertGreaterEqual(s.select(urgent).horizon, 6)  # artis aninda

    def test_ablations_remove_their_term(self):

        scene = state_with([trash(150.0, 285.0), fruit(60.0, 250.0)])

        for name, term, zero in [
            ("ahmpc_norisk", "risk", True),
            ("ahmpc_nocomplexity", "complexity", True),
            ("ahmpc_nolatency", "latency", True),
            ("ahmpc_nohysteresis", "switch", True)
        ]:
            s = HorizonSelector(make_config({**FIXED, **ABLATIONS[name]}))
            s.select(scene)
            decision = s.select(scene)
            self.assertTrue(
                all(v == 0 for v in getattr(decision, term).values()), name
            )

        full = selector().select(scene)
        self.assertTrue(any(v > 0 for v in full.risk.values()))
        self.assertTrue(any(v > 0 for v in full.complexity.values()))

    def test_controls(self):

        s = HorizonSelector(make_config({**FIXED, "selector": "random"}))
        s.reset(3)
        chosen = {s.select(state_with([])).horizon for _ in range(60)}
        self.assertGreater(len(chosen), 2)
        s.reset(3)
        again = [s.select(state_with([])).horizon for _ in range(10)]
        s.reset(3)
        self.assertEqual(again, [s.select(state_with([])).horizon
                                 for _ in range(10)])

        near = HorizonSelector(make_config({**FIXED, "selector": "nearest"}))
        self.assertEqual(near.select(state_with([])).horizon, 4)
        self.assertGreater(
            near.select(state_with([trash(150.0, 285.0)])).horizon, 4
        )

    def test_decision_is_json_serialisable(self):

        decision = selector().select(state_with([trash(150.0, 285.0)]))
        data = json.loads(json.dumps(decision.as_dict()))
        self.assertEqual(data["reason_name"], REASON_NAMES[decision.reason])
        self.assertEqual(set(data["total"]), {"4", "6", "8", "10"})

    def test_invalid_config_is_rejected(self):

        with self.assertRaises(ValueError):
            AHConfig(selector="oracle")
        with self.assertRaises(ValueError):
            AHConfig(horizons=(8, 4))


class LatencyModelTest(unittest.TestCase):

    def test_learns_linear_latency(self):

        model = LatencyModel(AHConfig())
        rng = np.random.default_rng(0)

        for i in range(200):
            h = (4, 6, 8, 10)[i % 4]
            model.update(h, 10 + 3 * h + rng.normal(0, 0.5))

        for h in (4, 10, 16):
            self.assertAlmostEqual(model.predict(h)[0], 10 + 3 * h, delta=1.5)
            self.assertGreater(model.predict(h)[1], model.predict(h)[0])

    def test_fixed_mode_does_not_update_and_outliers_are_clipped(self):

        fixed = LatencyModel(make_config(FIXED))
        before = fixed.predict(8)
        fixed.update(8, 500.0)
        self.assertEqual(before, fixed.predict(8))

        model = LatencyModel(AHConfig())
        model.update(8, 50_000.0)             # ilk CUDA cagrisi gibi aykiri
        self.assertLess(model.predict(8)[0], 200.0)


class PlannerTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        cls.path = Path(cls.directory.name) / "model.pt"
        random_checkpoint(cls.path)
        cls.base = LearnedPredictor(cls.path, CPU)

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def planner(self, **overrides):
        return AdaptivePlanner(
            self.base, make_config({**FIXED, **overrides}),
            MPCConfig(horizon=1), RewardWeights()
        )

    def test_single_horizon_equals_fixed_planner(self):

        adaptive = self.planner(horizons=[8])
        fixed = CEMPlanner(self.base, MPCConfig(horizon=8))
        env = FruitEnv()
        observation, _ = env.reset(seed=4_900_002)
        adaptive.reset(5)
        fixed.reset(5)

        for _ in range(25):
            action = fixed.act(observation)
            self.assertEqual(adaptive.act(observation), action)
            observation, *_ = env.step(action)

    def test_horizon_switching_keeps_warm_start_consistent(self):

        adaptive = self.planner(selector="random")
        env = FruitEnv()
        observation, _ = env.reset(seed=4_900_003)
        adaptive.reset(1)
        seen = set()

        for _ in range(40):
            action, info = adaptive.plan(observation)
            seen.add(info["horizon"])
            planner = adaptive.planners[info["horizon"]]
            self.assertEqual(planner.probability.shape, (info["horizon"], 3))
            observation, _, t, tr, _ = env.step(action)
            if t or tr:
                break

        self.assertGreater(len(seen), 2)

    def test_reproducible_in_fixed_latency_mode(self):

        def run():
            planner = self.planner()
            env = FruitEnv()
            observation, _ = env.reset(seed=4_900_004)
            planner.reset(2)
            out = []
            for _ in range(30):
                action, info = planner.plan(observation)
                out.append((action, info["horizon"]))
                observation, *_ = env.step(action)
            return out

        self.assertEqual(run(), run())

    def test_selection_uses_only_the_observation(self):

        planner = self.planner()
        env = FruitEnv()
        observation, _ = env.reset(seed=4_900_005)
        planner.reset(0)
        _, info = planner.plan(observation)
        self.assertEqual(
            info["horizon"],
            HorizonSelector(make_config(FIXED)).select(
                decode_observation(observation, CPU)
            ).horizon
        )


class SeedTest(unittest.TestCase):

    def test_allowed_and_forbidden_ranges(self):

        run_ahmpc.check_seeds([4_900_000, 4_910_005, 4_999_999])

        for seed in (4_000_000, 4_000_009, 3_000_000, 1_000_000, 20_000,
                     50_000, 5_000_000, 6_000_000):
            with self.assertRaises(ValueError):
                run_ahmpc.check_seeds([seed])

        run_ahmpc.check_seeds([6_000_000], final=True)

        with self.assertRaises(ValueError):
            run_ahmpc.check_seeds([4_900_000], final=True)

    def test_final_seed_lifecycle(self):

        with tempfile.TemporaryDirectory() as directory:

            root = Path(directory)
            path, seeds = run_ahmpc.make_final_seeds(root, 12)
            self.assertEqual(seeds, list(range(6_000_000, 6_000_012)))
            self.assertFalse(set(seeds) & set(range(4_900_000, 5_000_000)))

            with self.assertRaises(FileExistsError):   # secim kaydirilamaz
                run_ahmpc.make_final_seeds(root, 12)

            loaded, _ = run_ahmpc.load_final_seeds(path, "run_a")
            self.assertEqual(loaded, seeds)
            run_ahmpc.load_final_seeds(path, "run_a")    # devam: izinli

            with self.assertRaises(ValueError):          # baska deney: yasak
                run_ahmpc.load_final_seeds(path, "run_b")

            data = json.loads(path.read_text())
            data["seeds"][0] += 1
            path.write_text(json.dumps(data))

            with self.assertRaises(ValueError):          # muhur bozuldu
                run_ahmpc.load_final_seeds(path, "run_a")


class VerdictTest(unittest.TestCase):

    def test_no_verdict_with_few_episodes(self):

        self.assertEqual(run_ahmpc.verdict([1.0, 2.0], 3), "insufficient_n")
        self.assertEqual(run_ahmpc.verdict([1.0, 2.0], 10), "better")
        self.assertEqual(run_ahmpc.verdict([-2.0, -1.0], 10), "worse")
        self.assertEqual(run_ahmpc.verdict([-1.0, 1.0], 10), "inconclusive")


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
            "--agents", "h4,ahmpc,ctrl_random,ahmpc_norisk",
            "--scenarios", "normal,trash_rain", "--seed-set", "tune",
            "--episodes", "2", "--max-seconds", "2", "--device", "cpu",
            "--latency-mode", "fixed", *extra
        ]

    def read(self, name):
        return run_ahmpc.read_journal(
            self.root / "out" / name / "episodes.jsonl"
        )

    def test_resume_matches_uninterrupted_run(self):

        quiet(run_ahmpc.main, self.arguments("full"))
        quiet(run_ahmpc.main, self.arguments(
            "cut", "--max-episodes-this-run", "5"
        ))
        self.assertEqual(len(self.read("cut")), 5)

        quiet(run_ahmpc.main, self.arguments("cut"))

        def scores(name):
            rows = self.read(name)
            keys = [(r["agent"], r["scenario"], r["seed"]) for r in rows]
            self.assertEqual(len(keys), len(set(keys)))
            return {k: (r["score"], round(r["mean_horizon"], 6))
                    for k, r in zip(keys, rows)}

        self.assertEqual(scores("full"), scores("cut"))
        self.assertEqual(len(scores("cut")), 4 * 2 * 2)

        out = self.root / "out" / "cut"

        for name in ("episodes.csv", "summary.csv", "summary.json",
                     "comparisons.csv", "manifest.json"):
            self.assertTrue((out / name).exists(), name)

        with np.load(out / "decisions" / "ahmpc__normal__4910000.npz") as d:
            for key in run_ahmpc.COLUMNS:
                self.assertIn(key, d.files)
            self.assertTrue(set(d["horizon"].tolist()) <= {4, 6, 8, 10})

        summary = json.loads((out / "summary.json").read_text())
        cell = summary["cells"]["trash_rain"]["ahmpc"]
        self.assertAlmostEqual(
            sum(cell["horizon_distribution"].values()), 1.0
        )
        self.assertIn("p99", cell["latency_ms"])
        pairs = {(c["a"], c["b"]) for c in summary["comparisons"]}
        self.assertIn(("ahmpc", "h4"), pairs)
        self.assertIn(("ctrl_random", "ahmpc"), pairs)
        self.assertIn(("ahmpc_norisk", "ahmpc"), pairs)

    def test_budget_overrun_rate(self):

        quiet(run_ahmpc.main, self.arguments(
            "budget", "--budget-ms", "0.0001", "--scenarios", "normal"
        ))
        summary = json.loads(
            (self.root / "out" / "budget" / "summary.json").read_text()
        )

        for agent in summary["cells"]["normal"].values():
            self.assertEqual(agent["latency_ms"]["over_budget_rate"], 1.0)

    def test_resume_rejects_changed_settings_and_unknown_inputs(self):

        quiet(run_ahmpc.main, self.arguments(
            "guard", "--max-episodes-this-run", "1"
        ))

        with self.assertRaises(SystemExit):
            run_ahmpc.main(self.arguments("guard", "--gamma", "0.9"))
        with self.assertRaises(SystemExit):
            run_ahmpc.main(self.arguments("x", "--agents", "h4,bogus"))
        with self.assertRaises(SystemExit):     # dev araligini asar
            run_ahmpc.main(self.arguments("y", "--seed-set", "dev",
                                          "--episodes", "200000"))

    def test_custom_variant_and_frozen_config(self):

        config = self.root / "frozen.json"
        config.write_text(json.dumps({"lead_steps": 2.0}))
        quiet(run_ahmpc.main, self.arguments(
            "variant", "--agents", "ahmpc", "--scenarios", "normal",
            "--variant", "tuneA:latency_weight=12,down_patience=1",
            "--ah-config", str(config), "--episodes", "1"
        ))
        manifest = json.loads(
            (self.root / "out" / "variant" / "manifest.json").read_text()
        )
        spec = manifest["agents"]["tuneA"]["overrides"]
        self.assertEqual(spec["latency_weight"], 12)
        self.assertEqual(spec["lead_steps"], 2.0)

        with self.assertRaises(TypeError):
            run_ahmpc.parse_variant("bad:nonexistent_key=1")

    def test_final_mode_is_guarded(self):

        with self.assertRaises(SystemExit):     # dondurulmus config yok
            run_ahmpc.main(self.arguments(
                "fin", "--seed-set", "final", "--confirm-final"
            ))

    def test_estimate_writes_nothing(self):

        out = self.root / "out"
        before = set(out.glob("*")) if out.exists() else set()
        quiet(run_ahmpc.main, self.arguments(
            "est", "--estimate", "--scenarios", "normal"
        ))
        after = set(out.glob("*")) if out.exists() else set()
        self.assertEqual(before, after)

    def test_trace_has_reasons(self):

        quiet(run_ahmpc.main, self.arguments(
            "trace", "--agents", "ahmpc", "--scenarios", "normal",
            "--episodes", "1", "--trace-episodes", "1"
        ))
        trace = self.root / "out" / "trace" / "traces"
        line = json.loads(
            next(trace.glob("*.jsonl")).read_text().splitlines()[0]
        )

        for key in ("horizon", "reason_name", "risk", "complexity",
                    "latency", "explanation", "level", "lives"):
            self.assertIn(key, line)


class LiveDemoTest(unittest.TestCase):

    def test_headless_smoke(self):

        os.environ["SDL_VIDEODRIVER"] = "dummy"
        os.environ["SDL_AUDIODRIVER"] = "dummy"

        from worldmodel import live_ahmpc

        with tempfile.TemporaryDirectory() as directory:

            path = Path(directory) / "model.pt"
            shot = Path(directory) / "shot.png"
            random_checkpoint(path)
            live_ahmpc.main([
                "--checkpoint", str(path), "--device", "cpu",
                "--latency-mode", "fixed", "--max-decisions", "12",
                "--screenshot", str(shot)
            ])
            self.assertGreater(shot.stat().st_size, 1000)

            with self.assertRaises(ValueError):
                live_ahmpc.main(["--checkpoint", str(path), "--seed",
                                 "4000000"])


if __name__ == "__main__":
    unittest.main()
