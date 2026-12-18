"""World Model altyapi testleri (DQN modeli gerektirmez).

    python -m unittest worldmodel.test_world_model -v
"""

import contextlib
import io
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from worldmodel import collect_data, train_wm, evaluate_wm, metrics
from worldmodel.dataset import Split
from worldmodel.references import physics_reference


def quiet(function, argv):
    with contextlib.redirect_stdout(io.StringIO()):
        function(argv)


class WorldModelTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        cls.directory = tempfile.TemporaryDirectory()
        cls.root = Path(cls.directory.name)
        quiet(collect_data.main, [
            "--no-dqn", "--steps", "8000", "--shard-size", "700",
            "--output-root", str(cls.root), "--run-name", "data"
        ])
        cls.data = Split(cls.root / "data", "train")

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def test_windows_stay_inside_episode(self):

        data = self.data
        starts = torch.arange(data.n)
        batch = data.windows(starts, 16)
        rows = (starts[:, None] + torch.arange(16)).clamp(max=data.n - 1)
        same = data.episode_id[rows] == data.episode_id[starts][:, None]
        self.assertTrue(same[batch["step_mask"]].all())

    def test_uid_chain_and_physics_alignment(self):
        """Fizik referansi etiketleri birebir uretiyorsa hizalama dogrudur."""

        batch = self.data.windows(torch.arange(self.data.n), 16)
        reference = physics_reference(batch)
        mask = batch["known"] & batch["valid0"][:, None]
        self.assertTrue(torch.equal(reference[mask], batch["cum"][mask]))

        alive = batch["full"] & (batch["event"] == 0)
        steps = torch.arange(1, 17)[None, :, None]
        expected = batch["y0"][:, None] + batch["speed0"][:, None] * 4 * steps
        self.assertLess(
            float((expected - batch["next_y"])[alive].abs().max()), 1e-2
        )

    def test_average_precision(self):

        p = np.array([0.9, 0.8, 0.7, 0.6])
        t = np.array([True, False, True, False])
        self.assertAlmostEqual(
            metrics.average_precision(p, t), 0.5 + 0.5 * 2 / 3
        )
        self.assertAlmostEqual(
            metrics.average_precision(np.full(4, 0.5), t), 0.5
        )

    def test_train_without_test_split_and_evaluate(self):

        copy = self.root / "no_test"
        shutil.copytree(self.root / "data", copy)
        shutil.rmtree(copy / "test")

        quiet(train_wm.main, [
            "--data", str(copy), "--run-name", "smoke",
            "--output-root", str(self.root / "out"), "--device", "cpu",
            "--stages", "1:20,4:5,16:5", "--batch-size", "64",
            "--multi-batch-size", "32", "--eval-every", "20",
            "--eval-windows", "200"
        ])

        run = self.root / "out" / "smoke"

        for name in ("best.pt", "last.pt", "config.json",
                     "train_log.csv", "val_metrics.jsonl"):
            self.assertTrue((run / name).exists(), name)

        quiet(evaluate_wm.main, [
            "--data", str(copy), "--checkpoint", str(run / "best.pt"),
            "--windows", "200", "--device", "cpu"
        ])

        with self.assertRaises(SystemExit):
            evaluate_wm.main([
                "--data", str(copy), "--checkpoint", str(run / "best.pt"),
                "--split", "test"
            ])

        model, _ = evaluate_wm.load_checkpoint(run / "best.pt")
        sample = model.sample_spawn(
            torch.ones(5, dtype=torch.long), torch.zeros(5), torch.ones(5)
        )
        self.assertEqual(sample["x"].shape, (5,))


if __name__ == "__main__":
    unittest.main()
