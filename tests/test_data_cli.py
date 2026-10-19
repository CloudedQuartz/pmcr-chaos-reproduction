"""Integration tests for the NPZ episode schema and the demo/train/evaluate CLI.

Stdlib ``unittest`` + numpy/torch; run from the repository root with::

    python -m unittest discover -s tests -p test_data_cli.py
"""

import io
import json
import math
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import cast
from unittest import mock

import numpy as np
import torch

from pmcr.cli import main
from pmcr.data import EpisodeDataset
from pmcr.decoder import foreground_dice
from pmcr.model import PMCR

SEED = 0
SIZE = 16


def _arrays(num_episodes=2, shots=1, num_classes=1):
    rng = np.random.default_rng(SEED)
    support_images = (
        rng.standard_normal((num_episodes, shots, 3, SIZE, SIZE)).astype(np.float32)
    )
    support_masks = np.zeros((num_episodes, shots, SIZE, SIZE), dtype=np.float32)
    support_masks[..., 4:12, 4:12] = 1
    query_images = rng.standard_normal((num_episodes, 3, SIZE, SIZE)).astype(np.float32)
    query_masks = np.zeros((num_episodes, SIZE, SIZE), dtype=np.float32)
    query_masks[:, 4:12, 4:12] = 1
    class_ids = np.arange(num_episodes, dtype=np.int64) % num_classes
    return {"support_images": support_images, "support_masks": support_masks,
            "query_images": query_images, "query_masks": query_masks,
            "class_ids": class_ids}


class EpisodeDatasetTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.directory = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def _write(self, arrays, name="episodes.npz"):
        path = self.directory / name
        np.savez(path, **arrays)
        return str(path)

    def test_valid_schema_roundtrip(self):
        arrays = _arrays(num_episodes=3, num_classes=2)
        dataset = EpisodeDataset(self._write(arrays), num_classes=2)
        self.assertEqual(len(dataset), 3)
        self.assertEqual(dataset.max_shots, 1)
        item = dataset[1]
        self.assertEqual(item["support_images"].shape, (1, 3, 16, 16))
        self.assertEqual(item["support_images"].dtype, torch.float32)
        self.assertEqual(item["support_masks"].shape, (1, 16, 16))
        self.assertEqual(item["query_image"].shape, (1, 3, 16, 16))
        self.assertEqual(item["query_mask"].shape, (1, 16, 16))
        self.assertEqual(item["query_mask"].dtype, torch.int64)
        self.assertIsInstance(item["class_id"], int)
        self.assertEqual(item["class_id"], 1)  # integer class mapping
        torch.testing.assert_close(item["support_images"],
                                   torch.from_numpy(arrays["support_images"][1]))
        torch.testing.assert_close(item["query_mask"][0].float(),
                                   torch.from_numpy(arrays["query_masks"][1]))

    def test_malformed_inputs_rejected(self):
        cases = {}
        bad = _arrays()
        del bad["class_ids"]
        cases["missing field"] = bad
        bad = _arrays()
        bad["support_images"] = bad["support_images"][:, :, 0]
        cases["support rank"] = bad
        bad = _arrays()
        bad["query_images"] = bad["query_images"][:, :, :, :8]
        cases["query shape"] = bad
        bad = _arrays()
        bad["support_masks"][0, 0, 0, 0] = 0.5
        cases["fractional support mask"] = bad
        bad = _arrays()
        bad["query_masks"][0, 4, 4] = 0.5
        cases["fractional query mask"] = bad
        bad = _arrays()
        bad["support_images"] = bad["support_images"].astype(np.float64)
        bad["support_images"][0, 0, 0, 0, 0] = np.nan
        cases["nonfinite"] = bad
        bad = _arrays()
        bad["query_images"][0, 0, 0, 0] = np.inf
        cases["infinite"] = bad
        bad = _arrays()
        bad["class_ids"] = np.array([0.5, 1.5])
        cases["fractional class ids"] = bad
        bad = _arrays()
        bad["class_ids"] = np.array([0, 1])  # num_classes defaults to 1
        cases["class id out of range"] = bad
        bad = _arrays()
        bad["class_ids"] = np.array([-1, 0])
        cases["negative class id"] = bad
        cases["empty shots"] = _arrays(shots=0)
        bad = _arrays()
        bad["support_images"] = bad["support_images"][:, :, :, :4, :]
        cases["spatial below 8"] = bad
        bad = _arrays()
        bad["support_masks"][0, 0] = 1
        cases["all foreground"] = bad
        bad = _arrays()
        bad["support_masks"][0, 0] = 0
        cases["all background"] = bad
        for label, arrays in cases.items():
            with self.subTest(case=label), self.assertRaises(ValueError):
                EpisodeDataset(self._write(arrays, name="case.npz"))

    def test_rejects_object_arrays(self):
        bad = _arrays()
        bad["class_ids"] = bad["class_ids"].astype(object)
        with self.assertRaises(ValueError):
            EpisodeDataset(self._write(bad, name="objects.npz"))

    def test_float64_overflowing_float32_rejected_upfront(self):
        # Regression: a huge but finite float64 value used to pass the
        # finite check and silently become inf after the float32 cast in
        # __getitem__. Validation must reject it at load time instead.
        for key, index in (("support_images", (0, 0, 0, 0, 0)),
                           ("query_images", (0, 0, 0, 0))):
            with self.subTest(key=key):
                bad = _arrays()
                bad[key] = bad[key].astype(np.float64)
                bad[key][index] = 1e300
                with self.assertRaises(ValueError):
                    EpisodeDataset(self._write(bad, name="overflow.npz"))

    def test_finite_float64_within_float32_range_accepted(self):
        arrays = _arrays()
        arrays["support_images"] = arrays["support_images"].astype(np.float64)
        arrays["support_images"][0, 0, 0, 0, 0] = 1e30
        dataset = EpisodeDataset(self._write(arrays, name="large.npz"))
        item = dataset[0]
        self.assertEqual(item["support_images"].dtype, torch.float32)
        self.assertTrue(torch.isfinite(item["support_images"]).all())

    def test_invalid_num_classes_rejected(self):
        path = self._write(_arrays())
        bad_values: list = [0, -1, True, 1.5]
        for bad in bad_values:
            with self.subTest(num_classes=bad), self.assertRaises(ValueError):
                EpisodeDataset(path, num_classes=bad)


class CliTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.directory = Path(self._tmp.name)
        self.episodes = self.directory / "episodes.npz"
        np.savez(self.episodes, **_arrays())

    def tearDown(self):
        self._tmp.cleanup()

    def _run(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            result = main(argv)
        printed = json.loads(out.getvalue().strip().splitlines()[-1])
        return result, printed

    def _expect_cli_error(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with (
            redirect_stdout(out),
            redirect_stderr(err),
            self.assertRaises(SystemExit) as caught,
        ):
            main(argv)
        self.assertEqual(caught.exception.code, 2)

    def _train(self, name="model.pt", extra=()):
        path = self.directory / name
        self._run(["train", "--episodes", str(self.episodes), "--output", str(path),
                   "--steps", "2", "--channels", "8", *extra])
        return path

    def test_demo_uses_documented_argparse_defaults(self):
        result, printed = self._run(["demo", "--channels", "8"])
        self.assertEqual(result, printed)
        self.assertEqual(result["command"], "demo")
        self.assertEqual(result["ablation"], "both")   # default
        self.assertEqual(result["steps"], 3)           # default
        self.assertEqual(len(result["losses"]), 3)
        self.assertTrue(all(math.isfinite(loss) for loss in result["losses"]))

    def test_argparse_contract(self):
        cases = ([], ["train"], ["evaluate"],
                 ["demo", "--steps", "0"], ["demo", "--ablation", "nope"],
                 ["train", "--episodes", str(self.episodes),
                  "--output", str(self.directory / "x.pt"), "--steps", "0"])
        for argv in cases:
            with self.subTest(argv=argv):
                self._expect_cli_error(list(argv))

    def test_train_checkpoint_roundtrip(self):
        output = self.directory / "model.pt"
        result, printed = self._run(["train", "--episodes", str(self.episodes),
                                     "--output", str(output), "--steps", "2",
                                     "--channels", "8"])
        self.assertEqual(result, printed)
        self.assertTrue(output.exists())
        checkpoint = torch.load(output, map_location="cpu", weights_only=True)
        config = checkpoint["config"]
        self.assertEqual(config, {"channels": 8, "num_classes": 1, "max_shots": 1,
                                  "pcm_enabled": True, "crr_enabled": True})
        self.assertEqual(checkpoint["training"]["steps"], 2)
        self.assertEqual(checkpoint["training"]["ablation"], "both")
        state = checkpoint["state_dict"]
        self.assertIn("encoder.layers.0.weight", state)
        self.assertEqual(tuple(state["crr.memory"].shape), (1, 5, 8))
        self.assertEqual(tuple(state["crr.memory_valid"].shape), (1, 5))
        model = PMCR(**config)
        model.load_state_dict(state)
        crr = model.crr
        if crr is None:
            self.fail("crr branch not constructed")
        self.assertTrue(torch.isfinite(cast(torch.Tensor, crr.memory)).all())

    def test_train_refuses_to_overwrite_existing_output(self):
        output = self.directory / "existing.pt"
        output.write_bytes(b"sentinel")
        self._expect_cli_error(["train", "--episodes", str(self.episodes),
                                "--output", str(output), "--steps", "1",
                                "--channels", "8"])
        self.assertEqual(output.read_bytes(), b"sentinel")

    def test_train_serialization_failure_publishes_nothing(self):
        output = self.directory / "failed.pt"
        temporary_parents = []

        def failing_save(obj, destination):
            temporary_parents.append(Path(destination.name).parent)
            raise RuntimeError("simulated serialization failure")

        with (
            mock.patch.object(torch, "save", new=failing_save),
            self.assertRaises(RuntimeError),
        ):
            self._run(["train", "--episodes", str(self.episodes),
                       "--output", str(output), "--steps", "1", "--channels", "8"])
        # The partial serialization is never published and its temporary is removed.
        self.assertFalse(output.exists())
        self.assertEqual([str(parent) for parent in temporary_parents], [str(self.directory)])
        self.assertEqual(sorted(path.name for path in self.directory.iterdir()),
                         ["episodes.npz"])
        # The failure leaves the destination free, so a retry succeeds.
        result, printed = self._run(["train", "--episodes", str(self.episodes),
                                     "--output", str(output), "--steps", "1", "--channels", "8"])
        self.assertEqual(result, printed)
        self.assertTrue(output.exists())
        checkpoint = torch.load(output, map_location="cpu", weights_only=True)
        self.assertEqual(checkpoint["training"]["steps"], 1)

    def test_train_does_not_overwrite_output_appearing_during_serialization(self):
        output = self.directory / "competing.pt"
        sentinel = b"written by a competing process"
        real_save = torch.save

        def competing_save(obj, destination):
            output.write_bytes(sentinel)
            return real_save(obj, destination)

        with mock.patch.object(torch, "save", new=competing_save):
            self._expect_cli_error(["train", "--episodes", str(self.episodes),
                                    "--output", str(output), "--steps", "1", "--channels", "8"])
        self.assertEqual(output.read_bytes(), sentinel)
        self.assertEqual(sorted(path.name for path in self.directory.iterdir()),
                         ["competing.pt", "episodes.npz"])

    def test_evaluate_mean_foreground_dice_is_read_only(self):
        checkpoint_path = self._train()
        before_checkpoint = checkpoint_path.read_bytes()
        before_npz = self.episodes.read_bytes()
        # Any attempted memory write during evaluation must fail the run.
        error = RuntimeError("memory write during evaluation")
        with mock.patch.object(PMCR, "update_memory", side_effect=error):
            result, printed = self._run(["evaluate", "--episodes", str(self.episodes),
                                         "--checkpoint", str(checkpoint_path)])
        self.assertEqual(result, printed)
        self.assertEqual(result["command"], "evaluate")
        self.assertEqual(result["episodes"], 2)
        self.assertTrue(0.0 <= result["mean_foreground_dice"] <= 1.0)
        self.assertEqual(checkpoint_path.read_bytes(), before_checkpoint)
        self.assertEqual(self.episodes.read_bytes(), before_npz)
        # Independent recomputation of the reported mean hard foreground Dice.
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        model = PMCR(**checkpoint["config"])
        model.load_state_dict(checkpoint["state_dict"])
        model.eval()
        dataset = EpisodeDataset(str(self.episodes), model.num_classes)
        scores = []
        with torch.no_grad():
            for episode in dataset:
                outputs = model(episode["support_images"], episode["support_masks"],
                                episode["query_image"], episode["class_id"],
                                compute_auxiliary=False)
                scores.append(foreground_dice(outputs["logits"], episode["query_mask"]))
        self.assertAlmostEqual(result["mean_foreground_dice"],
                               sum(scores) / len(scores), places=5)

    def test_evaluate_accepts_pcm_only_checkpoint(self):
        output = self._train(name="pcm.pt", extra=("--ablation", "pcm"))
        checkpoint = torch.load(output, map_location="cpu", weights_only=True)
        self.assertFalse(checkpoint["config"]["crr_enabled"])
        self.assertFalse(any(key.startswith("crr.") for key in checkpoint["state_dict"]))
        self.assertTrue(any(key.startswith("pcm.") for key in checkpoint["state_dict"]))
        result, printed = self._run(["evaluate", "--episodes", str(self.episodes),
                                     "--checkpoint", str(output)])
        self.assertEqual(result, printed)
        self.assertEqual(result["command"], "evaluate")
        self.assertTrue(0.0 <= result["mean_foreground_dice"] <= 1.0)


if __name__ == "__main__":
    unittest.main()
