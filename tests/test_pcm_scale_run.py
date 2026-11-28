"""CPU-only controls for :mod:`pmcr.pcm_scale_run`.

These tests never build a model, read CHAOS, or touch an accelerator: they cover
the planning path, the exclusive publisher and the hashing error path.
"""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from pmcr import pcm_scale_run as runner


class PlanOnlyTests(unittest.TestCase):
    def test_plan_mode_prints_json_and_never_queries_an_accelerator(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "never-created"
            with (
                mock.patch.object(runner.torch.xpu, "is_available",
                                  side_effect=AssertionError("accelerator queried")),
                mock.patch.object(runner.torch.cuda, "is_available",
                                  side_effect=AssertionError("accelerator queried")),
                mock.patch("builtins.print") as printed,
            ):
                self.assertEqual(runner.main(["--out", str(out)]), 0)
            self.assertFalse(out.exists(), "plan mode must not create the run directory")
            payload = json.loads(printed.call_args.args[0])
            self.assertEqual(payload["kind"], "pcm-scale-three-arm-comparison")
            self.assertEqual(payload["arms"], list(runner.ARMS))
            self.assertIn("no held-out selection", payload["selection"])

    def test_execute_refuses_an_existing_directory_before_touching_a_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "occupied"
            out.mkdir()
            with (
                mock.patch.object(runner.torch.xpu, "is_available",
                                  side_effect=AssertionError("accelerator queried")),
                self.assertRaises(FileExistsError),
            ):
                runner.main(["--out", str(out), "--execute"])


class PublisherTests(unittest.TestCase):
    def test_publish_writes_once_and_never_overwrites(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "nested" / "arm.json"
            runner.publish(path, {"value": 1})
            self.assertEqual(json.loads(path.read_text()), {"value": 1})
            with self.assertRaises(FileExistsError):
                runner.publish(path, {"value": 2})
            self.assertEqual(json.loads(path.read_text()), {"value": 1})

    def test_publish_rejects_non_finite_payloads_without_leaving_the_target(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "arm.json"
            with self.assertRaises(ValueError):
                runner.publish(path, {"value": float("nan")})
            self.assertFalse(path.exists())


class HashTests(unittest.TestCase):
    def test_sha256_of_a_missing_file_is_a_clear_runtime_error(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            self.assertRaises(RuntimeError),
        ):
            runner.sha256(Path(tmp) / "absent.pt")


if __name__ == "__main__":
    unittest.main()
