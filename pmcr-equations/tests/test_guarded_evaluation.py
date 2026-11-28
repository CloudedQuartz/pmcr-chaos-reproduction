"""CPU-only tests for the guarded staged baseline evaluation wrapper.

No real CLI evaluation, checkpoint, clinical array, XPU or model is used.
Torch appears only for CPU toy modules and global forward-hook filtering.
"""
import contextlib
import importlib.util
import io
import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

import torch
from torch import nn

SCRIPT = Path(__file__).resolve().parents[1] / "experiments" / "staged-v1" / "evaluate_baseline_v1.py"
SPEC = importlib.util.spec_from_file_location("evaluate_baseline_v1", SCRIPT)
evaluate = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(evaluate)

NOW = datetime(2026, 10, 23, 12, 0, tzinfo=timezone.utc)
FUTURE = NOW + timedelta(hours=24)
METRICS = {
    "memory_allocated": 10,
    "memory_reserved": 20,
    "max_memory_allocated": 30,
    "max_memory_reserved": 40,
}


class ToyPMCR(nn.Module):
    def __init__(self, child=None):
        super().__init__()
        self.child = child

    def forward(self, value):
        if self.child is not None:
            return self.child(value)
        return value + 1


class Plain(nn.Module):
    def forward(self, value):
        return value * 2


class RecordingGuard:
    def __init__(self, deadline, events):
        self.deadline = deadline
        self.events = events
        self.max_bytes = evaluate.MAX_BYTES
        self.checks = 0
        self.last_metrics = None
        self.last_stage = None
        self.last_step = None

    def __call__(self, stage, step):
        self.checks += 1
        self.last_stage = stage
        self.last_step = step
        self.last_metrics = dict(METRICS)
        self.events.append(("guard", stage, step))
        return self.last_metrics

    @contextlib.contextmanager
    def deadline_alarm(self):
        self.events.append("alarm_enter")
        try:
            yield self
        finally:
            self.events.append("alarm_exit")


class FakeXPU:
    def __init__(self, events, available=True):
        self.events = events
        self.available = available

    def is_available(self):
        return self.available

    def reset_peak_memory_stats(self):
        self.events.append("reset_peak")


class FakeTorch:
    def __init__(self, events, available=True):
        self.nn = torch.nn
        self.xpu = FakeXPU(events, available)


def authorization_file(directory: Path, deadline: datetime = FUTURE) -> Path:
    path = directory / "authorization.json"
    path.write_text(json.dumps({"wall_deadline_utc": deadline.isoformat()}), encoding="utf-8")
    return path


def execute_paths(directory: Path):
    return {
        "run": directory / "run",
        "episodes": directory / "manifest.json",
        "output": directory / "baseline-evaluation-v1.json",
        "attempt": directory / "evaluation-attempt-v1.json",
        "safety": directory / "evaluation-safety-v1.json",
        "authorization": authorization_file(directory),
    }


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


class PlanTests(unittest.TestCase):
    def test_plan_imports_no_torch_and_creates_nothing(self):
        with tempfile.TemporaryDirectory() as raw:
            directory = Path(raw)
            paths = execute_paths(directory)
            output = io.StringIO()
            with mock.patch.object(evaluate, "AUTHORIZATION", paths["authorization"]), \
                 mock.patch.object(evaluate, "OUTPUT", paths["output"]), \
                 mock.patch.object(evaluate, "ATTEMPT", paths["attempt"]), \
                 mock.patch.object(evaluate, "SAFETY", paths["safety"]), \
                 mock.patch.object(evaluate, "_load_torch") as loader, \
                 contextlib.redirect_stdout(output):
                self.assertEqual(evaluate.main([]), 0)
            plan = json.loads(output.getvalue())
            loader.assert_not_called()
            self.assertEqual(plan["execution"], "none")
            self.assertEqual(plan["seed"], 1234)
            self.assertEqual(plan["checkpoint_sha256"], evaluate.CHECKPOINT_SHA256)
            self.assertFalse(paths["output"].exists())
            self.assertFalse(paths["attempt"].exists())
            self.assertFalse(paths["safety"].exists())


class DeadlineTests(unittest.TestCase):
    def test_deadline_is_minimum_of_ten_minutes_and_batch_deadline(self):
        self.assertEqual(
            evaluate._resolve_deadline(FUTURE, NOW),
            NOW + timedelta(seconds=600),
        )
        near = NOW + timedelta(seconds=30)
        self.assertEqual(evaluate._resolve_deadline(near, NOW), near)


class ForwardHookTests(unittest.TestCase):
    def setUp(self):
        self.module = torch.nn.modules.module
        self.pre_baseline = len(self.module._global_forward_pre_hooks)
        self.post_baseline = len(self.module._global_forward_hooks)
        self.events = []
        self.guard = RecordingGuard(NOW, self.events)

    def assert_hook_counts_restored(self):
        self.assertEqual(len(self.module._global_forward_pre_hooks), self.pre_baseline)
        self.assertEqual(len(self.module._global_forward_hooks), self.post_baseline)

    def test_filters_to_pmcr_and_guards_only_root_forward(self):
        remove = evaluate._install_forward_guards(torch, ToyPMCR, self.guard)
        try:
            self.assertEqual(len(self.module._global_forward_pre_hooks), self.pre_baseline + 1)
            self.assertEqual(len(self.module._global_forward_hooks), self.post_baseline + 1)
            Plain()(torch.zeros(1))
            self.assertEqual(self.events, [])
            ToyPMCR()(torch.zeros(1))
            self.assertEqual(
                self.events,
                [("guard", "before_root_forward", 0), ("guard", "after_root_forward", 0)],
            )
            self.events.clear()
            ToyPMCR(ToyPMCR())(torch.zeros(1))
            self.assertEqual(
                self.events,
                [("guard", "before_root_forward", 1), ("guard", "after_root_forward", 1)],
            )
            self.assertEqual(self.guard.checks, 4)
        finally:
            remove()
        self.assert_hook_counts_restored()
        self.events.clear()
        ToyPMCR()(torch.zeros(1))
        self.assertEqual(self.events, [])


class ExecuteTests(unittest.TestCase):
    def test_success_resets_peaks_guards_cli_and_records_artifacts(self):
        with tempfile.TemporaryDirectory() as raw:
            directory = Path(raw)
            paths = execute_paths(directory)
            events = []
            seen = {}

            def torch_loader():
                seen["attempt_at_load"] = read_json(paths["attempt"])
                return FakeTorch(events)

            def cli_runner(argv):
                seen["argv"] = argv
                ToyPMCR()(torch.zeros(1))
                return None

            guard = RecordingGuard(FUTURE, events)
            code = evaluate.execute(
                **paths,
                now=NOW,
                torch_loader=torch_loader,
                cli_runner=cli_runner,
                guard_factory=lambda deadline: guard,
                pmcr_type=lambda: ToyPMCR,
            )
            self.assertEqual(code, 0)
            self.assertEqual(seen["attempt_at_load"]["status"], "claimed")
            self.assertEqual(seen["argv"][0], "evaluate")
            self.assertIn("--execute", seen["argv"])
            self.assertEqual(seen["argv"][seen["argv"].index("--seed") + 1], "1234")
            self.assertEqual(
                events,
                [
                    "reset_peak",
                    ("guard", "before_cli", 0),
                    "alarm_enter",
                    ("guard", "before_root_forward", 0),
                    ("guard", "after_root_forward", 0),
                    "alarm_exit",
                ],
            )
            attempt = read_json(paths["attempt"])
            self.assertEqual(attempt["wrapper_sha256"], evaluate._self_sha256())
            self.assertEqual(attempt["deadline_utc"], (NOW + timedelta(seconds=600)).isoformat())
            safety = read_json(paths["safety"])
            self.assertEqual(safety["status"], "completed")
            self.assertEqual(safety["returncode"], 0)
            self.assertEqual(safety["checks"], 3)
            self.assertEqual(safety["metrics"], METRICS)
            self.assertEqual(safety["wrapper_sha256"], evaluate._self_sha256())
            with self.assertRaises(FileExistsError):
                evaluate.execute(**paths, now=NOW, torch_loader=lambda: self.fail("retried"))

    def test_refuses_existing_output_before_any_model_or_data_access(self):
        with tempfile.TemporaryDirectory() as raw:
            directory = Path(raw)
            paths = execute_paths(directory)
            paths["output"].write_text("occupied", encoding="utf-8")
            with mock.patch.object(evaluate, "_load_torch") as loader:
                with self.assertRaises(FileExistsError):
                    evaluate.execute(**paths, now=NOW, cli_runner=lambda argv: self.fail("ran"))
            loader.assert_not_called()
            self.assertFalse(paths["attempt"].exists())
            self.assertFalse(paths["safety"].exists())

    def test_refuses_existing_attempt_without_retry(self):
        with tempfile.TemporaryDirectory() as raw:
            directory = Path(raw)
            paths = execute_paths(directory)
            paths["attempt"].write_text("claimed", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                evaluate.execute(**paths, now=NOW, torch_loader=lambda: self.fail("ran"))
            self.assertFalse(paths["output"].exists())
            self.assertFalse(paths["safety"].exists())

    def test_xpu_unavailable_fails_closed_and_records_failure(self):
        with tempfile.TemporaryDirectory() as raw:
            directory = Path(raw)
            paths = execute_paths(directory)
            events = []
            with self.assertRaisesRegex(RuntimeError, "XPU explicitly required"):
                evaluate.execute(
                    **paths,
                    now=NOW,
                    torch_loader=lambda: FakeTorch(events, available=False),
                    cli_runner=lambda argv: self.fail("ran"),
                    guard_factory=lambda deadline: self.fail("guard built"),
                )
            self.assertEqual(events, [])
            safety = read_json(paths["safety"])
            self.assertEqual(safety["status"], "failed")
            self.assertEqual(safety["returncode"], 1)
            self.assertEqual(safety["failure"]["type"], "RuntimeError")

    def test_original_exception_survives_failure_and_hooks_are_removed(self):
        with tempfile.TemporaryDirectory() as raw:
            directory = Path(raw)
            paths = execute_paths(directory)
            events = []
            guard = RecordingGuard(FUTURE, events)

            def cli_runner(argv):
                raise ValueError("synthetic evaluation failure")

            with self.assertRaisesRegex(ValueError, "synthetic evaluation failure"):
                evaluate.execute(
                    **paths,
                    now=NOW,
                    torch_loader=lambda: FakeTorch(events),
                    cli_runner=cli_runner,
                    guard_factory=lambda deadline: guard,
                    pmcr_type=lambda: ToyPMCR,
                )
            safety = read_json(paths["safety"])
            self.assertEqual(safety["status"], "failed")
            self.assertEqual(safety["returncode"], 1)
            self.assertEqual(safety["failure"], {"type": "ValueError", "message": "synthetic evaluation failure"})
            self.assertEqual(safety["checks"], 1)
            self.assertIn(("guard", "before_cli", 0), events)
            before = len(torch.nn.modules.module._global_forward_pre_hooks)
            ToyPMCR()(torch.zeros(1))
            self.assertEqual(len(torch.nn.modules.module._global_forward_pre_hooks), before)

    def test_existing_safety_artifact_does_not_mask_original_exception(self):
        with tempfile.TemporaryDirectory() as raw:
            directory = Path(raw)
            paths = execute_paths(directory)
            paths["safety"].write_text("preserved", encoding="utf-8")
            events = []
            with self.assertRaisesRegex(ValueError, "first failure"):
                evaluate.execute(
                    **paths,
                    now=NOW,
                    torch_loader=lambda: FakeTorch(events),
                    cli_runner=lambda argv: (_ for _ in ()).throw(ValueError("first failure")),
                    guard_factory=lambda deadline: RecordingGuard(deadline, events),
                    pmcr_type=lambda: ToyPMCR,
                )
            self.assertEqual(paths["safety"].read_text(encoding="utf-8"), "preserved")


if __name__ == "__main__":
    unittest.main()
