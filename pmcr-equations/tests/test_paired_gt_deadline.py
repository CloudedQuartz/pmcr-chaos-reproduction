"""Deterministic CPU-only tests for paired-gt-v1 per-child deadline accounting.

No model, weights, episode array, XPU allocation or held-out artifact is used.
The synthetic runner and fake clock make every timeout assertion deterministic.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments" / "paired-gt-v1"


def _load_run():
    """Load run.py without leaving experiment-local imports in sys.modules."""
    path_before = list(sys.path)
    modules_before = dict(sys.modules)
    try:
        sys.path.insert(0, str(EXP))
        # run.py imports ``plan`` by bare name; load this experiment's sibling.
        sys.modules.pop("plan", None)
        spec = importlib.util.spec_from_file_location(
            "paired_gt_deadline_run", EXP / "run.py"
        )
        if spec is None or spec.loader is None:
            raise ImportError("run.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path[:] = path_before
        for name in tuple(sys.modules):
            if name not in modules_before:
                del sys.modules[name]
        sys.modules.update(modules_before)


pg_run = _load_run()


class FakeClock:
    """UTC clock advanced explicitly by the synthetic runner."""

    def __init__(self, start: datetime) -> None:
        self._moment = start

    def __call__(self) -> datetime:
        return self._moment

    def advance(self, seconds: float) -> None:
        self._moment += timedelta(seconds=seconds)


def _deadline(start: datetime, seconds: float) -> str:
    return (start + timedelta(seconds=seconds)).isoformat()


def _child(name: str, root: Path) -> dict[str, Any]:
    return {
        "name": name,
        "command": [name],
        "result_path": root / f"{name}.json",
    }


def _synthetic_runner(
    root: Path,
    clock: FakeClock,
    consume_seconds: dict[str, float],
    calls: list[tuple[str, float | None]],
):
    def runner(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess:
        calls.append((command[0], kwargs.get("timeout")))
        clock.advance(consume_seconds.get(command[0], 0.0))
        (root / f"{command[0]}.json").write_text(
            json.dumps({"status": "completed"}), encoding="utf-8"
        )
        return subprocess.CompletedProcess(command, 0)

    return runner


class DeadlineRecomputationTests(unittest.TestCase):
    def test_second_child_gets_remaining_not_stale_deadline(self):
        start = datetime(2030, 1, 1, tzinfo=timezone.utc)
        clock = FakeClock(start)
        calls: list[tuple[str, float | None]] = []
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            results = pg_run.run_children(
                [_child("first", root), _child("second", root)],
                log_dir=root / "logs",
                runner=_synthetic_runner(root, clock, {"first": 5.0}, calls),
                deadline_utc=_deadline(start, 60.0),
                clock=clock,
            )
        # No timeout override: this is the production deadline-only call path.
        self.assertEqual(calls, [("first", 60.0), ("second", 55.0)])
        self.assertEqual(
            [result["status"] for result in results], ["completed", "completed"]
        )

    def test_expired_deadline_after_child_prevents_next_spawn(self):
        start = datetime(2030, 1, 1, tzinfo=timezone.utc)
        clock = FakeClock(start)
        calls: list[tuple[str, float | None]] = []
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            results = pg_run.run_children(
                [_child("first", root), _child("second", root)],
                log_dir=root / "logs",
                runner=_synthetic_runner(root, clock, {"first": 60.0}, calls),
                deadline_utc=_deadline(start, 60.0),
                clock=clock,
            )
            timeout_record = json.loads(
                (root / "logs" / "second.timeout.json").read_text(encoding="utf-8")
            )
            second_log_exists = (root / "logs" / "second.log").exists()
        self.assertEqual([name for name, _timeout in calls], ["first"])
        self.assertEqual(
            [result["status"] for result in results], ["completed", "timeout"]
        )
        self.assertEqual(timeout_record["timeout_seconds"], 0.0)
        self.assertIs(timeout_record["lifecycle"]["child_spawned"], False)
        self.assertIs(timeout_record["lifecycle"]["child_killed"], False)
        self.assertIs(timeout_record["retry_performed"], False)
        self.assertFalse(second_log_exists)

    def test_explicit_timeout_override_can_only_shorten_remaining(self):
        start = datetime(2030, 1, 1, tzinfo=timezone.utc)
        clock = FakeClock(start)
        calls: list[tuple[str, float | None]] = []
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            results = pg_run.run_children(
                [_child("first", root), _child("second", root)],
                log_dir=root / "logs",
                runner=_synthetic_runner(root, clock, {"first": 45.0}, calls),
                timeout_seconds=50.0,
                deadline_utc=_deadline(start, 60.0),
                clock=clock,
            )
        # The first override (50) shortens 60; the second cannot grant 50 when
        # only 15 seconds remain. It never extends the absolute deadline.
        self.assertEqual(calls, [("first", 50.0), ("second", 15.0)])
        self.assertEqual(
            [result["status"] for result in results], ["completed", "completed"]
        )

    def test_far_future_deadline_real_child_with_redirected_log(self):
        deadline = "2100-01-01T00:00:00+00:00"
        self.assertIsNotNone(pg_run.validate_deadline_utc(deadline))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            result_path = root / "real.json"
            code = (
                "import json, sys\n"
                "with open(sys.argv[1], 'w', encoding='utf-8') as stream:\n"
                "    stream.write(json.dumps({'status': 'completed'}))\n"
                "print('real-child-ok')\n"
            )
            results = pg_run.run_children(
                [
                    {
                        "name": "real",
                        "command": [sys.executable, "-c", code, str(result_path)],
                        "result_path": result_path,
                    }
                ],
                log_dir=root / "logs",
                deadline_utc=deadline,
            )
            log_text = (root / "logs" / "real.log").read_text(encoding="utf-8")
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["status"], "completed")
        self.assertEqual(results[0]["returncode"], 0)
        self.assertIn("real-child-ok", log_text)


if __name__ == "__main__":
    unittest.main()
