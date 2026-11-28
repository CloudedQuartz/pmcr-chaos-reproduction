import json
import math
import signal
import tempfile
import threading
import time
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

import numpy as np
import torch
from torch import nn

from equation_pmcr.runner import train_episode_stream
from equation_pmcr.safety import (
    DEFAULT_MAX_BYTES,
    REQUIRED_STATS,
    BudgetExceededError,
    DeadlineExceededError,
    ExecutionGuard,
    MemoryStatsError,
)

H = W = 2
DEADLINE = datetime(2026, 10, 25, 7, 3, 54, 133579, tzinfo=timezone.utc)
BEFORE_DEADLINE = DEADLINE - timedelta(hours=1)


class FakeAllocator:
    def __init__(self, **values):
        self.values = {key: 0 for key in REQUIRED_STATS}
        self.values.update(values)

    def stats(self):
        return dict(self.values)


class FakeClock:
    def __init__(self, moment=BEFORE_DEADLINE):
        self.moment = moment

    def __call__(self):
        return self.moment


def make_guard(**kwargs):
    kwargs.setdefault("allocator", FakeAllocator())
    kwargs.setdefault("clock", FakeClock())
    return ExecutionGuard(DEADLINE, **kwargs)


class ExecutionGuardTests(unittest.TestCase):
    def test_default_budget_is_four_gib(self):
        self.assertEqual(DEFAULT_MAX_BYTES, 4 * 1024**3)

    def test_check_passes_and_records_all_stats(self):
        allocator = FakeAllocator(
            memory_allocated=10,
            memory_reserved=20,
            max_memory_allocated=30,
            max_memory_reserved=40,
        )
        guard = make_guard(allocator=allocator, max_bytes=100)
        metrics = guard("gt", 7)
        expected = {
            "memory_allocated": 10,
            "memory_reserved": 20,
            "max_memory_allocated": 30,
            "max_memory_reserved": 40,
        }
        self.assertEqual(metrics, expected)
        for value in metrics.values():
            self.assertIs(type(value), int)
        self.assertEqual(guard.last_metrics, expected)
        self.assertEqual((guard.last_stage, guard.last_step, guard.checks), ("gt", 7, 1))

    def test_deadline_uses_injected_clock(self):
        guard = make_guard(clock=FakeClock(DEADLINE - timedelta(microseconds=1)))
        guard("gt", 0)
        self.assertEqual(guard.checks, 1)
        guard = make_guard(clock=FakeClock(DEADLINE))
        with self.assertRaises(DeadlineExceededError):
            guard("gt", 0)
        self.assertIsNone(guard.last_metrics)
        self.assertEqual(guard.checks, 0)
        with self.assertRaises(DeadlineExceededError):
            guard("gt", 1)

    def test_deadline_accepts_iso_string(self):
        guard = ExecutionGuard(
            "2026-10-25T07:03:54.133579Z",
            allocator=FakeAllocator(),
            clock=FakeClock(BEFORE_DEADLINE),
        )
        self.assertEqual(guard.wall_deadline_utc, DEADLINE)

    def test_budget_caps_both_peaks_only(self):
        for peak in ("max_memory_allocated", "max_memory_reserved"):
            with self.subTest(peak=peak):
                guard = make_guard(
                    allocator=FakeAllocator(memory_allocated=10**9, memory_reserved=10**9, **{peak: 101}),
                    max_bytes=100,
                )
                with self.assertRaises(BudgetExceededError):
                    guard("ssl", 3)
                self.assertEqual(guard.last_metrics[peak], 101)
        # Current allocated/reserved are not capped; only the peaks are.
        guard = make_guard(
            allocator=FakeAllocator(memory_allocated=10**9, memory_reserved=10**9),
            max_bytes=100,
        )
        guard("ssl", 0)

    def test_missing_or_invalid_stats_fail(self):
        for key in REQUIRED_STATS:
            with self.subTest(missing=key):
                allocator = FakeAllocator()
                del allocator.values[key]
                guard = make_guard(allocator=allocator)
                with self.assertRaises(MemoryStatsError):
                    guard("gt", 0)
                self.assertEqual(guard.checks, 0)
        invalid = (-1, 1.5, float("nan"), float("inf"), True, "16")
        for value in invalid:
            with self.subTest(value=value):
                guard = make_guard(allocator=FakeAllocator(max_memory_allocated=value))
                with self.assertRaises(MemoryStatsError):
                    guard("gt", 0)

    def test_backend_failure_is_terminal_without_retry(self):
        class Broken:
            def stats(self):
                raise RuntimeError("allocator exploded")

        guard = make_guard(allocator=Broken())
        for _ in range(2):
            with self.assertRaises(MemoryStatsError):
                guard("gt", 0)
        self.assertEqual(guard.checks, 0)

    def test_default_backend_requires_xpu(self):
        guard = ExecutionGuard(DEADLINE, clock=FakeClock())
        with mock.patch("torch.xpu.is_available", return_value=False):
            with self.assertRaises(MemoryStatsError):
                guard("gt", 0)
            self.assertIsNone(guard.last_metrics)

    def test_default_backend_reads_xpu_stats(self):
        guard = ExecutionGuard(DEADLINE, clock=FakeClock(), max_bytes=100)
        readings = {
            "memory_allocated": 1,
            "memory_reserved": 2,
            "max_memory_allocated": 3,
            "max_memory_reserved": 4,
        }
        patches = [mock.patch("torch.xpu.is_available", return_value=True)]
        patches += [mock.patch(f"torch.xpu.{key}", return_value=value) for key, value in readings.items()]
        for patcher in patches:
            patcher.start()
            self.addCleanup(patcher.stop)
        self.assertEqual(guard("gt", 0), readings)

    def test_constructor_validation(self):
        with self.assertRaises(ValueError):
            ExecutionGuard(datetime(2026, 1, 1))
        with self.assertRaises((ValueError, TypeError)):
            ExecutionGuard("not-a-date")
        for bad in (0, -1, 1.5, True):
            with self.subTest(max_bytes=bad):
                with self.assertRaises(ValueError):
                    make_guard(max_bytes=bad)

    @unittest.skipUnless(hasattr(signal, "SIGALRM"), "SIGALRM required")
    def test_deadline_alarm_expires_and_restores_state(self):
        guard = ExecutionGuard(
            datetime.now(timezone.utc) + timedelta(seconds=0.2),
            allocator=FakeAllocator(),
        )
        previous_handler = signal.getsignal(signal.SIGALRM)
        previous_timer = signal.getitimer(signal.ITIMER_REAL)
        try:
            with self.assertRaises(DeadlineExceededError):
                with guard.deadline_alarm():
                    self.assertGreater(signal.getitimer(signal.ITIMER_REAL)[0], 0.0)
                    time.sleep(2.0)
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
            signal.signal(signal.SIGALRM, previous_handler)
        self.assertIs(signal.getsignal(signal.SIGALRM), previous_handler)
        if previous_timer[0] == 0.0:
            self.assertEqual(signal.getitimer(signal.ITIMER_REAL)[0], 0.0)

    @unittest.skipUnless(hasattr(signal, "SIGALRM"), "SIGALRM required")
    def test_deadline_alarm_rejects_non_main_thread(self):
        guard = make_guard()
        errors = []

        def worker():
            try:
                with guard.deadline_alarm():
                    pass
            except RuntimeError as error:
                errors.append(error)

        thread = threading.Thread(target=worker)
        thread.start()
        thread.join()
        self.assertEqual(len(errors), 1)
        self.assertIn("main thread", str(errors[0]))


def write_episode(path, patient="p1"):
    support = np.zeros((1, 3, H, W), dtype=np.float32)
    query = np.zeros((1, 3, H, W), dtype=np.float32)
    query[:, 0] = 0.5
    mask = np.zeros((1, H, W), dtype=np.uint8)
    mask[0, 0, 0] = 1
    target = np.zeros((1, H, W), dtype=np.int64)
    target[0, 1, 1] = 1
    np.savez(
        path,
        support=support,
        query=query,
        mask=mask,
        target=target,
        support_patient=np.array(patient),
        query_patient=np.array(patient),
        class_id=np.int64(0),
    )


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(1.0))

    def forward(self, support, query, mask, class_id=0):
        return {"logits": self.weight * query}


def tiny_loss(outputs, target):
    return outputs["logits"].sum()


class SpyGuard:
    def __init__(self, fail_on=None, error=None):
        self.calls = []
        self.fail_on = fail_on
        self.error = error

    def __call__(self, stage, step):
        self.calls.append((stage, step))
        if self.fail_on is not None and len(self.calls) == self.fail_on:
            raise self.error


def run_training(root, steps, guard=None):
    episodes = []
    for index in range(steps):
        path = root / f"episode-{index}.npz"
        write_episode(path)
        episodes.append(str(path))
    manifest = {
        "stage": "ssl",
        "split": {
            "train_ids": ["p1", "p2"],
            "query_ids": ["q1"],
            "support_id": "s1",
        },
        "episodes": episodes,
    }
    return train_episode_stream(
        TinyModel(),
        tiny_loss,
        manifest,
        root / "out",
        steps=steps,
        device="cpu",
        seed=0,
        momentum=0.0,
        weight_decay=0.0,
        max_seconds=None,
        record_choices={},
        execution_guard=guard,
    )


class RunnerGuardIntegrationTests(unittest.TestCase):
    def test_guard_called_at_each_boundary_and_run_completes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            guard = SpyGuard()
            report = run_training(root, steps=2, guard=guard)
            self.assertEqual(
                guard.calls,
                [("ssl", 0)] * 4 + [("ssl", 1)] * 3,
            )
            self.assertEqual(report["optimizer_steps"], 2)
            self.assertEqual(report["steps_completed"], 2)
            self.assertTrue((root / "out" / "checkpoint.pt").is_file())

    def test_guard_failure_after_step_preserves_counts_and_failed_model(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            # 1: before model.train, 2-4: step 0 load/step/accounting.
            guard = SpyGuard(fail_on=4, error=BudgetExceededError("budget exhausted"))
            with self.assertRaises(BudgetExceededError):
                run_training(root, steps=2, guard=guard)
            output = root / "out"
            self.assertEqual(len(guard.calls), 4)
            self.assertTrue((output / "failed-model.pt").is_file())
            self.assertFalse((output / "checkpoint.pt").exists())
            failure = json.loads((output / "failure.json").read_text())
            self.assertEqual(failure["status"], "failed")
            self.assertEqual(failure["optimizer_steps"], 1)
            self.assertEqual(failure["steps_completed"], 0)
            self.assertEqual(failure["bank_updates"], 0)
            self.assertEqual(failure["error"]["type"], "BudgetExceededError")
            self.assertIn("failed_model_sha256", failure)

    def test_guard_failure_before_optimizer_step_keeps_zero_optimizer_steps(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            guard = SpyGuard(fail_on=3, error=DeadlineExceededError("deadline"))
            with self.assertRaises(DeadlineExceededError):
                run_training(root, steps=2, guard=guard)
            output = root / "out"
            failure = json.loads((output / "failure.json").read_text())
            self.assertEqual(failure["optimizer_steps"], 0)
            self.assertEqual(failure["error"]["type"], "DeadlineExceededError")
            self.assertTrue((output / "failed-model.pt").is_file())

    def test_non_callable_guard_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(TypeError):
                run_training(Path(directory), steps=1, guard=object())


if __name__ == "__main__":
    unittest.main()
