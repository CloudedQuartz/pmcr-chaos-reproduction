"""Minimal execution safety guard for sequential XPU training runs.

The guard enforces an explicit UTC wall deadline and a hard cap on the XPU
allocator peaks (both ``max_memory_allocated`` and ``max_memory_reserved``).
Allocator statistics are read through a dependency-injected backend.  The only
built-in backend is :class:`XPUAllocatorBackend`, which reads ``torch.xpu`` and
fails when XPU is unavailable: there is no silent whole-model CPU fallback.

``ExecutionGuard(stage, step)`` checks the deadline, records the current
allocator metrics and raises an explicit :class:`DeadlineExceededError` or
:class:`BudgetExceededError`.  Failures are terminal; the guard never retries.
:meth:`ExecutionGuard.deadline_alarm` optionally arms a bounded ``SIGALRM`` in
the main thread and restores the previous handler and timer afterwards.  That
alarm is best-effort only: it interrupts Python bytecode, not long-running
native kernels, so it is not a hard preemption guarantee.
"""

from __future__ import annotations

import contextlib
import math
import numbers
import signal
import threading
from collections.abc import Callable, Iterator, Mapping
from datetime import datetime, timezone
from typing import Any

import torch

__all__ = [
    "BudgetExceededError",
    "DeadlineExceededError",
    "DEFAULT_MAX_BYTES",
    "ExecutionGuard",
    "ExecutionSafetyError",
    "MemoryStatsError",
    "REQUIRED_STATS",
    "XPUAllocatorBackend",
]

DEFAULT_MAX_BYTES = 4 * 1024**3
REQUIRED_STATS = (
    "memory_allocated",
    "memory_reserved",
    "max_memory_allocated",
    "max_memory_reserved",
)


class ExecutionSafetyError(RuntimeError):
    """Base class for terminal execution-safety failures."""


class BudgetExceededError(ExecutionSafetyError):
    """An XPU allocator peak exceeded the authorized byte budget."""


class DeadlineExceededError(ExecutionSafetyError):
    """The explicit UTC wall deadline has been reached."""


class MemoryStatsError(ExecutionSafetyError):
    """Required allocator statistics are unavailable or malformed."""


def _utc_moment(value: Any, name: str) -> datetime:
    if isinstance(value, datetime):
        moment = value
    elif isinstance(value, str):
        text = value.strip()
        if text.endswith(("Z", "z")):
            text = text[:-1] + "+00:00"
        try:
            moment = datetime.fromisoformat(text)
        except ValueError as error:
            raise ValueError(f"{name} must be an ISO-8601 datetime, got {value!r}") from error
    else:
        raise TypeError(f"{name} must be a datetime or ISO-8601 string, got {value!r}")
    if moment.tzinfo is None or moment.utcoffset() is None:
        raise ValueError(f"{name} must be timezone-aware UTC, got {value!r}")
    return moment.astimezone(timezone.utc)


def _stat_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise MemoryStatsError(f"{name} must be a finite nonnegative integer, got {value!r}")
    number = float(value)
    if not math.isfinite(number) or not number.is_integer():
        raise MemoryStatsError(f"{name} must be a finite nonnegative integer, got {value!r}")
    result = int(number)
    if result < 0:
        raise MemoryStatsError(f"{name} must be nonnegative, got {result}")
    return result


class XPUAllocatorBackend:
    """Default allocator backend: read-only ``torch.xpu`` statistics, no CPU path."""

    name = "xpu"

    def stats(self) -> dict[str, int]:
        xpu = getattr(torch, "xpu", None)
        if xpu is None or not xpu.is_available():
            raise MemoryStatsError(
                "torch.xpu is unavailable; XPU allocator statistics cannot be read "
                "and CPU fallback is not permitted"
            )
        result: dict[str, int] = {}
        for key in REQUIRED_STATS:
            reader = getattr(xpu, key, None)
            if not callable(reader):
                raise MemoryStatsError(f"torch.xpu.{key} is unavailable")
            try:
                result[key] = _stat_int(reader(), key)
            except Exception as error:  # pragma: no cover - defensive
                raise MemoryStatsError(f"torch.xpu.{key} failed: {error}") from error
        return result


class ExecutionGuard:
    """Callable ``guard(stage, step)`` enforcing a UTC deadline and byte budget.

    ``wall_deadline_utc`` is timezone-aware (or an ISO-8601 string) and ``max_bytes``
    defaults to 4 GiB.  ``allocator`` is injected with a ``stats()`` method for
    CPU-mockable tests; the default reads ``torch.xpu`` only.  ``clock`` returns the
    current timezone-aware time and is injectable for deterministic deadline tests.
    """

    def __init__(
        self,
        wall_deadline_utc: Any,
        *,
        max_bytes: int = DEFAULT_MAX_BYTES,
        allocator: Any = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self.wall_deadline_utc = _utc_moment(wall_deadline_utc, "wall_deadline_utc")
        if isinstance(max_bytes, bool) or not isinstance(max_bytes, numbers.Integral):
            raise ValueError(f"max_bytes must be a positive integer, got {max_bytes!r}")
        if int(max_bytes) <= 0:
            raise ValueError(f"max_bytes must be positive, got {max_bytes!r}")
        self.max_bytes = int(max_bytes)
        self.allocator = XPUAllocatorBackend() if allocator is None else allocator
        if clock is None:
            clock = lambda: datetime.now(timezone.utc)
        if not callable(clock):
            raise TypeError("clock must be callable returning a timezone-aware datetime")
        self.clock = clock
        self.last_metrics: dict[str, int] | None = None
        self.last_stage: str | None = None
        self.last_step: int | None = None
        self.checks = 0

    def seconds_remaining(self) -> float:
        """Seconds until the UTC deadline (negative once it has passed)."""
        now = _utc_moment(self.clock(), "clock()")
        return (self.wall_deadline_utc - now).total_seconds()

    def _read_metrics(self) -> dict[str, int]:
        try:
            raw = self.allocator.stats()
        except MemoryStatsError:
            raise
        except Exception as error:
            raise MemoryStatsError(
                f"XPU allocator statistics are unavailable: {error}"
            ) from error
        if isinstance(raw, Mapping):
            source: Mapping[str, Any] = raw
        elif raw is not None and all(hasattr(raw, key) for key in REQUIRED_STATS):
            source = {key: getattr(raw, key) for key in REQUIRED_STATS}
        else:
            raise MemoryStatsError("allocator.stats() must return the required statistics")
        metrics: dict[str, int] = {}
        for key in REQUIRED_STATS:
            try:
                metrics[key] = _stat_int(source[key], key)
            except KeyError as error:
                raise MemoryStatsError(f"allocator statistics lack {key}") from error
        return metrics

    def check(self, stage: Any, step: Any) -> dict[str, int]:
        """Check deadline and peaks; raise on violation and record metrics otherwise."""
        if not isinstance(step, numbers.Integral) or isinstance(step, bool):
            raise TypeError(f"step must be an integer, got {step!r}")
        remaining = self.seconds_remaining()
        if remaining <= 0.0:
            raise DeadlineExceededError(
                f"wall deadline {self.wall_deadline_utc.isoformat()} is exhausted "
                f"at stage {stage!r} step {int(step)}"
            )
        metrics = self._read_metrics()
        self.last_metrics = metrics
        self.last_stage = str(stage)
        self.last_step = int(step)
        self.checks += 1
        for key in ("max_memory_allocated", "max_memory_reserved"):
            if metrics[key] > self.max_bytes:
                raise BudgetExceededError(
                    f"{key}={metrics[key]} exceeds max_bytes={self.max_bytes} "
                    f"at stage {stage!r} step {int(step)}"
                )
        return metrics

    __call__ = check

    @contextlib.contextmanager
    def deadline_alarm(self) -> Iterator["ExecutionGuard"]:
        """Best-effort ``SIGALRM`` bound until the deadline (main thread only).

        Raises :class:`DeadlineExceededError` when the alarm fires.  The previous
        handler and timer are restored on exit; a pre-existing timer restarts from
        its full delay, so restoration is approximate.  Native kernels are not
        hard-interrupted; the caller must still call :meth:`check`.
        """
        if not hasattr(signal, "SIGALRM"):
            raise RuntimeError("SIGALRM is unavailable on this platform")
        if threading.current_thread() is not threading.main_thread():
            raise RuntimeError("deadline_alarm() must be entered from the main thread")
        remaining = self.seconds_remaining()
        if remaining <= 0.0:
            raise DeadlineExceededError(
                f"wall deadline {self.wall_deadline_utc.isoformat()} is exhausted"
            )
        previous_handler = signal.getsignal(signal.SIGALRM)

        def _expired(signum: int, frame: Any) -> None:
            raise DeadlineExceededError(
                f"wall deadline {self.wall_deadline_utc.isoformat()} expired during execution"
            )

        signal.signal(signal.SIGALRM, _expired)
        try:
            previous_timer = signal.setitimer(signal.ITIMER_REAL, remaining)
        except BaseException:
            signal.signal(signal.SIGALRM, previous_handler)
            raise
        try:
            yield self
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
            signal.signal(signal.SIGALRM, previous_handler)
            if previous_timer[0] > 0.0:
                signal.setitimer(signal.ITIMER_REAL, previous_timer[0], previous_timer[1])
