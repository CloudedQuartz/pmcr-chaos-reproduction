"""Focused CPU tests for :mod:`pmcr.reproduction.optimization`.

Independent float64 oracles, float32 extreme-value checks, and read-only SGD
preview comparisons against actual ``torch.optim.SGD`` steps.  No real model,
data, network or XPU session is touched.  Run from the repository root::

    .venv-xpu212/bin/python -m unittest discover -s tests -p 'test_pmcr_optimization.py'
"""

from __future__ import annotations

import copy
import json
import math
import unittest

import torch
from torch import nn

from pmcr.reproduction.optimization import (
    ProposedStepError,
    clip_global_gradients,
    guard_sgd_step,
)

_SEED = 1234
_AGGREGATE_GROUPS = {"all", "encoder", "pcm_heads", "crr_heads"}
_GROUP_KEYS = {"parameter_l2", "proposed_update_l2", "relative_update", "passed"}


def _l2(tensor: torch.Tensor) -> float:
    """Independent float64 L2 oracle (moderate, finite input only)."""
    if tensor.numel() == 0:
        return 0.0
    return float(tensor.detach().double().pow(2).sum().sqrt().item())


def _aggregate_l2(tensors) -> float:
    total = torch.zeros((), dtype=torch.float64)
    for tensor in tensors:
        if tensor.numel():
            total = total + tensor.detach().double().pow(2).sum()
    return float(total.sqrt().item())


def _close(test: unittest.TestCase, value: float, expected: float, rel: float, name: str = "") -> None:
    if expected == 0.0:
        test.assertEqual(value, 0.0, name)
    else:
        test.assertAlmostEqual(value / expected, 1.0, delta=rel, msg=name)


class _TinyPcm(nn.Module):
    """Names the PCM head tensors exactly like the real ``pcm.*`` module."""

    def __init__(self, dtype: torch.dtype) -> None:
        super().__init__()
        self.q_support = nn.Linear(2, 2, bias=False, dtype=dtype)
        self.v_support = nn.Linear(2, 2, bias=False, dtype=dtype)
        self.q_query = nn.Linear(2, 2, bias=False, dtype=dtype)


class _TinyCrr(nn.Module):
    """Names bare legacy CRR head tensors exactly like the real ``crr.*`` module."""

    def __init__(self, dtype: torch.dtype) -> None:
        super().__init__()
        self.query_linear = nn.Linear(2, 2, bias=False, dtype=dtype)
        self.base_kernel = nn.Parameter(torch.randn(2, dtype=dtype))
        self.channel_weight = nn.Parameter(torch.randn(1, dtype=dtype))


class _TinyModel(nn.Module):
    """Tiny stand-in reusing the real ``encoder.*`` / ``pcm.*`` / ``crr.*`` names."""

    def __init__(self, dtype: torch.dtype = torch.float64, *, zero_pcm: bool = False,
                 frozen_crr: bool = False) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(3, 4, bias=False, dtype=dtype),
            nn.Linear(4, 2, bias=False, dtype=dtype),
        )
        self.pcm = _TinyPcm(dtype)
        self.crr = _TinyCrr(dtype)
        self.misc = nn.Linear(2, 2, bias=False, dtype=dtype)
        self.classifier = nn.Identity()  # real classifier has no parameters
        if zero_pcm:
            with torch.no_grad():
                self.pcm.q_support.weight.zero_()
        self.crr.requires_grad_(not frozen_crr)


def _build_model(dtype: torch.dtype = torch.float64, seed: int = _SEED, **kwargs) -> _TinyModel:
    torch.manual_seed(seed)
    return _TinyModel(dtype, **kwargs)


def _assign_gradients(model: nn.Module, seed: int = 0, skip: tuple[str, ...] = ()) -> None:
    generator = torch.Generator().manual_seed(seed)
    for name, parameter in model.named_parameters():
        if name in skip or not parameter.requires_grad:
            parameter.grad = None
            continue
        parameter.grad = torch.randn(
            parameter.shape, generator=generator, dtype=parameter.dtype
        ) * 0.25


def _snapshot(model: nn.Module, optimizer: torch.optim.Optimizer) -> dict:
    record: dict = {"params": {}, "grads": {}, "grad_ids": {}, "versions": {}, "state": {}}
    for name, parameter in model.named_parameters():
        grad = parameter.grad
        record["params"][name] = parameter.detach().clone()
        record["grads"][name] = None if grad is None else grad.detach().clone()
        record["grad_ids"][name] = None if grad is None else id(grad)
        record["versions"][name] = int(parameter._version)
        state = optimizer.state.get(parameter, {})
        record["state"][name] = {
            key: (value.detach().clone() if torch.is_tensor(value) else value)
            for key, value in state.items()
        }
    return record


def _assert_unchanged(test: unittest.TestCase, model: nn.Module,
                      optimizer: torch.optim.Optimizer, record: dict) -> None:
    for name, parameter in model.named_parameters():
        test.assertTrue(torch.equal(parameter.detach(), record["params"][name]), name)
        grad = parameter.grad
        if record["grads"][name] is None:
            test.assertIsNone(grad, name)
        else:
            test.assertIsNotNone(grad, name)
            assert grad is not None
            test.assertEqual(id(grad), record["grad_ids"][name], name)
            test.assertTrue(torch.equal(grad.detach(), record["grads"][name]), name)
        test.assertEqual(int(parameter._version), record["versions"][name], name)
        state = optimizer.state.get(parameter, {})
        test.assertEqual(set(state), set(record["state"][name]), name)
        for key, value in state.items():
            expected = record["state"][name][key]
            if torch.is_tensor(value):
                test.assertTrue(torch.equal(value, expected), f"{name}.{key}")
            else:
                test.assertEqual(value, expected, f"{name}.{key}")


class ClipGlobalGradientsTests(unittest.TestCase):
    def test_validation_rejects_bad_max_norm(self) -> None:
        parameter = nn.Parameter(torch.ones(2, dtype=torch.float64))
        parameter.grad = torch.ones(2, dtype=torch.float64)
        for bad in (0.0, -1.0, float("inf"), float("nan")):
            with self.subTest(max_norm=bad), self.assertRaises(ValueError):
                clip_global_gradients([parameter], max_norm=bad)
        with self.assertRaises(TypeError):
            clip_global_gradients([parameter], max_norm=True)
        with self.assertRaises(TypeError):
            clip_global_gradients([parameter], max_norm="1.0")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            clip_global_gradients([1.0])  # type: ignore[list-item]
        self.assertTrue(torch.equal(parameter.grad, torch.ones(2, dtype=torch.float64)))

    def test_moderate_norm_clips_to_limit_and_preserves_direction(self) -> None:
        for dtype in (torch.float64, torch.float32):
            rel = 1e-12 if dtype is torch.float64 else 1e-5
            with self.subTest(dtype=dtype):
                a = nn.Parameter(torch.tensor([3.0, 4.0], dtype=dtype))
                b = nn.Parameter(torch.tensor([0.0, 12.0], dtype=dtype))
                a.grad = torch.tensor([3.0, 4.0], dtype=dtype)
                b.grad = torch.tensor([0.0, 12.0], dtype=dtype)
                report = clip_global_gradients([a, b], max_norm=1.0)
                self.assertTrue(report["clipped"])
                _close(self, report["raw_norm"], 13.0, rel)
                _close(self, report["applied_norm"], 1.0, rel)
                _close(self, report["clip_factor"], 1.0 / 13.0, rel)
                self.assertEqual(report["gradient_tensors"], 2)
                self.assertEqual(report["nonzero_gradient_tensors"], 2)
                _close(self, _l2(a.grad), 1.0 / 13.0 * 5.0, rel)
                _close(self, _l2(b.grad), 1.0 / 13.0 * 12.0, rel)
                _close(self, _l2(torch.cat([a.grad, b.grad])), 1.0, rel)
                self.assertAlmostEqual(
                    float(a.grad[0] / 3.0), float(b.grad[1] / 12.0),
                    delta=rel,
                )
                self.assertTrue(torch.equal(a.detach(), torch.tensor([3.0, 4.0], dtype=dtype)))
                self.assertTrue(a.requires_grad and b.requires_grad)
                c = nn.Parameter(torch.tensor([3.0, 4.0], dtype=dtype))
                d = nn.Parameter(torch.tensor([0.0, 12.0], dtype=dtype))
                c.grad = torch.tensor([3.0, 4.0], dtype=dtype)
                d.grad = torch.tensor([0.0, 12.0], dtype=dtype)
                no_clip = clip_global_gradients([c, d], max_norm=20.0)
                self.assertFalse(no_clip["clipped"])
                self.assertEqual(no_clip["clip_factor"], 1.0)
                _close(self, no_clip["applied_norm"], 13.0, rel)
                self.assertTrue(torch.equal(c.grad, torch.tensor([3.0, 4.0], dtype=dtype)))
                self.assertTrue(torch.equal(d.grad, torch.tensor([0.0, 12.0], dtype=dtype)))

    def test_extreme_float32_norm_is_finite_where_naive_norm_overflows(self) -> None:
        value = 1e30
        parameter = nn.Parameter(torch.full((4096,), value, dtype=torch.float32))
        parameter.grad = torch.full((4096,), value, dtype=torch.float32)
        naive = float(torch.linalg.vector_norm(parameter.grad.detach()).item())
        self.assertFalse(math.isfinite(naive))
        report = clip_global_gradients([parameter], max_norm=1.0)
        self.assertTrue(math.isfinite(report["raw_norm"]))
        _close(self, report["raw_norm"], value * math.sqrt(4096.0), 1e-5)
        self.assertTrue(report["clipped"])
        _close(self, _l2(parameter.grad), 1.0, 1e-5)
        expected = 1.0 / math.sqrt(4096.0)
        self.assertTrue(torch.allclose(
            parameter.grad, torch.full_like(parameter.grad, expected), rtol=1e-4, atol=1e-7))

    def test_underflow_prone_clip_ratio_keeps_nonzero_gradients(self) -> None:
        parameter = nn.Parameter(torch.full((4,), 1e30, dtype=torch.float32))
        parameter.grad = torch.full((4,), 1e30, dtype=torch.float32)
        report = clip_global_gradients([parameter], max_norm=1e-30)
        self.assertTrue(report["clipped"])
        self.assertLess(1e-30 / report["raw_norm"], 1e-45)  # naive single coefficient underflows
        self.assertTrue(bool(torch.all(parameter.grad > 0.0)))
        _close(self, _l2(parameter.grad), 1e-30, 1e-4)
        expected = 1e-30 / 2.0
        self.assertTrue(torch.allclose(
            parameter.grad, torch.full_like(parameter.grad, expected), rtol=1e-4, atol=0.0))

    def test_subnormal_float32_gradients_are_preserved(self) -> None:
        value = 1e-40
        parameter = nn.Parameter(torch.full((4,), value, dtype=torch.float32))
        parameter.grad = torch.full((4,), value, dtype=torch.float32)
        report = clip_global_gradients([parameter], max_norm=1.0)
        self.assertFalse(report["clipped"])
        self.assertTrue(report["raw_norm"] > 0.0)
        self.assertEqual(report["nonzero_gradient_tensors"], 1)
        self.assertTrue(torch.equal(parameter.grad, torch.full((4,), value, dtype=torch.float32)))

    def test_duplicate_parameters_and_shared_gradient_storage_rejected_before_mutation(self) -> None:
        first = nn.Parameter(torch.zeros(2))
        first.grad = torch.tensor([3.0, 4.0])
        before = first.grad.clone()
        with self.assertRaisesRegex(ValueError, "duplicate parameter"):
            clip_global_gradients([first, first])
        torch.testing.assert_close(first.grad, before, rtol=0, atol=0)
        second = nn.Parameter(torch.zeros(2))
        shared = torch.tensor([3.0, 4.0, 6.0, 8.0])
        first.grad, second.grad = shared[:2], shared[2:]
        saved = shared.clone()
        with self.assertRaisesRegex(ValueError, "shared gradient storage"):
            clip_global_gradients([first, second])
        torch.testing.assert_close(shared, saved, rtol=0, atol=0)

    def test_low_precision_rejected_without_silent_zeroing(self) -> None:
        for dtype in (torch.float16, torch.bfloat16):
            parameter = nn.Parameter(torch.ones(65536, dtype=dtype))
            parameter.grad = torch.ones_like(parameter)
            before = parameter.grad.clone()
            with self.assertRaisesRegex(ValueError, "float32 or float64"):
                clip_global_gradients([parameter])
            torch.testing.assert_close(parameter.grad, before, rtol=0, atol=0)

    def test_float64_norm_beyond_scalar_range_fails_before_mutation(self) -> None:
        parameter = nn.Parameter(torch.zeros(4, dtype=torch.float64))
        parameter.grad = torch.full_like(parameter, 1e308)
        before = parameter.grad.clone()
        with self.assertRaisesRegex(ValueError, "finite scalar range"):
            clip_global_gradients([parameter])
        torch.testing.assert_close(parameter.grad, before, rtol=0, atol=0)

    def test_all_zero_and_no_active_gradients_are_metadata_only_noops(self) -> None:
        zero = nn.Parameter(torch.zeros(3, dtype=torch.float64))
        zero.grad = torch.zeros(3, dtype=torch.float64)
        frozen = nn.Parameter(torch.ones(3, dtype=torch.float64), requires_grad=False)
        no_grad = nn.Parameter(torch.ones(3, dtype=torch.float64))
        report = clip_global_gradients([zero, frozen, no_grad], max_norm=1.0)
        self.assertEqual(report, {
            "raw_norm": 0.0,
            "applied_norm": 0.0,
            "clip_factor": 1.0,
            "clipped": False,
            "nonzero_gradient_tensors": 0,
            "gradient_tensors": 1,
        })
        self.assertTrue(torch.equal(zero.grad, torch.zeros(3, dtype=torch.float64)))
        empty = clip_global_gradients([frozen, no_grad], max_norm=1.0)
        self.assertEqual(empty["gradient_tensors"], 0)
        self.assertFalse(math.isnan(empty["clip_factor"]))

    def test_nonfinite_gradient_rejected_before_mutation(self) -> None:
        good = nn.Parameter(torch.tensor([3.0, 4.0], dtype=torch.float64))
        bad = nn.Parameter(torch.tensor([1.0, 2.0], dtype=torch.float64))
        good.grad = torch.tensor([3.0, 4.0], dtype=torch.float64)
        good_before = good.grad.clone()
        bad.grad = torch.tensor([float("inf"), 2.0], dtype=torch.float64)
        with self.assertRaises(ValueError) as ctx:
            clip_global_gradients([good, bad], max_norm=0.5)
        self.assertIn("clip_global_gradients", str(ctx.exception))
        self.assertTrue(torch.equal(good.grad, good_before))
        bad.grad = torch.tensor([float("nan"), 2.0], dtype=torch.float64)
        with self.assertRaises(ValueError):
            clip_global_gradients([good, bad], max_norm=0.5)
        self.assertTrue(torch.equal(good.grad, good_before))
        self.assertTrue(math.isnan(float(bad.grad[0])))

    def test_dtype_and_device_validation(self) -> None:
        parameter = nn.Parameter(torch.ones(3, dtype=torch.float64))
        parameter.grad_dtype = None
        parameter.grad = torch.ones(3, dtype=torch.float32)
        with self.assertRaises(ValueError):
            clip_global_gradients([parameter])
        first = nn.Parameter(torch.ones(2, dtype=torch.float64))
        first.grad = torch.ones(2, dtype=torch.float64)
        second = nn.Parameter(torch.ones(2, dtype=torch.float32))
        second.grad = torch.ones(2, dtype=torch.float32)
        with self.assertRaises(ValueError):
            clip_global_gradients([first, second])

    def test_metadata_is_plain_finite_python(self) -> None:
        parameter = nn.Parameter(torch.full((5,), 1e30, dtype=torch.float32))
        parameter.grad = torch.full((5,), 1e30, dtype=torch.float32)
        report = clip_global_gradients([parameter], max_norm=1.0)
        self.assertEqual(set(report), {
            "raw_norm", "applied_norm", "clip_factor", "clipped",
            "nonzero_gradient_tensors", "gradient_tensors",
        })
        for key in ("raw_norm", "applied_norm", "clip_factor"):
            self.assertIsInstance(report[key], float)
            self.assertTrue(math.isfinite(report[key]), key)
        self.assertIsInstance(report["clipped"], bool)
        self.assertIsInstance(report["nonzero_gradient_tensors"], int)
        self.assertIsInstance(report["gradient_tensors"], int)


class GuardSgdStepTests(unittest.TestCase):
    def test_optimizer_type_and_cap_validation(self) -> None:
        model = _build_model(seed=11)
        _assign_gradients(model, seed=13)
        named = list(model.named_parameters())
        with self.assertRaises(TypeError):
            guard_sgd_step(torch.optim.Adam(model.parameters(), lr=0.1), named)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        for bad in (0.0, -0.1, float("inf"), float("nan")):
            with self.subTest(cap=bad), self.assertRaises(ValueError):
                guard_sgd_step(optimizer, named, max_relative_update=bad)
        with self.assertRaises(TypeError):
            guard_sgd_step(optimizer, named, max_relative_update=True)

    def test_identity_and_optimizer_association_validation(self) -> None:
        model = _build_model(seed=17)
        _assign_gradients(model, seed=19)
        named = list(model.named_parameters())
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        with self.assertRaises(ValueError):
            guard_sgd_step(optimizer, named + named[:1])
        with self.assertRaises(ValueError):
            guard_sgd_step(optimizer, [("dup", named[0][1]), ("dup", named[1][1])])
        with self.assertRaises(ValueError):
            guard_sgd_step(optimizer, named[:-1])
        subset = [p for name, p in named if not name.startswith("crr.")]
        partial = torch.optim.SGD(subset, lr=0.1)
        with self.assertRaises(ValueError):
            guard_sgd_step(partial, named)
        all_params = [p for _, p in named]
        frozen_model = _build_model(seed=23, frozen_crr=True)
        with self.assertRaises(ValueError):
            guard_sgd_step(torch.optim.SGD(all_params, lr=0.1), list(frozen_model.named_parameters()))

    def test_preview_matches_actual_sgd_without_momentum(self) -> None:
        for dtype in (torch.float64, torch.float32):
            rel = 1e-10 if dtype is torch.float64 else 1e-5
            with self.subTest(dtype=dtype):
                model = _build_model(dtype, seed=29)
                _assign_gradients(model, seed=31)
                optimizer = torch.optim.SGD(
                    model.parameters(), lr=0.01, momentum=0.0, weight_decay=5e-4
                )
                before = {name: p.detach().clone() for name, p in model.named_parameters()}
                snapshot = _snapshot(model, optimizer)
                report = guard_sgd_step(optimizer, model.named_parameters(), max_relative_update=10.0)
                _assert_unchanged(self, model, optimizer, snapshot)
                self.assertEqual(set(report), {"max_relative_update", "passed", "groups", "offenders"})
                self.assertTrue(report["passed"])
                self.assertEqual(report["offenders"], [])
                for key, entry in report["groups"].items():
                    self.assertEqual(set(entry), _GROUP_KEYS, key)
                    self.assertTrue(entry["passed"], key)
                optimizer.step()
                updates = {name: p.detach() - before[name] for name, p in model.named_parameters()}
                _close(self, report["groups"]["all"]["proposed_update_l2"],
                       _aggregate_l2(updates.values()), rel)
                _close(self, report["groups"]["all"]["parameter_l2"],
                       _aggregate_l2(before.values()), rel)
                self.assertEqual(report["groups"]["all"]["relative_update"],
                                 report["groups"]["all"]["proposed_update_l2"]
                                 / report["groups"]["all"]["parameter_l2"])
                for key, prefix in (("encoder", "encoder."), ("pcm_heads", "pcm."),
                                    ("crr_heads", "crr.")):
                    self.assertIn(key, report["groups"])
                    group_names = [n for n in updates if n.startswith(prefix)]
                    _close(self, report["groups"][key]["proposed_update_l2"],
                           _aggregate_l2(updates[n] for n in group_names), rel)
                for name in ("pcm.q_support.weight", "crr.base_kernel"):
                    self.assertIn(name, report["groups"])
                    _close(self, report["groups"][name]["proposed_update_l2"],
                           _l2(updates[name]), rel)
                    _close(self, report["groups"][name]["parameter_l2"],
                           _l2(before[name]), rel)
                self.assertNotIn("misc", report["groups"])
                self.assertNotIn("misc.weight", report["groups"])
                self.assertEqual(report["max_relative_update"], 10.0)

    def test_preview_matches_actual_sgd_with_existing_momentum_and_decay(self) -> None:
        for dtype in (torch.float64, torch.float32):
            rel = 1e-9 if dtype is torch.float64 else 1e-4
            with self.subTest(dtype=dtype):
                torch.manual_seed(37)
                model_a = _TinyModel(dtype)
                model_b = copy.deepcopy(model_a)
                optimizer_a = torch.optim.SGD(
                    model_a.parameters(), lr=0.001, momentum=0.9, weight_decay=5e-4)
                optimizer_b = torch.optim.SGD(
                    model_b.parameters(), lr=0.001, momentum=0.9, weight_decay=5e-4)
                _assign_gradients(model_a, seed=41)
                _assign_gradients(model_b, seed=41)
                optimizer_a.step()
                optimizer_b.step()
                _assign_gradients(model_a, seed=43)
                _assign_gradients(model_b, seed=43)
                for name, parameter in model_a.named_parameters():
                    buffer = optimizer_a.state.get(parameter, {}).get("momentum_buffer")
                    self.assertIsNotNone(buffer, name)
                    self.assertTrue(bool((buffer != 0).any()), name)
                before = {name: p.detach().clone() for name, p in model_a.named_parameters()}
                report = guard_sgd_step(optimizer_a, model_a.named_parameters(),
                                        max_relative_update=10.0)
                optimizer_a.step()
                optimizer_b.step()
                params_b = dict(model_b.named_parameters())
                for name, parameter in model_a.named_parameters():
                    self.assertTrue(torch.equal(parameter.detach(), params_b[name].detach()), name)
                    state_a = optimizer_a.state.get(parameter, {})
                    state_b = optimizer_b.state.get(params_b[name], {})
                    self.assertEqual(set(state_a), set(state_b), name)
                    for key, value in state_a.items():
                        self.assertTrue(torch.equal(value, state_b[key]), f"{name}.{key}")
                updates = {name: p.detach() - before[name] for name, p in model_a.named_parameters()}
                _close(self, report["groups"]["all"]["proposed_update_l2"],
                       _aggregate_l2(updates.values()), rel)
                _close(self, report["groups"]["all"]["parameter_l2"],
                       _aggregate_l2(before.values()), rel)
                for key, entry in report["groups"].items():
                    if key in _AGGREGATE_GROUPS:
                        continue
                    _close(self, entry["proposed_update_l2"], _l2(updates[key]), rel)
                    _close(self, entry["parameter_l2"], _l2(before[key]), rel)

    def test_multiple_optimizer_groups_use_each_groups_scalar_policy(self) -> None:
        model = _build_model(torch.float64, seed=47)
        _assign_gradients(model, seed=53)
        named = list(model.named_parameters())
        encoder = [p for name, p in named if name.startswith("encoder.")]
        heads = [p for name, p in named if not name.startswith("encoder.")]
        optimizer = torch.optim.SGD([
            {"params": encoder, "lr": 0.02, "momentum": 0.9, "weight_decay": 5e-4},
            {"params": heads, "lr": 0.004, "momentum": 0.9, "weight_decay": 5e-4},
        ])
        optimizer.step()
        _assign_gradients(model, seed=59)
        before = {name: p.detach().clone() for name, p in named}
        report = guard_sgd_step(optimizer, named, max_relative_update=10.0)
        optimizer.step()
        updates = {name: p.detach() - before[name] for name, p in named}
        encoder_names = [name for name, _ in named if name.startswith("encoder.")]
        head_names = [name for name, _ in named if not name.startswith("encoder.")]
        _close(self, report["groups"]["encoder"]["proposed_update_l2"],
               _aggregate_l2(updates[name] for name in encoder_names), 1e-10)
        _close(self, report["groups"]["all"]["proposed_update_l2"],
               _aggregate_l2(updates.values()), 1e-10)
        self.assertGreater(report["groups"]["encoder"]["relative_update"],
                           report["groups"]["crr_heads"]["relative_update"])
        _close(self, report["groups"]["crr_heads"]["proposed_update_l2"],
               _aggregate_l2(updates[name] for name in head_names
                             if name.startswith("crr.")), 1e-10)
        _close(self, report["groups"]["pcm_heads"]["proposed_update_l2"],
               _aggregate_l2(updates[name] for name in head_names
                             if name.startswith("pcm.")), 1e-10)

    def test_missing_gradient_skipped_and_stale_momentum_unused(self) -> None:
        model = _build_model(torch.float64, seed=61)
        _assign_gradients(model, seed=67, skip=("misc.weight",))
        named = list(model.named_parameters())
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9, weight_decay=5e-4)
        target = dict(named)["misc.weight"]
        optimizer.state[target]["momentum_buffer"] = torch.full_like(target, 0.75)
        buffer_before = optimizer.state[target]["momentum_buffer"].clone()
        before = {name: p.detach().clone() for name, p in named}
        report = guard_sgd_step(optimizer, named, max_relative_update=10.0)
        self.assertTrue(torch.equal(optimizer.state[target]["momentum_buffer"], buffer_before))
        optimizer.step()
        self.assertTrue(torch.equal(optimizer.state[target]["momentum_buffer"], buffer_before))
        self.assertTrue(torch.equal(target.detach(), before["misc.weight"]))
        updates = {name: p.detach() - before[name] for name, p in named}
        _close(self, report["groups"]["all"]["proposed_update_l2"],
               _aggregate_l2(updates[name] for name in updates if name != "misc.weight"), 1e-10)
        _close(self, report["groups"]["all"]["parameter_l2"],
               _aggregate_l2(before.values()), 1e-10)

    def test_failed_guard_raises_and_mutates_nothing(self) -> None:
        model = _build_model(torch.float64, seed=71)
        _assign_gradients(model, seed=73)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.001, momentum=0.9, weight_decay=5e-4)
        optimizer.step()
        _assign_gradients(model, seed=79)
        snapshot = _snapshot(model, optimizer)
        with self.assertRaises(ProposedStepError) as ctx:
            guard_sgd_step(optimizer, model.named_parameters(), max_relative_update=1e-9)
        _assert_unchanged(self, model, optimizer, snapshot)
        report = ctx.exception.report
        self.assertFalse(report["passed"])
        self.assertTrue(report["offenders"])
        self.assertEqual(report["max_relative_update"], 1e-9)
        self.assertIn("guard_sgd_step", str(ctx.exception))
        for key, entry in report["groups"].items():
            self.assertEqual(set(entry), _GROUP_KEYS, key)
            if key in report["offenders"]:
                self.assertFalse(entry["passed"], key)

    def test_zero_norm_head_fails_closed_but_other_groups_pass(self) -> None:
        model = _build_model(torch.float64, seed=83, zero_pcm=True)
        _assign_gradients(model, seed=89)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
        with self.assertRaises(ProposedStepError) as ctx:
            guard_sgd_step(optimizer, model.named_parameters(), max_relative_update=10.0)
        report = ctx.exception.report
        entry = report["groups"]["pcm.q_support.weight"]
        self.assertEqual(entry["parameter_l2"], 0.0)
        self.assertFalse(entry["passed"])
        self.assertIsNone(entry["relative_update"])
        json.dumps(report, allow_nan=False)
        self.assertIn("pcm.q_support.weight", report["offenders"])
        self.assertTrue(report["groups"]["pcm_heads"]["passed"])
        self.assertTrue(report["groups"]["all"]["passed"])
        self.assertGreater(report["groups"]["all"]["parameter_l2"], 0.0)

    def test_no_active_gradients_is_rejected_not_silently_passed(self) -> None:
        model = _build_model(torch.float64, seed=97)
        for _, parameter in model.named_parameters():
            parameter.grad = None
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        with self.assertRaises(ProposedStepError) as ctx:
            guard_sgd_step(optimizer, model.named_parameters(), max_relative_update=10.0)
        report = ctx.exception.report
        self.assertFalse(report["passed"])
        self.assertEqual(report["groups"], {})
        self.assertIn("no active gradients", str(ctx.exception))

    def test_unsupported_sgd_options_rejected(self) -> None:
        model = _build_model(seed=101)
        _assign_gradients(model, seed=103)
        named = list(model.named_parameters())
        with self.assertRaises(ValueError):
            guard_sgd_step(torch.optim.SGD(model.parameters(), lr=0.1,
                                           momentum=0.9, nesterov=True), named)
        with self.assertRaises(ValueError):
            guard_sgd_step(torch.optim.SGD(model.parameters(), lr=0.1, maximize=True), named)
        with self.assertRaises(ValueError):
            guard_sgd_step(torch.optim.SGD(model.parameters(), lr=0.1,
                                           momentum=0.9, dampening=0.5), named)

    def test_nonfinite_parameter_gradient_and_momentum_rejected(self) -> None:
        model = _build_model(torch.float64, seed=107)
        _assign_gradients(model, seed=109)
        named = list(model.named_parameters())
        params = dict(named)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
        bad_grad = params["pcm.v_support.weight"].grad
        assert bad_grad is not None
        bad_grad[0, 0] = float("nan")
        with self.assertRaises(ValueError) as ctx:
            guard_sgd_step(optimizer, named)
        self.assertIn("guard_sgd_step", str(ctx.exception))
        params["pcm.v_support.weight"].grad = None
        optimizer.step()
        target = params["crr.query_linear.weight"]
        optimizer.state[target]["momentum_buffer"][0, 0] = float("inf")
        with self.assertRaises(ValueError):
            guard_sgd_step(optimizer, named)
        inf_model = _build_model(torch.float64, seed=113)
        _assign_gradients(inf_model, seed=127)
        inf_optimizer = torch.optim.SGD(inf_model.parameters(), lr=0.01)
        dict(inf_model.named_parameters())["encoder.0.weight"].data[0, 0] = float("inf")
        with self.assertRaises(ValueError):
            guard_sgd_step(inf_optimizer, inf_model.named_parameters())

    def test_sparse_parameter_rejected(self) -> None:
        indices = torch.tensor([[0, 1]])
        sparse = torch.sparse_coo_tensor(indices, torch.tensor([1.0, 2.0]), (3,))
        parameter = nn.Parameter(sparse)
        parameter.grad = torch.sparse_coo_tensor(
            indices, torch.tensor([0.1, 0.2]), (3,), check_invariants=False
        )
        optimizer = torch.optim.SGD([parameter], lr=0.1)
        with self.assertRaises(ValueError):
            guard_sgd_step(optimizer, [("pcm.q_support.weight", parameter)])

    def test_frozen_crr_skipped_and_unknown_names_only_in_all(self) -> None:
        model = _build_model(torch.float64, seed=131, frozen_crr=True)
        _assign_gradients(model, seed=137)
        named = list(model.named_parameters())
        self.assertTrue(all(not p.requires_grad for name, p in named if name.startswith("crr.")))
        optimizer = torch.optim.SGD(
            model.parameters(), lr=0.01, momentum=0.9, weight_decay=5e-4
        )
        for name, parameter in named:
            if name.startswith("crr."):
                optimizer.state[parameter]["momentum_buffer"] = torch.full_like(parameter, 0.2)
        before = {name: p.detach().clone() for name, p in named}
        report = guard_sgd_step(optimizer, named, max_relative_update=10.0)
        for key in ("all", "encoder", "pcm_heads"):
            self.assertIn(key, report["groups"])
        self.assertNotIn("crr_heads", report["groups"])
        self.assertNotIn("misc", report["groups"])
        self.assertNotIn("misc.weight", report["groups"])
        self.assertIn("pcm.q_support.weight", report["groups"])
        self.assertIn("pcm.v_support.weight", report["groups"])
        self.assertIn("pcm.q_query.weight", report["groups"])
        optimizer.step()
        for name, parameter in named:
            if name.startswith("crr."):
                self.assertTrue(torch.equal(parameter.detach(), before[name]), name)
                torch.testing.assert_close(optimizer.state[parameter]["momentum_buffer"],
                                           torch.full_like(parameter, 0.2), rtol=0, atol=0)
        active_before = {name: before[name] for name, p in named if p.requires_grad}
        updates = {name: dict(named)[name].detach() - before[name] for name in active_before}
        _close(self, report["groups"]["all"]["parameter_l2"],
               _aggregate_l2(active_before.values()), 1e-10)
        _close(self, report["groups"]["all"]["proposed_update_l2"],
               _aggregate_l2(updates.values()), 1e-10)
        _close(self, report["groups"]["encoder"]["proposed_update_l2"],
               _aggregate_l2(updates[name] for name in updates if name.startswith("encoder.")),
               1e-10)
        _close(self, report["groups"]["pcm_heads"]["proposed_update_l2"],
               _aggregate_l2(updates[name] for name in updates if name.startswith("pcm.")),
               1e-10)

    def test_frozen_gradient_rejected_inside_and_outside_optimizer(self) -> None:
        for include_frozen in (False, True):
            model = _build_model(torch.float64, seed=151, frozen_crr=True)
            _assign_gradients(model, seed=157)
            named = list(model.named_parameters())
            parameters = [p for _, p in named if include_frozen or p.requires_grad]
            optimizer = torch.optim.SGD(parameters, lr=0.01, momentum=0.9)
            name, frozen = next((n, p) for n, p in named if not p.requires_grad)
            frozen.grad = torch.zeros_like(frozen)
            before = frozen.detach().clone()
            with self.assertRaisesRegex(ValueError, "frozen parameter.*has a gradient"):
                guard_sgd_step(optimizer, named)
            self.assertTrue(torch.equal(frozen, before), name)
            self.assertIsNotNone(frozen.grad)
            self.assertFalse(optimizer.state)

    def test_success_metadata_is_plain_finite_python(self) -> None:
        model = _build_model(torch.float64, seed=139)
        _assign_gradients(model, seed=149)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9, weight_decay=5e-4)
        report = guard_sgd_step(optimizer, model.named_parameters(), max_relative_update=10.0)
        stack = [report]
        while stack:
            item = stack.pop()
            if isinstance(item, dict):
                stack.extend(item.values())
            elif isinstance(item, list):
                stack.extend(item)
            else:
                self.assertIsInstance(item, (bool, int, float, str), repr(item))
                if isinstance(item, float):
                    self.assertTrue(math.isfinite(item), repr(item))
        self.assertTrue(report["passed"])


if __name__ == "__main__":
    unittest.main()
