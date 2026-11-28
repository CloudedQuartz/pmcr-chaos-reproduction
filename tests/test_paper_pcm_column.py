"""CPU-only tests for the opt-in LIVE column-preconditioned homotopy.

The frozen prototype under ``runs/`` is the numerical reference.  Production
must expose the flag through the real ``_solve_transport`` wrapper, reproduce
the prototype stage/root/unit counts and float32 cast gates on the captured
matrices, and never return a warm or unconverged plan.  The default flag-off
path must stay bit-identical to the archived module.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import sys
import unittest
from pathlib import Path
from unittest import mock

import torch

from pmcr.reproduction.paper_pcm import (
    PaperPCM,
    PaperPCMConfig,
    _ColumnRootFailure,
)

REPO = Path(__file__).resolve().parents[1]
PROTOTYPE = REPO / "runs/pmcr-homotopy-column-prototype-v2.py"
PROTOTYPE_SHA = "3614602b16d75da8e6ac48aa1a9f112f8edcc9c078dc4f9dc9af0a0969ed85e4"
ARCHIVE = (REPO / "runs/pmcr-homotopy-sources-v4/files/pmcr/reproduction"
           / "paper_pcm.py")
FIXTURES = (
    (REPO / "runs/pmcr-scale-invariant-f0-n2-s1-1000-v4"
     / "transport-failure-inputs.json", 1655, 20),
    (REPO / "runs/pmcr-scale-invariant-f0-n2-s1-1000-v3"
     / "transport-failure-inputs.json", 799, 6),
    (REPO / "runs/pmcr-scale-invariant-f0-n2-s1-1000-v1"
     / "transport-failure-inputs.json", 1628, 7),
)
COST3 = [[0.0, 0.7, 1.2], [0.6, 0.1, 0.9], [1.1, 0.8, 0.2]]
UL3, VL3 = [0.2, -0.1, 0.5], [-0.2, 0.4, 0.1]
_PROTOTYPE = None


def load_module(name: str, path: Path):
    """Load a standalone module with a registered name (dataclass-safe)."""
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def frozen_prototype():
    global _PROTOTYPE
    if _PROTOTYPE is None:
        digest = hashlib.sha256(PROTOTYPE.read_bytes()).hexdigest()
        if digest != PROTOTYPE_SHA:
            raise AssertionError(f"frozen prototype SHA mismatch: {digest}")
        _PROTOTYPE = load_module("_pmcr_column_prototype_v2", PROTOTYPE)
    return _PROTOTYPE


def column_config(**overrides):
    values = {
        "channels": 4,
        "prototypes": 2,
        "mu": 0.1,
        "iterations": 10000,
        "tolerance": 1e-3,
        "transport_backend": "cpu64",
        "adaptive_sinkhorn": True,
        "sinkhorn_check_interval": 25,
        "log_floor": None,
        "transport_convention": "standard_convex",
        "kernel_shift": "row",
        "epsilon_scaling": True,
        "column_preconditioner": True,
    }
    values.update(overrides)
    return PaperPCMConfig(**values)


def load_fixture(path: Path):
    data = json.loads(Path(path).read_text())
    tensors = tuple(
        torch.tensor(data[name], dtype=torch.float32)
        for name in ("cost", "log_u", "log_v"))
    return data, tensors


def toy_problem(n: int):
    cost = torch.tensor([row[:n] for row in COST3[:n]], dtype=torch.float64)
    log_u = torch.log_softmax(
        torch.tensor(UL3[:n], dtype=torch.float64), dim=0)
    log_v = torch.log_softmax(
        torch.tensor(VL3[:n], dtype=torch.float64), dim=0)
    return cost, log_u, log_v


class CPUOnlyTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(mock.patch.object(
            torch.xpu, "is_available", return_value=False))
        self.enterContext(mock.patch.object(
            torch.cuda, "is_available", return_value=False))


class ConfigTests(CPUOnlyTests):
    def test_default_flag_is_false_and_last(self):
        fields = list(PaperPCMConfig.__dataclass_fields__)
        self.assertFalse(PaperPCMConfig().column_preconditioner)
        self.assertEqual(fields[-2:], ["column_preconditioner",
                                      "column_policy"])

    def test_non_bool_flag_rejected(self):
        for value in (1, 0, "yes", None):
            with self.subTest(value=value), self.assertRaisesRegex(
                    ValueError, "column_preconditioner"):
                PaperPCMConfig(column_preconditioner=value)  # type: ignore[arg-type]

    def test_missing_dependencies_rejected(self):
        for overrides, message in (
                ({"transport_backend": "native"}, "column_preconditioner"),
                ({"epsilon_scaling": False}, "column_preconditioner"),
                ({"adaptive_sinkhorn": False}, "adaptive_sinkhorn"),
                ({"log_floor": -80.0}, "log_floor")):
            with self.subTest(overrides=overrides), self.assertRaisesRegex(
                    ValueError, message):
                column_config(**overrides)

    def test_column_mode_requires_fixed_check_interval(self):
        for value in (7, 10):
            with self.subTest(value=value), self.assertRaisesRegex(
                    ValueError, "sinkhorn_check_interval=25"):
                column_config(sinkhorn_check_interval=value)
        legacy = PaperPCMConfig(sinkhorn_check_interval=7)
        self.assertFalse(legacy.column_preconditioner)
        self.assertEqual(legacy.sinkhorn_check_interval, 7)

    def test_probability_driver_is_rejected(self):
        model = PaperPCM(column_config())
        cost = torch.zeros(3, 3, dtype=torch.float64)
        row = torch.softmax(torch.tensor([0.2, 0.3, 0.5]), dim=0)
        with self.assertRaisesRegex(RuntimeError, "probability path is unsupported"):
            model._sinkhorn(cost, row, row)
        with self.assertRaisesRegex(RuntimeError, "probability path is unsupported"):
            model._solve_transport(cost, torch.log(row), torch.log(row),
                                   check_log=False)
        with self.assertRaisesRegex(RuntimeError, "caller-supplied"):
            model._solve_transport(cost, torch.log(row), torch.log(row),
                                   check_log=True, row=row, col=row)


class LegacyFlagOffTests(CPUOnlyTests):
    def test_default_field_set_and_rng_plan_grads_match_archive(self):
        archive = load_module("_pmcr_paper_pcm_archive_v4", ARCHIVE)
        self.assertEqual(
            list(PaperPCMConfig.__dataclass_fields__),
            list(archive.PaperPCMConfig.__dataclass_fields__)
            + ["column_preconditioner", "column_policy"])
        for seed in (17, 23):
            torch.manual_seed(seed)
            current = PaperPCM(PaperPCMConfig(channels=8, prototypes=4))
            torch.manual_seed(seed)
            previous = archive.PaperPCM(
                archive.PaperPCMConfig(channels=8, prototypes=4))
            for (name, left), (other, right) in zip(
                    current.state_dict().items(),
                    previous.state_dict().items(), strict=True):
                self.assertEqual(name, other)
                self.assertTrue(torch.equal(left, right))

        cost = torch.tensor([[0.0, 0.3, 0.7], [0.2, 0.9, 0.1],
                             [0.6, 0.4, 0.8]], dtype=torch.float64)
        log_row = torch.log_softmax(
            torch.tensor([0.2, -0.1, 0.5], dtype=torch.float64), dim=0)
        leaves = [cost.clone().requires_grad_(),
                  log_row.clone().requires_grad_(),
                  log_row.clone().requires_grad_()]
        archive_leaves = [leaf.detach().clone().requires_grad_()
                          for leaf in leaves]
        model = PaperPCM(PaperPCMConfig(channels=4, prototypes=2,
                                        iterations=1000))
        other = archive.PaperPCM(archive.PaperPCMConfig(
            channels=4, prototypes=2, iterations=1000))
        residual: dict = {}
        transport, _, _ = model._solve_transport(
            *leaves, check_log=False, residuals=residual)
        reference, _, _ = other._solve_transport(*archive_leaves,
                                                 check_log=False)
        self.assertTrue(torch.equal(transport, reference))
        self.assertEqual(residual["iterations_used"], 1000)
        weights = torch.arange(9, dtype=torch.float64).reshape(3, 3)
        (transport * weights).sum().backward()
        (reference * weights).sum().backward()
        for gradient, expected in zip(
                (leaf.grad for leaf in leaves),
                (leaf.grad for leaf in archive_leaves), strict=True):
            assert gradient is not None and expected is not None
            self.assertTrue(torch.equal(gradient, expected))


class FixtureParityTests(CPUOnlyTests):
    def test_captured_matrices_match_frozen_prototype(self):
        prototype = frozen_prototype()
        for path, units, roots in FIXTURES:
            with self.subTest(path=path.name):
                data, (cost32, log_u32, log_v32) = load_fixture(path)
                proto_cost = cost32.detach().double().requires_grad_(True)
                proto_u = log_u32.detach().double().requires_grad_(True)
                proto_v = log_v32.detach().double().requires_grad_(True)
                proto_kernel = prototype.H.MODEL._kernel_logits(proto_cost)
                solution = prototype.solve(
                    proto_kernel, proto_u, proto_v, tol=1e-3,
                    dtype=torch.float32)
                self.assertTrue(solution["success"])
                self.assertEqual(solution["total_units"], units)

                model = PaperPCM(column_config(mu=data.get("mu", 0.1)))
                leaves = [cost32.clone().requires_grad_(),
                          log_u32.clone().requires_grad_(),
                          log_v32.clone().requires_grad_()]
                residuals: dict = {}
                with mock.patch.object(
                        model, "_solve_transport_impl",
                        side_effect=AssertionError("old staged path used")):
                    transport, log_l1, floor_active = model._solve_transport(
                        *leaves, check_log=True, residuals=residuals)
                self.assertFalse(floor_active)
                self.assertEqual(transport.dtype, torch.float32)
                self.assertEqual(transport.device, cost32.device)
                self.assertTrue(bool(torch.isfinite(transport).all()))
                self.assertTrue(residuals["column_preconditioner"])
                self.assertEqual(residuals["iterations_used"], units)
                self.assertEqual(len(residuals["homotopy_stages"]),
                                 len(solution["scales"]))
                self.assertEqual(
                    [stage["rounds"] for stage in residuals["homotopy_stages"]],
                    [stage["rounds"] for stage in solution["stages"]])
                stages = residuals["homotopy_stages"]
                self.assertEqual(stages[-1]["scale"], 1.0)
                self.assertTrue(all(stage["gates"]["passed"] for stage in stages))
                events = residuals["column_preconditioner_events"]
                root_events = [event for event in events
                               if event.get("root_units") == 53]
                self.assertEqual(len(root_events), roots)
                self.assertEqual(
                    units,
                    sum(stage["rounds"] for stage in stages)
                    + sum(event["row_elim_units"]
                          + event.get("root_units", 0) for event in events))
                for event in root_events:
                    guard = event["root_guard"]
                    self.assertTrue(guard["newton_inside_initial_bracket"])
                    self.assertTrue(guard["coordinate_check_passed"])
                    self.assertEqual(guard["bisection_updates"], 52)
                    self.assertEqual(guard["newton_updates"], 1)
                    self.assertGreater(event["derivative"], 0.0)
                    self.assertIsNotNone(
                        event["selection"]["selected_error_share"])

                final_gate = residuals["homotopy_final_gate"]
                self.assertTrue(final_gate["passed"])
                self.assertLessEqual(residuals["mass_l1"], 1e-3)
                self.assertLessEqual(residuals["column_preconditioner_cast_mass_l1"],
                                     1e-3)
                self.assertLessEqual(residuals["returned_mass_l1"], 1e-3)
                assert log_l1 is not None
                self.assertLessEqual(float(log_l1), math.log(1e-3))

                weights = torch.linspace(
                    0.25, 1.0, cost32.numel(),
                    dtype=torch.float64).reshape(cost32.shape)
                (transport * weights.float()).sum().backward()
                (solution["T"] * weights).sum().backward()
                self.assertLessEqual(
                    float((transport.detach().double()
                           - solution["T"].detach()).abs().max()), 1e-6)
                for gradient, expected in zip(
                        (leaf.grad for leaf in leaves),
                        (proto_cost.grad, proto_u.grad, proto_v.grad),
                        strict=True):
                    assert gradient is not None and expected is not None
                    self.assertTrue(bool(torch.isfinite(gradient).all()))
                    self.assertLessEqual(
                        float((gradient.double() - expected).abs().max()), 1e-6)

    def test_physical_toys_match_native_plan_and_vjps(self):
        for n in (2, 3):
            with self.subTest(n=n):
                cost, log_u, log_v = toy_problem(n)
                native = PaperPCM(column_config(
                    epsilon_scaling=False, adaptive_sinkhorn=False,
                    iterations=1000, tolerance=1e-10,
                    transport_backend="native", column_preconditioner=False))
                native_leaves = [cost.clone().requires_grad_(),
                                 log_u.clone().requires_grad_(),
                                 log_v.clone().requires_grad_()]
                native_t, _, _ = native._solve_transport_impl(
                    *native_leaves, check_log=True)
                model = PaperPCM(column_config(tolerance=1e-10))
                leaves = [cost.clone().requires_grad_(),
                          log_u.clone().requires_grad_(),
                          log_v.clone().requires_grad_()]
                residuals: dict = {}
                transport, log_l1, _ = model._solve_transport(
                    *leaves, check_log=True, residuals=residuals)
                start = max(1.0, float(
                    model._kernel_logits(cost).detach().abs().max()))
                self.assertEqual(residuals["homotopy_max_stages"],
                                 math.ceil(math.log2(start)) + 1)
                self.assertEqual(len(residuals["homotopy_stages"]),
                                 residuals["homotopy_max_stages"])
                self.assertTrue(residuals["homotopy_final_gate"]["passed"])
                self.assertLessEqual(residuals["mass_l1"], 1e-10)
                assert log_l1 is not None
                self.assertLessEqual(float(log_l1), math.log(1e-10))
                self.assertLessEqual(
                    float((transport.detach()
                           - native_t.detach()).abs().max()), 1e-6)
                weights = torch.arange(1, n * n + 1, dtype=torch.float64
                                       ).reshape(n, n)
                (transport * weights).sum().backward()
                (native_t * weights).sum().backward()
                for gradient, expected in zip(
                        (leaf.grad for leaf in leaves),
                        (leaf.grad for leaf in native_leaves), strict=True):
                    assert gradient is not None and expected is not None
                    self.assertLessEqual(
                        float((gradient - expected).abs().max()), 1e-6)


class GuardTests(CPUOnlyTests):
    def test_non_finite_kernel_rejected(self):
        model = PaperPCM(column_config())
        cost = torch.tensor([[0.0, math.inf], [1.0, 2.0]], dtype=torch.float64)
        log_row = torch.log_softmax(
            torch.tensor([0.3, 0.7], dtype=torch.float64), dim=0)
        with self.assertRaisesRegex(RuntimeError, "non-finite"):
            model._solve_transport(cost, log_row, log_row, check_log=True)

    def test_one_column_uses_ordinary_solver_without_root(self):
        model = PaperPCM(column_config())
        cost = torch.tensor([[0.1], [0.2], [0.3]], dtype=torch.float64)
        log_row = torch.log_softmax(
            torch.tensor([0.2, 0.3, 0.5], dtype=torch.float64), dim=0)
        log_col = torch.zeros(1, dtype=torch.float64)
        residuals: dict = {}
        transport, _, _ = model._solve_transport(
            cost, log_row, log_col, check_log=True, residuals=residuals)
        self.assertEqual(transport.shape, (3, 1))
        self.assertEqual(residuals["iterations_used"], 25)
        self.assertEqual(residuals["column_preconditioner_events"], [])
        torch.testing.assert_close(transport.sum(0), torch.exp(log_col),
                                   atol=1e-3, rtol=0)

    def test_cap_before_root_budget_fails_closed(self):
        data, (cost, log_u, log_v) = load_fixture(FIXTURES[0][0])
        model = PaperPCM(column_config(
            mu=data.get("mu", 0.1), iterations=125))
        residuals: dict = {}
        with self.assertRaisesRegex(
                RuntimeError, "stopped before the column preconditioner"):
            model._solve_transport(cost, log_u, log_v, check_log=True,
                                   residuals=residuals)
        self.assertEqual(residuals["iterations_used"], 100)
        self.assertFalse(residuals["homotopy_stages"][-1]["accepted"])
        event = residuals["homotopy_stages"][-1]["preconditioner"]
        self.assertFalse(event["attempted"])
        self.assertEqual(event["needed"], 54)
        self.assertEqual(event["remaining"], 25)
        self.assertEqual(len(residuals["column_preconditioner_events"]), 1)
        self.assertFalse(residuals["column_preconditioner_events"][0]["attempted"])

    def test_root_guard_failure_charges_actual_bisections(self):
        cost, log_u, log_v = toy_problem(3)
        model = PaperPCM(column_config(tolerance=1e-30))
        stats = {"bisection_updates": 52, "newton_updates": 0,
                 "diagnostic_F_evaluations": 54}
        residuals: dict = {}
        with (
            mock.patch.object(
                model, "_column_root",
                side_effect=_ColumnRootFailure("synthetic guard", stats)),
            self.assertRaisesRegex(RuntimeError, "column root failed"),
        ):
            model._solve_transport(cost, log_u, log_v, check_log=True,
                                   residuals=residuals)
        event = residuals["column_preconditioner_events"][-1]
        self.assertEqual(residuals["iterations_used"], 78)
        self.assertEqual(event["root_units_charged"], 52)
        self.assertEqual(event["root_units_reserved"], 53)
        self.assertEqual(event["root_error"]["bisection_updates"], 52)
        self.assertEqual(event["root_error"]["root_units_actual"], 52)
        self.assertEqual(residuals["mass_l1"],
                         event["after_rowelim"]["mass_l1"])
        self.assertFalse(residuals["homotopy_stages"][-1]["accepted"])

    def test_post_root_failure_uses_fresh_root_gate(self):
        cost, log_u, log_v = toy_problem(3)
        model = PaperPCM(column_config(tolerance=1e-30, iterations=79))
        root = {
            "alpha": torch.zeros_like(log_u),
            "beta": torch.zeros_like(log_v),
            "delta": torch.zeros((), dtype=torch.float64),
            "stats": {"bisection_updates": 52, "newton_updates": 1,
                      "delta_new": 0.0, "F_prime": 1.0},
        }
        residuals: dict = {}
        with (
            mock.patch.object(model, "_column_root", return_value=root),
            self.assertRaisesRegex(RuntimeError, "cap_after_root"),
        ):
            model._solve_transport(cost, log_u, log_v, check_log=True,
                                   residuals=residuals)
        event = residuals["column_preconditioner_events"][-1]
        self.assertEqual(residuals["iterations_used"], 79)
        self.assertEqual(event["root_units"], 53)
        self.assertFalse(event["after_root"]["passed"])
        self.assertEqual(residuals["mass_l1"],
                         event["after_root"]["mass_l1"])

    def test_helper_rejects_non_float64_target(self):
        model = PaperPCM(column_config())
        cost, log_u, log_v = toy_problem(3)
        with self.assertRaisesRegex(RuntimeError, "float64"):
            model._solve_transport_column_homotopy(
                cost.float(), log_u, log_v, check_log=True,
                original_dtype=torch.float32)

    def test_root_guard_keeps_newton_inside_initial_bracket(self):
        cost, log_u, log_v = toy_problem(3)
        model = PaperPCM(column_config(tolerance=1e-10))
        residuals: dict = {}
        model._solve_transport(
            cost.clone().requires_grad_(),
            log_u.clone().requires_grad_(),
            log_v.clone().requires_grad_(),
            check_log=True, residuals=residuals)
        roots = [event for event in residuals["column_preconditioner_events"]
                 if event.get("root_units") == 53]
        self.assertTrue(roots)
        for event in roots:
            stats = event["root_stats"]
            self.assertTrue(stats["newton_inside_initial_bracket"])
            self.assertEqual(stats["bisection_updates"], 52)
            self.assertEqual(stats["newton_updates"], 1)
            self.assertTrue(stats["F_prime_positive_finite"])
            self.assertIn("newton_inside_final_bracket", stats)
            self.assertIn("bracket_lo_final", stats)
            self.assertIn("bracket_hi_final", stats)


if __name__ == "__main__":
    unittest.main()
