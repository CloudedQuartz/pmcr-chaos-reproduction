"""CPU-only tests for the probe transport precision adapter.

These tests exercise only the numerical interface between the probe and the
existing ``log_sinkhorn`` solver.  No model, weights, clinical data, GPU/XPU or
real probe run is used.  The adapter is intentionally tested against the
unmodified factory CPU64 wrapper to reproduce the float32 dtype-provenance
rejection before showing that the adapter accepts the same values unchanged.
"""
from __future__ import annotations

import importlib.util
import json
import sys
import unittest
from functools import partial
from pathlib import Path
from unittest import mock

import torch

from equation_pmcr import pcm as pcm_equations
from equation_pmcr.factory import cpu64_transport_wrapper
from equation_pmcr.safety import BudgetExceededError, MemoryStatsError
from equation_pmcr.transport import log_sinkhorn, transport_fixed_detach

ROOT = Path(__file__).resolve().parents[1]
PRECISION_PATH = (
    ROOT / "experiments" / "pcm-ambiguity-probes-v1" / "precision_policy.py"
)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


precision = _load("pcm_probe_precision_test_v1", PRECISION_PATH)

DT = torch.float64
F32 = torch.float32
MU = 0.2
F32_MASS_DRIFT = 2.60770320892334e-08


def _base_16():
    return torch.full((16,), 1.0 / 16.0, dtype=F32)


def _row_with_positive_drift():
    """A 16-vector whose float64 sum is exactly 1 + 7 * 2**-28."""
    row = _base_16()
    row[0] = torch.nextafter(row[0], torch.tensor(-float("inf")))
    value = row[1]
    for _ in range(4):
        value = torch.nextafter(value, torch.tensor(float("inf")))
    row[1] = value
    return row


def _col_with_negative_drift():
    """A 16-vector whose float64 sum is exactly 1 - 7 * 2**-28."""
    col = _base_16()
    value = col[0]
    for _ in range(7):
        value = torch.nextafter(value, torch.tensor(-float("inf")))
    col[0] = value
    return col


def _float32_softmax_underflow_row():
    """A finite float32 Eq.7 softmax output whose tail underflows to exactly 0."""
    raw = torch.zeros((16, 8), dtype=F32)
    raw[:, :] = torch.linspace(0.0, -200.0, 16, dtype=F32).unsqueeze(1)
    return pcm_equations.equation_7(
        raw, torch.eye(8, dtype=F32), pcm_equations.softmax_dot_mean
    )


def _zero_energy_col():
    """A valid Eq.7 output with one exact zero energy row and unit total mass."""
    raw = torch.ones((4, 5), dtype=F32)
    raw[0, :] = 0.0
    return pcm_equations.equation_7(
        raw, torch.eye(5, dtype=F32), pcm_equations.squared_score_energy
    )


def _small_problem(dtype=DT):
    cost = torch.tensor(
        [[0.2, -0.1, 0.4], [0.7, 0.3, -0.2], [0.1, 0.5, 0.0]], dtype=dtype
    )
    row = torch.tensor([0.25, 0.25, 0.5], dtype=dtype)
    col = torch.tensor([0.5, 0.25, 0.25], dtype=dtype)
    return cost, row, col


class PrecisionPolicyTests(unittest.TestCase):
    def test_factory_cpu64_wrapper_rejects_float32_mass_provenance(self):
        row = _row_with_positive_drift()
        col = _base_16()
        cost = torch.zeros((16, 16), dtype=F32)
        drift = row.double().sum().item() - 1.0
        self.assertEqual(drift, F32_MASS_DRIFT)

        factory_solver = cpu64_transport_wrapper(
            partial(log_sinkhorn, max_iter=10000, tol=1e-3), 1e-3
        )
        with self.assertRaisesRegex(ValueError, "sum to 1"):
            factory_solver(cost, row, col, MU)

        adapter = precision.PrecisionPolicy(tolerance=1e-3)
        plan = adapter(cost, row, col, MU)
        self.assertEqual(plan.dtype, F32)
        self.assertEqual(plan.device, cost.device)
        metrics = adapter.last_metrics
        self.assertTrue(metrics["accepted"])
        self.assertEqual(metrics["original_row_sum"], row.double().sum().item())
        self.assertEqual(metrics["original_col_sum"], col.double().sum().item())
        self.assertEqual(metrics["original_to_work_adjustment_l1"], 0.0)
        self.assertLessEqual(metrics["max_castback_l1"], 1e-3)

    def test_adapter_preserves_original_marginal_dtype_and_exact_values(self):
        row = _row_with_positive_drift()
        col = _col_with_negative_drift()
        cost = torch.zeros((16, 16), dtype=F32)
        captured = {}

        def spy(cost_work, row_work, col_work, mu):
            captured["cost"] = cost_work
            captured["row"] = row_work
            captured["col"] = col_work
            captured["mu"] = mu
            return log_sinkhorn(
                cost_work, row_work, col_work, mu, max_iter=10000, tol=1e-3
            )

        cost_before = cost.clone()
        row_before = row.clone()
        col_before = col.clone()
        adapter = precision.PrecisionPolicy(solver=spy, tolerance=1e-3)
        plan = adapter(cost, row, col, MU)

        self.assertEqual(captured["cost"].dtype, DT)
        self.assertEqual(captured["cost"].device.type, "cpu")
        self.assertEqual(captured["row"].dtype, F32)
        self.assertEqual(captured["col"].dtype, F32)
        self.assertTrue(torch.equal(captured["row"], row))
        self.assertTrue(torch.equal(captured["col"], col))
        self.assertEqual(captured["mu"], MU)
        self.assertEqual(plan.dtype, F32)
        self.assertTrue(torch.equal(cost, cost_before))
        self.assertTrue(torch.equal(row, row_before))
        self.assertTrue(torch.equal(col, col_before))
        self.assertEqual(adapter.last_metrics["solver_row_dtype"], "torch.float32")
        self.assertEqual(adapter.last_metrics["solver_col_dtype"], "torch.float32")

    def test_unequal_float32_row_and_col_masses_use_unmodified_residuals(self):
        row = _row_with_positive_drift()
        col = _col_with_negative_drift()
        cost = torch.zeros((16, 16), dtype=F32)
        adapter = precision.PrecisionPolicy(tolerance=1e-3)
        plan = adapter(cost, row, col, MU)
        metrics = adapter.last_metrics

        row_sum = row.double().sum().item()
        col_sum = col.double().sum().item()
        self.assertEqual(metrics["original_row_sum"], row_sum)
        self.assertEqual(metrics["original_col_sum"], col_sum)
        self.assertEqual(metrics["total_mass_difference"], row_sum - col_sum)
        self.assertEqual(
            metrics["absolute_mass_difference"], abs(row_sum - col_sum)
        )
        self.assertGreater(metrics["absolute_mass_difference"], 1e-8)
        self.assertLess(metrics["absolute_mass_difference"], 1e-6)
        self.assertEqual(metrics["original_to_work_row_l1"], 0.0)
        self.assertEqual(metrics["original_to_work_col_l1"], 0.0)
        self.assertEqual(metrics["original_to_work_adjustment_l1"], 0.0)

        plan64 = plan.double()
        expected_row = (plan64.sum(dim=1) - row.double()).abs().sum().item()
        expected_col = (plan64.sum(dim=0) - col.double()).abs().sum().item()
        self.assertEqual(metrics["castback_row_l1"], expected_row)
        self.assertEqual(metrics["castback_col_l1"], expected_col)
        self.assertEqual(
            metrics["max_castback_l1"], max(expected_row, expected_col)
        )
        self.assertLessEqual(metrics["max_castback_l1"], 1e-3)
        self.assertGreaterEqual(
            metrics["max_castback_l1"], metrics["max_l1_lower_bound"]
        )
        self.assertGreaterEqual(
            metrics["castback_row_l1"] + metrics["castback_col_l1"],
            metrics["absolute_mass_difference"] - 1e-15,
        )
        self.assertFalse(metrics["exact_coupling"])
        self.assertEqual(metrics["fallback"], "none")

    def test_invalid_mass_signed_zero_and_nonfinite_inputs_fail_before_solver(self):
        base = _base_16()
        cost = torch.zeros((16, 16), dtype=F32)

        def forbidden(*args, **kwargs):
            raise AssertionError("solver must not be called for invalid inputs")

        adapter = precision.PrecisionPolicy(solver=forbidden, tolerance=1e-3)
        too_much = base.clone()
        too_much[0] += 1e-5
        signed = base.clone()
        signed[0] = 1.1
        signed[1] = -0.1
        zero = base.clone()
        zero[0] = 0.0
        zero[1] = 2.0 / 16.0
        nan_cost = cost.clone()
        nan_cost[0, 0] = float("nan")
        inf_row = base.clone()
        inf_row[0] = float("inf")
        wrong_shape_row = base[:-1]

        cases = (
            ("row mass > 1e-6", cost, too_much, base),
            ("col mass > 1e-6", cost, base, too_much),
            ("signed row", cost, signed, base),
            ("zero row", cost, zero, base),
            ("nan cost", nan_cost, base, base),
            ("inf row", cost, inf_row, base),
            ("wrong row shape", cost, wrong_shape_row, base),
            ("integer cost", torch.zeros((16, 16), dtype=torch.int64), base, base),
        )
        for name, cost_case, row_case, col_case in cases:
            with self.subTest(name=name):
                with self.assertRaises(ValueError):
                    adapter(cost_case, row_case, col_case, MU)
                self.assertFalse(adapter.last_metrics["accepted"])
                self.assertEqual(adapter.last_metrics["failure"], "invalid_input")
                self.assertEqual(adapter.last_metrics["fallback"], "none")

        for bad_mu in (0.0, -0.1, float("nan"), float("inf")):
            with self.subTest(mu=bad_mu):
                with self.assertRaises(ValueError):
                    adapter(cost, base, base, bad_mu)
                self.assertEqual(adapter.last_metrics["failure"], "invalid_input")

    def test_real_small_log_sinkhorn_converges_and_reports_residuals(self):
        cost, row, col = _small_problem(DT)
        adapter = precision.PrecisionPolicy(tolerance=1e-10)
        plan = adapter(cost, row, col, 0.3)
        metrics = adapter.last_metrics

        self.assertEqual(plan.dtype, DT)
        self.assertTrue(torch.isfinite(plan).all())
        self.assertTrue((plan >= 0).all())
        self.assertTrue(metrics["accepted"])
        self.assertLessEqual(metrics["max_castback_l1"], 1e-10)
        self.assertEqual(metrics["original_to_work_adjustment_l1"], 0.0)
        expected_row = (plan.sum(dim=1) - row).abs().sum().item()
        expected_col = (plan.sum(dim=0) - col).abs().sum().item()
        self.assertEqual(metrics["castback_row_l1"], expected_row)
        self.assertEqual(metrics["castback_col_l1"], expected_col)

    def test_live_gradients_cost_and_marginals_match_finite_difference(self):
        torch.manual_seed(3)
        cost = torch.randn((3, 3), dtype=DT) * 0.3
        cost.requires_grad_()
        row = torch.tensor([0.25, 0.25, 0.5], dtype=DT, requires_grad=True)
        col = torch.tensor([0.5, 0.25, 0.25], dtype=DT, requires_grad=True)
        weights = torch.randn((3, 3), dtype=DT)
        adapter = precision.PrecisionPolicy(
            tolerance=1e-8, solver_kwargs={"tol": 1e-12, "max_iter": 4000}
        )

        plan = adapter(cost, row, col, 0.3)
        self.assertTrue(plan.requires_grad)
        (plan * weights).sum().backward()
        analytic_cost = cost.grad.detach().clone()
        analytic_row = row.grad.detach().clone()
        analytic_col = col.grad.detach().clone()
        self.assertTrue(torch.isfinite(analytic_cost).all())
        self.assertTrue(torch.isfinite(analytic_row).all())
        self.assertTrue(torch.isfinite(analytic_col).all())

        def value(cost_value, row_value, col_value):
            with torch.no_grad():
                return float(
                    (adapter(cost_value, row_value, col_value, 0.3) * weights)
                    .sum()
                    .item()
                )

        eps = 1e-6
        fd_cost = torch.zeros_like(cost)
        for i in range(3):
            for j in range(3):
                plus = cost.detach().clone()
                minus = cost.detach().clone()
                plus[i, j] += eps
                minus[i, j] -= eps
                fd_cost[i, j] = (
                    value(plus, row.detach(), col.detach())
                    - value(minus, row.detach(), col.detach())
                ) / (2 * eps)
        torch.testing.assert_close(analytic_cost, fd_cost, rtol=1e-4, atol=1e-7)

        directions = (
            torch.tensor([1.0, -1.0, 0.0], dtype=DT),
            torch.tensor([0.0, 1.0, -1.0], dtype=DT),
        )
        for direction in directions:
            row_plus = row.detach() + eps * direction
            row_minus = row.detach() - eps * direction
            fd_row = (
                value(cost.detach(), row_plus, col.detach())
                - value(cost.detach(), row_minus, col.detach())
            ) / (2 * eps)
            self.assertAlmostEqual(
                float((analytic_row * direction).sum().item()), fd_row, places=6
            )

            col_plus = col.detach() + eps * direction
            col_minus = col.detach() - eps * direction
            fd_col = (
                value(cost.detach(), row.detach(), col_plus)
                - value(cost.detach(), row.detach(), col_minus)
            ) / (2 * eps)
            self.assertAlmostEqual(
                float((analytic_col * direction).sum().item()), fd_col, places=6
            )

    def test_live_float32_gradients_finite_and_match_finite_difference(self):
        cost, row, col = _small_problem(F32)
        cost.requires_grad_()
        row.requires_grad_()
        col.requires_grad_()
        weights = torch.tensor(
            [[0.3, -0.7, 1.1], [0.4, 0.9, -0.2], [-0.5, 0.6, 0.8]],
            dtype=F32,
        )
        adapter = precision.PrecisionPolicy(tolerance=1e-3)
        plan = adapter(cost, row, col, 0.3)
        self.assertEqual(plan.dtype, F32)
        self.assertTrue(plan.requires_grad)
        self.assertTrue(adapter.last_metrics["accepted"])
        (plan * weights).sum().backward()
        for gradient in (cost.grad, row.grad, col.grad):
            self.assertIsNotNone(gradient)
            self.assertTrue(torch.isfinite(gradient).all())
            self.assertGreater(float(gradient.abs().sum().item()), 0.0)

        def value(cost_value, row_value, col_value):
            with torch.no_grad():
                return float(
                    (adapter(cost_value, row_value, col_value, 0.3) * weights)
                    .sum()
                    .item()
                )

        eps = 1e-3
        plus = cost.detach().clone()
        minus = cost.detach().clone()
        plus[1, 2] += eps
        minus[1, 2] -= eps
        fd_cost = (
            value(plus, row.detach(), col.detach())
            - value(minus, row.detach(), col.detach())
        ) / (2 * eps)
        self.assertAlmostEqual(
            float(cost.grad[1, 2].item()), fd_cost, delta=1e-3
        )

        direction = torch.tensor([1.0, -1.0, 0.0], dtype=F32)
        row_plus = row.detach() + eps * direction
        row_minus = row.detach() - eps * direction
        fd_row = (
            value(cost.detach(), row_plus, col.detach())
            - value(cost.detach(), row_minus, col.detach())
        ) / (2 * eps)
        self.assertAlmostEqual(
            float((row.grad * direction).sum().item()), fd_row, delta=1e-3
        )

        col_plus = col.detach() + eps * direction
        col_minus = col.detach() - eps * direction
        fd_col = (
            value(cost.detach(), row.detach(), col_plus)
            - value(cost.detach(), row.detach(), col_minus)
        ) / (2 * eps)
        self.assertAlmostEqual(
            float((col.grad * direction).sum().item()), fd_col, delta=1e-3
        )

    def test_fixed_plan_caller_detach_preserves_forward_values(self):
        cost, row, col = _small_problem(DT)
        cost.requires_grad_()
        adapter = precision.PrecisionPolicy(
            tolerance=1e-8, solver_kwargs={"tol": 1e-12, "max_iter": 4000}
        )
        live_plan = adapter(cost, row, col, 0.3)
        fixed_plan = transport_fixed_detach(live_plan)
        self.assertTrue(live_plan.requires_grad)
        self.assertFalse(fixed_plan.requires_grad)
        self.assertTrue(torch.equal(live_plan, fixed_plan))
        self.assertTrue(adapter.last_metrics["accepted"])

    def test_float32_softmax_underflow_zero_marginal_is_reported_not_repaired(self):
        # Eq.7 accepts finite non-negative unit mass, so an exact zero is a valid
        # normalizer output; the solver's strict-positive domain rejects it.
        row = _float32_softmax_underflow_row()
        self.assertEqual(row.dtype, F32)
        self.assertGreater(int((row == 0).sum()), 0)
        self.assertEqual(int((row < 0).sum()), 0)
        self.assertAlmostEqual(row.double().sum().item(), 1.0, places=6)
        col = torch.full((8,), 1.0 / 8.0, dtype=F32)
        cost = torch.zeros((16, 8), dtype=F32)
        row_before = row.clone()
        col_before = col.clone()

        def forbidden(*args, **kwargs):
            raise AssertionError("solver must not be called for a rejected domain")

        adapter = precision.PrecisionPolicy(solver=forbidden, tolerance=1e-3)
        with self.assertRaises(precision.PrecisionPolicyInputError) as raised:
            adapter(cost, row, col, MU)
        self.assertIn("must be strictly positive", str(raised.exception))
        self.assertEqual(raised.exception.code, "zero_marginal")
        self.assertEqual(raised.exception.marginal, "row")

        metrics = adapter.last_metrics
        self.assertFalse(metrics["accepted"])
        self.assertEqual(metrics["failure"], "invalid_input")
        self.assertEqual(metrics["fallback"], "none")
        stats = metrics["marginal_diagnostics"]
        self.assertTrue(stats["row"]["available"])
        self.assertEqual(stats["row"]["dtype"], "torch.float32")
        self.assertIs(stats["row"]["finite"], True)
        self.assertEqual(stats["row"]["min"], 0.0)
        self.assertEqual(stats["row"]["max"], float(row.max().item()))
        self.assertEqual(stats["row"]["total"], row.double().sum().item())
        self.assertEqual(
            stats["row"]["count_exactly_zero"], int((row == 0).sum().item())
        )
        self.assertEqual(stats["row"]["count_negative"], 0)
        self.assertTrue(stats["col"]["available"])
        self.assertEqual(stats["col"]["count_exactly_zero"], 0)
        self.assertEqual(stats["col"]["count_negative"], 0)
        self.assertEqual(stats["col"]["total"], 1.0)
        self.assertTrue(stats["row"]["observation_only"])
        self.assertFalse(stats["row"]["values_modified"])
        self.assertTrue(torch.equal(row, row_before))
        self.assertTrue(torch.equal(col, col_before))
        json.dumps(metrics, allow_nan=False)

    def test_zero_energy_eq7_output_is_valid_mass_but_solver_domain(self):
        col = _zero_energy_col()
        self.assertEqual(int((col == 0).sum()), 1)
        self.assertAlmostEqual(col.double().sum().item(), 1.0, places=6)
        cost = torch.zeros((8, 4), dtype=F32)
        row = torch.full((8,), 1.0 / 8.0, dtype=F32)

        adapter = precision.PrecisionPolicy(tolerance=1e-3)
        with self.assertRaises(precision.PrecisionPolicyInputError) as raised:
            adapter(cost, row, col, MU)
        self.assertEqual(raised.exception.code, "zero_marginal")
        self.assertEqual(raised.exception.marginal, "col")
        stats = adapter.last_metrics["marginal_diagnostics"]
        self.assertTrue(stats["col"]["available"])
        self.assertEqual(stats["col"]["count_exactly_zero"], 1)
        self.assertEqual(stats["col"]["min"], 0.0)
        self.assertEqual(stats["col"]["count_negative"], 0)
        self.assertTrue(stats["row"]["available"])
        self.assertEqual(stats["row"]["count_exactly_zero"], 0)
        json.dumps(adapter.last_metrics, allow_nan=False)

    def test_negative_marginal_keeps_unit_mass_contract_code(self):
        cost = torch.zeros((16, 16), dtype=F32)
        row = torch.zeros(16, dtype=F32)
        row[0] = 1.1
        row[1] = -0.1
        self.assertAlmostEqual(row.double().sum().item(), 1.0, places=6)
        adapter = precision.PrecisionPolicy(tolerance=1e-3)
        with self.assertRaises(precision.PrecisionPolicyInputError) as raised:
            adapter(cost, row, _base_16(), MU)
        self.assertIn("must be non-negative", str(raised.exception))
        self.assertEqual(raised.exception.code, "negative_marginal")
        self.assertEqual(raised.exception.marginal, "row")
        stats = adapter.last_metrics["marginal_diagnostics"]
        self.assertEqual(stats["row"]["count_negative"], 1)
        self.assertEqual(stats["row"]["count_exactly_zero"], 14)
        self.assertAlmostEqual(stats["row"]["min"], -0.1, places=6)
        self.assertTrue(stats["row"]["available"])

    def test_row_domain_failure_still_samples_column_diagnostics(self):
        observed = _float32_softmax_underflow_row()
        row = observed.detach().requires_grad_(True)
        col = torch.full((8,), 1.0 / 8.0, dtype=F32)
        col[0] = float("nan")
        cost = torch.zeros((16, 8), dtype=F32)
        adapter = precision.PrecisionPolicy(tolerance=1e-3)
        with self.assertRaises(precision.PrecisionPolicyInputError) as raised:
            adapter(cost, row, col, MU)
        # Row validation runs first and is reported first, but the column is
        # still observed independently.
        self.assertEqual(raised.exception.marginal, "row")
        # Observation is detached: autograd state and values are untouched.
        self.assertTrue(row.requires_grad)
        self.assertIsNone(row.grad)
        self.assertIsNone(row.grad_fn)
        self.assertTrue(torch.equal(row, observed.detach()))
        stats = adapter.last_metrics["marginal_diagnostics"]
        self.assertTrue(stats["row"]["available"])
        self.assertFalse(stats["col"]["available"])
        self.assertIs(stats["col"]["finite"], False)
        self.assertIsNone(stats["col"]["min"])
        self.assertIsNone(stats["col"]["max"])
        self.assertIsNone(stats["col"]["total"])
        self.assertIn("non-finite", stats["col"]["reason"])
        self.assertEqual(stats["col"]["dtype"], "torch.float32")
        self.assertEqual(stats["col"]["count_exactly_zero"], 0)
        self.assertEqual(stats["col"]["count_negative"], 0)
        text = json.dumps(adapter.last_metrics, allow_nan=False)
        self.assertNotIn("NaN", text)
        self.assertNotIn("Infinity", text)

    def test_non_tensor_marginal_is_described_without_binding(self):
        cost = torch.zeros((16, 16), dtype=F32)
        adapter = precision.PrecisionPolicy(tolerance=1e-3)
        with self.assertRaises(precision.PrecisionPolicyInputError):
            adapter(cost, [0.5] * 16, _base_16(), MU)
        stats = adapter.last_metrics["marginal_diagnostics"]
        self.assertFalse(stats["row"]["available"])
        self.assertIn("not a torch.Tensor", stats["row"]["reason"])
        self.assertIsNone(stats["row"]["dtype"])
        self.assertTrue(stats["col"]["available"])

    def test_resource_errors_propagate_unmasked(self):
        cost, row, col = _small_problem(F32)
        for error in (
            MemoryStatsError("synthetic allocator statistics failure"),
            BudgetExceededError("synthetic budget exhaustion"),
        ):
            with self.subTest(error=type(error).__name__):
                def raising(cost_work, row_work, col_work, mu, _error=error):
                    raise _error

                adapter = precision.PrecisionPolicy(solver=raising, tolerance=1e-3)
                with self.assertRaises(type(error)) as raised:
                    adapter(cost, row, col, MU)
                self.assertIs(raised.exception, error)
                self.assertEqual(adapter.last_metrics["failure"], "solver_error")
                self.assertNotIn("marginal_diagnostics", adapter.last_metrics)

    def test_observation_failure_does_not_mask_the_validation_error(self):
        cost = torch.zeros((16, 16), dtype=F32)
        row = _base_16()
        row[0] = 0.0
        row[1] = 2.0 / 16.0

        def exploding(name, value):
            raise MemoryStatsError("observation unavailable")

        adapter = precision.PrecisionPolicy(tolerance=1e-3)
        with mock.patch.object(precision, "_marginal_diagnostics", exploding):
            with self.assertRaises(precision.PrecisionPolicyInputError) as raised:
                adapter(cost, row, _base_16(), MU)
        self.assertIn("must be strictly positive", str(raised.exception))
        stats = adapter.last_metrics["marginal_diagnostics"]
        self.assertFalse(stats["row"]["available"])
        self.assertEqual(
            stats["row"]["reason"],
            "diagnostic sampling failed: MemoryStatsError; "
            "original validation error preserved",
        )

    def test_true_castback_failure_fails_closed(self):
        # Row and column sums are exactly 1 in float64, and the fake plan is an
        # exact float64 coupling.  Its float32 cast-back loses marginal mass.
        row = torch.tensor(
            [5592405 / (2**24), 1.0 - 5592405 / (2**24)], dtype=F32
        )
        col = torch.tensor(
            [11744051 / (2**24), 1.0 - 11744051 / (2**24)], dtype=F32
        )
        cost = torch.zeros((2, 2), dtype=F32)
        self.assertEqual(row.double().sum().item(), 1.0)
        self.assertEqual(col.double().sum().item(), 1.0)

        def exact_float64_plan(cost_work, row_work, col_work, mu):
            return row_work.double().unsqueeze(1) * col_work.double().unsqueeze(0)

        adapter = precision.PrecisionPolicy(
            solver=exact_float64_plan, tolerance=1e-12
        )
        with self.assertRaises(precision.CastBackToleranceError):
            adapter(cost, row, col, MU)
        metrics = adapter.last_metrics
        self.assertFalse(metrics["accepted"])
        self.assertEqual(
            metrics["failure"], "castback_marginal_l1_exceeds_tolerance"
        )
        self.assertGreater(metrics["max_castback_l1"], 1e-12)
        self.assertEqual(metrics["fallback"], "none")

    def test_bad_solver_results_fail_closed_without_repair(self):
        cost, row, col = _small_problem(F32)

        def negative(cost_work, row_work, col_work, mu):
            return -torch.ones_like(cost_work)

        def nonfinite(cost_work, row_work, col_work, mu):
            return torch.full_like(cost_work, float("nan"))

        def solver_error(cost_work, row_work, col_work, mu):
            raise RuntimeError("synthetic solver failure")

        for solver, failure in (
            (negative, "invalid_plan"),
            (nonfinite, "invalid_plan"),
            (solver_error, "solver_error"),
        ):
            with self.subTest(failure=failure):
                adapter = precision.PrecisionPolicy(solver=solver, tolerance=1e-3)
                with self.assertRaises(RuntimeError):
                    adapter(cost, row, col, MU)
                self.assertFalse(adapter.last_metrics["accepted"])
                self.assertEqual(adapter.last_metrics["failure"], failure)
                self.assertEqual(adapter.last_metrics["fallback"], "none")
                self.assertEqual(
                    adapter.last_metrics["original_row_sum"],
                    row.double().sum().item(),
                )
                self.assertEqual(adapter.last_metrics["original_to_work_adjustment_l1"], 0.0)

    def test_metrics_are_isolated_per_instance_and_not_global(self):
        cost, row, col = _small_problem(DT)
        first = precision.PrecisionPolicy(tolerance=1e-10)
        second = precision.PrecisionPolicy(tolerance=1e-10)
        self.assertIsNone(first.last_metrics)
        self.assertIsNone(second.last_metrics)
        self.assertFalse(hasattr(precision, "last_metrics"))

        first(cost, row, col, 0.3)
        first_metrics = first.metrics()
        self.assertTrue(first_metrics["accepted"])
        self.assertIsNone(second.last_metrics)

        second(cost, row, col, 0.3)
        self.assertEqual(first.metrics(), first_metrics)
        self.assertTrue(second.metrics()["accepted"])

        first_metrics["accepted"] = False
        self.assertTrue(first.metrics()["accepted"])

    def test_scope_is_interface_completion_not_exact_coupling(self):
        cost, row, col = _small_problem(DT)
        adapter = precision.PrecisionPolicy(tolerance=1e-10)
        adapter(cost, row, col, 0.3)
        metrics = adapter.last_metrics
        self.assertEqual(precision.SCOPE, metrics["scope"])
        self.assertIn("numerical-interface-completion", metrics["scope"])
        self.assertIn("not-mathematical-exactness", metrics["scope"])
        self.assertFalse(metrics["exact_coupling"])
        self.assertEqual(metrics["fallback"], "none")


if __name__ == "__main__":
    unittest.main()
