"""CPU-only tests for the opt-in transport backend and adaptive Sinkhorn.

The default ``native`` fixed-iteration path must remain bit-identical.  The
``cpu64`` backend is an explicit numerical opt-in whose returned tensor is
checked after the cast, and adaptive stopping may use only the existing gates:
it must never return an unconverged transport.
"""
from __future__ import annotations

import math
import unittest
from unittest import mock

import torch

from pmcr.reproduction.paper_pcm import (
    PaperPCM,
    PaperPCMConfig,
    cosine_similarity,
    softmax_cosine_mean,
)


class CPUOnlyTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(mock.patch.object(torch.xpu, "is_available", return_value=False))
        self.enterContext(mock.patch.object(torch.cuda, "is_available", return_value=False))


def solver(iterations=100, tolerance=1e-4, backend="native", adaptive=False,
           interval=25, **kwargs):
    return PaperPCM(PaperPCMConfig(
        channels=4, prototypes=2, iterations=iterations, tolerance=tolerance,
        transport_backend=backend, adaptive_sinkhorn=adaptive,
        sinkhorn_check_interval=interval, **kwargs))


def easy_problem(size=4, dtype=torch.float32):
    cost = torch.zeros(size, size, dtype=dtype)
    marginal = torch.full((size,), 1.0 / size, dtype=dtype)
    return cost, marginal, torch.log(marginal)


def make_inputs():
    generator = torch.Generator().manual_seed(0)
    support = torch.randn(1, 8, 8, 8, generator=generator)
    query = torch.randn(1, 8, 8, 8, generator=generator)
    mask = torch.zeros(1, 8, 8, dtype=torch.bool)
    mask[:, 2:6, 2:6] = True
    return support, query, mask


class ConfigValidationTests(CPUOnlyTests):
    def test_new_fields_follow_transport_for_loss(self):
        fields = list(PaperPCMConfig.__dataclass_fields__)
        index = fields.index("transport_for_loss")
        self.assertEqual(fields[index + 1:index + 7],
                         ["transport_backend", "adaptive_sinkhorn",
                          "sinkhorn_check_interval", "epsilon_scaling",
                          "column_preconditioner", "column_policy"])

    def test_bad_backend_rejected(self):
        with self.assertRaisesRegex(ValueError, "transport_backend"):
            PaperPCMConfig(transport_backend="cuda")  # type: ignore[arg-type]

    def test_bad_adaptive_flag_rejected(self):
        for value in (1, 0, "yes", None):
            with self.subTest(value=value), self.assertRaisesRegex(
                    ValueError, "adaptive_sinkhorn"):
                PaperPCMConfig(adaptive_sinkhorn=value)  # type: ignore[arg-type]

    def test_bad_check_interval_rejected(self):
        for value in (True, 0, -1, 2.5, "5"):
            with self.subTest(value=value), self.assertRaisesRegex(
                    ValueError, "sinkhorn_check_interval"):
                PaperPCMConfig(sinkhorn_check_interval=value)  # type: ignore[arg-type]


class FixedNativeTests(CPUOnlyTests):
    def test_explicit_defaults_preserve_math_and_rng(self):
        torch.manual_seed(17)
        baseline = PaperPCM(PaperPCMConfig(
            channels=8, prototypes=4, heads=1,
            similarity=cosine_similarity, marginal=softmax_cosine_mean))
        torch.manual_seed(17)
        explicit = PaperPCM(PaperPCMConfig(
            channels=8, prototypes=4, heads=1,
            similarity=cosine_similarity, marginal=softmax_cosine_mean,
            transport_backend="native", adaptive_sinkhorn=False,
            sinkhorn_check_interval=25))
        for (name, left), (other_name, right) in zip(
                baseline.state_dict().items(), explicit.state_dict().items(),
                strict=True):
            self.assertEqual(name, other_name)
            self.assertTrue(torch.equal(left, right))
        support, query, mask = make_inputs()
        baseline_output = baseline(support, query, mask)
        explicit_output = explicit(support, query, mask)
        self.assertTrue(torch.equal(
            baseline_output["loss_be"], explicit_output["loss_be"]))
        self.assertEqual(baseline_output["diagnostics"]["shots"],
                         explicit_output["diagnostics"]["shots"])

    def test_fixed_native_always_uses_full_budget(self):
        model = solver(iterations=7)
        cost, row, _ = easy_problem()
        residuals: dict = {}
        transport = model._sinkhorn(cost, row, row, residuals=residuals)
        self.assertEqual(residuals["iterations_used"], 7)
        self.assertNotIn("returned_mass_l1", residuals)
        torch.testing.assert_close(
            transport, torch.full((4, 4), 1.0 / 16), atol=1e-6, rtol=0)

    def test_forward_diagnostics_report_backend_and_actual_iterations(self):
        support, query, mask = make_inputs()
        model = PaperPCM(PaperPCMConfig(
            channels=8, prototypes=4, heads=1,
            similarity=cosine_similarity, marginal=softmax_cosine_mean))
        diagnostics = model(support, query, mask)["diagnostics"]
        shot = diagnostics["shots"][0]
        self.assertEqual(shot["transport_backend"], "native")
        self.assertFalse(shot["adaptive_sinkhorn"])
        self.assertEqual(shot["sinkhorn_check_interval"], 25)
        self.assertEqual(shot["transport_iterations_used"], 100)
        self.assertEqual(shot["transport_iterations_budget"], 100)
        self.assertIsNone(shot["returned_mass_l1"])
        self.assertEqual(diagnostics["config"]["transport_backend"], "native")
        self.assertFalse(diagnostics["config"]["adaptive_sinkhorn"])
        self.assertEqual(diagnostics["config"]["sinkhorn_check_interval"], 25)


class AdaptiveSinkhornTests(CPUOnlyTests):
    def test_easy_probability_path_stops_before_budget(self):
        model = solver(iterations=100, adaptive=True, interval=1)
        cost, row, _ = easy_problem()
        residuals: dict = {}
        transport = model._sinkhorn(cost, row, row, residuals=residuals)
        self.assertEqual(residuals["iterations_used"], 1)
        torch.testing.assert_close(
            transport, torch.full((4, 4), 1.0 / 16), atol=1e-6, rtol=0)
        torch.testing.assert_close(transport.sum(1), row, atol=1e-6, rtol=0)
        torch.testing.assert_close(transport.sum(0), row, atol=1e-6, rtol=0)

    def test_interval_delays_the_first_check(self):
        model = solver(iterations=100, adaptive=True, interval=3)
        cost, row, _ = easy_problem()
        residuals: dict = {}
        model._sinkhorn(cost, row, row, residuals=residuals)
        self.assertEqual(residuals["iterations_used"], 3)

    def test_adaptive_log_path_checks_both_existing_gates(self):
        model = solver(iterations=100, adaptive=True, interval=1)
        cost, _, log_row = easy_problem()
        residuals: dict = {}
        transport, log_l1, _ = model._solve_transport(
            cost, log_row, log_row, check_log=True, residuals=residuals)
        self.assertEqual(residuals["iterations_used"], 1)
        self.assertLessEqual(residuals["mass_l1"], 1e-4)
        self.assertIsNotNone(log_l1)
        assert log_l1 is not None
        self.assertLessEqual(float(log_l1), math.log(1e-4))
        torch.testing.assert_close(
            transport, torch.full((4, 4), 1.0 / 16), atol=1e-6, rtol=0)

    def test_cap_exhaustion_still_raises(self):
        model = solver(iterations=1, tolerance=1e-12, adaptive=True, interval=1)
        cost = torch.tensor([[0.0, 0.3, 0.7],
                             [0.2, 0.9, 0.1],
                             [0.6, 0.4, 0.8]])
        row = torch.full((3,), 1.0 / 3.0)
        residuals: dict = {}
        with self.assertRaisesRegex(RuntimeError, "Sinkhorn did not converge"):
            model._sinkhorn(cost, row, row, residuals=residuals)
        self.assertEqual(residuals["iterations_used"], 1)


class CPU64BackendTests(CPUOnlyTests):
    def test_cpu64_matches_live_float64_reference_and_restores_input(self):
        generator = torch.Generator().manual_seed(3)
        cost32 = torch.rand(
            4, 4, generator=generator, dtype=torch.float32, requires_grad=True)
        log_u32 = torch.log_softmax(
            torch.randn(4, generator=generator, dtype=torch.float32), dim=0
        ).requires_grad_(True)
        log_v32 = torch.log_softmax(
            torch.randn(4, generator=generator, dtype=torch.float32), dim=0
        ).requires_grad_(True)
        model = solver(iterations=2000, tolerance=1e-6, backend="cpu64")

        reference_cost = cost32.detach().clone().double().requires_grad_(True)
        reference_u = log_u32.detach().clone().double().requires_grad_(True)
        reference_v = log_v32.detach().clone().double().requires_grad_(True)
        reference_t, _, _ = model._solve_transport_impl(
            reference_cost, reference_u, reference_v, check_log=True)
        weights = torch.arange(16, dtype=torch.float32).reshape(4, 4)
        (reference_t * weights.double()).sum().backward()

        residuals: dict = {}
        transport, _, _ = model._solve_transport(
            cost32, log_u32, log_v32, check_log=True, residuals=residuals)
        self.assertEqual(transport.dtype, torch.float32)
        self.assertEqual(transport.device, cost32.device)
        self.assertTrue(bool(torch.isfinite(transport).all()))
        self.assertGreater(float(transport.detach().sum()), 0.0)
        torch.testing.assert_close(
            transport.detach(), reference_t.detach().float(), atol=1e-6, rtol=0)
        self.assertIn("returned_mass_l1", residuals)
        self.assertLessEqual(residuals["returned_mass_l1"], 1e-6)

        (transport * weights).sum().backward()
        for gradient, reference in (
                (cost32.grad, reference_cost.grad),
                (log_u32.grad, reference_u.grad),
                (log_v32.grad, reference_v.grad)):
            self.assertIsNotNone(gradient)
            self.assertIsNotNone(reference)
            assert gradient is not None and reference is not None
            self.assertGreater(float(reference.abs().sum()), 0.0)
            torch.testing.assert_close(
                gradient, reference.float(), atol=1e-5, rtol=1e-4)

    def test_cast_mass_inconsistency_fails_closed(self):
        model = solver(iterations=200, tolerance=1e-12, backend="cpu64")
        cost = torch.zeros(4, 4)
        log_row = torch.log_softmax(
            torch.tensor([0.1, 0.2, 0.3, 0.4]), dim=0)
        residuals: dict = {}
        with self.assertRaisesRegex(RuntimeError, "cast changed solved marginal mass"):
            model._solve_transport(
                cost, log_row, log_row, check_log=True, residuals=residuals)
        self.assertGreater(residuals["returned_mass_l1"], 1e-12)
