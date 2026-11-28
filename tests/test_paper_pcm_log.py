"""CPU-only regressions for logarithmic Eq. 7 marginals in PaperPCM.

The logarithmic path is an arithmetic representation of the same selected N, not
a changed normalizer, entropy weight, or Eq. 9 objective.
"""

from __future__ import annotations

import json
import math
import unittest
from unittest import mock

import torch

from pmcr.reproduction.paper_pcm import (
    PaperPCM,
    PaperPCMConfig,
    cosine_similarity,
    dot_similarity,
    log_softmax_cosine_mean,
    log_softmax_dot_mean,
    softmax_cosine_mean,
    softmax_dot_mean,
    squared_frobenius_sum,
)


class CPUOnlyTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(mock.patch.object(torch.xpu, "is_available", return_value=False))
        self.enterContext(mock.patch.object(torch.cuda, "is_available", return_value=False))


def _inputs(seed=7, channels=8, size=4, scale=1.0):
    generator = torch.Generator().manual_seed(seed)
    support = torch.randn(1, channels, size, size, generator=generator) * scale
    query = torch.randn(1, channels, size, size, generator=generator) * scale
    mask = torch.zeros(1, size, size, dtype=torch.bool)
    mask[:, 1:3, 1:3] = True
    return support, query, mask


def _config(**overrides):
    values = {
        "channels": 8,
        "prototypes": 4,
        "heads": 1,
        "mu": 0.1,
        "marginal": softmax_dot_mean,
        "reduction": squared_frobenius_sum,
        "similarity": dot_similarity,
        "iterations": 300,
        "tolerance": 1e-3,
    }
    values.update(overrides)
    return PaperPCMConfig(**values)


class LogMarginalTests(CPUOnlyTests):
    def test_log_callable_is_log_of_the_same_softmax_scores(self):
        generator = torch.Generator().manual_seed(3)
        prototypes = torch.randn(4, 8, generator=generator)
        pixels = torch.randn(8, 12, generator=generator)
        expected = torch.log(softmax_dot_mean(prototypes, pixels))
        actual = log_softmax_dot_mean(prototypes, pixels)
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
        self.assertAlmostEqual(float(torch.logsumexp(actual, dim=0)), 0.0, places=5)

    def test_moderate_probability_and_log_modes_match_loss_and_gradients(self):
        support, query, mask = _inputs(scale=0.4)
        probability = PaperPCM(_config(
            marginal=softmax_cosine_mean, similarity=cosine_similarity, log_floor=None))
        logarithmic = PaperPCM(_config(
            marginal=softmax_cosine_mean, log_marginal=log_softmax_cosine_mean,
            similarity=cosine_similarity, log_floor=None))
        logarithmic.load_state_dict(probability.state_dict())
        probability_loss = probability(support, query, mask)["loss_be"]
        logarithmic_loss = logarithmic(support, query, mask)["loss_be"]
        torch.testing.assert_close(logarithmic_loss, probability_loss, atol=1e-6, rtol=1e-5)
        probability_loss.backward()
        logarithmic_loss.backward()
        for name, parameter in probability.named_parameters():
            other = dict(logarithmic.named_parameters())[name]
            self.assertIsNotNone(parameter.grad)
            self.assertIsNotNone(other.grad)
            torch.testing.assert_close(other.grad, parameter.grad, atol=1e-6, rtol=1e-5)

    def test_default_probability_path_is_unchanged_and_has_no_log_fields(self):
        support, query, mask = _inputs()
        model = PaperPCM(PaperPCMConfig(
            channels=8, prototypes=4, heads=1, similarity=cosine_similarity,
            marginal=softmax_cosine_mean, iterations=300, tolerance=1e-3,
        ))
        first = model(support, query, mask)
        second = model(support, query, mask)
        self.assertTrue(torch.equal(first["loss_be"], second["loss_be"]))
        diagnostics = first["diagnostics"]["shots"][0]
        self.assertEqual(diagnostics["log_floor"], -80.0)
        self.assertFalse(diagnostics["log_floor_active"])
        self.assertNotIn("marginal_representation", diagnostics)
        self.assertNotIn("log_marginal", first["diagnostics"]["config"]
                         if "log_marginal" in first["diagnostics"]["config"] else {})

    def test_none_floor_disables_clamps_for_large_cost(self):
        cost = torch.tensor([[0.0, 1000.0], [1000.0, 0.0]])
        log_marginal = torch.log(torch.tensor([0.5, 0.5]))
        unclamped = PaperPCM(PaperPCMConfig(
            channels=2, prototypes=1, log_floor=None,
            transport_convention="standard_convex",
        ))
        transport, log_residual, active = unclamped._sinkhorn_log(
            cost, log_marginal, log_marginal)
        self.assertFalse(active)
        self.assertTrue(torch.isfinite(transport).all())
        self.assertLess(log_residual, 1e-3)
        torch.testing.assert_close(transport.sum(1), log_marginal.exp(), atol=1e-3, rtol=0)
        clamped = PaperPCM(PaperPCMConfig(
            channels=2, prototypes=1, log_floor=-80.0,
            transport_convention="standard_convex"))
        _, _, active = clamped._solve_transport(
            cost, log_marginal, log_marginal, check_log=True)
        self.assertTrue(active)

    def test_log_residual_uses_the_returned_plan_with_unequal_marginals(self):
        cost = torch.tensor([[100000.0, 100001.0], [100001.0, 100000.0]])
        row = torch.log(torch.tensor([0.8, 0.2]))
        col = torch.log(torch.tensor([0.3, 0.7]))
        model = PaperPCM(PaperPCMConfig(
            channels=2, prototypes=1, log_floor=None,
            transport_convention="standard_convex", iterations=1000, tolerance=1e-4,
        ))
        transport, log_residual, active = model._sinkhorn_log(cost, row, col)
        self.assertFalse(active)
        self.assertLess(log_residual, 1e-4)
        torch.testing.assert_close(transport.sum(1), row.exp(), atol=1e-4, rtol=0)
        torch.testing.assert_close(transport.sum(0), col.exp(), atol=1e-4, rtol=0)

    def test_invalid_log_callable_is_rejected(self):
        support, query, mask = _inputs()
        cases = {
            "shape": lambda p, x: torch.zeros(p.shape[0] + 1),
            "not-normalized": lambda p, x: torch.zeros(p.shape[0]),
            "non-finite": lambda p, x: torch.full((p.shape[0],), float("nan")),
        }
        for name, callable_ in cases.items():
            with self.subTest(name=name):
                model = PaperPCM(_config(log_marginal=callable_, log_floor=None))
                with self.assertRaises(ValueError):
                    model(support, query, mask)

    def test_log_mode_mass_scaling_uses_log_mass(self):
        support, query, mask = _inputs()
        model = PaperPCM(_config(log_marginal=log_softmax_dot_mean, log_floor=None,
                                 marginal_mass=4.0))
        output = model(support, query, mask)
        diagnostics = output["diagnostics"]["shots"][0]
        self.assertAlmostEqual(diagnostics["transport_sum"], 4.0, places=3)
        self.assertEqual(diagnostics["marginal_mass"], 4.0)
        self.assertIn("log_marginal_residual", diagnostics)

    def test_full_loss_backward_in_log_mode_with_ni_below_channels(self):
        support, query, mask = _inputs(seed=11, channels=16, size=8, scale=0.1)
        support.requires_grad_()
        query.requires_grad_()
        model = PaperPCM(PaperPCMConfig(
            channels=16, prototypes=4, heads=1, mu=0.1,
            marginal=softmax_dot_mean, log_marginal=log_softmax_dot_mean,
            reduction=squared_frobenius_sum, similarity=dot_similarity,
            iterations=300, tolerance=1e-3, log_floor=None,
        ))
        output = model(support, query, mask)
        self.assertLess(int(mask.sum()), support.shape[1])
        diagnostics = output["diagnostics"]["shots"][0]
        self.assertTrue(torch.isfinite(output["loss_be"]))
        self.assertFalse(diagnostics["log_floor_active"])
        self.assertIsNone(diagnostics["log_floor"])
        self.assertTrue(torch.isfinite(torch.tensor(diagnostics["log_marginal_residual"])))
        output["loss_be"].backward()
        for value in (support.grad, query.grad):
            self.assertIsNotNone(value)
            assert value is not None
            self.assertTrue(bool(torch.isfinite(value).all()))
        self.assertTrue(any(p.grad is not None and float(p.grad.abs().sum()) > 0
                            for p in model.parameters()))

    def test_extreme_scores_finite_log_marginals_or_precise_solver_stop(self):
        generator = torch.Generator().manual_seed(19)
        prototypes = torch.randn(4, 16, generator=generator) * 1000.0
        pixels = torch.randn(16, 5, generator=generator) * 1000.0
        log_marginal = log_softmax_dot_mean(prototypes, pixels)
        self.assertTrue(bool(torch.isfinite(log_marginal).all()))
        support, query, mask = _inputs(seed=19, channels=16, size=8, scale=1000.0)
        model = PaperPCM(PaperPCMConfig(
            channels=16, prototypes=4, heads=1, mu=0.1,
            marginal=softmax_dot_mean, log_marginal=log_softmax_dot_mean,
            reduction=squared_frobenius_sum, similarity=dot_similarity,
            iterations=100, tolerance=1e-3, log_floor=None,
        ))
        try:
            output = model(support, query, mask)
        except RuntimeError as error:
            self.assertRegex(str(error), "log-domain|logsumexp|Sinkhorn did not converge")
        else:
            self.assertTrue(torch.isfinite(output["loss_be"]))
            output["loss_be"].backward()

    def test_kernel_shift_validation_and_default_global_exact(self):
        cost = torch.tensor([[0.0, 1.0], [2.0, 3.0]])
        for convention in ("legacy_positive_cost", "standard_convex"):
            model = PaperPCM(PaperPCMConfig(
                channels=2, prototypes=1, transport_convention=convention))
            self.assertEqual(model.config.kernel_shift, "global")
            reference = cost.detach().min()
            expected = (-(reference - cost) if convention == "legacy_positive_cost"
                        else -(cost - reference)) / model.config.mu
            self.assertTrue(torch.equal(model._kernel_logits(cost), expected))
        with self.assertRaisesRegex(ValueError, "kernel_shift"):
            PaperPCMConfig(kernel_shift="column")

    def test_row_shift_matches_global_transport_and_gradients_finite_iterations(self):
        generator = torch.Generator().manual_seed(23)
        size = 64
        base_cost = torch.randn(size, size, generator=generator) * 0.2
        scores = torch.linspace(-6.0, 0.0, size)
        log_row = torch.log_softmax(scores, dim=0)
        log_col = torch.log_softmax(torch.flip(scores, dims=(0,)) * 0.7, dim=0)
        weights = torch.randn(size, size, generator=generator)
        for iterations in (1, 2, 5):
            results = {}
            for shift in ("global", "row"):
                cost = base_cost.clone().requires_grad_()
                row = log_row.clone().requires_grad_()
                col = log_col.clone().requires_grad_()
                model = PaperPCM(PaperPCMConfig(
                    channels=size, prototypes=4, iterations=iterations,
                    tolerance=10.0, log_floor=None, kernel_shift=shift,
                    transport_convention="standard_convex"))
                transport, log_l1, active = model._sinkhorn_log(cost, row, col)
                (transport * weights).sum().backward()
                self.assertFalse(active)
                results[shift] = (transport.detach(), cost.grad, row.grad, col.grad)
            for actual, expected in zip(results["row"], results["global"], strict=True):
                torch.testing.assert_close(actual, expected, atol=2e-6, rtol=1e-4)

    def test_static_row_constant_fixture_mass_metric_and_row_gauge(self):
        rows = [-280160.09375, -287545.875, -287953.6875, -284505.3125,
                -285664.6875, -285708.90625, -286203.9375, -285715.40625,
                -285535.28125, -285640.25, -285680.71875, -285688.6875,
                -285560.78125, -285744.5, -285562.6875, -285196.28125]
        log_row = torch.tensor([
            -118.36544036865234, -17.475849151611328, -12.504140853881836,
            -0.059815242886543274, -5.641298770904541, -6.32405948638916,
            -5.9529218673706055, -4.664387226104736, -5.518117427825928,
            -5.371382713317871, -5.287781238555908, -5.346560955047607,
            -5.142400741577148, -5.2909088134765625, -5.2963690757751465,
            -5.063338756561279])
        log_col = torch.tensor([
            -175.4530029296875, 0.0, -19.125335693359375, -63.92807388305664,
            -59.54393768310547, -67.11659240722656, -26.255043029785156,
            -35.4988899230957, -47.19295120239258, -38.735721588134766,
            -47.891441345214844, -46.166500091552734, -43.32081604003906,
            -35.354515075683594, -40.24301528930664, -40.52866744995117])
        cost = torch.tensor(rows).unsqueeze(1).repeat(1, 16)
        def make(shift: str) -> PaperPCM:
            return PaperPCM(PaperPCMConfig(
                channels=16, prototypes=4, iterations=100, tolerance=1e-3,
                log_floor=None, transport_convention="standard_convex",
                kernel_shift=shift))
        residuals = {}
        global_model = make("global")
        transport, log_l1, active = global_model._sinkhorn_log(
            cost, log_row, log_col, residuals=residuals)
        direct = float((transport.sum(1) - log_row.exp()).abs().sum()
                       + (transport.sum(0) - log_col.exp()).abs().sum())
        self.assertFalse(active)
        self.assertLess(direct, 1e-3)
        self.assertLess(log_l1, math.log(1e-3))
        self.assertGreater(residuals["sum_log"], 1e-3)  # diagnostic only
        row_model = make("row")
        row_transport, row_log_l1, _ = row_model._sinkhorn_log(cost, log_row, log_col)
        torch.testing.assert_close(row_transport,
                                   log_row.exp()[:, None] * log_col.exp()[None, :],
                                   atol=1e-7, rtol=1e-5)
        self.assertLessEqual(row_log_l1, math.log(1e-3))

    def test_genuinely_big_mass_error_still_fails(self):
        cost = torch.tensor([[0.0, 100.0], [100.0, 0.0]])
        row = torch.log(torch.tensor([0.9, 0.1]))
        col = torch.log(torch.tensor([0.1, 0.9]))
        model = PaperPCM(PaperPCMConfig(
            channels=2, prototypes=1, iterations=1, tolerance=1e-3,
            log_floor=None, kernel_shift="global",
            transport_convention="standard_convex"))
        with self.assertRaisesRegex(RuntimeError, "absolute marginal-mass|log-domain"):
            model._sinkhorn_log(cost, row, col)
    def test_exact_zero_log_residual_serializes_without_nan(self):
        value = torch.tensor([0.0, -2.0])
        log_error = PaperPCM._log_abs_error(value, value)
        self.assertTrue(torch.equal(log_error, torch.full_like(value, -math.inf)))
        log_l1 = float(torch.logsumexp(log_error, dim=0))
        self.assertEqual(log_l1, -math.inf)
        payload = {
            "log_marginal_residual": None if log_l1 == -math.inf else log_l1,
            "stable_mass_l1_residual": 0.0 if log_l1 == -math.inf else math.exp(log_l1),
            "log_marginal_exact_zero": log_l1 == -math.inf,
        }
        self.assertIn('"log_marginal_residual": null', json.dumps(payload, allow_nan=False))

    def test_single_available_prototype_has_json_safe_actual_diagnostics(self):
        features = torch.ones(1, 2, 2, 2)
        mask = torch.zeros(1, 2, 2, dtype=torch.bool)
        mask[0, 0, 0] = True
        model = PaperPCM(PaperPCMConfig(
            channels=2, prototypes=1, heads=1, marginal=softmax_dot_mean,
            log_marginal=log_softmax_dot_mean, similarity=dot_similarity,
            transport_convention="standard_convex", kernel_shift="row",
            log_floor=None,
        ))
        output = model(features, features, mask)
        diagnostics = output["diagnostics"]
        json.dumps(diagnostics, allow_nan=False)
        shot = diagnostics["shots"][0]
        self.assertTrue(shot["log_marginal_exact_zero"])
        self.assertIsNone(shot["log_marginal_residual"])
        self.assertEqual(shot["stable_mass_l1_residual"], 0.0)
        self.assertEqual(shot["attention_support"]["logit_std"], 0.0)
        self.assertEqual(shot["mb_std"], 0.0)


if __name__ == "__main__":
    unittest.main()
