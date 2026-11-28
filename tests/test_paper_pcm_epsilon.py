"""CPU-only tests for opt-in epsilon scaling in the Eq. 6 transport solver.

The default path must stay byte-for-byte equivalent to the pre-epsilon module.
The homotopy path uses only existing gates and the configured global iteration
cap; it never returns a warm-temperature plan or a plan at the wrong ``mu``.
"""
from __future__ import annotations

import importlib.util
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

from pmcr.reproduction.paper_pcm import (
    PaperPCM,
    PaperPCMConfig,
    cosine_similarity,
    softmax_cosine_mean,
)

REPO = Path(__file__).resolve().parents[1]
ARCHIVE = (Path(tempfile.gettempdir()) / "pmcr-epsilon-stage-v1"
           / "paper_pcm.py")
HARD_CASES = (
    REPO / "runs/pmcr-scale-invariant-f0-n2-s1-1000-v3/transport-failure-inputs.json",
    REPO / "runs/pmcr-scale-invariant-f0-n2-s1-1000-v1/transport-failure-inputs.json",
)


class CPUOnlyTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(mock.patch.object(torch.xpu, "is_available", return_value=False))
        self.enterContext(mock.patch.object(torch.cuda, "is_available", return_value=False))


def uniform_marginal(prototypes: torch.Tensor, pixels: torch.Tensor) -> torch.Tensor:
    return torch.full((prototypes.shape[0],), 1.0 / prototypes.shape[0],
                      dtype=prototypes.dtype, device=prototypes.device)


def epsilon_config(**overrides):
    values = {
        "channels": 4,
        "prototypes": 2,
        "mu": 0.1,
        "iterations": 10000,
        "tolerance": 1e-10,
        "adaptive_sinkhorn": True,
        "sinkhorn_check_interval": 25,
        "log_floor": None,
        "transport_convention": "standard_convex",
        "kernel_shift": "row",
        "epsilon_scaling": True,
    }
    values.update(overrides)
    return PaperPCMConfig(**values)


def toy_problem():
    cost = torch.tensor([
        [0.0, 0.7, 1.2],
        [0.6, 0.1, 0.9],
        [1.1, 0.8, 0.2],
    ], dtype=torch.float64)
    log_u = torch.log_softmax(
        torch.tensor([0.2, -0.1, 0.5], dtype=torch.float64), dim=0)
    log_v = torch.log_softmax(
        torch.tensor([-0.2, 0.4, 0.1], dtype=torch.float64), dim=0)
    return cost, log_u, log_v


def load_hard_case(path):
    data = json.loads(Path(path).read_text())
    cost = torch.tensor(data["cost"], dtype=torch.float64)
    log_u = torch.tensor(data["log_u"], dtype=torch.float64)
    log_v = torch.tensor(data["log_v"], dtype=torch.float64)
    return data, cost, log_u, log_v


class ConfigTests(CPUOnlyTests):
    def test_default_is_off_and_valid_opt_in(self):
        self.assertFalse(PaperPCMConfig().epsilon_scaling)
        config = epsilon_config()
        self.assertTrue(config.epsilon_scaling)

    def test_non_bool_rejected(self):
        for value in (1, 0, "yes", None):
            with self.subTest(value=value), self.assertRaisesRegex(
                    ValueError, "epsilon_scaling must be a bool"):
                epsilon_config(epsilon_scaling=value)  # type: ignore[arg-type]

    def test_requires_adaptive_sinkhorn(self):
        with self.assertRaisesRegex(ValueError, "adaptive_sinkhorn=True"):
            epsilon_config(adaptive_sinkhorn=False)

    def test_requires_no_log_floor(self):
        with self.assertRaisesRegex(ValueError, "log_floor=None"):
            epsilon_config(log_floor=-80.0)


class DefaultEquivalenceTests(CPUOnlyTests):
    def test_default_never_calls_the_homotopy_helper(self):
        cost, log_u, log_v = toy_problem()
        model = PaperPCM(epsilon_config(epsilon_scaling=False))
        with mock.patch.object(
                PaperPCM, "_solve_transport_homotopy",
                side_effect=AssertionError("default path used homotopy")):
            transport, log_l1, floor_active = model._solve_transport_impl(
                cost, log_u, log_v, check_log=True)
        self.assertIsNotNone(log_l1)
        self.assertFalse(floor_active)
        self.assertTrue(bool(torch.isfinite(transport).all()))

    @unittest.skipUnless(ARCHIVE.is_file(), "archived pre-epsilon module unavailable")
    def test_archived_default_plan_gradient_and_rng_are_identical(self):
        spec = importlib.util.spec_from_file_location("archived_paper_pcm", ARCHIVE)
        assert spec is not None and spec.loader is not None
        archived = importlib.util.module_from_spec(spec)
        with mock.patch.dict(sys.modules, {spec.name: archived}):
            spec.loader.exec_module(archived)

        config = {
            "channels": 8, "prototypes": 4, "heads": 1,
            "similarity": cosine_similarity, "marginal": softmax_cosine_mean,
        }
        torch.manual_seed(17)
        current = PaperPCM(PaperPCMConfig(**config))
        current_rng = torch.get_rng_state().clone()
        torch.manual_seed(17)
        previous = archived.PaperPCM(archived.PaperPCMConfig(**config))
        self.assertTrue(torch.equal(current_rng, torch.get_rng_state()))
        for (name, left), (other_name, right) in zip(
                current.state_dict().items(), previous.state_dict().items(),
                strict=True):
            self.assertEqual(name, other_name)
            self.assertTrue(torch.equal(left, right))

        generator = torch.Generator().manual_seed(5)
        support = torch.randn(1, 8, 4, 4, generator=generator, requires_grad=True)
        query = torch.randn(1, 8, 4, 4, generator=generator, requires_grad=True)
        mask = torch.zeros(1, 4, 4, dtype=torch.bool)
        mask[:, :2, :2] = True
        current_loss = current(support, query, mask)["loss_be"]
        previous_loss = previous(support, query, mask)["loss_be"]
        self.assertTrue(torch.equal(current_loss, previous_loss))
        current_loss.backward()
        assert support.grad is not None and query.grad is not None
        support_grad = support.grad.detach().clone()
        query_grad = query.grad.detach().clone()
        support.grad = None
        query.grad = None
        previous_loss.backward()
        assert support.grad is not None and query.grad is not None
        self.assertTrue(torch.equal(support_grad, support.grad))
        self.assertTrue(torch.equal(query_grad, query.grad))

    def test_forward_default_reports_no_homotopy(self):
        model = PaperPCM(PaperPCMConfig(
            channels=4, prototypes=2, iterations=100,
            adaptive_sinkhorn=False, log_floor=None,
            marginal=uniform_marginal, similarity=cosine_similarity))
        generator = torch.Generator().manual_seed(1)
        support = torch.randn(1, 4, 4, 4, generator=generator)
        query = torch.randn(1, 4, 4, 4, generator=generator)
        mask = torch.zeros(1, 4, 4, dtype=torch.bool)
        mask[:, 1:3, 1:3] = True
        shot = model(support, query, mask)["diagnostics"]["shots"][0]
        self.assertFalse(shot["epsilon_scaling"])
        self.assertEqual(shot["target_mu"], 0.1)
        self.assertIsNone(shot["homotopy_stages"])
        self.assertEqual(shot["transport_iterations_used"], 100)


class HomotopyTests(CPUOnlyTests):
    def test_balanced_double_toy_matches_native_plan_and_vjps(self):
        cost, log_u, log_v = toy_problem()
        homotopy = PaperPCM(epsilon_config(iterations=10000, tolerance=1e-10))
        native = PaperPCM(epsilon_config(
            epsilon_scaling=False, iterations=1000, tolerance=1e-10))
        weights = torch.arange(1, 10, dtype=torch.float64).reshape(3, 3)

        leaves = [cost.clone().requires_grad_(), log_u.clone().requires_grad_(),
                  log_v.clone().requires_grad_()]
        residuals: dict = {}
        transport, _, _ = homotopy._solve_transport_impl(
            *leaves, check_log=True, residuals=residuals)
        (transport * weights).sum().backward()
        homotopy_grads = [leaf.grad for leaf in leaves]

        native_leaves = [
            cost.clone().requires_grad_(), log_u.clone().requires_grad_(),
            log_v.clone().requires_grad_()]
        native_transport, _, _ = native._solve_transport_impl(
            *native_leaves, check_log=True)
        (native_transport * weights).sum().backward()

        self.assertEqual(residuals["homotopy_stages"][-1]["scale"], 1.0)
        self.assertLessEqual(residuals["iterations_used"], 10000)
        torch.testing.assert_close(
            transport.detach(), native_transport.detach(), atol=1e-10, rtol=0)
        for gradient, reference in zip(
                homotopy_grads, (leaf.grad for leaf in native_leaves),
                strict=True):
            assert gradient is not None and reference is not None
            torch.testing.assert_close(gradient, reference, atol=1e-6, rtol=0)

    def test_physical_potential_is_preserved_and_log_marginals_unchanged(self):
        cost, log_u, log_v = toy_problem()
        model = PaperPCM(epsilon_config())
        cost.requires_grad_()
        log_u.requires_grad_()
        log_v.requires_grad_()
        before = (log_u.detach().clone(), log_v.detach().clone())
        residuals: dict = {}
        model._solve_transport_impl(
            cost, log_u, log_v, check_log=True, residuals=residuals)
        self.assertTrue(torch.equal(log_u.detach(), before[0]))
        self.assertTrue(torch.equal(log_v.detach(), before[1]))

        stages = residuals["homotopy_stages"]
        self.assertGreaterEqual(len(stages), 2)
        self.assertEqual(stages[-1]["scale"], 1.0)
        for previous, current in zip(stages, stages[1:], strict=False):
            for old, new in zip(
                    previous["alpha"], current["alpha_entry"], strict=True):
                self.assertTrue(math.isclose(
                    previous["mu"] * old, current["mu"] * new,
                    rel_tol=1e-12, abs_tol=1e-12))
            for old, new in zip(
                    previous["beta"], current["beta_entry"], strict=True):
                self.assertTrue(math.isclose(
                    previous["mu"] * old, current["mu"] * new,
                    rel_tol=1e-12, abs_tol=1e-12))

    def test_cap_at_a_warm_stage_raises_without_a_26th_update(self):
        data, cost, log_u, log_v = load_hard_case(HARD_CASES[0])
        model = PaperPCM(epsilon_config(
            mu=data["mu"], iterations=25, tolerance=1e-3))
        residuals: dict = {}
        with self.assertRaisesRegex(RuntimeError, "global homotopy update cap"):
            model._solve_transport_impl(
                cost, log_u, log_v, check_log=True, residuals=residuals)
        self.assertEqual(residuals["iterations_used"], 25)
        stages = residuals["homotopy_stages"]
        self.assertTrue(stages)
        self.assertEqual(stages[-1]["cumulative_iterations"], 25)
        self.assertGreater(stages[-1]["scale"], 1.0)
        self.assertTrue(stages[-1]["gates"]["passed"])
        self.assertGreater(stages[-1]["mu"], data["mu"])

    def test_hard_captured_cases_converge_to_scale_one_with_finite_vjps(self):
        weights = torch.sin(torch.arange(256, dtype=torch.float64)).reshape(16, 16)
        for path in HARD_CASES:
            with self.subTest(path=path.name):
                data, cost, log_u, log_v = load_hard_case(path)
                cost.requires_grad_()
                log_u.requires_grad_()
                log_v.requires_grad_()
                model = PaperPCM(epsilon_config(
                    mu=data["mu"], iterations=10000, tolerance=1e-3))
                residuals: dict = {}
                transport, log_l1, floor_active = model._solve_transport_impl(
                    cost, log_u, log_v, check_log=True, residuals=residuals)
                self.assertFalse(floor_active)
                self.assertTrue(bool(torch.isfinite(transport).all()))
                self.assertLessEqual(residuals["iterations_used"], 10000)
                self.assertEqual(
                    residuals["homotopy_stages"][-1]["scale"], 1.0)
                self.assertTrue(all(
                    stage["gates"]["passed"]
                    for stage in residuals["homotopy_stages"]))
                self.assertLessEqual(residuals["mass_l1"], 1e-3)
                assert log_l1 is not None
                self.assertLessEqual(float(log_l1), math.log(1e-3))

                (transport * weights).sum().backward()
                for gradient in (cost.grad, log_u.grad, log_v.grad):
                    assert gradient is not None
                    self.assertTrue(bool(torch.isfinite(gradient).all()))

    def test_probability_path_uses_mass_gate_only(self):
        model = PaperPCM(epsilon_config(iterations=1000, tolerance=1e-6))
        cost = torch.zeros(3, 3, dtype=torch.float64)
        row = torch.tensor([0.2, 0.3, 0.5], dtype=torch.float64)
        residuals: dict = {}
        transport = model._sinkhorn(cost, row, row, residuals=residuals)
        self.assertEqual(residuals["iterations_used"], 25)
        self.assertNotIn("log_l1", residuals)
        self.assertLessEqual(residuals["mass_l1"], 1e-6)
        self.assertEqual(residuals["homotopy_stages"][-1]["scale"], 1.0)
        self.assertNotIn(
            "log_l1", residuals["homotopy_stages"][-1]["gates"])
        torch.testing.assert_close(transport.sum(dim=1), row, atol=1e-6, rtol=0)
        torch.testing.assert_close(transport.sum(dim=0), row, atol=1e-6, rtol=0)


if __name__ == "__main__":
    unittest.main()
