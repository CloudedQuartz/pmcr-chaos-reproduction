import itertools
import math
import unittest

import torch

from equation_pmcr.transport import (
    entropy_transport_objective,
    exact_literal_2x2,
    exact_literal_transport,
    literal_uniform_assignment,
    log_sinkhorn,
    printed_positive_transport,
    require_transport_capability,
    transport_capabilities,
    transport_fixed_detach,
    transport_identity,
)

DT = torch.float64


def unit2(a, b=None):
    if b is None:
        b = 1.0 - a
    return torch.tensor([a, b], dtype=DT)


def plan2(r0, c0, t):
    return torch.tensor(
        [[t, r0 - t], [c0 - t, 1.0 - r0 - c0 + t]], dtype=DT
    )


def printed(cost, plan, mu):
    return entropy_transport_objective(cost, plan, mu, entropy_sign="printed-positive")


def standard(cost, plan, mu):
    return entropy_transport_objective(cost, plan, mu, entropy_sign="standard-negative")


class TransportTests(unittest.TestCase):
    def test_objective_formula_and_negative_plan_rejected(self):
        cost = torch.tensor([[0.0, 2.0], [2.0, 0.0]], dtype=DT)
        plan = torch.tensor([[0.5, 0.0], [0.0, 0.5]], dtype=DT)
        mu = 0.3
        linear = (cost * plan).sum()
        entropy = -torch.special.xlogy(plan, plan).sum()
        self.assertTrue(torch.allclose(printed(cost, plan, mu), linear + mu * entropy))
        self.assertTrue(torch.allclose(standard(cost, plan, mu), linear - mu * entropy))
        bad = plan.clone()
        bad[0, 0] = -1e-3
        with self.assertRaises(ValueError):
            printed(cost, bad, mu)

    def test_2x2_sign_counterexample(self):
        cost = torch.tensor([[0.0, 2.0], [2.0, 0.0]], dtype=DT)
        row = unit2(0.7)
        col = unit2(0.6)
        mu = 10.0
        literal = exact_literal_2x2(cost, row, col, mu)
        sink = log_sinkhorn(cost, row, col, mu, max_iter=3000, tol=1e-10)
        self.assertTrue(torch.allclose(literal, plan2(0.7, 0.6, 0.6)))
        self.assertFalse(torch.allclose(literal, sink, atol=1e-6))
        self.assertLessEqual(printed(cost, literal, mu).item(), printed(cost, sink, mu).item() + 1e-12)
        self.assertLessEqual(standard(cost, sink, mu).item(), standard(cost, literal, mu).item() + 1e-10)

    def test_exact_2x2_bruteforce_nonuniform_and_tie(self):
        cases = [
            (0.7, 0.6, [[0.0, 2.0], [2.0, 0.0]]),
            (0.2, 0.9, [[3.0, -1.0], [-2.0, 0.5]]),
            (0.65, 0.35, [[-1.0, 4.0], [2.0, -3.0]]),
        ]
        mu = 0.1
        for r0, c0, values in cases:
            cost = torch.tensor(values, dtype=DT)
            row, col = unit2(r0), unit2(c0)
            plan = exact_literal_2x2(cost, row, col, mu)
            lower = max(0.0, r0 + c0 - 1.0)
            upper = min(r0, c0)
            grid = torch.linspace(lower, upper, 501, dtype=DT)
            objectives = torch.stack([
                printed(cost, plan2(r0, c0, t).clamp_min(0.0), mu) for t in grid
            ])
            self.assertLessEqual(printed(cost, plan, mu).item(), objectives.min().item() + 1e-10)
            self.assertTrue(
                torch.allclose(plan, plan2(r0, c0, lower))
                or torch.allclose(plan, plan2(r0, c0, upper))
            )
            self.assertLess((plan.sum(1) - row).abs().sum().item(), 1e-10)
            self.assertLess((plan.sum(0) - col).abs().sum().item(), 1e-10)

        cost = torch.tensor([[0.0, 1.0], [1.0, 2.0]], dtype=DT)
        row = col = torch.tensor([0.5, 0.5], dtype=DT)
        t1 = exact_literal_2x2(cost, row, col, mu)
        t2 = exact_literal_2x2(cost, row, col, mu)
        self.assertTrue(torch.equal(t1, t2))
        self.assertTrue(torch.allclose(t1, plan2(0.5, 0.5, 0.0)))

    def test_exact_2x2_active_vertex_gradient(self):
        cost = torch.tensor([[1.0, 0.0], [0.0, 0.0]], dtype=DT)
        weights = torch.tensor([[0.3, -0.7], [1.1, 0.4]], dtype=DT)
        mu = 0.1

        def value(r0, c0):
            r0t = r0 if isinstance(r0, torch.Tensor) else torch.as_tensor(r0, dtype=DT)
            c0t = c0 if isinstance(c0, torch.Tensor) else torch.as_tensor(c0, dtype=DT)
            plan = exact_literal_2x2(
                cost,
                torch.stack((r0t, 1.0 - r0t)),
                torch.stack((c0t, 1.0 - c0t)),
                mu,
            )
            return (plan * weights).sum()

        r0 = torch.tensor(0.8, dtype=DT, requires_grad=True)
        c0 = torch.tensor(0.7, dtype=DT, requires_grad=True)
        out = value(r0, c0)
        out.backward()
        eps = 1e-6
        fd_r0 = (value(0.8 + eps, 0.7) - value(0.8 - eps, 0.7)) / (2 * eps)
        fd_c0 = (value(0.8, 0.7 + eps) - value(0.8, 0.7 - eps)) / (2 * eps)
        self.assertAlmostEqual(r0.grad.item(), fd_r0.item(), places=6)
        self.assertAlmostEqual(c0.grad.item(), fd_c0.item(), places=6)

    def test_uniform_3x3_assignment_bruteforce(self):
        cost = torch.tensor(
            [[0.4, -0.2, 1.0], [0.7, 0.1, -0.5], [-0.3, 0.9, 0.2]], dtype=DT
        )
        row = col = torch.full((3,), 1.0 / 3.0, dtype=DT)
        plan = literal_uniform_assignment(cost, row, col, 0.1)
        best = None
        for perm in itertools.permutations(range(3)):
            candidate = torch.zeros((3, 3), dtype=DT)
            candidate[torch.arange(3), torch.tensor(perm)] = 1.0 / 3.0
            obj = printed(cost, candidate, 0.1)
            best = obj if best is None else torch.minimum(best, obj)
        self.assertTrue(torch.allclose(plan.sum(1), row))
        self.assertTrue(torch.allclose(plan.sum(0), col))
        self.assertTrue(torch.equal(plan, torch.round(plan * 3.0) / 3.0))
        self.assertLessEqual(printed(cost, plan, 0.1).item(), best.item() + 1e-12)

    def test_uniform_16_assignment_and_capabilities(self):
        torch.manual_seed(7)
        cost = torch.randn(16, 16, dtype=DT)
        row = col = torch.full((16,), 1.0 / 16.0, dtype=DT)
        plan = literal_uniform_assignment(cost, row, col, 0.1)
        uniform_plan = torch.full((16, 16), 1.0 / 256.0, dtype=DT)
        self.assertLessEqual(
            printed(cost, plan, 0.1).item(),
            printed(cost, uniform_plan, 0.1).item() + 1e-12,
        )
        self.assertTrue(torch.equal(plan.sum(1), row))
        self.assertTrue(torch.equal(plan.sum(0), col))
        self.assertFalse(plan.requires_grad)

        caps = transport_capabilities()
        self.assertEqual(caps["printed-positive"]["gradient_modes"], ("fixed-plan",))
        self.assertTrue(caps["standard-sinkhorn"]["supported"])
        require_transport_capability("standard-sinkhorn", "unrolled")
        require_transport_capability("printed-positive", "fixed-plan")
        with self.assertRaises(ValueError):
            require_transport_capability("printed-positive", "unrolled")
        with self.assertRaises(NotImplementedError):
            require_transport_capability("printed-positive-general", "fixed-plan")

    def test_literal_uniform_strict_rejection_and_no_fallback(self):
        cost3 = torch.zeros(3, 3, dtype=DT)
        approx = torch.tensor([1.0 / 3.0 + 1e-12, 1.0 / 3.0, 1.0 / 3.0], dtype=DT)
        exact = torch.full((3,), 1.0 / 3.0, dtype=DT)
        with self.assertRaises(ValueError):
            literal_uniform_assignment(cost3, approx, exact, 0.1)
        with self.assertRaises(ValueError):
            literal_uniform_assignment(torch.zeros(3, 4, dtype=DT), exact, exact, 0.1)

        nonuniform = torch.tensor([0.5, 0.3, 0.2], dtype=DT)
        with self.assertRaises(ValueError):
            literal_uniform_assignment(cost3, nonuniform, nonuniform, 0.1)
        with self.assertRaises(NotImplementedError):
            printed_positive_transport(cost3, nonuniform, nonuniform, 0.1)
        with self.assertRaises(NotImplementedError):
            exact_literal_transport(torch.zeros(16, 16, dtype=DT), torch.full((16,), 1 / 16, dtype=DT), torch.full((16,), 1 / 16, dtype=DT), 0.1)

    def test_sinkhorn_marginals_float32_dtype_aware_and_postcast(self):
        cost64 = torch.tensor([[0.2, -0.1], [0.4, 0.7]], dtype=DT)
        row64 = unit2(0.6)
        col64 = unit2(0.35)
        plan64 = log_sinkhorn(cost64, row64, col64, 0.2, max_iter=2000, tol=1e-10)
        self.assertEqual(plan64.dtype, DT)
        self.assertLess((plan64.sum(1) - row64).abs().sum().item(), 1e-9)
        self.assertLess((plan64.sum(0) - col64).abs().sum().item(), 1e-9)

        # Actual float32 totals are used unchanged; no renormalization.
        row32 = torch.tensor([0.4, 0.6000005], dtype=torch.float32)
        col32 = torch.tensor([0.3, 0.7000005], dtype=torch.float32)
        cost32 = cost64.to(torch.float32)
        plan32 = log_sinkhorn(cost32, row32, col32, 0.2, max_iter=3000, tol=1e-6)
        self.assertEqual(plan32.dtype, torch.float32)
        self.assertLess(
            (plan32.to(DT).sum(1) - row32.to(DT)).abs().sum().item(), 1e-6
        )
        self.assertLess(
            (plan32.to(DT).sum(0) - col32.to(DT)).abs().sum().item(), 1e-6
        )
        # float32 cannot honestly satisfy the float64-strict gate.
        with self.assertRaises(RuntimeError):
            log_sinkhorn(cost32, row32, col32, 0.2, max_iter=3000, tol=1e-10)

    def test_sinkhorn_cost_vjp_and_cap(self):
        torch.manual_seed(3)
        cost = torch.randn(3, 3, dtype=DT, requires_grad=True)
        row = torch.tensor([0.2, 0.3, 0.5], dtype=DT)
        col = torch.tensor([0.4, 0.35, 0.25], dtype=DT)
        weights = torch.randn(3, 3, dtype=DT)
        plan = log_sinkhorn(cost, row, col, 0.3, max_iter=4000, tol=1e-12)
        (plan * weights).sum().backward()
        analytic = cost.grad.detach().clone()
        fd = torch.zeros_like(analytic)
        eps = 1e-6
        with torch.no_grad():
            for i in range(3):
                for j in range(3):
                    cp = cost.detach().clone()
                    cm = cost.detach().clone()
                    cp[i, j] += eps
                    cm[i, j] -= eps
                    lp = (log_sinkhorn(cp, row, col, 0.3, max_iter=4000, tol=1e-12) * weights).sum()
                    lm = (log_sinkhorn(cm, row, col, 0.3, max_iter=4000, tol=1e-12) * weights).sum()
                    fd[i, j] = (lp - lm) / (2 * eps)
        torch.testing.assert_close(analytic, fd, rtol=1e-4, atol=1e-6)
        with self.assertRaises(RuntimeError):
            log_sinkhorn(cost.detach(), row, col, 0.01, max_iter=1, tol=1e-14)

    def test_sinkhorn_strict_marginals_and_hooks(self):
        cost = torch.zeros(2, 2, dtype=DT)
        with self.assertRaises(ValueError):
            log_sinkhorn(cost, torch.tensor([0.0, 1.0], dtype=DT), unit2(0.5), 0.1)
        with self.assertRaises(ValueError):
            log_sinkhorn(cost, torch.tensor([0.6, 0.6], dtype=DT), unit2(0.5), 0.1)
        with self.assertRaises(ValueError):
            log_sinkhorn(cost, torch.tensor([float("nan"), 1.0], dtype=DT), unit2(0.5), 0.1)

        plan = torch.tensor([[0.4, 0.1], [0.1, 0.4]], dtype=DT, requires_grad=True)
        self.assertIs(transport_identity(plan), plan)
        fixed = transport_fixed_detach(plan)
        self.assertFalse(fixed.requires_grad)
        self.assertTrue(torch.equal(fixed, plan.detach()))


if __name__ == "__main__":
    unittest.main()
