"""CPU-only tests for the explicit adapted PMCR loss (not Eq.9).

No GPU, model weights, clinical data, training loop or hyperparameter tuning is
used.  The experiment directory is deliberately not a Python package, so the
loss module is loaded by path.  No library function is monkeypatched.
"""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

MODULE_PATH = ROOT / "experiments" / "adapted-pcm-v1" / "adapted_pcm_loss.py"
SPEC = importlib.util.spec_from_file_location("adapted_pcm_loss_v1", MODULE_PATH)
adapted = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = adapted
SPEC.loader.exec_module(adapted)

from equation_pmcr.pcm import (  # noqa: E402
    PaperPCM,
    softmax_dot_mean,
    torch_default_head_initializer,
)
from equation_pmcr.transport import (  # noqa: E402
    log_sinkhorn,
    transport_fixed_detach,
    transport_identity,
)

DT = torch.float64


def _output(mb, transport_loss, reference):
    return {
        "mb": mb,
        "reference": reference,
        "diagnostics": {"transport_loss": transport_loss},
    }


def _paper_pcm(transport_for_loss, scale):
    def solver(cost, row, col, mu):
        return torch.outer(row, col) * scale

    return PaperPCM(
        channels=4,
        prototypes=3,
        heads=1,
        mu=0.1,
        normalizer=softmax_dot_mean,
        head_initializer=torch_default_head_initializer,
        svd_fn=torch.linalg.svd,
        transport_solver=solver,
        transport_for_loss=transport_for_loss,
    ).double()


def _data(seed):
    generator = torch.Generator().manual_seed(seed)
    support = torch.randn(4, 3, 2, dtype=DT, generator=generator).requires_grad_(True)
    query = torch.randn(4, 2, 3, dtype=DT, generator=generator).requires_grad_(True)
    mask = torch.zeros(3, 2, dtype=torch.bool)
    mask[0, 0] = True
    mask[1, 0] = True
    mask[2, 1] = True
    return support, query, mask


class AdaptedPCMLossTests(unittest.TestCase):
    def test_manual_formula_scale_invariance_and_departure_from_eq9(self):
        torch.manual_seed(4)
        # Non-square on purpose: the scalar formula is shape-agnostic.
        matched = 25.0 * torch.randn(2, 3, dtype=DT)
        reference = 0.1 * torch.randn(2, 3, dtype=DT)
        transport = torch.ones_like(matched)

        got = adapted.adapted_pcm_loss(_output(matched, transport, reference))
        matched_unit = matched / matched.abs().sum()
        reference_unit = reference / reference.abs().sum()
        manual = (matched_unit - reference_unit).square().sum()
        torch.testing.assert_close(got, manual, rtol=1e-12, atol=1e-12)
        self.assertEqual(got.ndim, 0)
        self.assertEqual(got.dtype, DT)

        frobenius = torch.linalg.matrix_norm(matched_unit - reference_unit, ord="fro")
        torch.testing.assert_close(got, frobenius**2, rtol=1e-12, atol=1e-12)

        # Positive factors on each operand independently leave each normalized
        # operand unchanged. A common negative factor preserves the loss.
        rescaled = adapted.abs_l1_normalized_squared_frobenius(
            3.5 * matched, 0.2 * reference
        )
        torch.testing.assert_close(rescaled, got, rtol=1e-12, atol=1e-12)
        negated = adapted.abs_l1_normalized_squared_frobenius(
            -2.0 * matched, -2.0 * reference
        )
        torch.testing.assert_close(negated, got, rtol=1e-12, atol=1e-12)

        # Exact departure from Eq.9: the raw squared-Frobenius sum is not this
        # mass-normalized quantity.
        raw_eq9 = (matched - reference).square().sum()
        self.assertFalse(torch.allclose(got, raw_eq9))

    def test_gradcheck_and_live_versus_fixed_plan_gradients(self):
        torch.manual_seed(5)
        mb = torch.randn(2, 3, dtype=DT, requires_grad=True)
        transport_loss = torch.rand(2, 3, dtype=DT, requires_grad=True) + 0.5
        reference = torch.randn(2, 3, dtype=DT, requires_grad=True)

        def loss_fn(m, t, r):
            return adapted.adapted_pcm_loss(_output(m, t, r))

        self.assertTrue(
            torch.autograd.gradcheck(
                loss_fn,
                (mb, transport_loss, reference),
                eps=1e-6,
                atol=1e-4,
                rtol=1e-3,
            )
        )

        loss = loss_fn(mb, transport_loss, reference)
        self.assertTrue(loss.requires_grad)
        grads = torch.autograd.grad(loss, (mb, transport_loss, reference))
        for grad in grads:
            self.assertTrue(bool(torch.isfinite(grad).all()))
            self.assertGreater(grad.abs().sum().item(), 0.0)

        # Fixed-plan semantics: the detached transport operand receives no
        # gradient, while the live mb path still does.
        fixed_transport = transport_loss.detach()
        fixed_loss = loss_fn(mb, fixed_transport, reference)
        self.assertTrue(fixed_loss.requires_grad)
        self.assertFalse(fixed_transport.requires_grad)
        mb_grad, reference_grad = torch.autograd.grad(
            fixed_loss, (mb, reference)
        )
        self.assertTrue(bool(torch.isfinite(mb_grad).all()))
        self.assertGreater(mb_grad.abs().sum().item(), 0.0)
        self.assertTrue(bool(torch.isfinite(reference_grad).all()))
        self.assertIsNone(fixed_transport.grad)

        # If both operands are fixed, the adapted loss is a constant.
        all_fixed = adapted.adapted_pcm_loss(
            _output(mb.detach(), fixed_transport, reference.detach())
        )
        self.assertFalse(all_fixed.requires_grad)

    def test_actual_paperpcm_live_transport_keeps_gradient_path(self):
        torch.manual_seed(6)
        scale = torch.tensor(1.0, dtype=DT, requires_grad=True)
        module = _paper_pcm(transport_identity, scale)
        support, query, mask = _data(seed=12)

        out = module(support, query, mask)
        diagnostics = out["diagnostics"]
        self.assertEqual(tuple(out["mb"].shape), (3, 3))
        self.assertEqual(tuple(out["reference"].shape), (3, 3))
        self.assertEqual(tuple(diagnostics["transport_loss"].shape), (3, 3))
        self.assertTrue(diagnostics["transport_loss"].requires_grad)

        loss = adapted.adapted_pcm_loss(out)
        matched = out["mb"] * diagnostics["transport_loss"]
        manual = (
            matched / matched.abs().sum()
            - out["reference"] / out["reference"].abs().sum()
        ).square().sum()
        torch.testing.assert_close(loss, manual, rtol=1e-12, atol=1e-12)

        grads = torch.autograd.grad(
            loss,
            (out["mb"], diagnostics["transport_loss"], out["reference"]),
            retain_graph=True,
        )
        for grad in grads:
            self.assertTrue(bool(torch.isfinite(grad).all()))
            self.assertGreater(grad.abs().sum().item(), 0.0)

        # A positive global plan scale cancels under live L1 normalization.
        # Test a shape-changing plan perturbation instead, using an independent
        # central difference to verify a meaningful transport derivative.
        plan = diagnostics["transport_loss"].detach()
        direction = grads[1].detach()
        direction = direction / direction.abs().max()
        h = 1e-6
        positive = adapted.adapted_pcm_loss(_output(out["mb"].detach(), plan + h * direction, out["reference"].detach()))
        negative = adapted.adapted_pcm_loss(_output(out["mb"].detach(), plan - h * direction, out["reference"].detach()))
        directional = (grads[1] * direction).sum()
        self.assertGreater(directional.abs().item(), 1e-10)
        torch.testing.assert_close((positive - negative) / (2 * h), directional, rtol=1e-5, atol=1e-8)

        loss.backward()
        self.assertIsNotNone(scale.grad)
        self.assertLess(scale.grad.abs().item(), 1e-10)
        self.assertTrue(bool(torch.isfinite(support.grad).all()))
        self.assertTrue(bool(torch.isfinite(query.grad).all()))

    def test_actual_paperpcm_fixed_transport_blocks_transport_gradient(self):
        torch.manual_seed(7)
        scale = torch.tensor(1.0, dtype=DT, requires_grad=True)
        module = _paper_pcm(transport_fixed_detach, scale)
        support, query, mask = _data(seed=13)

        out = module(support, query, mask)
        diagnostics = out["diagnostics"]
        self.assertTrue(out["transport"].requires_grad)
        self.assertFalse(diagnostics["transport_loss"].requires_grad)

        loss = adapted.adapted_pcm_loss(out)
        self.assertTrue(loss.requires_grad)
        mb_grad, = torch.autograd.grad(loss, out["mb"], retain_graph=True)
        self.assertTrue(bool(torch.isfinite(mb_grad).all()))
        self.assertGreater(mb_grad.abs().sum().item(), 0.0)
        with self.assertRaises(RuntimeError):
            torch.autograd.grad(loss, diagnostics["transport_loss"])

        loss.backward()
        self.assertIsNone(scale.grad)
        self.assertTrue(bool(torch.isfinite(support.grad).all()))
        self.assertTrue(bool(torch.isfinite(query.grad).all()))

    def test_actual_paperpcm_standard_sinkhorn_track_is_finite(self):
        def solver(cost, row, col, mu):
            return log_sinkhorn(cost, row, col, mu, max_iter=2000, tol=1e-10)

        torch.manual_seed(8)
        module = PaperPCM(
            channels=4,
            prototypes=3,
            heads=1,
            mu=0.1,
            normalizer=softmax_dot_mean,
            head_initializer=torch_default_head_initializer,
            svd_fn=torch.linalg.svd,
            transport_solver=solver,
            transport_for_loss=transport_identity,
        ).double()
        support, query, mask = _data(seed=14)
        out = module(support, query, mask)
        self.assertTrue(out["diagnostics"]["transport_loss"].requires_grad)

        loss = adapted.adapted_pcm_loss(out)
        self.assertTrue(bool(torch.isfinite(loss)))
        self.assertTrue(loss.requires_grad)
        loss.backward()
        self.assertTrue(bool(torch.isfinite(support.grad).all()))
        self.assertTrue(bool(torch.isfinite(query.grad).all()))

    def test_missing_nonfinite_zero_and_malformed_inputs_fail_closed(self):
        good_mb = torch.rand(2, 2, dtype=DT) + 0.5
        good_transport = torch.rand(2, 2, dtype=DT) + 0.5
        good_reference = torch.randn(2, 2, dtype=DT)

        for key in ("mb", "reference", "diagnostics"):
            payload = _output(good_mb, good_transport, good_reference)
            del payload[key]
            with self.assertRaises(ValueError):
                adapted.adapted_pcm_loss(payload)

        payload = _output(good_mb, good_transport, good_reference)
        payload["diagnostics"] = None
        with self.assertRaises(ValueError):
            adapted.adapted_pcm_loss(payload)

        payload = _output(good_mb, good_transport, good_reference)
        del payload["diagnostics"]["transport_loss"]
        with self.assertRaises(ValueError):
            adapted.adapted_pcm_loss(payload)

        for key in ("mb", "transport", "reference"):
            for bad in (float("nan"), float("inf"), -float("inf")):
                mb = good_mb.clone()
                transport = good_transport.clone()
                reference = good_reference.clone()
                if key == "mb":
                    mb[0, 0] = bad
                elif key == "transport":
                    transport[0, 0] = bad
                else:
                    reference[0, 0] = bad
                with self.assertRaises(ValueError):
                    adapted.adapted_pcm_loss(_output(mb, transport, reference))

        zero = torch.zeros(2, 2, dtype=DT)
        with self.assertRaises(ValueError):
            adapted.adapted_pcm_loss(_output(zero, good_transport, good_reference))
        with self.assertRaises(ValueError):
            adapted.adapted_pcm_loss(_output(good_mb, zero, good_reference))
        with self.assertRaises(ValueError):
            adapted.adapted_pcm_loss(_output(good_mb, good_transport, zero))

        # Finite entries whose absolute-L1 sum overflows float32: a non-finite
        # mass is rejected, not repaired.
        huge = torch.full((1, 2), 3e38, dtype=torch.float32)
        ones = torch.ones_like(huge)
        self.assertTrue(bool(torch.isfinite(huge).all()))
        self.assertFalse(bool(torch.isfinite(huge.abs().sum())))
        with self.assertRaises(ValueError):
            adapted.adapted_pcm_loss(_output(huge, ones, ones))
        with self.assertRaises(ValueError):
            adapted.adapted_pcm_loss(_output(ones, ones, huge))

        # Broadcasting between mb and transport_loss is rejected rather than
        # silently producing a wider matched matrix.
        with self.assertRaises(ValueError):
            adapted.adapted_pcm_loss(
                _output(
                    torch.ones(2, 1, dtype=DT),
                    torch.ones(1, 2, dtype=DT),
                    torch.ones(2, 2, dtype=DT),
                )
            )
        with self.assertRaises(ValueError):
            adapted.adapted_pcm_loss(
                _output(
                    torch.ones(2, 2, dtype=DT),
                    torch.ones(2, 2, dtype=DT),
                    torch.ones(3, 2, dtype=DT),
                )
            )
        with self.assertRaises(ValueError):
            adapted.adapted_pcm_loss(
                _output(
                    torch.ones(2, 2, dtype=DT),
                    torch.ones(2, 2, dtype=torch.float32),
                    torch.ones(2, 2, dtype=DT),
                )
            )
        with self.assertRaises(ValueError):
            adapted.adapted_pcm_loss(
                _output(
                    torch.ones(2, 2, dtype=DT),
                    torch.ones(2, 2, dtype=DT),
                    torch.ones(4, dtype=DT),
                )
            )
        with self.assertRaises(ValueError):
            adapted.adapted_pcm_loss(
                _output(
                    torch.ones(2, 2, dtype=torch.int64),
                    torch.ones(2, 2, dtype=DT),
                    torch.ones(2, 2, dtype=DT),
                )
            )
        with self.assertRaises(ValueError):
            adapted.adapted_pcm_loss(
                _output(
                    torch.empty(0, 2, dtype=DT),
                    torch.empty(0, 2, dtype=DT),
                    torch.empty(0, 2, dtype=DT),
                )
            )
        with self.assertRaises(ValueError):
            adapted.adapted_pcm_loss("not a mapping")

        # The non-finite-loss guard is exercised directly.  For validated
        # finite operands with positive L1 mass, ||a-b||_F^2 <= ||a-b||_1^2
        # <= 4, so ordinary tensor inputs cannot reach this defensive branch.
        with self.assertRaises(ValueError):
            adapted._require_finite(
                "adapted PCM loss", torch.tensor(float("nan"), dtype=DT)
            )


if __name__ == "__main__":
    unittest.main()
