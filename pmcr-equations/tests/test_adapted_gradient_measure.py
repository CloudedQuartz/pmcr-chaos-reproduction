"""CPU-only tests for exploratory adapted-PCM gradient calibration.

No model, weights, episode data, optimizer, GPU, clinical material or RNG is
used.  The experiment directory is deliberately not a Python package, so the
measurement module is loaded by path.  Expected norms are computed with
independent ``torch.autograd.grad`` calls, not with the module under test.
"""

from __future__ import annotations

import importlib.util
import math
import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "experiments" / "adapted-pcm-v1" / "gradient_measure.py"
SPEC = importlib.util.spec_from_file_location(
    "adapted_gradient_measure_v1", MODULE_PATH
)
gradient_measure = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = gradient_measure
SPEC.loader.exec_module(gradient_measure)

DT = torch.float64


def _norm_from_gradients(gradients):
    """Independently sum squared gradients on CPU in float64."""

    total = torch.zeros((), dtype=DT, device="cpu")
    for gradient in gradients:
        if gradient is None:
            continue
        total = total + (
            gradient.detach().to(device="cpu", dtype=DT).square().sum(dtype=DT)
        )
    return float(torch.sqrt(total).item())


def _assert_close(test, got, expected, *, rel_tol=1e-14, abs_tol=1e-14):
    test.assertTrue(
        math.isclose(got, expected, rel_tol=rel_tol, abs_tol=abs_tol),
        f"{got!r} != {expected!r}",
    )


class SeparateGradientNormsTests(unittest.TestCase):
    def test_separate_norms_match_direct_gradients_not_combined_sum(self):
        p = torch.tensor([1.5, -2.0], dtype=DT, requires_grad=True)
        q = torch.tensor([0.5, 3.0], dtype=DT, requires_grad=True)
        seg = p.square().sum() + 2.0 * q.square().sum()
        pcm = 4.0 * p.square().sum() + 9.0 * q.square().sum()

        seg_gradients = torch.autograd.grad(seg, (p, q), retain_graph=True)
        pcm_gradients = torch.autograd.grad(pcm, (p, q), retain_graph=True)
        seg_norm = _norm_from_gradients(seg_gradients)
        pcm_norm = _norm_from_gradients(pcm_gradients)
        self.assertGreater(seg_norm, 0.0)
        self.assertGreater(pcm_norm, 0.0)

        # A single call with both outputs returns the gradient of their sum.
        # This is deliberately NOT the measurement used by the module.
        combined_gradients = torch.autograd.grad(
            [seg, pcm], (p, q), retain_graph=True
        )
        combined_norm = _norm_from_gradients(combined_gradients)
        torch.testing.assert_close(
            combined_gradients[0], seg_gradients[0] + pcm_gradients[0]
        )
        torch.testing.assert_close(
            combined_gradients[1], seg_gradients[1] + pcm_gradients[1]
        )
        self.assertFalse(
            math.isclose(combined_norm, seg_norm, rel_tol=1e-12, abs_tol=1e-12)
        )
        self.assertFalse(
            math.isclose(combined_norm, pcm_norm, rel_tol=1e-12, abs_tol=1e-12)
        )

        got_seg, got_pcm = gradient_measure.separate_gradient_norms(
            seg, pcm, (p, q), retain_graph=True
        )
        _assert_close(self, got_seg, seg_norm)
        _assert_close(self, got_pcm, pcm_norm)
        self.assertFalse(
            math.isclose(got_seg, combined_norm, rel_tol=1e-12, abs_tol=1e-12)
        )
        self.assertFalse(
            math.isclose(got_pcm, combined_norm, rel_tol=1e-12, abs_tol=1e-12)
        )
        self.assertIsNone(p.grad)
        self.assertIsNone(q.grad)

    def test_repeated_calls_are_deterministic_and_leave_grad_untouched(self):
        p = torch.tensor([1.25, -0.5], dtype=DT, requires_grad=True)
        q = torch.tensor([2.0], dtype=DT, requires_grad=True)
        existing = torch.tensor([123.0, -456.0], dtype=DT)
        p.grad = existing
        seg = (p.square().sum() + q.square().sum()).square()
        pcm = 3.0 * p.square().sum() + q.square().sum()

        first = gradient_measure.separate_gradient_norms(
            seg, pcm, (p, q), retain_graph=True
        )
        second = gradient_measure.separate_gradient_norms(
            seg, pcm, (p, q), retain_graph=True
        )
        self.assertEqual(first, second)
        self.assertIs(p.grad, existing)
        torch.testing.assert_close(p.grad, torch.tensor([123.0, -456.0], dtype=DT))
        self.assertIsNone(q.grad)

    def test_unused_branch_contributes_zero_but_all_unused_and_zero_fail(self):
        p = torch.tensor([1.0, -2.0], dtype=DT, requires_grad=True)
        q = torch.tensor([0.5, 3.0], dtype=DT, requires_grad=True)
        unused = torch.tensor([7.0], dtype=DT, requires_grad=True)
        seg = p.square().sum() + q.square().sum()
        pcm = 4.0 * p.square().sum()

        seg_gradients = torch.autograd.grad(
            seg, (p, q, unused), retain_graph=True, allow_unused=True
        )
        pcm_gradients = torch.autograd.grad(
            pcm, (p, q, unused), retain_graph=True, allow_unused=True
        )
        self.assertIsNone(seg_gradients[2])
        self.assertIsNone(pcm_gradients[1])
        self.assertIsNone(pcm_gradients[2])

        got_seg, got_pcm = gradient_measure.separate_gradient_norms(
            seg, pcm, (p, q, unused), retain_graph=True
        )
        _assert_close(self, got_seg, _norm_from_gradients(seg_gradients))
        _assert_close(self, got_pcm, _norm_from_gradients(pcm_gradients))
        self.assertIsNone(unused.grad)

        # A loss with no path to any supplied parameter is not a zero branch.
        parameter = torch.tensor([2.0], dtype=DT, requires_grad=True)
        source = torch.tensor([3.0], dtype=DT, requires_grad=True)
        unrelated_seg = source.square().sum()
        unrelated_pcm = 2.0 * source.square().sum()
        with self.assertRaises(ValueError):
            gradient_measure.separate_gradient_norms(
                unrelated_seg, unrelated_pcm, (parameter,), retain_graph=True
            )

        # A present-but-zero gradient branch produces a zero norm and is
        # rejected rather than silently normalized.
        for zero_side in ("seg", "pcm"):
            parameter = torch.tensor([3.0], dtype=DT, requires_grad=True)
            positive = parameter.square().sum() + 1.0
            zero = (parameter * 0.0).sum()
            if zero_side == "seg":
                seg, pcm = zero, positive
            else:
                seg, pcm = positive, zero
            with self.subTest(zero_side=zero_side), self.assertRaises(ValueError):
                gradient_measure.separate_gradient_norms(
                    seg, pcm, (parameter,), retain_graph=True
                )

    def test_nonfinite_losses_and_gradients_are_rejected(self):
        p = torch.tensor([0.0], dtype=DT, requires_grad=True)
        q = torch.tensor([2.0], dtype=DT, requires_grad=True)
        pcm = q.square().sum() + 1.0

        nan_loss = p.sum() * torch.tensor(float("nan"), dtype=DT)
        self.assertTrue(nan_loss.requires_grad)
        with self.assertRaises(ValueError):
            gradient_measure.separate_gradient_norms(
                nan_loss, pcm, (p, q), retain_graph=True
            )

        inf_loss = p.sum() + torch.tensor(float("inf"), dtype=DT)
        self.assertTrue(inf_loss.requires_grad)
        with self.assertRaises(ValueError):
            gradient_measure.separate_gradient_norms(
                inf_loss, pcm, (p, q), retain_graph=True
            )

        # sqrt(0) is a finite loss with an infinite derivative at the boundary.
        boundary_loss = torch.sqrt(p).sum()
        self.assertTrue(bool(torch.isfinite(boundary_loss)))
        with self.assertRaises(ValueError):
            gradient_measure.separate_gradient_norms(
                boundary_loss, pcm, (p, q), retain_graph=True
            )

        # A finite gradient whose float64 square overflows is rejected too.
        tiny_parameter = torch.tensor([1e-200], dtype=DT, requires_grad=True)
        huge_gradient_loss = torch.log(tiny_parameter).sum()
        self.assertTrue(bool(torch.isfinite(huge_gradient_loss)))
        with self.assertRaises(ValueError):
            gradient_measure.separate_gradient_norms(
                huge_gradient_loss, pcm, (tiny_parameter, q), retain_graph=True
            )

    def test_retain_graph_contract_for_later_backward(self):
        def build_shared_graph():
            parameter = torch.tensor([1.5, -2.0], dtype=DT, requires_grad=True)
            base = parameter.square().sum()
            return parameter, base, 3.0 * base

        parameter, seg, pcm = build_shared_graph()
        gradient_measure.separate_gradient_norms(
            seg, pcm, (parameter,), retain_graph=True
        )
        self.assertIsNone(parameter.grad)
        seg.backward()
        torch.testing.assert_close(parameter.grad, 2.0 * parameter.detach())

        parameter, seg, pcm = build_shared_graph()
        gradient_measure.separate_gradient_norms(
            seg, pcm, (parameter,), retain_graph=False
        )
        self.assertIsNone(parameter.grad)
        with self.assertRaises(RuntimeError):
            seg.backward()

        # Norm validation happens after both gradient calls, so a rejected
        # norm does not leave a shared graph retained when the flag is false.
        parameter, seg, pcm = build_shared_graph()
        zero_seg = (parameter * 0.0).sum()
        with self.assertRaises(ValueError):
            gradient_measure.separate_gradient_norms(
                zero_seg, pcm, (parameter,), retain_graph=False
            )
        with self.assertRaises(RuntimeError):
            seg.backward()

    def test_malformed_parameters_and_losses_fail_closed(self):
        p = torch.tensor([1.0, 2.0], dtype=DT, requires_grad=True)
        q = torch.tensor([3.0], dtype=DT, requires_grad=True)
        seg = p.square().sum()
        pcm = q.square().sum()

        bad_parameter_cases = (
            (),
            [p, q],
            (p, p),
            (p, object()),
            (p, torch.tensor([1.0], dtype=DT)),
        )
        for parameters in bad_parameter_cases:
            with self.subTest(parameters=parameters), self.assertRaises(ValueError):
                gradient_measure.separate_gradient_norms(seg, pcm, parameters)

        for loss in (
            p.square(),
            p[:1].square(),
            torch.tensor(1.0, dtype=DT),
            torch.tensor(1.0, dtype=DT, requires_grad=True),
            1.0,
        ):
            with self.subTest(loss_type=type(loss).__name__), self.assertRaises(
                ValueError
            ):
                gradient_measure.separate_gradient_norms(
                    loss, pcm, (p, q), retain_graph=True
                )


class AggregateOverSixTests(unittest.TestCase):
    def test_exact_six_formula_and_no_hidden_epsilon_or_clipping(self):
        pairs = (
            (3.0, 1.0),
            (4.0, 2.0),
            (0.0, 3.0),
            (1.0, 4.0),
            (2.0, 0.0),
            (5.0, 5.0),
        )
        seg_squares = sum(seg * seg for seg, _ in pairs)
        pcm_squares = sum(pcm * pcm for _, pcm in pairs)
        expected = 0.5 * math.sqrt(seg_squares / pcm_squares)
        got = gradient_measure.aggregate_over_six(pairs)
        self.assertIsInstance(got, float)
        _assert_close(self, got, expected)

        # All-zero numerator yields exactly zero; no epsilon floor is added.
        self.assertEqual(
            gradient_measure.aggregate_over_six(((0.0, 1.0),) * 6), 0.0
        )

        # A tiny but valid denominator is used directly, not clamped.
        tiny = tuple((1.0, 1e-150) for _ in range(6))
        tiny_expected = 0.5 * math.sqrt(6.0 / (6.0 * (1e-150**2)))
        _assert_close(
            self,
            gradient_measure.aggregate_over_six(tiny),
            tiny_expected,
        )

    def test_exactly_six_and_finite_nonnegative_validation(self):
        pairs = ((1.0, 1.0),) * 6
        bad_cases = (
            pairs[:5],
            pairs + ((1.0, 1.0),),
            pairs[:5] + ((-0.1, 1.0),),
            pairs[:5] + ((1.0, -0.1),),
            pairs[:5] + ((float("nan"), 1.0),),
            pairs[:5] + ((1.0, float("inf")),),
            pairs[:5] + ((1.0,),),
            pairs[:5] + ((1.0, 1.0, 1.0),),
            pairs[:5] + (("x", 1.0),),
            pairs[:5] + ((True, 1.0),),
            ((0.0, 0.0),) * 6,
            ((1e200, 1.0),) * 6,
            None,
            3.0,
            "abcdef",
        )
        for bad in bad_cases:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                gradient_measure.aggregate_over_six(bad)

    def test_module_predeclares_exploratory_status(self):
        text = (gradient_measure.__doc__ or "").lower()
        self.assertIn("exploratory calibration target only", text)
        self.assertIn("not paper fidelity", text)
        self.assertIn("not a performance guarantee", text)


if __name__ == "__main__":
    unittest.main()
