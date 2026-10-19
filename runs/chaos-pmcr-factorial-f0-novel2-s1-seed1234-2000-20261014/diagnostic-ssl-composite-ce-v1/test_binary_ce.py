"""CPU-only equivalence, gradient and negative-control tests for the canonical
weighted/ignored binary categorical objective candidate.

The suite imports no production code and never touches an accelerator, a model,
an optimizer or training data.  It uses ``torch.autograd.grad`` plus CPU
``gradcheck``/``gradgradcheck`` only.  Running the file directly with
``SSL_CE_REPORT`` set additionally writes the exclusive CPU report JSON that
pins the motivating production sources and the test results; running it through
``python -m unittest <file>`` only executes the tests.
"""
from __future__ import annotations

import ast
import hashlib
import io
import json
import os
import sys
import time
import unittest
from pathlib import Path

import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))

from binary_ce import composite_binary_cross_entropy as ce  # noqa: E402

MEASUREMENTS: dict[str, float] = {}

PRODUCTION_SITES = (
    ("pmcr/reproduction/model.py", "ssl_loss", "ssl_query_weighted_ce"),
    ("pmcr/reproduction/model.py", "SSLALPNet.alignment_loss", "ssl_alignment_ignored_ce"),
    ("pmcr/reproduction/train.py", "SSLController._query_ce", "ssl_logging_query_ce"),
)
PRODUCTION_FILES = (
    "pmcr/reproduction/model.py",
    "pmcr/reproduction/train.py",
    "pmcr/reproduction/losses.py",
)


def native(logits, target, weight=None, ignore_index=None):
    """Native CPU categorical CE oracle; never used by the candidate helper."""
    if ignore_index is None:
        return F.cross_entropy(logits, target, weight=weight)
    return F.cross_entropy(logits, target, weight=weight, ignore_index=ignore_index)


def oracle(logits, target, weight=None, ignore_index=None):
    """Independent two-class logaddexp/one-hot oracle over the actual inputs."""
    if ignore_index is None:
        valid = torch.ones(target.shape, dtype=torch.bool, device=logits.device)
    else:
        valid = target != ignore_index
    delta = logits[:, 1] - logits[:, 0]
    zero = logits.new_zeros(())
    log_background = -torch.logaddexp(zero, delta)
    log_foreground = -torch.logaddexp(zero, -delta)
    onehot_background = (target == 0) & valid
    onehot_foreground = (target == 1) & valid
    selected_log_probability = torch.where(
        onehot_background, log_background, torch.where(onehot_foreground, log_foreground, zero)
    )
    if weight is None:
        selected_weights = valid.to(logits.dtype)
    else:
        selected_weights = torch.where(
            onehot_background, weight[0], torch.where(onehot_foreground, weight[1], zero)
        )
    return -(selected_log_probability * selected_weights).sum() / selected_weights.sum()


def relative_l2(actual, expected):
    difference = (actual.double() - expected.double()).flatten()
    denominator = expected.double().flatten().norm()
    if float(denominator) == 0.0:
        return float(difference.norm())
    return float(difference.norm() / denominator)


def _cases(dtype):
    generator = torch.Generator().manual_seed(20261019)
    random_logits = torch.randn(1, 2, 4, 5, generator=generator, dtype=dtype)
    random_target = torch.randint(0, 2, (1, 4, 5), generator=generator)
    ignored_target = random_target.clone()
    ignored_target[0, 0, 0] = 255
    ignored_target[0, 2, 3] = 255
    extreme_logits = torch.zeros(1, 2, 1, 4, dtype=dtype)
    extreme_logits[0, 0] = torch.tensor([10000.0, -10000.0, 0.0, 0.5], dtype=dtype)
    extreme_logits[0, 1] = torch.tensor([-10000.0, 10000.0, 0.0, -0.5], dtype=dtype)
    extreme_target = torch.tensor([[[255, 255, 0, 1]]])
    confident_logits = torch.tensor(
        [[[[-50.0, 50.0], [50.0, -50.0]], [[50.0, -50.0], [-50.0, 50.0]]]], dtype=dtype
    )
    confident_target = torch.tensor([[[0, 0], [1, 1]]])
    near_ties_logits = torch.tensor(
        [[[[0.0, 1e-6], [0.0, 0.0]], [[0.0, -1e-6], [0.0, 0.0]]]], dtype=dtype
    )
    near_ties_target = torch.tensor([[[0, 1], [1, 0]]])
    tied_logits = torch.zeros(1, 2, 1, 2, dtype=dtype)
    tied_target = torch.tensor([[[0, 1]]])
    return [
        {"name": "weighted_mixed", "logits": random_logits, "target": random_target,
         "weight": torch.tensor([0.05, 1.0], dtype=dtype), "ignore_index": None},
        {"name": "weighted_all_background", "logits": random_logits,
         "target": torch.zeros_like(random_target),
         "weight": torch.tensor([0.05, 1.0], dtype=dtype), "ignore_index": None},
        {"name": "weighted_all_foreground", "logits": random_logits,
         "target": torch.ones_like(random_target),
         "weight": torch.tensor([0.05, 1.0], dtype=dtype), "ignore_index": None},
        {"name": "weighted_unequal_norm", "logits": random_logits, "target": random_target,
         "weight": torch.tensor([0.03, 1.7], dtype=dtype), "ignore_index": None},
        {"name": "weighted_reversed", "logits": random_logits, "target": random_target,
         "weight": torch.tensor([1.0, 0.05], dtype=dtype), "ignore_index": None},
        {"name": "unweighted_ignore_mixed", "logits": random_logits, "target": ignored_target,
         "weight": None, "ignore_index": 255},
        {"name": "unweighted_ignore_none_present", "logits": random_logits, "target": random_target,
         "weight": None, "ignore_index": 255},
        {"name": "unweighted_no_ignore", "logits": random_logits, "target": random_target,
         "weight": None, "ignore_index": None},
        {"name": "weighted_ignore_mixed", "logits": random_logits, "target": ignored_target,
         "weight": torch.tensor([0.05, 1.0], dtype=dtype), "ignore_index": 255},
        {"name": "offset_1e4_unweighted", "logits": random_logits + 10000.0,
         "target": random_target, "weight": None, "ignore_index": None},
        {"name": "offset_1e4_weighted", "logits": random_logits + 10000.0,
         "target": random_target, "weight": torch.tensor([0.05, 1.0], dtype=dtype),
         "ignore_index": None},
        {"name": "confident_wrong_unweighted", "logits": confident_logits,
         "target": confident_target, "weight": None, "ignore_index": None},
        {"name": "confident_wrong_weighted", "logits": confident_logits,
         "target": confident_target, "weight": torch.tensor([0.05, 1.0], dtype=dtype),
         "ignore_index": None},
        {"name": "near_ties_unweighted", "logits": near_ties_logits, "target": near_ties_target,
         "weight": None, "ignore_index": None},
        {"name": "near_ties_weighted", "logits": near_ties_logits, "target": near_ties_target,
         "weight": torch.tensor([0.05, 1.0], dtype=dtype), "ignore_index": None},
        {"name": "exactly_tied_unweighted", "logits": tied_logits, "target": tied_target,
         "weight": None, "ignore_index": None},
        {"name": "extreme_ignored_unweighted", "logits": extreme_logits, "target": extreme_target,
         "weight": None, "ignore_index": 255},
        {"name": "extreme_ignored_weighted", "logits": extreme_logits, "target": extreme_target,
         "weight": torch.tensor([0.05, 1.0], dtype=dtype), "ignore_index": 255},
    ]


class CompositeBinaryCETests(unittest.TestCase):
    def _check_f64(self, case):
        logits = case["logits"].detach().clone().requires_grad_()
        target = case["target"]
        weight = case["weight"]
        ignore = case["ignore_index"]
        logits_before = logits.detach().clone()
        target_before = target.clone()
        value = ce(logits, target, weight=weight, ignore_index=ignore)
        native_value = native(logits, target, weight=weight, ignore_index=ignore)
        oracle_value = oracle(logits, target, weight=weight, ignore_index=ignore)
        self.assertEqual(value.shape, ())
        self.assertEqual(value.dtype, logits.dtype)
        self.assertEqual(value.device, logits.device)
        torch.testing.assert_close(value, native_value, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(value, oracle_value, rtol=1e-12, atol=1e-12)
        gradient = torch.autograd.grad(value, logits)[0]
        native_gradient = torch.autograd.grad(native_value, logits, retain_graph=True)[0]
        oracle_gradient = torch.autograd.grad(oracle_value, logits, retain_graph=True)[0]
        torch.testing.assert_close(gradient, native_gradient, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(gradient, oracle_gradient, rtol=1e-12, atol=1e-12)
        if ignore is not None:
            ignored = target == ignore
            self.assertEqual(int(torch.count_nonzero(gradient[:, 0][ignored]).item()), 0)
            self.assertEqual(int(torch.count_nonzero(gradient[:, 1][ignored]).item()), 0)
        self.assertTrue(torch.equal(logits.detach(), logits_before))
        self.assertTrue(torch.equal(target, target_before))
        self.assertIsNone(logits.grad)
        return value, oracle_value, gradient, oracle_gradient

    def _check_f32(self, case):
        logits = case["logits"].detach().clone().requires_grad_()
        target = case["target"]
        weight = case["weight"]
        ignore = case["ignore_index"]
        value = ce(logits, target, weight=weight, ignore_index=ignore)
        native_value = native(logits, target, weight=weight, ignore_index=ignore)
        gradient = torch.autograd.grad(value, logits)[0]
        native_gradient = torch.autograd.grad(native_value, logits, retain_graph=True)[0]
        reference = logits.detach().double().requires_grad_()
        reference_weight = None if weight is None else weight.double()
        oracle_value = oracle(reference, target, weight=reference_weight, ignore_index=ignore)
        oracle_gradient = torch.autograd.grad(oracle_value, reference)[0]
        torch.testing.assert_close(value.double(), native_value.double(), rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(value.double(), oracle_value, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(gradient, native_gradient, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(gradient.double(), oracle_gradient, rtol=1e-5, atol=1e-6)
        self.assertLessEqual(relative_l2(gradient, oracle_gradient), 1e-6)
        if ignore is not None:
            ignored = target == ignore
            self.assertEqual(int(torch.count_nonzero(gradient[:, 0][ignored]).item()), 0)
            self.assertEqual(int(torch.count_nonzero(gradient[:, 1][ignored]).item()), 0)
        self.assertIsNone(logits.grad)
        return value, oracle_value, gradient, oracle_gradient

    def test_float64_matches_native_and_independent_oracle(self):
        max_value_error = 0.0
        max_gradient_error = 0.0
        for case in _cases(torch.float64):
            with self.subTest(case=case["name"]):
                value, oracle_value, gradient, oracle_gradient = self._check_f64(case)
                max_value_error = max(max_value_error, float((value - oracle_value).abs().detach()))
                max_gradient_error = max(
                    max_gradient_error, float((gradient - oracle_gradient).abs().detach().max())
                )
        MEASUREMENTS["float64_max_value_abs_error_vs_independent_oracle"] = max_value_error
        MEASUREMENTS["float64_max_gradient_abs_error_vs_independent_oracle"] = max_gradient_error

    def test_float32_matches_native_and_float64_oracle(self):
        max_value_error = 0.0
        max_gradient_error = 0.0
        max_relative_l2 = 0.0
        for case in _cases(torch.float32):
            with self.subTest(case=case["name"]):
                value, oracle_value, gradient, oracle_gradient = self._check_f32(case)
                max_value_error = max(max_value_error,
                                      float((value.double() - oracle_value).abs().detach()))
                max_gradient_error = max(
                    max_gradient_error,
                    float((gradient.double() - oracle_gradient).abs().detach().max()),
                )
                max_relative_l2 = max(max_relative_l2, relative_l2(gradient, oracle_gradient))
        MEASUREMENTS["float32_max_value_abs_error_vs_float64_oracle"] = max_value_error
        MEASUREMENTS["float32_max_gradient_abs_error_vs_float64_oracle"] = max_gradient_error
        MEASUREMENTS["float32_max_gradient_relative_l2_vs_float64_oracle"] = max_relative_l2

    def test_weighted_denominator_is_selected_weight_sum_not_pixel_count(self):
        generator = torch.Generator().manual_seed(7)
        logits = torch.randn(1, 2, 3, 4, generator=generator, dtype=torch.float64).requires_grad_()
        target = torch.tensor([[[0, 1, 0, 1], [1, 1, 0, 0], [0, 0, 1, 1]]])
        weight = torch.tensor([0.05, 1.0], dtype=torch.float64)
        value = ce(logits, target, weight=weight)
        log_probabilities = F.log_softmax(logits, dim=1)
        selected = torch.where(target == 0, log_probabilities[:, 0], log_probabilities[:, 1])
        selected_weights = torch.where(target == 0, weight[0], weight[1])
        selected_weight_sum = selected_weights.sum()
        manual = -(selected * selected_weights).sum() / selected_weight_sum
        torch.testing.assert_close(value, manual, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(value, native(logits, target, weight=weight), rtol=1e-12, atol=1e-12)
        self.assertNotEqual(float(selected_weight_sum), float(target.numel()))
        pixel_count_mean = -(selected * selected_weights).sum() / target.numel()
        self.assertFalse(torch.allclose(value, pixel_count_mean, rtol=1e-6, atol=1e-6))
        self.assertFalse(torch.allclose(
            value, ce(logits, target), rtol=1e-6, atol=1e-6
        ))
        for fill in (0, 1):
            constant_target = torch.full((1, 3, 4), fill, dtype=torch.long)
            weighted = ce(logits, constant_target, weight=weight)
            unweighted = ce(logits, constant_target)
            torch.testing.assert_close(weighted, unweighted, rtol=1e-12, atol=1e-12)
            torch.testing.assert_close(
                weighted, native(logits, constant_target, weight=weight), rtol=1e-12, atol=1e-12
            )

    def test_unweighted_ignore_normalizes_by_valid_pixels_only(self):
        generator = torch.Generator().manual_seed(11)
        logits = torch.randn(1, 2, 3, 4, generator=generator, dtype=torch.float64).requires_grad_()
        target = torch.tensor([[[0, 1, 255, 1], [255, 0, 1, 0], [1, 0, 0, 255]]])
        value = ce(logits, target, ignore_index=255)
        valid = target != 255
        log_probabilities = F.log_softmax(logits, dim=1)
        selected = torch.where(target == 0, log_probabilities[:, 0], log_probabilities[:, 1])
        valid_count_mean = -selected[valid].sum() / valid.sum().to(logits.dtype)
        pixel_total_mean = -selected[valid].sum() / target.numel()
        torch.testing.assert_close(value, valid_count_mean, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(value, native(logits, target, ignore_index=255), rtol=1e-12, atol=1e-12)
        self.assertFalse(torch.allclose(value, pixel_total_mean, rtol=1e-6, atol=1e-6))
        extracted_logits = (logits.detach().reshape(1, 2, -1)[:, :, valid.reshape(-1)]
                            .reshape(1, 2, 1, -1))
        extracted_target = target.reshape(-1)[valid.reshape(-1)].reshape(1, 1, -1)
        extracted_value = ce(extracted_logits, extracted_target)
        torch.testing.assert_close(
            extracted_value, value.detach(), rtol=1e-12, atol=1e-12
        )
        binary_target = torch.tensor([[[0, 1, 1, 0], [1, 0, 1, 0], [1, 0, 0, 1]]])
        torch.testing.assert_close(
            ce(logits, binary_target, ignore_index=255), ce(logits, binary_target),
            rtol=1e-12, atol=1e-12,
        )
        torch.testing.assert_close(
            ce(logits, binary_target, ignore_index=255), native(logits, binary_target),
            rtol=1e-12, atol=1e-12,
        )
        with self.assertRaises(ValueError):
            ce(logits, torch.full_like(target, 255), ignore_index=255)
        with self.assertRaises(ValueError):
            ce(logits, torch.full_like(target, 255), weight=torch.tensor([0.05, 1.0],
                                                                        dtype=torch.float64),
               ignore_index=255)

    def test_logit_regimes_offset_confident_wrong_near_ties_and_weights(self):
        generator = torch.Generator().manual_seed(13)
        base = torch.randn(1, 2, 3, 4, generator=generator, dtype=torch.float64)
        target = torch.randint(0, 2, (1, 3, 4), generator=generator)
        weight = torch.tensor([0.05, 1.0], dtype=torch.float64)
        unweighted_base = ce(base, target)
        weighted_base = ce(base, target, weight=weight)
        unweighted_offset = ce(base + 10000.0, target)
        weighted_offset = ce(base + 10000.0, target, weight=weight)
        torch.testing.assert_close(unweighted_offset, native(base + 10000.0, target),
                                   rtol=1e-9, atol=1e-9)
        torch.testing.assert_close(weighted_offset, native(base + 10000.0, target, weight=weight),
                                   rtol=1e-9, atol=1e-9)
        torch.testing.assert_close(unweighted_offset, unweighted_base, rtol=1e-9, atol=1e-9)
        torch.testing.assert_close(weighted_offset, weighted_base, rtol=1e-9, atol=1e-9)
        self.assertGreater(float(unweighted_base), 0.0)
        confident_logits = torch.tensor([[[[-50.0], [50.0]], [[50.0], [-50.0]]]],
                                        dtype=torch.float64)
        confident_target = torch.tensor([[[0], [1]]])
        confident_value = ce(confident_logits, confident_target)
        self.assertGreater(float(confident_value), 1.0)
        torch.testing.assert_close(confident_value, native(confident_logits, confident_target),
                                   rtol=1e-12, atol=1e-12)
        tied_logits = torch.zeros(1, 2, 1, 2, dtype=torch.float64)
        tied_target = torch.tensor([[[0, 1]]])
        tied_value = ce(tied_logits, tied_target)
        torch.testing.assert_close(
            tied_value, torch.log(torch.tensor(2.0, dtype=torch.float64)), rtol=1e-12, atol=1e-12
        )
        unequal = torch.tensor([0.01, 3.0], dtype=torch.float64)
        unequal_value = ce(base, target, weight=unequal)
        torch.testing.assert_close(unequal_value, native(base, target, weight=unequal),
                                   rtol=1e-12, atol=1e-12)
        self.assertFalse(torch.allclose(unequal_value, unweighted_base, rtol=1e-6, atol=1e-6))
        for dtype in (torch.float32, torch.float64):
            for case_name in ("offset_1e4_weighted", "confident_wrong_weighted",
                              "near_ties_weighted", "weighted_unequal_norm"):
                case = next(item for item in _cases(dtype) if item["name"] == case_name)
                with self.subTest(dtype=dtype, case=case_name):
                    logits = case["logits"].detach().clone().requires_grad_()
                    value = ce(logits, case["target"], weight=case["weight"],
                               ignore_index=case["ignore_index"])
                    reference = logits.detach().double().requires_grad_()
                    reference_value = oracle(reference, case["target"],
                                             weight=case["weight"].double(),
                                             ignore_index=case["ignore_index"])
                    torch.testing.assert_close(value.double(), reference_value,
                                               rtol=1e-5, atol=1e-6)

    def test_noncontiguous_logits_and_target(self):
        generator = torch.Generator().manual_seed(23)
        for dtype in (torch.float64, torch.float32):
            for ignore_index, weight_values in ((None, None), (None, (0.05, 1.0)),
                                                (255, None), (255, (0.05, 1.0))):
                with self.subTest(dtype=dtype, ignore_index=ignore_index, weighted=weight_values is not None):
                    base_logits = torch.randn(1, 2, 3, 4, generator=generator, dtype=dtype)
                    base_target = torch.randint(0, 2, (1, 3, 4), generator=generator)
                    if ignore_index is not None:
                        base_target[0, 0, 0] = 255
                        base_target[0, 2, 3] = 255
                    logits = base_logits.transpose(2, 3).detach().requires_grad_()
                    target = base_target.transpose(1, 2)
                    weight = None if weight_values is None else torch.tensor(weight_values, dtype=dtype)
                    self.assertFalse(logits.is_contiguous())
                    self.assertFalse(target.is_contiguous())
                    target_before = target.clone()
                    value = ce(logits, target, weight=weight, ignore_index=ignore_index)
                    native_value = native(logits, target, weight=weight, ignore_index=ignore_index)
                    gradient = torch.autograd.grad(value, logits)[0]
                    native_gradient = torch.autograd.grad(native_value, logits, retain_graph=True)[0]
                    torch.testing.assert_close(value, native_value, rtol=1e-5, atol=1e-6)
                    torch.testing.assert_close(gradient, native_gradient, rtol=1e-5, atol=1e-6)
                    self.assertTrue(torch.equal(target, target_before))
                    if ignore_index is not None:
                        ignored = target == ignore_index
                        self.assertEqual(int(torch.count_nonzero(gradient[:, 0][ignored]).item()), 0)
                        self.assertEqual(int(torch.count_nonzero(gradient[:, 1][ignored]).item()), 0)
                    reference = logits.detach().double().requires_grad_()
                    reference_value = oracle(reference, target,
                                             weight=None if weight is None else weight.double(),
                                             ignore_index=ignore_index)
                    reference_gradient = torch.autograd.grad(reference_value, reference)[0]
                    torch.testing.assert_close(value.double(), reference_value, rtol=1e-5, atol=1e-6)
                    torch.testing.assert_close(gradient.double(), reference_gradient,
                                               rtol=1e-5, atol=1e-6)

    def test_float64_value_gradient_second_derivative_and_gradchecks(self):
        generator = torch.Generator().manual_seed(31)
        logits = torch.randn(1, 2, 2, 3, generator=generator, dtype=torch.float64).requires_grad_()
        target = torch.tensor([[[0, 1, 255], [1, 0, 1]]])
        weight = torch.tensor([0.05, 1.0], dtype=torch.float64)
        value = ce(logits, target, weight=weight, ignore_index=255)
        gradient = torch.autograd.grad(value, logits, create_graph=True)[0]
        direction = torch.randn_like(logits)
        hvp = torch.autograd.grad((gradient * direction).sum(), logits)[0]
        oracle_value = oracle(logits, target, weight=weight, ignore_index=255)
        oracle_gradient = torch.autograd.grad(oracle_value, logits, create_graph=True)[0]
        oracle_hvp = torch.autograd.grad((oracle_gradient * direction).sum(), logits)[0]
        torch.testing.assert_close(value, oracle_value, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(gradient, oracle_gradient, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(hvp, oracle_hvp, rtol=1e-9, atol=1e-12)
        ignored = target == 255
        self.assertEqual(int(torch.count_nonzero(gradient[:, 0][ignored]).item()), 0)
        self.assertEqual(int(torch.count_nonzero(hvp[:, 0][ignored]).item()), 0)
        check_logits = logits.detach().clone().requires_grad_()
        self.assertTrue(torch.autograd.gradcheck(
            lambda z: ce(z, target, weight=weight, ignore_index=255), (check_logits,),
            eps=1e-6, atol=1e-5, rtol=1e-4,
        ))
        self.assertTrue(torch.autograd.gradgradcheck(
            lambda z: ce(z, target, weight=weight, ignore_index=255), (check_logits,),
            eps=1e-6, atol=1e-4, rtol=1e-3,
        ))
        unweighted_logits = logits.detach().clone().requires_grad_()
        self.assertTrue(torch.autograd.gradcheck(
            lambda z: ce(z, target, ignore_index=255), (unweighted_logits,),
            eps=1e-6, atol=1e-5, rtol=1e-4,
        ))

    def test_ignored_logits_have_exact_zero_gradient_and_no_effect(self):
        generator = torch.Generator().manual_seed(37)
        for dtype in (torch.float64, torch.float32):
            for weighted in (False, True):
                with self.subTest(dtype=dtype, weighted=weighted):
                    logits = torch.randn(1, 2, 3, 4, generator=generator, dtype=dtype).requires_grad_()
                    target = torch.randint(0, 2, (1, 3, 4), generator=generator)
                    target[0, 0, 0] = 255
                    target[0, 1, 2] = 255
                    weight = (torch.tensor([0.05, 1.0], dtype=dtype)
                              if weighted else None)
                    value = ce(logits, target, weight=weight, ignore_index=255)
                    gradient = torch.autograd.grad(value, logits)[0]
                    ignored = target == 255
                    self.assertEqual(int(torch.count_nonzero(gradient[:, 0][ignored]).item()), 0)
                    self.assertEqual(int(torch.count_nonzero(gradient[:, 1][ignored]).item()), 0)
                    changed = logits.detach().clone().requires_grad_()
                    full_mask = torch.zeros_like(changed, dtype=torch.bool)
                    full_mask[:, 0][ignored] = True
                    full_mask[:, 1][ignored] = True
                    with torch.no_grad():
                        changed[full_mask] = 12345.0
                    changed_value = ce(changed, target, weight=weight, ignore_index=255)
                    changed_gradient = torch.autograd.grad(changed_value, changed)[0]
                    self.assertTrue(torch.equal(value, changed_value))
                    self.assertTrue(torch.equal(gradient[~full_mask], changed_gradient[~full_mask]))
                    self.assertEqual(int(torch.count_nonzero(changed_gradient[full_mask]).item()), 0)

    def test_invalid_inputs_rejected(self):
        logits = torch.zeros(1, 2, 2, 3, dtype=torch.float32)
        target = torch.zeros(1, 2, 3, dtype=torch.long)
        weight = torch.tensor([0.05, 1.0], dtype=torch.float32)
        with self.assertRaises(TypeError):
            ce("logits", target)
        with self.assertRaises(TypeError):
            ce(torch.zeros(1, 2, 2, 3, dtype=torch.int64), target)
        with self.assertRaises(TypeError):
            ce(logits.half(), target)
        with self.assertRaises(TypeError):
            ce(logits.bfloat16(), target)
        with self.assertRaises(ValueError):
            ce(logits[0], target)
        with self.assertRaises(ValueError):
            ce(logits[:, :1], target)
        with self.assertRaises(ValueError):
            ce(torch.zeros(1, 3, 2, 3), target)
        with self.assertRaises(ValueError):
            ce(torch.empty(0, 2, 2, 3), torch.empty(0, 2, 3, dtype=torch.long))
        with self.assertRaises(ValueError):
            ce(torch.empty(1, 2, 0, 3), torch.empty(1, 0, 3, dtype=torch.long))
        with self.assertRaises(ValueError):
            ce(torch.empty(1, 2, 3, 0), torch.empty(1, 3, 0, dtype=torch.long))
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.assertRaises(ValueError):
                ce(torch.full((1, 2, 2, 3), bad), target)
        with self.assertRaises(TypeError):
            ce(logits, "target")
        with self.assertRaises(TypeError):
            ce(logits, target.to(torch.int32))
        with self.assertRaises(TypeError):
            ce(logits, target.to(torch.float32))
        with self.assertRaises(ValueError):
            ce(logits, target[0])
        with self.assertRaises(ValueError):
            ce(logits, target.unsqueeze(0))
        with self.assertRaises(ValueError):
            ce(logits, target[:, :, :2])
        with self.assertRaises(ValueError):
            ce(logits, target.to("meta"))
        for bad_label in (-1, 2, 255):
            with self.assertRaises(ValueError):
                ce(logits, torch.full_like(target, bad_label))
        with self.assertRaises(ValueError):
            ce(logits, torch.full_like(target, 3), ignore_index=255)
        for bad_ignore in (-100, 0, 1, 254, 256):
            with self.assertRaises(ValueError):
                ce(logits, target, ignore_index=bad_ignore)
        with self.assertRaises(TypeError):
            ce(logits, target, ignore_index="255")
        with self.assertRaises(TypeError):
            ce(logits, target, ignore_index=True)
        with self.assertRaises(ValueError):
            ce(logits, torch.full_like(target, 255), ignore_index=255)
        with self.assertRaises(ValueError):
            ce(logits, torch.full_like(target, 255), weight=weight, ignore_index=255)
        with self.assertRaises(TypeError):
            ce(logits, target, weight=[0.05, 1.0])
        with self.assertRaises(TypeError):
            ce(logits, target, weight=weight.half())
        with self.assertRaises(TypeError):
            ce(logits, target, weight=weight.double())
        with self.assertRaises(ValueError):
            ce(logits, target, weight=torch.tensor([0.05]))
        with self.assertRaises(ValueError):
            ce(logits, target, weight=torch.tensor([0.05, 1.0, 2.0]))
        with self.assertRaises(ValueError):
            ce(logits, target, weight=weight.reshape(2, 1))
        with self.assertRaises(ValueError):
            ce(logits, target, weight=torch.tensor([0.05, 0.0]))
        with self.assertRaises(ValueError):
            ce(logits, target, weight=torch.tensor([0.05, -1.0]))
        with self.assertRaises(ValueError):
            ce(logits, target, weight=torch.tensor([0.05, float("nan")]))
        with self.assertRaises(ValueError):
            ce(logits, target, weight=torch.tensor([0.05, float("inf")]))
        with self.assertRaises(ValueError):
            ce(logits, target, weight=torch.tensor([0.05, 1.0], requires_grad=True))
        with self.assertRaises(ValueError):
            ce(logits, target, weight=weight.to("meta"))

    def test_autocast_state_rejected(self):
        logits = torch.zeros(1, 2, 2, 2, dtype=torch.float32)
        target = torch.zeros(1, 2, 2, dtype=torch.long)
        self.assertFalse(torch.is_autocast_enabled("cpu"))
        with torch.autocast("cpu", dtype=torch.bfloat16):
            self.assertTrue(torch.is_autocast_enabled("cpu"))
            with self.assertRaises(ValueError):
                ce(logits, target)
        self.assertTrue(torch.isfinite(ce(logits, target)))

    def test_source_contract_static(self):
        source = (HERE / "binary_ce.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        imported_modules = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported_modules.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                imported_modules.add(node.module or "")
        self.assertLessEqual(imported_modules, {"__future__", "torch", "torch.nn"})
        calls = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Attribute):
                    calls.append(node.func.attr)
                elif isinstance(node.func, ast.Name):
                    calls.append(node.func.id)
        self.assertEqual(calls.count("log_softmax"), 1)
        self.assertNotIn("cross_entropy", calls)
        self.assertNotIn("binary_cross_entropy_with_logits", calls)
        self.assertNotIn("clamp", calls)
        self.assertNotIn("backward", calls)
        self.assertNotIn("step", calls)
        self.assertNotIn("autocast", calls)
        self.assertIn("is_autocast_enabled", calls)
        log_softmax_calls = [
            node for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "log_softmax"
        ]
        self.assertEqual(len(log_softmax_calls), 1)
        dim_keywords = [keyword for keyword in log_softmax_calls[0].keywords if keyword.arg == "dim"]
        self.assertEqual(len(dim_keywords), 1)
        self.assertEqual(ast.literal_eval(dim_keywords[0].value), 1)
        for token in ("float16", "bfloat16", "harmful_epsilon", "alignment", "query_ce",
                      "shots", "pmcr", "optim"):
            self.assertNotIn(token, source)
        test_source = (HERE / "test_binary_ce.py").read_text(encoding="utf-8")
        test_tree = ast.parse(test_source)
        for node in ast.walk(test_tree):
            if isinstance(node, ast.Attribute):
                self.assertNotIn(node.attr, {"backward", "step"})
                if isinstance(node.value, ast.Name) and node.value.id == "torch":
                    self.assertNotEqual(node.attr, "optim")

    def test_outer_coefficients_stay_outside_helper(self):
        generator = torch.Generator().manual_seed(43)
        logits = torch.randn(1, 2, 2, 3, generator=generator, dtype=torch.float64).requires_grad_()
        target = torch.randint(0, 2, (1, 2, 3), generator=generator)
        weight = torch.tensor([0.05, 1.0], dtype=torch.float64)
        value = ce(logits, target, weight=weight)
        native_value = native(logits, target, weight=weight)
        self.assertEqual(value.ndim, 0)
        torch.testing.assert_close(value, native_value, rtol=1e-12, atol=1e-12)
        shots = 3
        torch.testing.assert_close(2.0 * value, 2.0 * native_value, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(value / shots, native_value / shots, rtol=1e-12, atol=1e-12)
        self.assertFalse(torch.allclose(value, native_value / shots, rtol=1e-9, atol=1e-12))
        self.assertFalse(torch.allclose(value, native_value / 2.0, rtol=1e-9, atol=1e-12))


def _sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _find_symbol_node(tree, symbol):
    parts = symbol.split(".")
    scope = tree
    node = None
    for part in parts:
        found = None
        for child in getattr(scope, "body", []):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and child.name == part:
                found = child
                break
        if found is None:
            raise ValueError(f"production symbol {symbol} not found")
        node = found
        scope = found
    return node


def _source_pin(relative_path, symbol, role):
    path = REPO_ROOT / relative_path
    text = path.read_text(encoding="utf-8")
    node = _find_symbol_node(ast.parse(text), symbol)
    segment = ast.get_source_segment(text, node)
    if segment is None:
        raise ValueError(f"could not extract source segment for {symbol}")
    return {
        "role": role,
        "relative_path": relative_path,
        "path": str(path),
        "symbol": symbol,
        "line": int(node.lineno),
        "file_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "definition_sha256": hashlib.sha256(segment.encode("utf-8")).hexdigest(),
    }


class _RecordingResult(unittest.TextTestResult):
    def __init__(self, stream, descriptions, verbosity):
        super().__init__(stream, descriptions, verbosity)
        self.outcomes = []

    def addSuccess(self, test):
        super().addSuccess(test)
        self.outcomes.append((test.id(), "passed"))

    def addError(self, test, err):
        super().addError(test, err)
        self.outcomes.append((test.id(), "error"))

    def addFailure(self, test, err):
        super().addFailure(test, err)
        self.outcomes.append((test.id(), "failure"))

    def addSkip(self, test, reason):
        super().addSkip(test, reason)
        self.outcomes.append((test.id(), "skipped"))

    def addExpectedFailure(self, test, err):
        super().addExpectedFailure(test, err)
        self.outcomes.append((test.id(), "expected_failure"))

    def addUnexpectedSuccess(self, test):
        super().addUnexpectedSuccess(test)
        self.outcomes.append((test.id(), "unexpected_success"))


def _run_suite():
    suite = unittest.TestLoader().loadTestsFromModule(sys.modules[__name__])
    stream = io.StringIO()
    runner = unittest.TextTestRunner(stream=stream, verbosity=2, resultclass=_RecordingResult)
    started = time.monotonic()
    result = runner.run(suite)
    return result, time.monotonic() - started


def _authoritative_summary():
    log_path = os.environ.get("SSL_CE_TEST_LOG")
    if not log_path or not Path(log_path).is_file():
        return {"log_path": log_path, "summary": []}
    lines = Path(log_path).read_text(encoding="utf-8", errors="replace").splitlines()
    summary = [
        line for line in lines
        if line.startswith("Ran ") or line.startswith("OK") or line.startswith("FAILED")
    ]
    return {"log_path": log_path, "summary": summary[-4:]}


def main():
    report_target = os.environ.get("SSL_CE_REPORT")
    if not report_target:
        unittest.main(verbosity=2)
        return
    started = time.monotonic()
    production_paths = [REPO_ROOT / name for name in PRODUCTION_FILES]
    before = {str(path): _sha256_file(path) for path in production_paths}
    source_pins = [_source_pin(relative, symbol, role) for relative, symbol, role in PRODUCTION_SITES]
    result, suite_seconds = _run_suite()
    after = {str(path): _sha256_file(path) for path in production_paths}
    success = result.wasSuccessful() and before == after
    report = {
        "kind": "cpu-ssl-composite-binary-categorical-ce-operator-proof-v1",
        "status": ("passed_cpu_ssl_composite_ce_operator_proof" if success
                   else "failed_cpu_ssl_composite_ce_operator_proof"),
        "scope": ("CPU-only mathematical operator proof for the SSL categorical objective; "
                  "not a full SSL pipeline run and not an XPU certification"),
        "device": "cpu",
        "accelerator_used": False,
        "raw_tensors_in_report": False,
        "case_files_written": [],
        "dataset_reads": 0,
        "real_model_forwards": 0,
        "optimizer_steps": 0,
        "gradient_api": "torch.autograd.grad plus explicit CPU gradcheck/gradgradcheck only",
        "objective_contract": {
            "log_softmax_calls": 1,
            "log_softmax_dim": 1,
            "weighted_denominator": "sum of selected target weights over valid targets",
            "unweighted_denominator": "valid target pixel count",
            "ignore_index": 255,
            "supported_logits_dtypes": ["float32", "float64"],
            "target_dtype": "int64",
            "weight": "two-element constant float32/float64 tensor, same device and dtype as logits",
            "ignored_pixels": "zero numerator contribution and exactly zero gradient",
            "all_ignored": "rejected with ValueError (fail closed, never zero or NaN)",
            "autocast": "rejected for the logits device",
            "outer_coefficients": "not applied; per-example and stage coefficients stay with the caller",
            "logging_call_site": "separate production call, not folded into the helper",
        },
        "production_pins": {
            "source_count": len(source_pins),
            "sources": source_pins,
            "reference_files": {str(path): _sha256_file(path) for path in production_paths},
            "unchanged_before_after": before == after,
        },
        "test_run": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "tests_run": result.testsRun,
            "failures": len(result.failures),
            "errors": len(result.errors),
            "skipped": len(result.skipped),
            "elapsed_seconds": suite_seconds,
            "outcomes": dict(result.outcomes),
            "authoritative_run": _authoritative_summary(),
        },
        "test_commands": [
            {
                "name": "authoritative-unittest",
                "command": f"{sys.executable} -m unittest {HERE / 'test_binary_ce.py'} -v",
                "working_directory": str(REPO_ROOT),
            },
            {
                "name": "report-generator",
                "command": (f"SSL_CE_REPORT={report_target} "
                            f"SSL_CE_TEST_LOG={os.environ.get('SSL_CE_TEST_LOG', '')} "
                            f"{sys.executable} {HERE / 'test_binary_ce.py'}"),
                "working_directory": str(REPO_ROOT),
            },
        ],
        "measurements": dict(sorted(MEASUREMENTS.items())),
        "source_sha256": {
            str(HERE / "binary_ce.py"): _sha256_file(HERE / "binary_ce.py"),
            str(HERE / "test_binary_ce.py"): _sha256_file(HERE / "test_binary_ce.py"),
        },
        "limitations": [
            "CPU-only operator proof; no accelerator, production model, data or optimizer was used.",
            "The three production sites are pinned by source hash but were not executed here.",
            "Outer coefficients, per-example scaling and the separate logging call site remain outside "
            "the helper and are only verified by source pinning.",
            "gradcheck/gradgradcheck are numerical CPU checks on small float64 tensors, not formal proofs.",
            "This is not a full SSL pipeline validation and not an XPU/native-kernel certification.",
        ],
        "total_seconds": time.monotonic() - started,
    }
    report_path = Path(report_target)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if not success:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
