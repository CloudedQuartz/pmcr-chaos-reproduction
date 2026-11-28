import sys
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from equation_pmcr.losses import (  # noqa: E402
    categorical_mean_ce,
    dice_loss,
    one_hot_target,
    pmcr_objective,
    prototype_enhancement_loss,
    ssl_objective,
    weighted_cross_entropy,
)

torch.manual_seed(0)


class LossTests(unittest.TestCase):
    def setUp(self):
        self.logits = torch.randn(2, 3, 4, 4, dtype=torch.float64)
        self.target = torch.randint(0, 3, (2, 4, 4))
        self.probabilities = torch.softmax(self.logits.permute(0, 2, 3, 1), dim=-1)
        self.onehot = one_hot_target(self.target, 3)

    def test_eq15_matches_manual_class_mean_ce(self):
        got = categorical_mean_ce(self.probabilities, self.onehot)
        manual = -(self.onehot * self.probabilities.log()).sum() / (2 * 4 * 4 * 3)
        self.assertTrue(torch.allclose(got, manual, atol=1e-12))
        ce = F.cross_entropy(
            self.logits, self.target, reduction="mean"
        ) / 3
        self.assertTrue(torch.allclose(got, ce, atol=1e-12))
        # C=2 coincidentally equals CE/2; the general denominator is C.
        binary_logits = torch.randn(2, 2, 3, 3, dtype=torch.float64)
        binary_target = torch.randint(0, 2, (2, 3, 3))
        binary_p = torch.softmax(binary_logits.permute(0, 2, 3, 1), -1)
        binary_g = one_hot_target(binary_target, 2)
        self.assertTrue(
            torch.allclose(
                categorical_mean_ce(binary_p, binary_g),
                F.cross_entropy(binary_logits, binary_target) / 2,
                atol=1e-12,
            )
        )

    def test_eq16_global_all_classes_not_foreground(self):
        got = dice_loss(self.probabilities, self.onehot)
        numerator = 2.0 * (self.probabilities * self.onehot).sum()
        denominator = self.probabilities.sum() + self.onehot.sum()
        manual = 1.0 - numerator / denominator
        self.assertTrue(torch.allclose(got, manual, atol=1e-12))
        fg_dice = dice_loss(
            self.probabilities[..., 1:],
            self.onehot[..., 1:],
            validate_one_hot=False,
        )
        self.assertFalse(torch.allclose(got, fg_dice, atol=1e-6))
        with self.assertRaises(ValueError):
            dice_loss(
                torch.zeros(2, 4, 4, 3, dtype=torch.float64),
                torch.zeros_like(self.onehot),
                validate_one_hot=False,
            )

    def test_eq17_terms_and_target_guard(self):
        be = torch.tensor(2.0, dtype=torch.float64)
        terms = pmcr_objective(self.probabilities, self.target, be)
        expected_se = categorical_mean_ce(self.probabilities, self.onehot)
        expected_dc = dice_loss(self.probabilities, self.onehot)
        self.assertTrue(torch.allclose(terms.segmentation, expected_se))
        self.assertTrue(torch.allclose(terms.total, expected_se + 0.5 * be + expected_dc))
        bad = self.target.clone()
        bad[0, 0, 0] = 255
        with self.assertRaises(ValueError):
            pmcr_objective(self.probabilities, bad, be)

    def test_eq9_is_a_sum_not_a_mean(self):
        a = torch.randn(4, 3, 3)
        b = torch.randn(4, 3, 3)
        self.assertTrue(
            torch.allclose(
                prototype_enhancement_loss(a, b), ((a - b) ** 2).sum()
            )
        )

    def test_weighted_ce_nchw_and_separate_ssl_objective(self):
        logits = torch.randn(2, 3, 4, 4, dtype=torch.float64)
        target = torch.randint(0, 3, (2, 4, 4))
        weights = torch.tensor([0.05, 1.0, 0.7], dtype=torch.float64)
        got = weighted_cross_entropy(logits, target, weights)
        expected = F.cross_entropy(logits, target, weight=weights)
        self.assertTrue(torch.allclose(got, expected))
        align = torch.tensor(1.5, dtype=torch.float64)
        ssl = ssl_objective(logits, target, weights, align, alignment_weight=0.5)
        self.assertTrue(torch.allclose(ssl, expected + 0.75))
        with self.assertRaises(ValueError):
            weighted_cross_entropy(logits, target, torch.ones(2))

    def test_finite_gradients_for_eq15_16_17(self):
        logits = torch.randn(2, 3, 4, 4, dtype=torch.float64, requires_grad=True)
        target = torch.randint(0, 3, (2, 4, 4))
        p = torch.softmax(logits.permute(0, 2, 3, 1), dim=-1)
        terms = pmcr_objective(p, target, torch.tensor(1.0, dtype=torch.float64))
        terms.total.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())


if __name__ == "__main__":
    unittest.main()
