"""Unit tests for the PCM/DCL ablation segmentation losses.

CPU-only; run from the repository root::

    .venv-xpu212/bin/python -m unittest discover -s tests \
        -p 'test_reproduction_losses.py'
"""

import unittest
from typing import Any

import torch
from torch.nn import functional as F

from pmcr.reproduction.losses import ablation_loss

LOGIT_SHAPE = (1, 2, 6, 8)
MASK_SHAPE = (1, 6, 8)


def _logits(seed=0, shape=LOGIT_SHAPE):
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, generator=generator)


def _mask(seed=1, shape=MASK_SHAPE):
    generator = torch.Generator().manual_seed(seed)
    return (torch.rand(shape, generator=generator) > 0.5).to(torch.int64)


def _close(testcase, first, second, tolerance=1e-6):
    torch.testing.assert_close(first, second, rtol=tolerance, atol=tolerance)


def _invalid(value: Any) -> Any:
    """Pass a deliberately wrong-typed value through a negative test."""
    return value


def _manual_global_dice(logits, mask):
    probabilities = F.softmax(logits, dim=1)
    onehot = F.one_hot(mask, 2).permute(0, 3, 1, 2).to(probabilities.dtype)
    numerator = 2.0 * (probabilities * onehot).sum()
    denominator = probabilities.sum() + onehot.sum()
    return 1.0 - numerator / denominator


class SegmentationLossTest(unittest.TestCase):
    def test_segmentation_is_mean_cross_entropy_divided_by_two(self):
        logits = _logits(0)
        mask = _mask()
        result = ablation_loss({"logits": logits}, mask)
        manual = F.cross_entropy(logits, mask) / 2
        _close(self, result["segmentation"], manual)
        _close(self, result["total"], manual)

    def test_baseline_defaults_disable_all_auxiliary_terms(self):
        logits = _logits(1)
        mask = _mask()
        result = ablation_loss(
            {"logits": logits, "loss_be": torch.tensor(7.0), "alignment_loss": torch.tensor(3.0)},
            mask,
        )
        self.assertEqual(result["pcm"].item(), 0.0)
        self.assertEqual(result["dice"].item(), 0.0)
        self.assertIsNone(result["pcm"].grad_fn)
        self.assertIsNone(result["dice"].grad_fn)
        self.assertEqual(result["pcm"].device, logits.device)


class PcmTermTest(unittest.TestCase):
    def test_pcm_flag_gates_the_provided_loss_be(self):
        logits = _logits(2)
        mask = _mask()
        loss_be = torch.tensor(3.5)
        enabled = ablation_loss(
            {"logits": logits, "loss_be": loss_be}, mask, pcm_enabled=True
        )
        disabled = ablation_loss({"logits": logits, "loss_be": loss_be}, mask)
        _close(self, enabled["pcm"], loss_be)
        _close(self, enabled["total"], enabled["segmentation"] + 0.5 * loss_be)
        _close(self, disabled["total"], disabled["segmentation"])

    def test_custom_pcm_weight_scales_only_the_pcm_term(self):
        logits = _logits(3)
        mask = _mask()
        loss_be = torch.tensor(2.0)
        result = ablation_loss(
            {"logits": logits, "loss_be": loss_be}, mask, pcm_enabled=True, pcm_weight=0.25
        )
        _close(self, result["total"], result["segmentation"] + 0.25 * loss_be)
        _close(self, result["pcm"], loss_be)


class DiceTermTest(unittest.TestCase):
    def test_dice_is_global_soft_dice_not_per_class_macro(self):
        logits = _logits(4)
        mask = _mask(5)
        unique = set(torch.unique(mask).tolist())
        self.assertEqual(unique, {0, 1})
        result = ablation_loss({"logits": logits}, mask, dice_enabled=True)

        manual = _manual_global_dice(logits, mask)
        _close(self, result["dice"], manual)
        _close(self, result["total"], result["segmentation"] + manual)

        probabilities = F.softmax(logits, dim=1)
        onehot = F.one_hot(mask, 2).permute(0, 3, 1, 2).to(probabilities.dtype)
        per_class = []
        for channel in range(2):
            prediction = probabilities[:, channel]
            target = onehot[:, channel]
            per_class.append(
                (2.0 * (prediction * target).sum()) / (prediction.sum() + target.sum())
            )
        macro = 1.0 - torch.stack(per_class).mean()
        self.assertFalse(torch.isclose(manual, macro, atol=1e-6))

    def test_dice_weight_and_combined_total(self):
        logits = _logits(6)
        mask = _mask()
        loss_be = torch.tensor(1.5)
        result = ablation_loss(
            {"logits": logits, "loss_be": loss_be},
            mask,
            pcm_enabled=True,
            dice_enabled=True,
            pcm_weight=0.5,
            dice_weight=2.0,
        )
        _close(self, result["pcm"], loss_be)
        _close(self, result["dice"], _manual_global_dice(logits, mask))
        _close(
            self,
            result["total"],
            result["segmentation"] + 0.5 * result["pcm"] + 2.0 * result["dice"],
        )


class GradientGatingTest(unittest.TestCase):
    def test_disabled_flags_block_auxiliary_gradients(self):
        logits = _logits(7).requires_grad_(True)
        loss_be = torch.tensor(2.0, requires_grad=True)
        result = ablation_loss({"logits": logits, "loss_be": loss_be}, _mask())
        result["total"].backward()
        self.assertIsNotNone(logits.grad)
        self.assertIsNone(loss_be.grad)
        self.assertIsNone(result["pcm"].grad_fn)
        self.assertIsNone(result["dice"].grad_fn)

    def test_enabled_flags_contribute_gradients(self):
        logits = _logits(8).requires_grad_(True)
        loss_be = torch.tensor(2.0, requires_grad=True)
        result = ablation_loss(
            {"logits": logits, "loss_be": loss_be},
            _mask(),
            pcm_enabled=True,
            dice_enabled=True,
        )
        result["total"].backward()
        self.assertIsNotNone(logits.grad)
        self.assertIsNotNone(result["dice"].grad_fn)
        self.assertIsNotNone(loss_be.grad)
        assert loss_be.grad is not None
        _close(self, loss_be.grad, torch.tensor(0.5))


class OutputContractTest(unittest.TestCase):
    def test_alignment_loss_is_ignored(self):
        logits = _logits(9).requires_grad_(True)
        mask = _mask()
        plain = ablation_loss({"logits": logits}, mask, dice_enabled=True)
        alignment = torch.tensor(12.0, requires_grad=True)
        with_alignment = ablation_loss(
            {"logits": logits, "alignment_loss": alignment}, mask, dice_enabled=True
        )
        for key in ("total", "segmentation", "pcm", "dice"):
            _close(self, with_alignment[key], plain[key])
        with_alignment["total"].backward()
        self.assertIsNone(alignment.grad)

    def test_attribute_style_outputs_are_supported(self):
        class Outputs:
            def __init__(self, logits, loss_be=None):
                self.logits = logits
                self.loss_be = loss_be

        logits = _logits(10)
        mask = _mask()
        result = ablation_loss(Outputs(logits), mask)
        _close(self, result["segmentation"], F.cross_entropy(logits, mask) / 2)

        loss_be = torch.tensor(4.0)
        with_pcm = ablation_loss(Outputs(logits, loss_be), mask, pcm_enabled=True)
        _close(self, with_pcm["pcm"], loss_be)


class ValidationTest(unittest.TestCase):
    def test_validation_rejects_bad_inputs(self):
        logits = _logits(0)
        mask = _mask()
        cases = [
            ("missing logits", lambda: ablation_loss({}, mask), ValueError),
            (
                "integer logits",
                lambda: ablation_loss(
                    {"logits": torch.zeros(LOGIT_SHAPE, dtype=torch.int64)}, mask
                ),
                TypeError,
            ),
            (
                "three classes",
                lambda: ablation_loss({"logits": _logits(0, (1, 3, 6, 8))}, mask),
                ValueError,
            ),
            (
                "five dimensions",
                lambda: ablation_loss({"logits": _logits(0, (1, 2, 1, 6, 8))}, mask),
                ValueError,
            ),
            (
                "non-finite logits",
                lambda: ablation_loss({"logits": torch.full(LOGIT_SHAPE, float("nan"))}, mask),
                ValueError,
            ),
            ("float mask", lambda: ablation_loss({"logits": logits}, mask.float()), TypeError),
            ("non-binary mask", lambda: ablation_loss({"logits": logits}, mask * 2), ValueError),
            (
                "mask shape mismatch",
                lambda: ablation_loss({"logits": logits}, _mask(shape=(1, 5, 7))),
                ValueError,
            ),
            (
                "pcm without loss_be",
                lambda: ablation_loss({"logits": logits}, mask, pcm_enabled=True),
                ValueError,
            ),
            (
                "pcm with vector loss_be",
                lambda: ablation_loss(
                    {"logits": logits, "loss_be": torch.ones(2)}, mask, pcm_enabled=True
                ),
                ValueError,
            ),
            (
                "pcm with non-finite loss_be",
                lambda: ablation_loss(
                    {"logits": logits, "loss_be": torch.tensor(float("inf"))},
                    mask,
                    pcm_enabled=True,
                ),
                ValueError,
            ),
            (
                "pcm with integer loss_be",
                lambda: ablation_loss(
                    {"logits": logits, "loss_be": torch.ones((), dtype=torch.int64)},
                    mask,
                    pcm_enabled=True,
                ),
                TypeError,
            ),
            (
                "non-bool pcm flag",
                lambda: ablation_loss({"logits": logits}, mask, pcm_enabled=_invalid(1)),
                TypeError,
            ),
            (
                "negative pcm weight",
                lambda: ablation_loss({"logits": logits}, mask, pcm_weight=-0.1),
                ValueError,
            ),
            (
                "non-finite dice weight",
                lambda: ablation_loss({"logits": logits}, mask, dice_weight=float("nan")),
                ValueError,
            ),
            (
                "bool weight",
                lambda: ablation_loss({"logits": logits}, mask, pcm_weight=True),
                TypeError,
            ),
            (
                "string weight",
                lambda: ablation_loss({"logits": logits}, mask, dice_weight=_invalid("1.0")),
                TypeError,
            ),
        ]
        for label, call, error in cases:
            with self.subTest(label=label), self.assertRaises(error):
                call()


if __name__ == "__main__":
    unittest.main()
