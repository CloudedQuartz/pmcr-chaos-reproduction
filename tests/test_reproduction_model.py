"""Unit tests for the real SSL-ALPNet baseline model.

Everything here runs on CPU with a lightweight injected encoder; the ResNet101
COCO path is only exercised when an approved checkpoint is present and torchvision
is installed.

Run from the repository root with::

    .venv-xpu212/bin/python -m unittest discover -s tests -p 'test_reproduction_model.py'
"""

import math
import os
import unittest
from pathlib import Path
from typing import cast

import torch
from torch import nn
from torch.nn import functional as F

from pmcr.reproduction.model import (
    AdaptiveLocalPrototypeModule,
    COCOResNet101Encoder,
    SSLALPNet,
    ssl_loss,
)

try:
    import torchvision
except ImportError:  # the optional backbone dependency
    torchvision = None

SEED = 0


class _MockEncoder(nn.Module):
    """OS8 encoder (256 -> 32) built from a single projection; no weights needed."""

    def __init__(self, channels=8):
        super().__init__()
        self.channels = channels
        self.proj = nn.Conv2d(3, channels, 3, stride=1, padding=1)

    def forward(self, images):
        return F.avg_pool2d(self.proj(images), 8)


def _episode(shots=3):
    torch.manual_seed(SEED)
    images = torch.randn(shots, 3, 256, 256)
    masks = torch.zeros(shots, 256, 256)
    masks[:, 64:192, 64:192] = 1
    query = torch.randn(1, 3, 256, 256)
    query_mask = torch.zeros(1, 256, 256)
    query_mask[:, 64:192, 64:192] = 1
    return images, masks, query, query_mask


def _coco_weights_path():
    """Approved COCO checkpoint, if one has been provisioned (never downloaded here)."""
    override = os.environ.get("PMCR_COCO_WEIGHTS")
    if override and Path(override).is_file():
        return Path(override)
    root = Path("data/weights")
    if root.is_dir():
        for path in sorted(root.glob("*.pth")):
            name = path.name.lower()
            if "deeplab" in name or "coco" in name:
                return path
    return None


#: Resolved once so the real-checkpoint sanity test skips, rather than fails,
#: when no approved COCO checkpoint has been provisioned.
_COCO_WEIGHTS = _coco_weights_path()


class SSLALPNetContractTests(unittest.TestCase):
    def test_shapes_keys_and_eval_has_no_alignment(self):
        model = SSLALPNet(_MockEncoder(8), channels=8)
        model.eval()
        images, masks, query, _ = _episode()
        outputs = model(images, masks, query)
        self.assertEqual(tuple(outputs["logits"].shape), (1, 2, 256, 256))
        self.assertEqual(tuple(outputs["query_features"].shape), (1, 8, 32, 32))
        self.assertEqual(tuple(outputs["support_features"].shape), (3, 8, 32, 32))
        self.assertIsNone(outputs["alignment_loss"])
        self.assertTrue(torch.isfinite(outputs["logits"]).all())

    def test_support_masks_must_be_binary(self):
        model = SSLALPNet(_MockEncoder(8), channels=8)
        images, masks, query, _ = _episode()
        bad = masks.clone()
        bad[0, 0, 0] = 0.5
        with self.assertRaises(ValueError):
            model(images, bad, query)

    def test_query_must_match_support_spatial_shape(self):
        model = SSLALPNet(_MockEncoder(8), channels=8)
        images, masks, _, _ = _episode()
        with self.assertRaises(ValueError):
            model(images, masks, torch.randn(1, 3, 128, 128))

    def test_non_finite_encoder_output_rejected(self):
        class _NanEncoder(nn.Module):
            def forward(self, images):
                return torch.full((images.shape[0], 8, 32, 32), float("nan"))

        model = SSLALPNet(_NanEncoder(), channels=8)
        images, masks, query, _ = _episode()
        with self.assertRaises(ValueError):
            model(images, masks, query)

    def test_channels_mismatch_rejected(self):
        images, masks, query, _ = _episode()
        model = SSLALPNet(_MockEncoder(8), channels=4)
        with self.assertRaises(ValueError):
            model(images, masks, query)


class SSLLossTests(unittest.TestCase):
    def _hand_case(self):
        logits = torch.tensor([[[[2.0, 0.0], [0.0, 2.0]],
                                [[0.0, 2.0], [2.0, 0.0]]]])
        mask = torch.tensor([[1, 0], [1, 1]])
        return logits, mask

    def test_hand_computed_class_weighted_cross_entropy(self):
        logits, mask = self._hand_case()
        outputs = {"logits": logits, "alignment_loss": None}
        # Per-pixel log-likelihoods: three foreground pixels and one background
        # pixel.  The weighted mean divides by the summed target weights.
        positive = math.log(math.exp(2.0) + 1.0)
        negative = math.log(1.0 + math.exp(-2.0))
        expected = (positive * 1.0 + positive * 0.05 + negative * 1.0 + positive * 1.0) / 3.05
        value = ssl_loss(outputs, mask)
        self.assertEqual(value.dtype, torch.float32)
        self.assertEqual(tuple(value.shape), ())
        self.assertAlmostEqual(value.item(), expected, places=6)
        reference = F.cross_entropy(logits, mask.long().unsqueeze(0),
                                    weight=torch.tensor([0.05, 1.0]))
        self.assertAlmostEqual(value.item(), reference.item(), places=6)

    def test_alignment_term_is_added(self):
        logits, mask = self._hand_case()
        outputs = {"logits": logits, "alignment_loss": torch.tensor(0.7)}
        base = ssl_loss({"logits": logits, "alignment_loss": None}, mask)
        self.assertAlmostEqual(ssl_loss(outputs, mask).item(), base.item() + 0.7, places=6)

    def test_non_binary_query_mask_rejected(self):
        logits, _ = self._hand_case()
        bad = torch.full((1, 2, 2), 2)
        with self.assertRaises(ValueError):
            ssl_loss({"logits": logits, "alignment_loss": None}, bad)


class ClassifierMaskTests(unittest.TestCase):
    def _inputs(self):
        torch.manual_seed(1)
        support = torch.randn(1, 4, 8, 8)
        query = torch.randn(1, 4, 8, 8)
        foreground = torch.zeros(1, 8, 8)
        foreground[0, 2:6, 2:6] = 1
        background_a = torch.zeros(1, 8, 8)
        background_a[0, 0:2, :] = 1
        background_b = torch.zeros(1, 8, 8)
        background_b[0, 6:8, :] = 1
        return support, query, foreground, background_a, background_b

    def test_explicit_background_mask_changes_background_scores(self):
        module = AdaptiveLocalPrototypeModule()
        module.eval()
        support, query, foreground, background_a, background_b = self._inputs()
        outputs_a = module(support, query, foreground, background_a)
        outputs_b = module(support, query, foreground, background_b)
        self.assertEqual(tuple(outputs_a.shape), (1, 2, 8, 8))
        # Background branch uses the supplied mask; the foreground branch does not.
        self.assertFalse(torch.allclose(outputs_a[:, 0], outputs_b[:, 0]))
        self.assertTrue(torch.allclose(outputs_a[:, 1], outputs_b[:, 1]))

    def test_default_background_is_complement(self):
        module = AdaptiveLocalPrototypeModule()
        module.eval()
        support, query, foreground, _, _ = self._inputs()
        default = module(support, query, foreground, None)
        complement = module(support, query, foreground, 1 - foreground)
        self.assertTrue(torch.allclose(default, complement))


class AlignmentTests(unittest.TestCase):
    def test_alignment_skipped_when_query_foreground_is_empty(self):
        model = SSLALPNet(_MockEncoder(8), channels=8)
        model.train()
        support_features = torch.randn(2, 8, 8, 8)
        query_features = torch.randn(1, 8, 8, 8)
        feature_logits = torch.zeros(1, 2, 8, 8)
        feature_logits[:, 0] = 1.0  # background wins everywhere
        masks = torch.zeros(2, 256, 256)
        masks[:, 64:192, 64:192] = 1
        loss = model.alignment_loss(support_features, query_features, feature_logits, masks)
        self.assertEqual(tuple(loss.shape), ())
        self.assertEqual(loss.item(), 0.0)

    def test_alignment_backprop_reaches_encoder_projection(self):
        model = SSLALPNet(_MockEncoder(8), channels=8)
        model.train()
        images, masks, query, query_mask = _episode()
        outputs = model(images, masks, query)
        alignment = outputs["alignment_loss"]
        self.assertIsNotNone(alignment)
        self.assertTrue(bool(torch.isfinite(alignment)))
        self.assertGreater(float(alignment.detach()), 0.0)
        loss = ssl_loss(outputs, query_mask)
        model.zero_grad(set_to_none=True)
        loss.backward()
        encoder = cast(_MockEncoder, model.encoder)
        grad = encoder.proj.weight.grad
        self.assertIsNotNone(grad)
        assert grad is not None
        self.assertTrue(bool(torch.isfinite(grad).all()))
        self.assertGreater(grad.abs().sum().item(), 0.0)


@unittest.skipUnless(torchvision is not None, "torchvision is not installed")
class COCOEncoderTests(unittest.TestCase):
    def test_architecture_only_mode(self):
        encoder = COCOResNet101Encoder(weights_path=None, channels=256)
        self.assertEqual(encoder.output_stride, 8)
        self.assertIsNone(encoder.coco_sha256)
        self.assertIsNone(encoder.weights_path)
        self.assertEqual(encoder.local_conv.weight.shape, (256, 2048, 1, 1))
        self.assertFalse(encoder.local_conv.bias)

    def test_missing_checkpoint_is_reported(self):
        with self.assertRaises(FileNotFoundError):
            COCOResNet101Encoder(weights_path="data/weights/does-not-exist.pth")

    @unittest.skipUnless(_COCO_WEIGHTS is not None, "approved COCO checkpoint is not present")
    def test_real_coco_weights_produce_os8_features(self):
        path = _coco_weights_path()
        encoder = COCOResNet101Encoder(weights_path=path, channels=256)
        encoder.eval()
        digest = encoder.coco_sha256
        self.assertIsNotNone(digest)
        assert digest is not None
        self.assertEqual(len(digest), 64)
        with torch.no_grad():
            features = encoder(torch.randn(1, 3, 256, 256))
        self.assertEqual(tuple(features.shape), (1, 256, 32, 32))  # output stride 8
        self.assertTrue(torch.isfinite(features).all())


if __name__ == "__main__":
    unittest.main()
