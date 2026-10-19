"""Integration tests for the PMCR model, decoder, and validation contracts.

Stdlib ``unittest`` + pure torch; run from the repository root with::

    python -m unittest discover -s tests -p test_model.py
"""

import math
import unittest
from typing import cast

import torch
from torch import nn

from pmcr.decoder import (AdaptiveLocalPrototypeClassifier, foreground_dice,
                          segmentation_loss)
from pmcr.encoder import TinyEncoder
from pmcr.model import PMCR

SEED = 0

ABLATIONS = {
    "baseline": (False, False),
    "pcm": (True, False),
    "crr": (False, True),
    "both": (True, True),
}


def _episode(shots=1, height=16, width=16, fg=(4, 12, 4, 12)):
    torch.manual_seed(SEED)
    support_images = torch.randn(shots, 3, height, width)
    support_masks = torch.zeros(shots, height, width)
    row0, row1, col0, col1 = fg
    support_masks[:, row0:row1, col0:col1] = 1
    query_image = torch.randn(1, 3, height, width)
    return support_images, support_masks, query_image


def _unpack(outputs):
    """Fetch PMCR forward outputs without its inferred dict value union."""
    return outputs["logits"], outputs["loss_be"], outputs["crr"]


class ConfigTests(unittest.TestCase):
    def test_defaults(self):
        model = PMCR()
        self.assertEqual(
            (model.channels, model.num_classes, model.max_shots), (32, 1, 1)
        )
        self.assertIsInstance(model.encoder, TinyEncoder)
        self.assertIsNotNone(model.pcm)
        self.assertIsNotNone(model.crr)
        self.assertIsInstance(model.decoder, AdaptiveLocalPrototypeClassifier)

    def test_invalid_config_rejected(self):
        bad_configs: list = [
            {"channels": 0},
            {"channels": True},
            {"num_classes": -1},
            {"max_shots": 0},
            {"max_shots": 1.5},
        ]
        for kwargs in bad_configs:
            with self.subTest(**kwargs), self.assertRaises(ValueError):
                PMCR(**kwargs)

    def test_tiny_encoder_os8_group_norm(self):
        encoder = TinyEncoder(8)
        output = encoder(torch.randn(2, 3, 32, 32))
        self.assertEqual(tuple(output.shape), (2, 8, 4, 4))  # OS8
        self.assertTrue(any(isinstance(m, nn.GroupNorm) for m in encoder.layers))


class _RecordingEncoder(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.inner = TinyEncoder(channels)
        self.seen: tuple[int, ...] | None = None

    def forward(self, images):
        self.seen = tuple(images.shape)
        return self.inner(images)


class _WrongChannelsEncoder(nn.Module):
    def forward(self, images):
        return torch.zeros(images.shape[0], 3, images.shape[-2] // 8, images.shape[-1] // 8)


class _NanEncoder(nn.Module):
    def forward(self, images):
        return torch.full((images.shape[0], 8, 2, 2), float("nan"))


class _RankEncoder(nn.Module):
    def forward(self, images):
        return torch.zeros(images.shape[0], 8)


class InjectedEncoderContractTests(unittest.TestCase):
    def test_injected_encoder_is_used(self):
        torch.manual_seed(SEED)
        encoder = _RecordingEncoder(8)
        model = PMCR(channels=8, encoder=encoder, pcm_enabled=False, crr_enabled=False)
        images, masks, query = _episode()
        outputs = model(images, masks, query)
        self.assertIs(model.encoder, encoder)
        self.assertEqual(encoder.seen, (2, 3, 16, 16))  # support + query batched
        self.assertEqual(tuple(outputs["logits"].shape), (1, 2, 16, 16))

    def test_encoder_contract_violations_rejected(self):
        images, masks, query = _episode()
        for encoder in (_WrongChannelsEncoder(), _NanEncoder(), _RankEncoder()):
            name = type(encoder).__name__
            with self.subTest(encoder=name), self.assertRaises(ValueError):
                model = PMCR(
                    channels=8, encoder=encoder, pcm_enabled=False, crr_enabled=False
                )
                model(images, masks, query)


class AblationTests(unittest.TestCase):
    def test_all_four_ablations_shapes_and_backward(self):
        for name, (pcm_on, crr_on) in ABLATIONS.items():
            with self.subTest(ablation=name):
                torch.manual_seed(SEED)
                model = PMCR(channels=8, pcm_enabled=pcm_on, crr_enabled=crr_on)
                model.train()
                images, masks, query = _episode()
                query_mask = masks[:1].long()
                outputs = model(images, masks, query, class_id=0)
                logits, loss_be, crr_output = _unpack(outputs)
                self.assertEqual(tuple(logits.shape), (1, 2, 16, 16))
                self.assertTrue(torch.isfinite(logits).all())
                self.assertEqual(tuple(loss_be.shape), ())
                self.assertTrue(torch.isfinite(loss_be))
                self.assertEqual(crr_output is not None, crr_on)
                if not pcm_on:
                    # PCM disabled (or bypassed) contributes an exact zero.
                    self.assertEqual(loss_be.item(), 0.0)
                loss = segmentation_loss(logits, query_mask, loss_be)["total"]
                self.assertTrue(torch.isfinite(loss))
                model.zero_grad(set_to_none=True)
                loss.backward()
                encoder_params = list(model.encoder.parameters())
                encoder_grads = [p.grad for p in encoder_params if p.grad is not None]
                self.assertTrue(encoder_grads)
                self.assertTrue(all(torch.isfinite(g).all() for g in encoder_grads))
                all_params = list(model.parameters())
                all_grads = [p.grad for p in all_params if p.grad is not None]
                self.assertTrue(all_grads)
                self.assertTrue(all(torch.isfinite(g).all() for g in all_grads))


class PCMLargeRegressionTests(unittest.TestCase):
    """256x256 regression: without per-context output mean-normalization the
    joint-stage sigmoid saturated and zeroed PCM QKV gradients at 32x32 features."""

    def setUp(self):
        self.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    def tearDown(self):
        torch.set_num_threads(self.threads)

    def _episode_256(self):
        # 256 input -> TinyEncoder yields 32x32 features; the 128x128 image
        # foreground becomes the reviewed 16x16 foreground at feature resolution
        # (nearest downsampling by the factor-8 encoder).
        return _episode(shots=1, height=256, width=256, fg=(0, 128, 0, 128))

    def _assert_qkv_grads_finite_and_nonzero(self, model, context):
        named = list(model.pcm.named_parameters())
        self.assertEqual(len(named), 9, "expected 9 PCM QKV projections")
        for name, parameter in named:
            grad = parameter.grad
            self.assertIsNotNone(grad, f"{context}: {name}")
            assert grad is not None
            self.assertTrue(bool(torch.isfinite(grad).all()), f"{context}: {name}")
            self.assertGreater(grad.abs().sum().item(), 0.0, f"{context}: {name}")

    def test_256_input_qkv_grads_finite_and_nonzero(self):
        torch.manual_seed(SEED)
        model = PMCR(channels=32, prototypes=16)
        model.train()
        images, masks, query = self._episode_256()
        with torch.no_grad():
            features = model.encoder(torch.cat((images, query), dim=0))
        self.assertEqual(tuple(features.shape), (2, 32, 32, 32))
        logits, loss_be, _ = _unpack(model(images, masks, query, class_id=0))
        self.assertEqual(tuple(logits.shape), (1, 2, 256, 256))
        total = segmentation_loss(logits, masks[:1].long(), loss_be)["total"]
        self.assertTrue(bool(torch.isfinite(total)))
        self.assertTrue(bool(torch.isfinite(loss_be)))
        self.assertNotEqual(loss_be.item(), 0.0, "PCM branch must be engaged")
        model.zero_grad(set_to_none=True)
        total.backward()
        self._assert_qkv_grads_finite_and_nonzero(model, "single step")

    def test_four_optimizer_steps_stay_finite_and_nonzero(self):
        torch.manual_seed(SEED)
        model = PMCR(channels=32, prototypes=16)
        model.train()
        images, masks, query = self._episode_256()
        query_mask = masks[:1].long()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        for step in range(4):
            with self.subTest(step=step):
                optimizer.zero_grad(set_to_none=True)
                logits, loss_be, _ = _unpack(
                    model(images, masks, query, class_id=0)
                )
                total = segmentation_loss(logits, query_mask, loss_be)["total"]
                self.assertTrue(bool(torch.isfinite(total)))
                self.assertGreater(total.abs().item(), 0.0)
                total.backward()
                self._assert_qkv_grads_finite_and_nonzero(model, f"step {step}")
                optimizer.step()


class DecoderHandTests(unittest.TestCase):
    def test_prototype_score_weighted_aggregation_by_hand(self):
        classifier = AdaptiveLocalPrototypeClassifier(scale=1.0)
        prototypes = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
        query = torch.tensor([[[[2.0]], [[1.0]]]])  # [1, 2, 1, 1]
        score = classifier.prototype_score(prototypes, query)
        # Cosines against the L2-normalized query [2, 1]/sqrt(5):
        first = 2.0 / math.sqrt(5.0)
        second = 1.0 / math.sqrt(5.0)
        weight_first = math.exp(first) / (math.exp(first) + math.exp(second))
        expected = weight_first * first + (1.0 - weight_first) * second
        self.assertEqual(tuple(score.shape), (1, 1, 1))
        self.assertAlmostEqual(score.item(), expected, places=5)

    def test_tiny_foreground_falls_back_to_global_prototypes(self):
        torch.manual_seed(SEED)
        classifier = AdaptiveLocalPrototypeClassifier()
        classifier.eval()  # 2x2 evaluation windows
        support = torch.randn(2, 4, 8, 8)
        query = torch.randn(1, 4, 8, 8)
        masks = torch.zeros(2, 8, 8)
        masks[0, 0, 0] = 1  # one pixel: pooled windows never exceed 0.95
        masks[1, 0, 1] = 1
        logits = classifier(support, query, masks)
        self.assertEqual(tuple(logits.shape), (1, 2, 8, 8))
        self.assertTrue(torch.isfinite(logits).all())
        mask = masks.unsqueeze(1)
        global_fg = (support * mask).sum((-2, -1)) / (mask.sum((-2, -1)) + 1e-6)
        # No local region above threshold: the foreground branch must be the
        # single mean global prototype, not the per-shot pair.
        mean_global = global_fg.mean(dim=0, keepdim=True)
        expected_fg = classifier.prototype_score(mean_global, query)
        # The decoder loop appends background first: channel 1 is foreground.
        torch.testing.assert_close(logits[:, 1], expected_fg)

    def test_background_global_fallback_when_no_background_exists(self):
        classifier = AdaptiveLocalPrototypeClassifier()
        classifier.eval()
        support = torch.randn(1, 4, 8, 8)
        query = torch.randn(1, 4, 8, 8)
        masks = torch.ones(1, 8, 8)  # every pixel is foreground
        logits = classifier(support, query, masks)
        self.assertTrue(torch.isfinite(logits).all())
        # No background pixels: the global background prototype is the zero
        # vector, so the background branch (channel 0: global fallback, no
        # local candidates) scores exactly 0.
        self.assertTrue(torch.allclose(logits[:, 0], torch.zeros_like(logits[:, 0])))

    def test_segmentation_loss_aggregate_dice_hand_computed(self):
        logits = torch.tensor([[[[2.0, -1.0], [0.5, 1.5]],
                                [[0.0, 2.0], [-0.5, 0.25]]]])
        mask = torch.tensor([[1, 0], [1, 1]])
        be = torch.tensor(0.25)
        out = segmentation_loss(logits, mask, be)

        def pair(a, b):
            first, second = math.exp(a), math.exp(b)
            return first / (first + second), second / (first + second)

        sites = {
            (0, 0): (2.0, 0.0),
            (0, 1): (-1.0, 2.0),
            (1, 0): (0.5, -0.5),
            (1, 1): (1.5, 0.25),
        }
        truth = {(0, 0): 1, (0, 1): 0, (1, 0): 1, (1, 1): 1}
        probs = {key: pair(*value) for key, value in sites.items()}
        ce = -sum(math.log(probs[key][truth[key]]) for key in sites) / 4 / 2
        # Aggregate all-channel Dice (Eq. 16): one-hot G holds class c in
        # channel c, so (P*G) picks p0 where the mask is 0 and p1 where it
        # is 1; (P+G) equals 2 per pixel over both channels.
        intersection = sum(probs[key][0] if truth[key] == 0 else probs[key][1]
                           for key in sites)
        dice = 1 - 2 * intersection / 8.0
        total = ce + dice + 0.5 * 0.25
        self.assertAlmostEqual(out["ce"].item(), ce, places=5)
        self.assertAlmostEqual(out["dice"].item(), dice, places=5)
        self.assertAlmostEqual(out["be"].item(), 0.25, places=6)
        self.assertAlmostEqual(out["total"].item(), total, places=5)
        # Regression guard: the aggregate must not be the mean of per-class
        # Dice values (old behavior differs by ~0.068 on these inputs).
        old_inter0 = sum(probs[key][0] for key in sites if truth[key] == 0)
        old_inter1 = sum(probs[key][1] for key in sites if truth[key] == 1)
        old_dice = ((1 - 2 * old_inter0 / 5.0) + (1 - 2 * old_inter1 / 7.0)) / 2
        self.assertGreater(abs(old_dice - dice), 0.05)

    def test_segmentation_loss_input_checks(self):
        logits = torch.zeros(1, 2, 4, 4)
        with self.assertRaises(ValueError):
            segmentation_loss(logits, torch.full((4, 4), 0.5), torch.tensor(0.0))
        with self.assertRaises(ValueError):
            segmentation_loss(logits, torch.zeros(1, 4, 5), torch.tensor(0.0))

    def test_foreground_dice_hand_values(self):
        logits = torch.tensor([[[[1.0, 0.0], [0.0, 1.0]],
                                [[0.0, 1.0], [1.0, 0.0]]]])
        mask = torch.tensor([[1, 1], [0, 0]])
        # predicted {(0,1),(1,0)}, truth {(0,0),(0,1)} -> 2*1 / (2+2) = 0.5
        self.assertAlmostEqual(foreground_dice(logits, mask), 0.5, places=6)
        # two empty masks score one
        empty_logits = torch.zeros(1, 2, 2, 2)
        self.assertEqual(foreground_dice(empty_logits, torch.zeros(2, 2)), 1.0)


class MaskRepairTests(unittest.TestCase):
    def test_tiny_foreground_repaired_for_crr(self):
        # Foreground at (4,4) is dropped by nearest 16->2 downsampling; the
        # explicit max-pool repair must restore it, otherwise CRR raises on
        # the now-empty support mask.
        torch.manual_seed(SEED)
        model = PMCR(channels=8, pcm_enabled=False, crr_enabled=True)
        model.train()
        images, masks, query = _episode(fg=(4, 5, 4, 5))
        outputs = model(images, masks, query, class_id=0)
        self.assertIsNotNone(outputs["crr"])
        self.assertEqual(tuple(outputs["logits"].shape), (1, 2, 16, 16))

    def test_soft_mask_falls_back_to_binary_when_bilinear_vanishes(self):
        class _RecordingDecoder(AdaptiveLocalPrototypeClassifier):
            def __init__(self):
                super().__init__()
                self.incoming: list[torch.Tensor] = []

            def forward(self, support_features, query_features, support_masks):
                self.incoming.append(support_masks.detach().clone())
                return super().forward(support_features, query_features, support_masks)

        # Foreground at pixel (0,0): bilinear 16->2 samples input coordinates
        # 3.5/11.5, so the soft mask is exactly zero and only the documented
        # fallback can deliver foreground to the decoder.
        torch.manual_seed(SEED)
        model = PMCR(channels=8, pcm_enabled=False, crr_enabled=False)
        recorder = _RecordingDecoder()
        model.decoder = recorder
        images, masks, query = _episode(fg=(0, 1, 0, 1))
        model(images, masks, query)
        self.assertTrue(recorder.incoming)
        self.assertGreater(recorder.incoming[-1].sum().item(), 0)
        # When the soft mask survives, the fallback must not fire: the
        # decoder then sees fractional bilinear values, not binary ones.
        images, masks, query = _episode(fg=(4, 12, 4, 12))
        model(images, masks, query)
        surviving = recorder.incoming[-1]
        self.assertTrue(((surviving > 0) & (surviving < 1)).any())
        self.assertTrue(torch.isfinite(surviving).all())


class ValidInputChecks(unittest.TestCase):
    def setUp(self):
        self.model = PMCR(channels=8, pcm_enabled=False, crr_enabled=False)
        self.images, self.masks, self.query = _episode()

    def _expect_rejected(self, **overrides):
        images = overrides.get("images", self.images)
        masks = overrides.get("masks", self.masks)
        query = overrides.get("query", self.query)
        class_id = overrides.get("class_id", 0)
        with self.assertRaises(ValueError):
            self.model(images, masks, query, class_id=class_id)

    def test_non_tensor_masks_raise_value_error_not_attribute_error(self):
        for bad in (None, [[0.0] * 16] * 16, "mask"):
            with self.subTest(type=type(bad).__name__), self.assertRaises(ValueError):
                self.model(self.images, bad, self.query)

    def test_class_id_checks(self):
        for bad in (True, 1, -1, 0.5, "0"):
            with self.subTest(class_id=bad):
                self._expect_rejected(class_id=bad)

    def test_image_checks(self):
        self._expect_rejected(query=self.query.squeeze(0))  # wrong rank
        self._expect_rejected(images=self.images[:, :1])  # missing channel
        broken = self.images.clone()
        broken[0, 0, 0, 0] = float("nan")
        self._expect_rejected(images=broken)
        broken = self.images.clone()
        broken[0, 0, 0, 0] = float("inf")
        self._expect_rejected(images=broken)
        self._expect_rejected(images=self.images.long())  # not floating point
        self._expect_rejected(query=self.query.double())  # dtype mismatch

    def test_geometry_and_mask_checks(self):
        images, masks, query = _episode(shots=2)  # exceeds max_shots
        self._expect_rejected(images=images, masks=masks, query=query)
        images, masks, query = _episode(height=4, width=4)  # below 8 pixels
        self._expect_rejected(images=images, masks=masks, query=query)
        self._expect_rejected(query=torch.randn(1, 3, 8, 8))  # spatial mismatch
        bad = self.masks.clone()
        bad[0, 0, 0] = 0.5
        self._expect_rejected(masks=bad)  # non-binary
        self._expect_rejected(masks=torch.ones_like(self.masks))  # no background
        self._expect_rejected(masks=torch.zeros_like(self.masks))  # no foreground


class MemoryTests(unittest.TestCase):
    def test_forward_never_mutates_memory_and_update_is_explicit(self):
        torch.manual_seed(SEED)
        model = PMCR(channels=8, pcm_enabled=False, crr_enabled=True)
        crr = model.crr
        if crr is None:
            self.fail("crr branch not constructed")
        memory = cast(torch.Tensor, crr.memory)
        memory_valid = cast(torch.Tensor, crr.memory_valid)
        model.train()
        images, masks, query = _episode()
        before_memory = memory.clone()
        before_valid = memory_valid.clone()
        outputs = model(images, masks, query, class_id=0)
        outputs = model(images, masks, query, class_id=0)
        self.assertTrue(torch.equal(memory, before_memory))
        self.assertTrue(torch.equal(memory_valid, before_valid))
        # buffers are checkpointed
        state = model.state_dict()
        self.assertIn("crr.memory", state)
        self.assertIn("crr.memory_valid", state)
        # only the explicit call writes
        model.update_memory(0, outputs)
        self.assertFalse(torch.equal(memory_valid, before_valid))
        model.eval()
        with self.assertRaises(RuntimeError):
            model.update_memory(0, outputs)


class PCMDisabledTests(unittest.TestCase):
    def test_pcm_disabled_inference_identical_with_same_encoder_state(self):
        torch.manual_seed(SEED)
        with_pcm = PMCR(channels=8, pcm_enabled=True, crr_enabled=False)
        without_pcm = PMCR(channels=8, pcm_enabled=False, crr_enabled=False)
        result = without_pcm.load_state_dict(with_pcm.state_dict(), strict=False)
        self.assertEqual(list(result.missing_keys), [])
        self.assertTrue(result.unexpected_keys)
        self.assertTrue(all(key.startswith("pcm.") for key in result.unexpected_keys))
        with_pcm.eval()
        without_pcm.eval()
        images, masks, query = _episode()
        with torch.no_grad():
            auxiliary_off = with_pcm(images, masks, query, compute_auxiliary=False)
            auxiliary_on = with_pcm(images, masks, query, compute_auxiliary=True)
            disabled_a = without_pcm(images, masks, query, compute_auxiliary=True)
            disabled_b = without_pcm(images, masks, query, compute_auxiliary=True)
        off_logits, off_be, _ = _unpack(auxiliary_off)
        on_logits, on_be, _ = _unpack(auxiliary_on)
        a_logits, a_be, _ = _unpack(disabled_a)
        b_logits, _, _ = _unpack(disabled_b)
        # PCM is a parallel auxiliary: it never perturbs the logits, and a
        # PCM-disabled model with the same shared weights is bit-identical.
        torch.testing.assert_close(off_logits, on_logits)
        torch.testing.assert_close(a_logits, off_logits)
        torch.testing.assert_close(a_logits, b_logits)
        self.assertEqual(off_be.item(), 0.0)
        self.assertEqual(a_be.item(), 0.0)
        self.assertTrue(torch.isfinite(on_be))


if __name__ == "__main__":
    unittest.main()
