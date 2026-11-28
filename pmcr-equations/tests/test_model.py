import sys
import unittest
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from equation_pmcr import upstream as U
from equation_pmcr.model import PMCR, PMCRModel


class TinyEncoder(nn.Module):
    def __init__(self, channels=8):
        super().__init__()
        self.conv = nn.Conv2d(3, channels, 3, stride=4, padding=1)
        self.calls = 0

    def forward(self, x, low_level=False):
        assert low_level is False
        self.calls += 1
        return F.relu(self.conv(x))


class FakePCM(nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = 0
        self.shapes = []
        self.mask_dtype = None

    def forward(self, support, query, latent_mask):
        self.calls += 1
        self.shapes.append((tuple(support.shape), tuple(query.shape), tuple(latent_mask.shape)))
        self.mask_dtype = latent_mask.dtype
        return {
            "loss_be": (support.mean() * query.mean()).pow(2) * 0.01,
            "diagnostics": {"source": "fake"},
        }


class FakeCRR(nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = 0
        self.seen = []
        self.updates = []

    def forward(self, support, query, support_mask, *, class_id, foreground_area):
        self.calls += 1
        self.seen.append(
            (
                tuple(support.shape),
                tuple(query.shape),
                tuple(support_mask.shape),
                class_id,
                foreground_area,
            )
        )
        return {
            "features": query + 0.25,
            "centroids": support[:, :2, :2].mean(dim=(1, 2)).unsqueeze(0),
            "diagnostics": {"class_id": class_id},
        }

    def update_memory(self, class_id, centroids):
        self.updates.append((class_id, centroids.detach().clone()))


def build(pcm=None, crr=None, align=False, num_classes=4):
    tiny = TinyEncoder()
    seg = U._upstream_baseline(
        None,
        None,
        coco_init=False,
        align=align,
        encoder_factory=lambda: tiny,
        proto_grid_size=2,
        feature_hw=8,
    )
    model = PMCR(seg, pcm=pcm, crr=crr, num_classes=num_classes)
    return model, tiny


def episode():
    support = torch.randn(1, 3, 32, 32)
    query = torch.randn(1, 3, 32, 32)
    mask = torch.zeros(1, 32, 32)
    mask[:, 8:16, 8:16] = 1.0
    return support, query, mask


class TestPMCRIntegration(unittest.TestCase):
    def test_actual_upstream_classifier_alignment_and_bridge(self):
        pcm, crr = FakePCM(), FakeCRR()
        model, tiny = build(pcm=pcm, crr=crr)
        self.assertIs(model.few_shot_seg.cls_unit, model.seg.cls_unit)
        self.assertTrue(type(model.few_shot_seg).__module__.startswith(U.PACKAGE))
        self.assertTrue(type(model.few_shot_seg.cls_unit).__module__.startswith(U.PACKAGE))
        self.assertTrue(
            type(model.few_shot_seg).forward.__module__.startswith(U.PACKAGE)
        )
        self.assertEqual(model.compatibility["mask_projector"], "nearest")
        self.assertEqual(model.encoder_bridge.mask_projector_name, "nearest")

        support, query, mask = episode()
        out = model(support, query, mask, class_id=1)
        self.assertEqual(
            set(
                [
                    "logits",
                    "align_loss",
                    "loss_be",
                    "crr",
                    "pcm",
                    "crr_pending",
                    "features",
                ]
            ).issubset(out),
            True,
        )
        self.assertEqual(tuple(out["logits"].shape), (1, 2, 32, 32))
        self.assertEqual(out["align_loss"].ndim, 0)
        self.assertEqual(out["loss_be"].ndim, 0)
        self.assertTrue(torch.isfinite(out["logits"]).all())
        self.assertTrue(torch.isfinite(out["align_loss"]))
        self.assertTrue(torch.isfinite(out["loss_be"]))
        self.assertEqual(tiny.calls, 1)
        self.assertEqual(pcm.calls, 1)
        self.assertEqual(crr.calls, 1)
        self.assertEqual(
            pcm.shapes[0],
            ((8, 8, 8), (8, 8, 8), (8, 8)),
        )
        self.assertEqual(pcm.mask_dtype, torch.bool)
        self.assertEqual(
            crr.seen[0],
            ((8, 8, 8), (8, 8, 8), (8, 8), 1, 64),
        )
        self.assertTrue(
            torch.allclose(
                out["features"]["refined_query"],
                out["features"]["query"] + 0.25,
            )
        )
        self.assertTrue(
            torch.equal(
                out["features"]["support"], out["features"]["support"]
            )
        )
        self.assertTrue(out["crr_pending"])
        self.assertTrue(model.bank_update_enabled)
        self.assertTrue(model.has_crr)

        (out["align_loss"] + out["loss_be"]).backward()
        self.assertIsNotNone(tiny.conv.weight.grad)
        self.assertTrue(out["logits"].requires_grad)
        self.assertIsNotNone(out["logits"].grad_fn)
        self.assertEqual(float(out["loss_be"].detach()) > 0.0, True)

        model.update_bank(1)
        self.assertEqual(len(crr.updates), 1)
        self.assertEqual(crr.updates[0][0], 1)
        self.assertFalse(crr.updates[0][1].requires_grad)
        self.assertFalse(model._bank_pending)
        self.assertFalse(model.bank_update_enabled)
        with self.assertRaises(RuntimeError):
            model.update_bank(1)

    def test_pcm_training_only_crr_gt_inference_and_ssl_bank_guard(self):
        pcm, crr = FakePCM(), FakeCRR()
        model, tiny = build(pcm=pcm, crr=crr)
        model.eval()
        support, query, mask = episode()
        out = model(support, query, mask, class_id=3, isval=False)
        self.assertEqual(pcm.calls, 0)
        self.assertEqual(crr.calls, 1)
        self.assertEqual(crr.seen[0][3], 3)
        self.assertGreater(crr.seen[0][4], 0)
        self.assertEqual(float(out["loss_be"].detach()), 0.0)
        self.assertFalse(out["crr_pending"])
        with self.assertRaises(RuntimeError):
            model.update_bank(3)

        model.train()
        model.set_ssl_mode(True)
        ssl_out = model(support, query, mask, class_id=0)
        self.assertEqual(crr.calls, 1)
        self.assertIsNone(ssl_out["crr"])
        self.assertFalse(model.bank_update_enabled)
        with self.assertRaises(RuntimeError):
            model.update_bank(0)
        model.set_ssl_mode(False)

    def test_val_wsize_actual_classifier_path(self):
        pcm, crr = FakePCM(), FakeCRR()
        model, tiny = build(pcm=pcm, crr=crr)
        support, query, mask = episode()
        out = model(support, query, mask, class_id=2, isval=True, val_wsize=4)
        self.assertEqual(tuple(out["logits"].shape), (1, 2, 32, 32))
        self.assertTrue(torch.isfinite(out["logits"]).all())
        self.assertEqual(tiny.calls, 1)
        self.assertEqual(pcm.calls, 1)

    def test_validation_registry_reentrancy_and_context_cleanup(self):
        pcm, crr = FakePCM(), FakeCRR()
        model, _ = build(pcm=pcm, crr=crr)
        support, query, mask = episode()
        with self.assertRaises(ValueError):
            model(support.repeat(2, 1, 1, 1), query.repeat(2, 1, 1, 1), mask.repeat(2, 1, 1), class_id=1)
        bad_mask = mask.clone()
        bad_mask[0, 0, 0] = 0.5
        with self.assertRaises(ValueError):
            model(support, query, bad_mask, class_id=1)
        with self.assertRaises(ValueError):
            model(support, query, mask)
        with self.assertRaises(ValueError):
            model(support, query, mask, class_id=1, isval=True)
        with self.assertRaises(ValueError):
            model(support, query, mask, class_id=0)
        with self.assertRaises(ValueError):
            model(support, query, mask, class_id=5)

        self.assertEqual(model.register_class("liver", 1), 1)
        self.assertEqual(model.register_class("liver", 1), 1)
        with self.assertRaises(ValueError):
            model.register_class("liver", 2)
        with self.assertRaises(ValueError):
            model.register_class("kidney", 1)
        with self.assertRaises(ValueError):
            model.register_class("spleen", 0)
        out = model(support, query, mask, class_id="liver")
        self.assertEqual(crr.seen[-1][3], 1)
        self.assertIsNotNone(out["logits"])

        model.encoder_bridge.begin_episode(mask, 1)
        with self.assertRaises(RuntimeError):
            model(support, query, mask, class_id=1)
        self.assertIsNone(model.encoder_bridge._context)
        self.assertFalse(model._active)
        model.encoder_bridge.begin_episode(mask, 1)
        with self.assertRaises(RuntimeError):
            model.encoder_bridge.begin_episode(mask, 1)
        model.encoder_bridge.end_episode()
        self.assertEqual(PMCRModel, PMCR)

    def test_export_upstream_state_roundtrip_and_single_bridge_registration(self):
        model, tiny = build(pcm=FakePCM(), crr=FakeCRR())
        duplicate_prefixes = [
            key
            for key in model.state_dict()
            if key.startswith("encoder_bridge.")
        ]
        self.assertEqual(duplicate_prefixes, [])
        self.assertIs(model.few_shot_seg.encoder, model.encoder_bridge)

        export = model.export_upstream_state()
        expected = len(tiny.state_dict()) + len(
            model.few_shot_seg.cls_unit.state_dict()
        )
        self.assertEqual(len(export), expected)
        for key in export:
            self.assertTrue(
                key.startswith("encoder.") or key.startswith("cls_unit.")
            )
            self.assertNotIn("pcm", key)
            self.assertNotIn("crr", key)
        self.assertFalse(any("few_shot_seg" in key for key in export))

        plain = U._upstream_baseline(
            None,
            None,
            coco_init=False,
            align=True,
            encoder_factory=lambda: TinyEncoder(),
            proto_grid_size=2,
            feature_hw=8,
        )
        plain.load_state_dict(export, strict=True)
        self.assertTrue(
            torch.equal(
                plain.encoder.conv.weight,
                model.few_shot_seg.encoder.encoder.conv.weight,
            )
        )
        self.assertTrue(
            torch.equal(
                plain.encoder.conv.bias,
                model.few_shot_seg.encoder.encoder.conv.bias,
            )
        )

    def test_without_pcm_or_crr_still_uses_author_path(self):
        model, tiny = build(pcm=None, crr=None, align=False)
        support, query, mask = episode()
        out = model(support, query, mask)
        self.assertEqual(tiny.calls, 1)
        self.assertIsNone(out["pcm"])
        self.assertIsNone(out["crr"])
        self.assertEqual(float(out["loss_be"].detach()), 0.0)
        self.assertFalse(out["crr_pending"])
        self.assertEqual(tuple(out["logits"].shape), (1, 2, 32, 32))
        out["logits"].sum().backward()
        self.assertIsNotNone(tiny.conv.weight.grad)


if __name__ == "__main__":
    unittest.main()
