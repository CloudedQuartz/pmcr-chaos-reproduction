import hashlib
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from equation_pmcr import upstream as U


class TinyEncoder(nn.Module):
    def __init__(self, channels=8):
        super().__init__()
        self.conv = nn.Conv2d(3, channels, 3, stride=4, padding=1)
        self.calls = 0

    def forward(self, x, low_level=False):
        assert low_level is False
        self.calls += 1
        return F.relu(self.conv(x))


class FakeDeepLab(nn.Module):
    """Minimal child layout consumed by TVDeeplabRes101Encoder.__init__."""

    def __init__(self):
        super().__init__()
        self.backbone = nn.Identity()
        self.classifier = nn.Sequential(nn.Identity(), nn.Identity())


class TestUpstreamSource(unittest.TestCase):
    def test_pin_hashes_transforms_and_semantic_parity(self):
        source = U.load_upstream()
        manifest = source.manifest
        self.assertEqual(manifest["pin"], U.PIN)
        self.assertEqual(manifest["git_head"], U.PIN)
        self.assertTrue(manifest["git_status_clean"])
        for rel, expected in U.EXPECTED_SHA256.items():
            entry = manifest["files"][rel]
            self.assertEqual(entry["sha256"], expected)
            self.assertEqual(entry["expected_sha256"], expected)
            self.assertEqual(entry["git_blob_sha256"], expected)
            self.assertEqual(len(entry["adapted_sha256"]), 64)
            if U.SOURCE_TRANSFORMS[rel]:
                self.assertNotEqual(entry["adapted_sha256"], entry["sha256"])

        adapted = source.transformed_sources
        self.assertNotIn("matplotlib", adapted["models/alpmodule.py"])
        self.assertNotIn(".cuda()", adapted["models/alpmodule.py"])
        self.assertIn(
            "_pmcr_build_deeplab(use_coco_init)",
            adapted["models/backbone/torchvision_backbones.py"],
        )
        self.assertNotIn(
            "pretrained=use_coco_init",
            adapted["models/backbone/torchvision_backbones.py"],
        )
        # The only source-level CUDA allocation fixed is in alpmodule.
        raw_cuda_counts = {
            rel: (ROOT / "upstream" / "ssl-alpnet" / rel).read_text().count(".cuda()")
            for rel in U.EXPECTED_SHA256
        }
        self.assertEqual(raw_cuda_counts["models/alpmodule.py"], 1)
        self.assertEqual(raw_cuda_counts["models/grid_proto_fewshot.py"], 0)
        self.assertEqual(
            raw_cuda_counts["models/backbone/torchvision_backbones.py"], 0
        )
        parity = manifest["semantic_parity"]
        self.assertEqual(parity["author_forward"], "unaltered")
        self.assertEqual(parity["author_classifier"], "unaltered")
        self.assertEqual(parity["author_alignment"], "unaltered")
        self.assertIn("port", parity["alpmodule_cuda_clamp"])
        self.assertIn("no global stub", parity["matplotlib_import"])

    def test_cpu_device_preserving_clamp_in_grid_and_gridconv_plus(self):
        source = U.load_upstream()
        conv = source.MultiProtoAsConv(proto_grid=[2, 2], feature_hw=[8, 8])
        self.assertEqual(tuple(conv.avg_pool_op.kernel_size), (4, 4))
        for mode in ("gridconv", "gridconv+"):
            query = torch.randn(1, 1, 8, 8, 8, requires_grad=True)
            support = torch.randn(1, 1, 1, 8, 8, 8)
            mask = (torch.rand(1, 1, 1, 8, 8) > 0.2).float()
            score, _, _ = conv(query, support, mask, mode=mode, thresh=0.5)
            self.assertEqual(tuple(score.shape), (1, 1, 8, 8))
            self.assertTrue(torch.isfinite(score).all())
            score.sum().backward()
            self.assertIsNotNone(query.grad)
            self.assertTrue(torch.isfinite(query.grad).all())
            conv.zero_grad(set_to_none=True)

    def test_builder_contract_no_download(self):
        calls = {}

        class FakeModel:
            def load_state_dict(self, state, strict):
                calls["loaded"] = (state, strict)

        def factory(**kwargs):
            calls["kwargs"] = kwargs
            return FakeModel()

        model = U._build_deeplab(False, None, None, model_factory=factory)
        self.assertIsInstance(model, FakeModel)
        self.assertEqual(
            calls["kwargs"],
            {
                "weights": None,
                "weights_backbone": None,
                "num_classes": 21,
                "aux_loss": True,
                "progress": False,
            },
        )
        self.assertNotIn("loaded", calls)

        with self.assertRaises(RuntimeError):
            U._build_deeplab(True, None, None, model_factory=factory)

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "coco.pth"
            torch.save({"fc.weight": torch.zeros(1)}, path)
            sha = hashlib.sha256(path.read_bytes()).hexdigest()
            U._build_deeplab(True, path, sha, model_factory=factory)
            self.assertIn("loaded", calls)
            self.assertTrue(calls["loaded"][1])
            with self.assertRaises(RuntimeError):
                U._build_deeplab(True, path, "0" * 64, model_factory=factory)

    def test_grid_imports_adapted_backbone_submodule_and_builder(self):
        calls = []

        def builder(use_coco_init):
            calls.append(use_coco_init)
            return FakeDeepLab()

        source = U.load_upstream(builder=builder)
        self.assertIs(
            source.grid.TVDeeplabRes101Encoder,
            source.backbones.TVDeeplabRes101Encoder,
        )
        self.assertIs(
            source.backbones,
            sys.modules[f"{U.PACKAGE}.models.backbone.torchvision_backbones"],
        )

        cfg = {
            "which_model": "dlfcn_res101",
            "use_coco_init": False,
            "proto_grid_size": 2,
            "feature_hw": [8, 8],
            "cls_name": "grid_proto",
            "align": False,
        }
        with mock.patch(
            "torchvision.models.segmentation.deeplabv3_resnet101",
            side_effect=AssertionError("public torchvision constructor was called"),
        ):
            seg = source.FewShotSeg(in_channels=3, pretrained_path=None, cfg=cfg)
        self.assertEqual(calls, [False])
        self.assertIs(type(seg.encoder), source.grid.TVDeeplabRes101Encoder)
        self.assertIs(type(seg.encoder), source.backbones.TVDeeplabRes101Encoder)

        first = source.backbones
        second_source = U.load_upstream(builder=builder)
        self.assertIsNot(first, second_source.backbones)
        self.assertIs(
            sys.modules[f"{U.PACKAGE}.models.backbone.torchvision_backbones"],
            second_source.backbones,
        )

    def test_tiny_baseline_uses_author_classes_and_tuple4_forward(self):
        seg = U._upstream_baseline(
            None,
            None,
            coco_init=False,
            align=False,
            encoder_factory=lambda: TinyEncoder(),
            proto_grid_size=2,
            feature_hw=8,
        )
        self.assertTrue(type(seg).__module__.startswith(U.PACKAGE))
        self.assertTrue(type(seg.cls_unit).__module__.startswith(U.PACKAGE))
        self.assertTrue(type(seg.cls_unit).__module__.endswith("alpmodule"))
        self.assertEqual(seg.config["proto_grid_size"], 2)
        self.assertEqual(seg.config["feature_hw"], [8, 8])
        self.assertTrue(seg.test_encoder_injected)
        self.assertEqual(tuple(seg.cls_unit.avg_pool_op.kernel_size), (4, 4))

        support = torch.randn(1, 3, 32, 32)
        query = torch.randn(1, 3, 32, 32)
        mask = torch.zeros(1, 32, 32)
        mask[:, 8:16, 8:16] = 1.0
        result = seg(
            [[support]], [[mask]], [[1.0 - mask]], [query], False, None
        )
        self.assertEqual(len(result), 4)
        logits, align_loss, visualizes, assign_maps = result
        self.assertEqual(tuple(logits.shape), (1, 2, 32, 32))
        self.assertTrue(torch.isfinite(logits).all())
        self.assertTrue(torch.isfinite(torch.as_tensor(align_loss)))
        self.assertEqual(len(visualizes), 2)
        self.assertIsNotNone(assign_maps)

        val_logits, _, _, _ = seg(
            [[support]], [[mask]], [[1.0 - mask]], [query], True, 4
        )
        self.assertEqual(tuple(val_logits.shape), (1, 2, 32, 32))
        self.assertTrue(torch.isfinite(val_logits).all())

        # Exercise the actual author alignment loss with a prediction that has
        # both classes, avoiding the author's positive-class assumption.
        qry_fts = torch.randn(1, 8, 8, 8, requires_grad=True)
        supp_fts = torch.randn(1, 1, 8, 8, 8)
        pred = torch.zeros(1, 2, 32, 32)
        pred[:, 1, 8:16, 8:16] = 10.0
        fore = torch.zeros(1, 1, 32, 32)
        fore[:, :, 8:16, 8:16] = 1.0
        back = 1.0 - fore
        align = seg.alignLoss(qry_fts, pred, supp_fts, fore, back)
        self.assertEqual(align.ndim, 0)
        self.assertTrue(torch.isfinite(align))
        align.backward()
        self.assertIsNotNone(qry_fts.grad)
        self.assertTrue(torch.isfinite(qry_fts.grad).all())


if __name__ == "__main__":
    unittest.main()
