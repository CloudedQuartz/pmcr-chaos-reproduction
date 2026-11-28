import json
import unittest
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from equation_pmcr.factory import ExecutionProtocol, build_model, make_loss
from equation_pmcr.upstream import _upstream_baseline

ROOT = Path(__file__).resolve().parents[1]


class TinyEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 256, 3, padding=1, bias=False)
    def forward(self, x, low_level=False):
        return F.adaptive_avg_pool2d(self.conv(x).relu(), (8, 8))


def choices():
    return json.loads((ROOT / 'examples/standard-sinkhorn.json').read_text())


def author(align=False):
    return _upstream_baseline(align=align, coco_init=False, encoder_factory=TinyEncoder,
                              proto_grid_size=2, feature_hw=8)


def protocol():
    return ExecutionProtocol(ot_iterations=1000, ot_tolerance=1e-5, query_descriptors=4,
                              relation_dim=16, kernel_size=3, kernel_padding=1,
                              feature_hw=8, prototype_grid=2)


class FactoryTests(unittest.TestCase):
    def test_fixed_equation_shapes_and_actual_author_classifier(self):
        torch.manual_seed(31)
        model = build_model(choices(), protocol(), pcm_enabled=True, crr_enabled=True,
                            stage='gt', test_author=author()).double().train()
        support = torch.randn(1, 3, 64, 64, dtype=torch.float64) * .01
        query = torch.randn_like(support)
        mask = torch.zeros(1, 64, 64, dtype=torch.bool)
        mask[:, :32, :32] = True
        out = model(support, query, mask, class_id=4)
        self.assertEqual(out['logits'].shape, (1, 2, 64, 64))
        target = torch.zeros(1, 64, 64, dtype=torch.long)
        target[:, 16:48, 16:48] = 1
        terms = make_loss(stage='gt', pcm_enabled=True, dice_enabled=True)(out, target)
        self.assertTrue(torch.isfinite(terms['total']))
        terms['total'].backward()
        self.assertTrue(any(p.grad is not None for p in model.parameters()))
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))
        self.assertTrue(model.crr_pending if hasattr(model, 'crr_pending') else out['crr_pending'])
        model.update_bank()
        self.assertTrue(model.encoder_bridge.crr.equations.memory.valid[3].any())
        self.assertFalse(model.encoder_bridge.crr.equations.memory.valid[:3].any())
        self.assertIn('_pmcr_ssl_alpnet', type(model.few_shot_seg.cls_unit).__module__)

    def test_baseline_loss_equals_ce_divided_by_two(self):
        logits = torch.tensor([[[[1., -1.]], [[-1., 1.]]]], requires_grad=True)
        target = torch.tensor([[[0, 1]]])
        out = {'logits': logits, 'loss_be': logits.new_zeros(())}
        terms = make_loss(stage='gt', pcm_enabled=False, dice_enabled=False)(out, target)
        torch.testing.assert_close(terms['total'], F.cross_entropy(logits, target) / 2)
        self.assertEqual(float(terms['dice']), 0.)

    def test_ssl_uses_author_alignment_and_not_dice(self):
        logits = torch.randn(1, 2, 4, 4, dtype=torch.float64)
        target = torch.zeros(1, 4, 4, dtype=torch.long)
        align = torch.tensor(.25, dtype=torch.float64)
        loss = make_loss(stage='ssl', pcm_enabled=False, dice_enabled=False)
        observed = loss({'logits': logits, 'align_loss': align}, target)['total']
        expected = F.cross_entropy(logits, target, weight=logits.new_tensor([.05, 1.])) + align
        torch.testing.assert_close(observed, expected)

    def test_unsupported_solver_gradient_rejected_before_cnn(self):
        selected = choices()
        selected['transport'] = 'printed-positive'
        with self.assertRaises(ValueError):
            build_model(selected, protocol(), pcm_enabled=True, crr_enabled=False, stage='gt')

    def test_stage_is_not_inferred_or_silently_mixed(self):
        with self.assertRaises(ValueError):
            build_model(choices(), protocol(), pcm_enabled=True, crr_enabled=False, stage='ssl')
        with self.assertRaises(ValueError):
            make_loss(stage='ssl', pcm_enabled=False, dice_enabled=True)


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main()
