"""CPU-only architecture check: actual author ResNet101/ALP, random test weights.

This is not training, not a COCO-weight check and not an accuracy experiment.
"""
import unittest
from unittest import mock

import torch

from equation_pmcr.model import PMCR
from equation_pmcr.upstream import _upstream_baseline


class ActualBaselineTests(unittest.TestCase):
    def test_real_author_backbone_shape_and_no_download(self):
        torch.manual_seed(104)
        with mock.patch('torch.hub.download_url_to_file', side_effect=AssertionError('No downloads in tests')):
            author = _upstream_baseline(coco_init=False, align=False)
            model = PMCR(author, num_classes=4).cpu().eval()
            support = torch.randn(1, 3, 256, 256)
            query = torch.randn_like(support)
            mask = torch.zeros(1, 256, 256, dtype=torch.bool)
            mask[:, 64:192, 64:192] = True
            with torch.no_grad():
                output = model(support, query, mask, class_id=4, isval=True, val_wsize=2)
        self.assertEqual(output['logits'].shape, (1, 2, 256, 256))
        self.assertEqual(output['features']['support'].shape, (1, 256, 32, 32))
        self.assertTrue(torch.isfinite(output['logits']).all())
        self.assertFalse(model.bank_update_enabled)
        self.assertTrue(all(p.device.type == 'cpu' for p in model.parameters()))


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main()
