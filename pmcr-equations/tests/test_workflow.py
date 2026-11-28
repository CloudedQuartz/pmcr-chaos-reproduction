"""Synthetic CPU workflow: original alignment -> canonical teacher -> GT -> frozen eval."""
import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from equation_pmcr.factory import ExecutionProtocol, build_model, make_loss
from equation_pmcr.runner import EVAL_PROTOCOL, evaluate_episodes, train_episode_stream
from equation_pmcr.upstream import _upstream_baseline

ROOT = Path(__file__).resolve().parents[1]


class TwoRegionEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(256, 3, 1, 1))
        with torch.no_grad():
            self.weight[:128, 0] = 1
            self.weight[128:, 1] = 1
    def forward(self, images, low_level=False):
        return F.avg_pool2d(F.conv2d(images, self.weight), 8)


def author(align):
    return _upstream_baseline(coco_init=False, align=align, encoder_factory=TwoRegionEncoder,
                              proto_grid_size=2, feature_hw=8)


def episode_arrays():
    mask = np.zeros((1, 64, 64), dtype=np.uint8)
    mask[:, :32, :32] = 1
    images = np.zeros((1, 3, 64, 64), dtype=np.float32)
    images[:, 0] = mask
    images[:, 1] = 1 - mask
    return images, mask


class WorkflowTests(unittest.TestCase):
    def test_actual_upstream_ssl_alignment_teacher_and_gt_evaluation(self):
        torch.manual_seed(5)
        choices = json.loads((ROOT / 'examples/standard-sinkhorn.json').read_text())
        choices['lifecycle'] = 'ssl-to-gt'
        protocol = ExecutionProtocol(1000, 1e-5, 4, 16, 3, 1, feature_hw=8, prototype_grid=2)
        images, mask = episode_arrays()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            ssl_npz = root / 'ssl.npz'
            np.savez(ssl_npz, support=images, query=images.copy(), mask=mask,
                     target=mask.astype(np.int64), support_patient='train-a',
                     query_patient='train-a', class_id=np.int64(0))
            ssl_manifest = {'stage': 'ssl', 'split': {'train_ids': ['train-a', 'train-b'],
                            'query_ids': ['query'], 'support_id': 'support',
                            'train_classes': [1, 2, 3], 'novel_classes': [4]},
                            'episodes': [str(ssl_npz)]}
            ssl_model = build_model(choices, protocol, pcm_enabled=False, crr_enabled=False,
                                    stage='ssl', test_author=author(True), initialization_seed=5)
            preview = ssl_model(torch.from_numpy(images), torch.from_numpy(images.copy()),
                                torch.from_numpy(mask), class_id=0)
            self.assertIsInstance(preview['align_loss'], torch.Tensor)
            self.assertTrue(preview['align_loss'].requires_grad)
            ssl_report = train_episode_stream(ssl_model, make_loss(stage='ssl', pcm_enabled=False, dice_enabled=False),
                                              ssl_manifest, root / 'ssl-run', steps=1, device='cpu', seed=5,
                                              momentum=.9, weight_decay=.0005, max_seconds=30, record_choices={'test': 'synthetic'})
            self.assertEqual(ssl_report['optimizer_steps'], 1)
            self.assertEqual(ssl_report['bank_updates'], 0)
            payload = torch.load(ssl_report['checkpoint'], map_location='cpu', weights_only=True)
            self.assertIn('upstream_model', payload)
            self.assertTrue(all(k.startswith(('encoder.', 'cls_unit.')) for k in payload['upstream_model']))
            gt_model = build_model(choices, protocol, pcm_enabled=False, crr_enabled=False,
                                   stage='gt', test_author=author(False), teacher=ssl_report['checkpoint'],
                                   teacher_sha256=ssl_report['checkpoint_sha256'], teacher_state_key='upstream_model')
            for key, value in gt_model.export_upstream_state().items():
                torch.testing.assert_close(value, payload['upstream_model'][key], rtol=0, atol=0)
            gt_npz = root / 'gt.npz'
            np.savez(gt_npz, support=images, query=images.copy(), mask=mask,
                     target=mask.astype(np.int64), support_patient='train-a',
                     query_patient='train-b', class_id=np.int64(1))
            gt_manifest = {**ssl_manifest, 'stage': 'gt', 'episodes': [str(gt_npz)]}
            gt_record = {'choices': choices, 'protocol': asdict(protocol),
                         'split': gt_manifest['split'], 'stage': 'gt',
                         'factors': {'pcm': False, 'crr': False, 'dice': False}}
            gt_report = train_episode_stream(gt_model, make_loss(stage='gt', pcm_enabled=False, dice_enabled=False),
                                             gt_manifest, root / 'gt-run', steps=1, device='cpu', seed=5,
                                             momentum=.9, weight_decay=.0005, max_seconds=30, record_choices=gt_record)
            self.assertEqual(gt_report['bank_updates'], 0)
            recipe = json.loads((root / 'gt-run' / 'recipe.json').read_text())
            self.assertEqual(recipe['choices'], gt_record)
            self.assertEqual(recipe['choices']['choices'], choices)
            gt_payload = torch.load(gt_report['checkpoint'], map_location='cpu', weights_only=True)
            self.assertEqual(gt_payload['choices'], recipe['choices'])
            evaluation_paths = []
            for part in range(3):
                path = root / f'eval-{part}.npz'
                np.savez(path, support=np.repeat(images, 3, axis=0), query=images.copy(),
                         mask=np.repeat(mask, 3, axis=0), target=mask.astype(np.int64),
                         support_patient='support', query_patient='query', class_id=np.int64(4),
                         query_slice=np.int64(part), query_part=np.int64(part))
                evaluation_paths.append(str(path))
            eval_manifest = {'protocol': EVAL_PROTOCOL, 'split': ssl_manifest['split'], 'episodes': evaluation_paths}
            result = evaluate_episodes(gt_model, eval_manifest, device='cpu', checkpoint=gt_report['checkpoint'],
                                       model_kwargs={'isval': True, 'val_wsize': 2})
            # A wiring test must not assume a trained toy model predicts perfectly.
            # Decode/count independently, bypassing every evaluator helper.
            with torch.no_grad():
                prediction = gt_model(torch.from_numpy(images), torch.from_numpy(images.copy()),
                                      torch.from_numpy(mask), class_id=4,
                                      isval=True, val_wsize=2)['logits'].argmax(dim=1).bool()
            truth = torch.from_numpy(mask).bool()
            tp = int((prediction & truth).sum()) * 3
            fp = int((prediction & ~truth).sum()) * 3
            fn = int((~prediction & truth).sum()) * 3
            expected = 2 * tp / (2 * tp + fp + fn)
            self.assertEqual(result['volume_dice'], expected)
            self.assertEqual(result['model_forward_kwargs'], {'isval': True, 'val_wsize': 2})
            self.assertEqual(result['query_slices'], 3)


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main()
