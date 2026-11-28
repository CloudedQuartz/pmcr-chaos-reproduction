"""Check what decides the prototype count, independently of query or ALP."""

import unittest

import torch

from adaptive_centers import adaptive_foreground_centers


class AdaptiveCentersTests(unittest.TestCase):
    def test_one_cluster_or_two_from_support_structure(self):
        tight = torch.tensor([[1., 0.], [1., 0.02], [1., -0.02], [1., 0.01]])
        multimodal = torch.tensor([[1., 0.], [1., 0.02], [0., 1.], [0.02, 1.]])
        a, one = adaptive_foreground_centers(tight, radius=0.1)
        b, two = adaptive_foreground_centers(multimodal, radius=0.1)
        self.assertEqual((len(a), len(b)), (1, 2))
        self.assertEqual((one['members'], two['members']), ([4], [2, 2]))

    def test_no_four_center_cap_and_singleton_noise_is_accounted_for(self):
        support = torch.eye(6).repeat_interleave(2, dim=0)[:-1]
        centers, stats = adaptive_foreground_centers(support, radius=0.1)
        torch.testing.assert_close(centers, torch.eye(6)[:5])
        self.assertEqual(stats, {'members': [2, 2, 2, 2, 2], 'groups_before_filter': 6,
                                 'unsupported_rows': 1})

    def test_single_row_is_valid_nonrecurring_rows_and_zero_norm_are_explicit_errors(self):
        center, info = adaptive_foreground_centers(torch.tensor([[3., 0.]]), radius=0.1)
        torch.testing.assert_close(center, torch.tensor([[1., 0.]]))
        self.assertEqual(info['members'], [1])
        with self.assertRaisesRegex(ValueError, 'no recurring'):
            adaptive_foreground_centers(torch.eye(2), radius=0.1)
        with self.assertRaisesRegex(ValueError, 'positive norms'):
            adaptive_foreground_centers(torch.zeros(2, 2), radius=0.1)
