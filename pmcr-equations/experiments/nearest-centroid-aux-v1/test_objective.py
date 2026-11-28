"""Deterministic checks of the user's nearest-centroid proposal, not Dice."""

import math
import unittest

import torch

from geometry import spherical_centers
from objective import nearest_foreground_distance


def tensor(values):
    return torch.tensor(values, dtype=torch.float64)


class NearestCentroidTests(unittest.TestCase):
    def test_diverse_support_helps_at_fixed_center_budget_but_nuisance_can_hurt(self):
        common = [1, 0, 0]
        rare = [0, 1, 0]
        query = tensor([[0.1, math.sqrt(0.99), 0], [0, 0, 1]])
        foreground = torch.tensor([True, False])
        # Equal support sample counts and cluster budgets. The rare query
        # appearance is present in two pools and absent in the third.
        narrow = tensor([common] * 8 + [[0.98, 0, math.sqrt(1 - 0.98**2)]] * 2)
        covered = tensor([common] * 8 + [rare] * 2)
        nuisance = tensor([common] * 7 + [rare] * 2 + [[-1, 0, 0]])

        def loss(pixels):
            return nearest_foreground_distance(query, foreground, spherical_centers(pixels, 2)).item()

        self.assertLess(loss(covered), 0.011)
        self.assertGreater(loss(narrow), 1.79)
        self.assertGreater(loss(nuisance), 0.9)
        pooled = nearest_foreground_distance(query, foreground, covered.mean(dim=0, keepdim=True))
        self.assertGreater(float(pooled), loss(covered))

    def test_gradient_matches_finite_difference_without_moving_centers_or_background(self):
        foreground = torch.tensor([True, True, False])
        centers = tensor([[1, 0], [0, 1]]).requires_grad_()
        query = tensor([[0.9, 0.2], [0.2, 0.9], [0.7, 0.3]]).requires_grad_()
        direction = tensor([[-0.2, 0.3], [0.1, -0.2], [7, 9]])
        loss = nearest_foreground_distance(query, foreground, centers)
        loss.backward()
        self.assertIsNone(centers.grad)
        torch.testing.assert_close(query.grad[-1], tensor([0, 0]))
        with torch.no_grad():
            h = 1e-5
            finite = (nearest_foreground_distance(query + h * direction, foreground, centers)
                      - nearest_foreground_distance(query - h * direction, foreground, centers)) / (2 * h)
            torch.testing.assert_close((query.grad * direction).sum(), finite, rtol=1e-7, atol=1e-9)
            moved = query - 0.01 * query.grad
            self.assertLess(nearest_foreground_distance(moved, foreground, centers).item(), loss.item())

    def test_empty_foreground_is_not_a_silent_zero_loss(self):
        with self.assertRaisesRegex(ValueError, 'nonempty'):
            nearest_foreground_distance(tensor([[1, 0]]), torch.tensor([False]), tensor([[1, 0]]))
