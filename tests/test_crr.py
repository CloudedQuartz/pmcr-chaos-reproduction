"""CPU checks of the specified CRR equations, masks, and explicit memory API."""

import io
import unittest

import torch
from torch.nn import functional as F

from pmcr.crr import ClassRelationReasoning


class ClassRelationReasoningTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        self.model = ClassRelationReasoning(
            channels=3, num_classes=3, max_shots=2, max_centroids=3,
            memory_per_class=2, query_nodes=2, pixels_per_centroid=2,
        ).double()
        self.support = torch.randn(1, 3, 3, 4, dtype=torch.double)
        self.query = torch.randn(1, 3, 3, 4, dtype=torch.double)
        self.mask = torch.ones(1, 3, 4, dtype=torch.bool)

    def test_soft_centroids_match_hand_formula(self):
        model = ClassRelationReasoning(1, 2, max_centroids=2, pixels_per_centroid=1, clustering_iterations=1).double()
        feature = torch.tensor([[[[0., 1., 3.]]]], dtype=torch.double)
        centers, valid = model._support_centroids(feature, torch.ones(1, 1, 3, dtype=torch.bool))
        # Spatial seeds are first and last pixels, not feature-based seeds.
        pixels = torch.tensor([0., 1., 3.], dtype=torch.double)
        weights = torch.exp(-(pixels[:, None] - torch.tensor([0., 3.], dtype=torch.double)).square())
        expected = ((weights / weights.sum(0)) * pixels[:, None]).sum(0)
        torch.testing.assert_close(centers[0, :, 0], expected)
        self.assertTrue(valid.all())

    def test_tiny_mask_and_padding(self):
        self.mask.zero_()
        self.mask[0, 1, 2] = True
        result = self.model(self.support, self.query, self.mask, 0)
        self.assertEqual(result["centroids"].shape, (1, 3, 3))
        self.assertEqual(result["centroid_valid"].tolist(), [[True, False, False]])
        torch.testing.assert_close(result["centroids"][0, 0], self.support[0, :, 1, 2])
        self.assertEqual(result["centroids"][0, 1:].count_nonzero().item(), 0)
        self.assertFalse(result["node_valid"][3:6].any())

    def test_empty_mask_rejected(self):
        with self.assertRaisesRegex(ValueError, "foreground"):
            self.model(self.support, self.query, torch.zeros_like(self.mask), 0)

    def test_centroid_count_floor_and_cap(self):
        model = ClassRelationReasoning(3, 2, max_centroids=3, pixels_per_centroid=2)
        for count, expected in ((1, 1), (3, 1), (4, 2), (6, 3), (12, 3)):
            mask = torch.zeros_like(self.mask)
            mask.flatten()[:count] = True
            _, valid = model._support_centroids(self.support, mask)
            self.assertEqual(valid.sum().item(), expected)

    def test_raw_graph_equation_and_invalid_padding(self):
        bag = torch.randn(3, self.model.node_capacity, dtype=torch.double)
        valid = torch.zeros(self.model.node_capacity, dtype=torch.bool)
        valid[[0, 3, 7, 12]] = True
        reasoned, attention = self.model._reason_nodes(bag, valid)
        nodes = bag[:, valid].T
        edges = self.model.graph_left(nodes) @ self.model.graph_right(nodes).T
        expected = self.model.graph_transform(edges @ nodes).T.softmax(-1)
        torch.testing.assert_close(attention[:, valid], expected)
        torch.testing.assert_close(reasoned[:, valid], bag[:, valid] * (1 + expected))
        self.assertEqual(attention[:, ~valid].count_nonzero().item(), 0)
        self.assertEqual(reasoned[:, ~valid].count_nonzero().item(), 0)
        changed = bag.clone()
        changed[:, ~valid] = torch.randn_like(changed[:, ~valid]) * 1e6
        other, other_attention = self.model._reason_nodes(changed, valid)
        torch.testing.assert_close(reasoned, other)
        torch.testing.assert_close(attention, other_attention)
        torch.testing.assert_close(self.model._make_kernel(reasoned)[0], self.model._make_kernel(other)[0])

    def test_kernel_normalization_and_no_query_residual(self):
        result = self.model(self.support, self.query, self.mask, 0)
        self.assertEqual(result["query_features"].shape, self.query.shape)
        attention = result["kernel_attention"]
        self.assertEqual(attention.shape, (3, 3, 3, 3))
        torch.testing.assert_close(attention.sum((0, 1)), torch.ones(3, 3, dtype=torch.double))
        torch.testing.assert_close(result["kernel"], attention * self.model.base_kernel)
        torch.testing.assert_close(result["query_features"], F.conv2d(self.query, result["kernel"], padding=1))

    def test_kernel_joint_softmax_is_separable_outer_product(self):
        channels, kernel_size = self.model.channels, self.model.kernel_size
        reasoned = torch.randn(channels, self.model.node_capacity, dtype=torch.double)
        attention = self.model._make_kernel(reasoned)[1]
        transformed = self.model.kernel_features(reasoned.T).T
        first = (transformed @ self.model.node_projection1).reshape(channels, kernel_size, kernel_size)
        second = (reasoned @ self.model.node_projection2).reshape(channels, kernel_size, kernel_size)
        expected = first.softmax(dim=0)[:, None] * second.softmax(dim=0)[None, :]
        torch.testing.assert_close(attention, expected)
        torch.testing.assert_close(attention.sum((0, 1)), torch.ones(kernel_size, kernel_size, dtype=torch.double))

    def test_first_branch_drives_attention_and_keeps_gradients(self):
        # Deterministic nondegenerate data: setUp's seed fixes support/query,
        # and joint normalization must not cancel the additive first branch.
        before = self.model(self.support, self.query, self.mask, 1)["kernel_attention"]
        with torch.no_grad():
            self.model.node_projection1.add_(0.25)
        after = self.model(self.support, self.query, self.mask, 1)["kernel_attention"]
        self.assertGreater((before - after).abs().max().item(), 0)

        support = self.support.clone().requires_grad_()
        query = self.query.clone().requires_grad_()
        self.model(support, query, self.mask, 1)["query_features"].square().mean().backward()
        gradients = dict(self.model.named_parameters())
        for name in ("kernel_features.weight", "node_projection1", "node_projection2"):
            with self.subTest(parameter=name):
                gradient = gradients[name].grad
                assert gradient is not None
                self.assertTrue(torch.isfinite(gradient).all())
                self.assertGreater(gradient.abs().sum().item(), 0)

    def test_finite_gradients(self):
        support = self.support.clone().requires_grad_()
        query = self.query.clone().requires_grad_()
        result = self.model(support, query, self.mask, 1)
        result["query_features"].square().mean().backward()
        for name, parameter in self.model.named_parameters():
            with self.subTest(parameter=name):
                gradient = parameter.grad
                assert gradient is not None
                self.assertTrue(torch.isfinite(gradient).all())
        for features in (support, query):
            gradient = features.grad
            assert gradient is not None
            self.assertTrue(torch.isfinite(gradient).all())
            self.assertGreater(gradient.abs().sum().item(), 0)
        # Both additive kernel branches must train: only isfinite would accept
        # the zero gradients produced when the softmax axis cancels one branch.
        parameters = dict(self.model.named_parameters())
        for name in ("kernel_features.weight", "node_projection1", "node_projection2"):
            with self.subTest(branch=name):
                gradient = parameters[name].grad
                assert gradient is not None
                self.assertGreater(gradient.abs().sum().item(), 0)
        self.assertIsNone(self.model.memory.grad)

    def test_forward_and_eval_do_not_mutate_memory(self):
        self.model.memory.normal_()
        self.model.memory_valid.fill_(True)
        before = {name: value.clone() for name, value in self.model.state_dict().items()}
        for training in (True, False):
            self.model.train(training)
            self.model(self.support, self.query, self.mask, 1)
            for name, value in self.model.state_dict().items():
                torch.testing.assert_close(value, before[name])

    def test_current_class_and_unavailable_memory_are_excluded(self):
        self.model.memory_valid[0] = True
        first = self.model(self.support, self.query, self.mask, 0)
        self.model.memory.fill_(1000)
        second = self.model(self.support, self.query, self.mask, 0)
        torch.testing.assert_close(first["query_features"], second["query_features"])
        self.assertFalse(second["node_valid"][6:12].any())
        self.model.memory_valid[1, 1] = True
        result = self.model(self.support, self.query, self.mask, 0)
        self.assertTrue(result["node_valid"][9])
        self.assertEqual(result["node_valid"][6:12].sum().item(), 1)

    def test_seeded_detached_class_local_memory_and_checkpoint(self):
        centers = torch.arange(18, dtype=torch.double).reshape(2, 3, 3).requires_grad_()
        valid = torch.ones(2, 3, dtype=torch.bool)
        self.model.update_memory(1, centers, valid, torch.Generator().manual_seed(23))
        self.assertFalse(self.model.memory.requires_grad)
        self.assertIsNone(self.model.memory.grad_fn)
        self.assertEqual(self.model.memory_valid.sum().item(), 2)
        self.assertFalse(self.model.memory_valid[[0, 2]].any())
        self.assertEqual(self.model.memory[[0, 2]].count_nonzero().item(), 0)
        expected_generator = torch.Generator().manual_seed(23)
        source = torch.randperm(6, generator=expected_generator)[:2]
        destination = torch.randperm(2, generator=expected_generator)
        torch.testing.assert_close(self.model.memory[1, destination], centers.detach().reshape(6, 3)[source])
        saved_memory = self.model.memory.clone()
        self.model.update_memory(1, centers, valid, torch.Generator().manual_seed(23))
        torch.testing.assert_close(self.model.memory, saved_memory)
        checkpoint = io.BytesIO()
        torch.save(self.model.state_dict(), checkpoint)
        checkpoint.seek(0)
        restored = ClassRelationReasoning(3, 3, max_shots=2, max_centroids=3, memory_per_class=2, query_nodes=2, pixels_per_centroid=2).double()
        restored.load_state_dict(torch.load(checkpoint, weights_only=True))
        torch.testing.assert_close(restored.memory, self.model.memory)
        torch.testing.assert_close(restored.memory_valid, self.model.memory_valid)
        torch.testing.assert_close(restored(self.support, self.query, self.mask, 0)["query_features"], self.model(self.support, self.query, self.mask, 0)["query_features"])

    def test_empty_memory_update_noop(self):
        centers = torch.zeros(1, 3, 3, dtype=torch.double)
        self.model.update_memory(0, centers, torch.zeros(1, 3, dtype=torch.bool))
        self.assertFalse(self.model.memory_valid.any())

    def test_multiple_shots_and_max_shots_violation(self):
        result = self.model(self.support.expand(2, -1, -1, -1), self.query, self.mask.expand(2, -1, -1), 0)
        self.assertEqual(result["centroids"].shape, (2, 3, 3))
        self.assertTrue(result["node_valid"][:6].all())
        with self.assertRaisesRegex(ValueError, "shots"):
            self.model(self.support.expand(3, -1, -1, -1), self.query, self.mask.expand(3, -1, -1), 0)

    def test_invalid_inputs(self):
        for class_id in (-1, 3, True):
            with self.subTest(class_id=class_id), self.assertRaises(ValueError):
                self.model(self.support, self.query, self.mask, class_id)
        for value in (float("nan"), float("inf")):
            bad = self.support.clone()
            bad[0, 0, 0, 0] = value
            with self.assertRaisesRegex(ValueError, "finite"):
                self.model(bad, self.query, self.mask, 0)
        with self.assertRaisesRegex(ValueError, "binary"):
            self.model(self.support, self.query, self.mask.float() * .5, 0)
        with self.assertRaisesRegex(ValueError, "query_features"):
            self.model(self.support, self.query[:, :, :2], self.mask, 0)
        with self.assertRaisesRegex(ValueError, "support_masks"):
            self.model(self.support, self.query, self.mask.unsqueeze(1), 0)

    def test_invalid_configuration(self):
        for kwargs in ({"channels": 0}, {"kernel_size": 2}, {"max_shots": 0}, {"query_nodes": True}, {"pixels_per_centroid": 1.5}):
            config = {"channels": 3, "num_classes": 2, **kwargs}
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                ClassRelationReasoning(**config)


if __name__ == "__main__":
    unittest.main()
