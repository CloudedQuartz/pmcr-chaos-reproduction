"""Independent tests for the full CRR reconstruction (``RealCRR``).

Run from the repository root with::

    .venv-xpu212/bin/python -m unittest discover -s tests -p test_real_crr.py -v

All tests use the lightweight CPU fixture (8 channels, 4x4 spatial); the real
256/32 configuration is only asserted through the constructor defaults.
"""

import inspect
import io
import json
import unittest

import torch

from pmcr.reproduction.crr import RealCRR


def small_model(
    channels=8,
    feature_size=(4, 4),
    num_classes=4,
    memory_per_class=5,
    max_centroids=10,
    pixels_per_centroid=80,
    query_nodes=16,
    kernel_size=3,
    seed=1234,
    max_shots=1,
):
    return RealCRR(
        channels=channels,
        feature_size=feature_size,
        num_classes=num_classes,
        memory_per_class=memory_per_class,
        max_centroids=max_centroids,
        pixels_per_centroid=pixels_per_centroid,
        query_nodes=query_nodes,
        kernel_size=kernel_size,
        seed=seed,
        max_shots=max_shots,
    )


def make_inputs(shots=1, channels=8, height=4, width=4, mask_height=None, mask_width=None, seed=0):
    generator = torch.Generator().manual_seed(seed)
    support = torch.randn(shots, channels, height, width, generator=generator)
    query = torch.randn(1, channels, height, width, generator=generator)
    mask_h = mask_height or height
    mask_w = mask_width or width
    masks = torch.zeros(shots, mask_h, mask_w, dtype=torch.bool)
    masks[:, mask_h // 4 : (3 * mask_h) // 4, mask_w // 4 : (3 * mask_w) // 4] = True
    return support, query, masks


def reference_centroids(feature, latent_mask, count, iterations=5):
    """Independent Eq. (10)/(11) reference: feature-only soft clustering."""
    positions = torch.nonzero(latent_mask, as_tuple=False)
    pixels = feature[:, positions[:, 0], positions[:, 1]].T
    coordinates = positions.to(dtype=torch.float64)
    mean = coordinates.mean(dim=0)
    distances = (coordinates - mean).square().sum(dim=-1)
    selected = [int(torch.argmin(distances).item())]
    minimum = (coordinates - coordinates[selected[0]]).square().sum(dim=-1)
    minimum[selected[0]] = -1.0
    for _ in range(count - 1):
        index = int(torch.argmax(minimum).item())
        selected.append(index)
        new = (coordinates - coordinates[index]).square().sum(dim=-1)
        minimum = torch.minimum(minimum, new)
        minimum[selected] = -1.0
    centers = pixels[selected]
    for _ in range(iterations):
        pairwise = (pixels[:, None, :] - centers[None, :, :]).square().sum(dim=-1)
        weights = torch.softmax(-pairwise, dim=0)
        centers = weights.T @ pixels
    return centers


class RealCRRForwardTests(unittest.TestCase):
    def test_shapes_keys_and_json_diagnostics(self):
        model = small_model()
        model.eval()
        support, query, masks = make_inputs()
        output = model(support, query, masks, 0)
        self.assertEqual(set(output), {"features", "centroids", "diagnostics"})
        self.assertEqual(tuple(output["features"].shape), (1, 8, 4, 4))
        self.assertTrue(torch.isfinite(output["features"]).all())
        self.assertEqual(output["centroids"].ndim, 2)
        self.assertEqual(output["centroids"].shape[1], 8)
        diagnostics = output["diagnostics"]
        json.dumps(diagnostics)
        for value in diagnostics.values():
            self.assertIsInstance(value, (int, float, str, bool))

    def test_eq10_eq11_centroid_reference(self):
        model = small_model(channels=2, pixels_per_centroid=1)
        feature = torch.randn(2, 4, 4)
        mask = torch.zeros(4, 4, dtype=torch.bool)
        mask[0, 0] = mask[1, 2] = mask[3, 3] = True
        centers, _, count = model._shot_centroids(feature, mask)
        self.assertEqual(count, 3)
        expected = reference_centroids(feature, mask, count)
        self.assertTrue(torch.allclose(centers, expected, atol=1e-6))

    def test_centroid_count_policy_area_latent_and_repair(self):
        # A: 16 pixels, one per latent cell -> area and latent agree, capped at 10.
        feature = torch.zeros(8, 4, 4)
        sparse = torch.zeros(8, 8, dtype=torch.bool)
        for row in (0, 2, 4, 6):
            for col in (0, 2, 4, 6):
                sparse[row, col] = True
        _, _, count = small_model(pixels_per_centroid=1)._shot_centroids(feature, sparse)
        self.assertEqual(count, 10)
        # B: 4 pixels inside one latent cell -> latent clamp wins over area//G.
        clustered = torch.zeros(8, 8, dtype=torch.bool)
        clustered[0:2, 0:2] = True
        _, _, count = small_model(pixels_per_centroid=1)._shot_centroids(feature, clustered)
        self.assertEqual(count, 1)
        # C: tiny original area -> max(1, floor(area/G)) repair at G=80.
        tiny = torch.zeros(16, 16, dtype=torch.bool)
        tiny[0, 0] = True
        _, _, count = small_model()._shot_centroids(feature, tiny)
        self.assertEqual(count, 1)

    def test_clustering_is_feature_only(self):
        # Identical constant features over two different geometries: the
        # converged centroids equal that feature and cannot carry geometry.
        constant = torch.arange(8, dtype=torch.float32).view(8, 1, 1).expand(8, 4, 4)
        first = torch.zeros(4, 4, dtype=torch.bool)
        first[0, 0] = first[0, 1] = first[3, 3] = True
        second = torch.zeros(4, 4, dtype=torch.bool)
        second[1, 1] = second[2, 0] = second[2, 3] = True
        model = small_model(pixels_per_centroid=1)
        centers_a, _, _ = model._shot_centroids(constant, first)
        centers_b, _, _ = model._shot_centroids(constant, second)
        self.assertTrue(torch.allclose(centers_a, constant[:, 0, 0].expand_as(centers_a)))
        self.assertTrue(torch.allclose(centers_a, centers_b))

    def test_bank_reads_other_classes_and_excludes_current(self):
        support, query, masks = make_inputs(seed=7)
        candidates = torch.randn(7, 8)

        torch.manual_seed(0)
        baseline = small_model()
        baseline.train()
        baseline.update_memory(2, candidates)
        baseline.eval()
        with_memory = baseline(support, query, masks, 0)["features"]

        torch.manual_seed(0)
        no_memory = small_model()
        no_memory.eval()
        plain = no_memory(support, query, masks, 0)["features"]
        self.assertFalse(torch.allclose(with_memory, plain))

        # Memory for the current bank class is excluded: identical output.
        torch.manual_seed(0)
        current = small_model()
        current.train()
        current.update_memory(0, candidates)
        current.eval()
        same = current(support, query, masks, 0)["features"]
        self.assertTrue(torch.allclose(same, plain, atol=1e-6))

    def test_eq14_both_branches_derive_from_the_refined_bag(self):
        # PDF p.6: F^n = W_c B_tilde^n, M1 = F^n W_c1, M2 = B_tilde^n W_c2.
        model = small_model()
        capacity = (model.max_shots * model.max_centroids
                    + model.num_classes * model.memory_per_class + model.query_nodes)
        refined = torch.randn(capacity, model.channels)
        attention, channel, spatial = model._kernel(refined)
        expected_channel = model.channel_transform.weight @ refined.T @ model.channel_weight
        expected_spatial = refined.T @ model.spatial_weight
        expected_attention = torch.softmax(
            expected_channel[:, None, :] + expected_spatial[None, :, :], dim=-1
        ).reshape(model.channels, model.channels, model.kernel_size, model.kernel_size)
        torch.testing.assert_close(channel, expected_channel)
        torch.testing.assert_close(spatial, expected_spatial)
        torch.testing.assert_close(attention, expected_attention)
        torch.testing.assert_close(attention.sum(dim=(-1, -2)),
                                   torch.ones(model.channels, model.channels))

    def test_invalid_padding_has_no_influence(self):
        support, query, masks = make_inputs(seed=3)
        model = small_model()
        model.eval()
        clean = model(support, query, masks, 0)["features"]
        with torch.no_grad():
            model.memory[1] = 1e4  # class 1 is valid=False and not the bank class
            model.valid[1] = False
        dirty = model(support, query, masks, 0)["features"]
        self.assertTrue(torch.allclose(clean, dirty, atol=1e-6))

    def test_forward_never_mutates_bank_or_generator(self):
        support, query, masks = make_inputs(seed=5)
        model = small_model()
        model.train()
        model.update_memory(1, torch.randn(7, 8))
        model.eval()
        before = {
            name: tensor.clone()
            for name, tensor in model.state_dict().items()
            if isinstance(tensor, torch.Tensor)
        }
        before_rng = model._generator.get_state().clone()
        model(support, query, masks, 0)
        after = model.state_dict()
        for name, tensor in before.items():
            self.assertTrue(torch.equal(tensor, after[name]), name)
        self.assertTrue(torch.equal(before_rng, model._generator.get_state()))

    def test_all_branches_receive_nonzero_gradients(self):
        support, query, masks = make_inputs(seed=11)
        model = small_model()
        model.train()
        model.update_memory(1, torch.randn(7, 8))
        output = model(support, query, masks, 0)
        output["features"].sum().backward()
        channel_grad = model.channel_weight.grad
        spatial_grad = model.spatial_weight.grad
        base_grad = model.base_kernel.grad
        self.assertIsNotNone(channel_grad)
        self.assertIsNotNone(spatial_grad)
        self.assertIsNotNone(base_grad)
        assert channel_grad is not None and spatial_grad is not None and base_grad is not None
        # Both Eq. (14) branches and all nine kernel offsets stay live.
        self.assertTrue((channel_grad.abs().sum(dim=0) > 0).all())
        self.assertTrue((spatial_grad.abs().sum(dim=0) > 0).all())
        self.assertTrue((base_grad.abs().sum(dim=(0, 1)) > 0).all())
        for parameter in (
            model.channel_transform.weight,
            model.graph_query.weight,
            model.graph_key.weight,
            model.graph_transform.weight,
            model.query_linear.weight,
        ):
            self.assertIsNotNone(parameter.grad)
            assert parameter.grad is not None
            self.assertTrue(torch.isfinite(parameter.grad).all())
            self.assertGreater(parameter.grad.abs().sum().item(), 0.0)

    def test_max_shots_capacity(self):
        support, query, masks = make_inputs(shots=2, seed=13)
        with self.assertRaises(ValueError):
            small_model(max_shots=1)(support, query, masks, 0)
        model = small_model(max_shots=2)
        model.eval()
        output = model(support, query, masks, 0)
        self.assertEqual(tuple(output["features"].shape), (1, 8, 4, 4))

    def test_bool_and_float_masks_accepted_with_binary_check(self):
        support, query, masks = make_inputs(seed=17)
        model = small_model()
        model.eval()
        bool_output = model(support, query, masks, 0)["features"]
        float_masks = masks.to(torch.float32)
        float_output = model(support, query, float_masks, 0)["features"]
        self.assertTrue(torch.allclose(bool_output, float_output, atol=1e-6))
        bad = masks.to(torch.float32)
        bad[0, 0, 0] = 0.5
        with self.assertRaises(ValueError):
            model(support, query, bad, 0)


class RealCRRValidationTests(unittest.TestCase):
    def setUp(self):
        self.support, self.query, self.masks = make_inputs(seed=19)

    def test_class_id_must_be_integral_not_bool_or_none(self):
        model = small_model()
        for bad in (True, False, None, 1.0, "0", torch.tensor(0), 4, -1):
            with self.assertRaises(ValueError):
                model(self.support, self.query, self.masks, bad)

    def test_strict_shape_and_dtype(self):
        model = small_model()
        with self.assertRaises(ValueError):
            model(self.support, self.query.to(torch.float64), self.masks, 0)
        with self.assertRaises(ValueError):
            model(self.support, torch.randn(2, 8, 4, 4), self.masks, 0)
        with self.assertRaises(ValueError):
            model(torch.randn(1, 7, 4, 4), self.query, self.masks, 0)
        with self.assertRaises(ValueError):
            model(torch.randn(1, 8, 5, 5), self.query, self.masks, 0)
        with self.assertRaises(ValueError):
            model(self.support, self.query, self.masks[0], 0)

    def test_default_real_configuration(self):
        model = RealCRR()
        self.assertEqual(model.channels, 256)
        self.assertEqual(model.feature_size, (32, 32))
        self.assertEqual(model.num_classes, 4)
        self.assertEqual(model.memory_per_class, 5)
        self.assertEqual(model.memory.shape, (4, 5, 256))
        self.assertEqual(model.valid.shape, (4, 5))
        self.assertEqual(model.num_nodes, 1 * 10 + 4 * 5 + 16)

    def test_no_query_ground_truth_api(self):
        parameters = list(inspect.signature(RealCRR.forward).parameters)
        self.assertEqual(
            parameters,
            ["self", "support_features", "query_features", "support_masks", "bank_class_id"],
        )
        output = small_model()(self.support, self.query, self.masks, 0)
        self.assertFalse(any("mask" in key for key in output))


class RealCRRMemoryTests(unittest.TestCase):
    def test_update_selects_five_slots_with_and_without_replacement(self):
        model = small_model()
        model.train()
        candidates = torch.randn(7, 8)
        model.update_memory(0, candidates)
        self.assertTrue(model.valid[0].all())
        rows = model.memory[0]
        self.assertTrue(all(any(torch.equal(row, candidate) for candidate in candidates) for row in rows))
        distinct = {tuple(row.tolist()) for row in rows}
        self.assertEqual(len(distinct), 5)

        model.update_memory(1, torch.randn(3, 8))
        self.assertTrue(model.valid[1].all())

    def test_update_is_seeded_deterministic_and_detached(self):
        candidates = torch.randn(7, 8, requires_grad=True)
        first = small_model(seed=99)
        first.train()
        first.update_memory(0, candidates)
        second = small_model(seed=99)
        second.train()
        second.update_memory(0, candidates)
        self.assertTrue(torch.equal(first.memory[0], second.memory[0]))
        self.assertIsNone(first.memory.grad)
        self.assertFalse(first.memory[0].requires_grad)

    def test_eval_update_raises(self):
        model = small_model()
        model.eval()
        with self.assertRaises(RuntimeError):
            model.update_memory(0, torch.randn(6, 8))

    def test_state_dict_weights_only_roundtrip_replays_updates(self):
        model = small_model(seed=2024)
        model.train()
        buffer = io.BytesIO()
        torch.save(model.state_dict(), buffer)
        buffer.seek(0)
        restored = torch.load(buffer, weights_only=True)

        fresh = small_model(seed=1)
        fresh.train()
        fresh.load_state_dict(restored)
        self.assertTrue(torch.equal(model._generator.get_state(), fresh._generator.get_state()))

        candidates = torch.randn(9, 8)
        model.update_memory(3, candidates)
        fresh.update_memory(3, candidates)
        self.assertTrue(torch.equal(model.memory, fresh.memory))
        self.assertTrue(torch.equal(model.valid, fresh.valid))

        # A second update continues the same random stream on both copies.
        model.update_memory(2, candidates)
        fresh.update_memory(2, candidates)
        self.assertTrue(torch.equal(model.memory, fresh.memory))


if __name__ == "__main__":
    unittest.main()
