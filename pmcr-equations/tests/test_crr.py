import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from equation_pmcr.crr import (  # noqa: E402
    CRR,
    CentroidMemory,
    make_crr_softmax_hook,
    make_uniform_random_masked,
    make_uniform_spatial_masked,
    pixel_affinity,
    slic_centroids,
    softmax_over_axes,
)

torch.manual_seed(0)


def make_crr(**overrides):
    config = dict(
        feature_dim=3,
        num_classes=3,
        bank_slots=5,
        num_query_descriptors=2,
        relation_dim=2,
        query_spatial_size=(4, 4),
        kernel_size=3,
        centroid_initializer="first",
        softmax_axis_hook=make_crr_softmax_hook(
            eq13="nodes", eq14="spatial_per_pair"
        ),
        base_kernel_init="dirac",
    )
    config.update(overrides)
    return CRR(**config)


def inputs(mask_values=None, feature_dim=3):
    support = torch.randn(feature_dim, 4, 4) * 0.5
    query = torch.randn(feature_dim, 4, 4) * 0.5
    if mask_values is None:
        mask = torch.zeros(4, 4, dtype=torch.bool)
        mask.view(-1)[:7] = True
    else:
        mask = torch.as_tensor(mask_values, dtype=torch.bool)
    return support, query, mask


class CRRTests(unittest.TestCase):
    def test_eq10_eq11_manual_slic(self):
        fg = torch.randn(3, 7) * 0.4
        seeds = fg[:, :3]
        z = pixel_affinity(fg, seeds)
        manual_z = torch.exp(
            -((fg.t().unsqueeze(1) - seeds.t().unsqueeze(0)) ** 2).sum(-1)
        )
        self.assertTrue(torch.allclose(z, manual_z, atol=1e-6))
        expected = seeds
        for _ in range(5):
            zz = torch.exp(
                -((fg.t().unsqueeze(1) - expected.t().unsqueeze(0)) ** 2).sum(-1)
            )
            expected = (fg @ zz) / zz.sum(0, keepdim=True)
        got = slic_centroids(fg, seeds, 5)
        self.assertTrue(torch.allclose(got, expected, atol=1e-6))

        crr = make_crr()
        support, query, mask = inputs()
        out = crr(support, query, mask, class_id=1, foreground_area=240)
        fg2 = support[:, mask]
        expected2 = slic_centroids(fg2, fg2[:, :3], 5)
        self.assertEqual(tuple(out["centroids"].shape), (3, 3))
        self.assertTrue(torch.allclose(out["centroids"], expected2, atol=1e-6))

    def test_eq11_stable_reduction_vjp_underflow_and_nonfinite(self):
        fg = (torch.randn(3, 6, dtype=torch.float64) * 0.5).requires_grad_()
        seeds = fg.detach()[:, :2].clone()

        def direct():
            centroids = seeds
            for _ in range(5):
                z = torch.exp(
                    -(
                        (fg.t().unsqueeze(1) - centroids.t().unsqueeze(0)) ** 2
                    ).sum(-1)
                )
                centroids = (fg @ z) / z.sum(0, keepdim=True)
            return centroids

        stable_loss = slic_centroids(fg, seeds, 5).square().sum()
        direct_loss = direct().square().sum()
        stable_grad = torch.autograd.grad(stable_loss, fg)[0]
        direct_grad = torch.autograd.grad(direct_loss, fg)[0]
        self.assertTrue(
            torch.allclose(stable_grad, direct_grad, atol=1e-10, rtol=1e-8)
        )

        # Raw Eq.10 underflows completely here; Eq.11 still returns a finite
        # centroid because softmax(-squared) is the same Z/sum(Z) reduction.
        far_fg = torch.tensor([[-1000.0, 1000.0], [0.0, 0.0]])
        far_seed = torch.tensor([[1e6], [1e6]])
        self.assertTrue(torch.equal(pixel_affinity(far_fg, far_seed), torch.zeros(2, 1)))
        centroid = slic_centroids(far_fg, far_seed, 1)
        self.assertTrue(torch.isfinite(centroid).all())

        with self.assertRaises(FloatingPointError):
            slic_centroids(
                torch.tensor([[float("nan")]]), torch.tensor([[0.0]]), 1
            )
        with self.assertRaises(FloatingPointError):
            slic_centroids(
                torch.tensor([[1e30]]), torch.tensor([[-1e30]]), 1
            )

    def test_ns_formula_zero_refusal_and_seed_hooks(self):
        crr = make_crr()
        support, query, mask = inputs()
        with self.assertRaises(ValueError):
            crr(support, query, mask, class_id=1, foreground_area=79)
        out = crr(support, query, mask, class_id=1, foreground_area=240)
        self.assertEqual(out["num_centroids"], 3)

        def empty(fg, count):
            self.assertEqual(count, 0)
            return fg[:, :0]

        out0 = make_crr(centroid_initializer=empty)(
            support, query, mask, class_id=1, foreground_area=0
        )
        self.assertEqual(out0["num_centroids"], 0)
        self.assertEqual(tuple(out0["centroids"].shape), (3, 0))

        all_mask = torch.ones(4, 4, dtype=torch.bool)
        out10 = make_crr(centroid_initializer="even")(
            support, query, all_mask, class_id=1, foreground_area=800
        )
        self.assertEqual(out10["num_centroids"], 10)

        seeded = make_crr(centroid_initializer=make_uniform_random_masked(7))
        a = seeded(support, query, mask, class_id=1, foreground_area=240)
        b = seeded(support, query, mask, class_id=1, foreground_area=240)
        self.assertTrue(torch.equal(a["centroids"], b["centroids"]))
        spatial = make_crr(centroid_initializer=make_uniform_spatial_masked())
        c = spatial(support, query, mask, class_id=1, foreground_area=240)
        d = spatial(support, query, mask, class_id=1, foreground_area=240)
        self.assertTrue(torch.equal(c["centroids"], d["centroids"]))

    def test_eq12_eq13_manual_and_separate_axes(self):
        crr = make_crr()
        support, query, mask = inputs()
        out = crr(support, query, mask, class_id=1, foreground_area=240)
        bag = out["relation_bag"]
        manual_e = (crr.Ws1 @ bag).t() @ (crr.Ws2 @ bag)
        self.assertTrue(torch.allclose(out["relation_edges"], manual_e, atol=1e-5))
        delta = out["graph_attention"]
        self.assertTrue(
            torch.allclose(delta.sum(dim=1), torch.ones(3), atol=1e-6)
        )
        self.assertTrue(
            torch.allclose(out["refined_bag"], bag + delta * bag, atol=1e-6)
        )

        channel_crr = make_crr(
            softmax_axis_hook=make_crr_softmax_hook(
                eq13="channels", eq14="spatial_per_pair"
            )
        )
        channel_out = channel_crr(
            support, query, mask, class_id=1, foreground_area=240
        )
        self.assertTrue(
            torch.allclose(
                channel_out["graph_attention"].sum(dim=0),
                torch.ones(channel_out["relation_bag"].shape[1]),
                atol=1e-6,
            )
        )

    def test_eq14_manual_direct_conv_and_axes(self):
        crr = make_crr()
        support, query, mask = inputs()
        out = crr(support, query, mask, class_id=1, foreground_area=240)
        bag_new = out["refined_bag"]
        nodes = bag_new.shape[1]
        fn = crr.Wc @ bag_new
        m1 = (fn @ crr.Wc1[:nodes]).reshape(3, 3, 3)
        m2 = (bag_new @ crr.Wc2[:nodes]).reshape(3, 3, 3)
        logits = m1.unsqueeze(1) + m2.unsqueeze(0)
        manual_a = torch.softmax(logits, dim=-1)
        manual_a = torch.softmax(
            manual_a.reshape(3, 3, 9), dim=-1
        ).reshape(3, 3, 3, 3)  # equivalent to joint (2,3) flatten
        # Explicit joint flatten check against the module's helper.
        manual_a = softmax_over_axes(logits, (2, 3))
        self.assertTrue(torch.allclose(out["kernel_attention"], manual_a, atol=1e-6))
        self.assertTrue(
            torch.allclose(
                out["kernel_attention"].sum(dim=(2, 3)),
                torch.ones(3, 3),
                atol=1e-6,
            )
        )
        self.assertTrue(
            torch.allclose(
                out["refined_kernel"], manual_a * crr.Qk, atol=1e-6
            )
        )

        kernel = out["refined_kernel"]
        oracle = torch.zeros_like(query)
        for y in range(4):
            for x in range(4):
                acc = torch.zeros(3)
                for ky in range(3):
                    iy = y + ky - 1
                    if not 0 <= iy < 4:
                        continue
                    for kx in range(3):
                        ix = x + kx - 1
                        if 0 <= ix < 4:
                            acc = acc + kernel[:, :, ky, kx] @ query[:, iy, ix]
                oracle[:, y, x] = acc
        self.assertTrue(
            torch.allclose(out["refined_query"], oracle, atol=1e-5)
        )

        all_crr = make_crr(
            softmax_axis_hook=make_crr_softmax_hook(
                eq13="nodes", eq14="all_entries"
            )
        )
        all_out = all_crr(support, query, mask, class_id=1, foreground_area=240)
        self.assertTrue(
            torch.allclose(all_out["kernel_attention"].sum(), torch.tensor(1.0))
        )

    def test_memory_no_auto_update_ids_state_roundtrip(self):
        crr = make_crr()
        support, query, mask = inputs()
        out = crr(support, query, mask, class_id=1, foreground_area=240)
        self.assertFalse(bool(crr.memory.valid.any()))
        self.assertEqual(tuple(crr.memory.bank.shape), (3, 5, 3))

        cents = torch.arange(21, dtype=torch.float32).reshape(3, 7)
        crr.update_bank(1, cents)
        self.assertTrue(bool(crr.memory.valid[0].all()))
        self.assertFalse(bool(crr.memory.valid[1:].any()))
        self.assertEqual(crr.memory.retrieve(1).shape, (3, 0))
        retrieved = crr.memory.retrieve(2)
        self.assertEqual(retrieved.shape, (3, 5))
        self.assertTrue(torch.equal(retrieved, crr.memory.bank[0].t()))

        before = crr.memory.valid.clone()
        out2 = crr(support, query, mask, class_id=2, foreground_area=240)
        self.assertTrue(torch.equal(before, crr.memory.valid))
        self.assertTrue(
            torch.equal(
                out2["support_bag"][:, out2["num_centroids"] :], retrieved
            )
        )

        state = crr.state_dict()
        self.assertIn("memory.bank", state)
        self.assertIn("memory.valid", state)
        clone = make_crr()
        clone.load_state_dict(state)
        self.assertTrue(torch.equal(clone.memory.bank, crr.memory.bank))
        self.assertTrue(torch.equal(clone.memory.valid, crr.memory.valid))
        clone_out = clone(support, query, mask, class_id=2, foreground_area=240)
        self.assertTrue(
            torch.allclose(clone_out["refined_query"], out2["refined_query"])
        )
        with self.assertRaises(ValueError):
            crr.memory.retrieve(0)
        with self.assertRaises(ValueError):
            crr.memory.retrieve(4)

    def test_finite_gradients_all_projections_and_control(self):
        crr = make_crr()
        support, query, mask = inputs()
        out = crr(support, query, mask, class_id=1, foreground_area=240)
        baseline = out["refined_query"].detach().clone()
        loss = (
            out["refined_query"].square().sum()
            + out["centroids"].square().sum()
            + out["query_bag"].square().sum()
        )
        loss.backward()
        for name, parameter in crr.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(torch.isfinite(parameter.grad).all(), name)

        with torch.no_grad():
            crr.Wq.add_(0.1)
        changed = crr(support, query, mask, class_id=1, foreground_area=240)
        self.assertFalse(torch.allclose(baseline, changed["refined_query"]))

        with torch.no_grad():
            crr.Qk.zero_()
        zeroed = crr(support, query, mask, class_id=1, foreground_area=240)
        self.assertTrue(torch.equal(zeroed["refined_query"], torch.zeros_like(query)))


if __name__ == "__main__":
    unittest.main()
