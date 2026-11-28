import math
import unittest

import torch
from torch import nn

from equation_pmcr.pcm import (
    PaperPCM,
    canonical_paired_svd,
    equation_3_attention,
    equation_8,
    equation_9,
    l1_dot_mean,
    softmax_dot_mean,
    squared_score_energy,
    torch_default_head_initializer,
    validate_unit_mass,
    xavier_uniform_head_initializer,
)
from equation_pmcr.transport import (
    log_sinkhorn,
    transport_fixed_detach,
    transport_identity,
)

DT = torch.float64


def solver(cost, row, col, mu):
    return log_sinkhorn(cost, row, col, mu, max_iter=5000, tol=1e-11)


def make_module(
    channels=4,
    prototypes=3,
    heads=1,
    normalizer=softmax_dot_mean,
    initializer=torch_default_head_initializer,
    svd_fn=torch.linalg.svd,
    transport_for_loss=transport_identity,
    transport_solver=solver,
):
    return PaperPCM(
        channels=channels,
        prototypes=prototypes,
        heads=heads,
        mu=0.1,
        normalizer=normalizer,
        head_initializer=initializer,
        svd_fn=svd_fn,
        transport_solver=transport_solver,
        transport_for_loss=transport_for_loss,
    ).double()


def data(channels=4, height=3, width=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    support = torch.randn(channels, height, width, dtype=DT, generator=g)
    query = torch.randn(channels, height, width, dtype=DT, generator=g)
    mask = torch.zeros(height, width, dtype=torch.bool)
    mask[0, 0] = True
    mask[1, 1] = True
    mask[2, 0] = True
    return support, query, mask


def manual_attention(tokens, context, q_proj, k_proj, v_proj, heads):
    channels = tokens.shape[1]
    d = channels // heads
    t = tokens.shape[0]
    n = context.shape[0]
    q = q_proj(tokens).reshape(t, heads, d).transpose(0, 1)
    k = k_proj(context).reshape(n, heads, d).transpose(0, 1)
    v = v_proj(context).reshape(n, heads, d).transpose(0, 1)
    weights = torch.sigmoid(q @ k.transpose(-1, -2) / math.sqrt(d))
    return (weights @ v).transpose(0, 1).reshape(t, channels)


class PCMTests(unittest.TestCase):
    def test_forward_matches_manual_equations_and_reference_diagonal(self):
        module = make_module()
        support, query, mask = data()
        out = module(support, query, mask)
        self.assertEqual(
            set(out), {"loss_be", "mb", "reference", "transport", "diagnostics"}
        )
        diag = out["diagnostics"]
        self.assertEqual(diag["rank"], 3)
        self.assertEqual(tuple(out["mb"].shape), (3, 3))
        self.assertEqual(out["loss_be"].dtype, DT)

        c = module.channels
        sp = support.reshape(c, -1)
        sf = sp[:, mask.reshape(-1)]
        qp = query.reshape(c, -1)
        affinity = qp.transpose(0, 1) @ sf
        u, s, vh = torch.linalg.svd(affinity, full_matrices=False)
        rank = min(module.prototypes, u.shape[1], vh.shape[0])
        fbq = u[:, :rank].transpose(0, 1) @ qp.transpose(0, 1)
        fbs = vh[:rank, :] @ sf.transpose(0, 1)
        self.assertEqual(tuple(fbq.shape), (rank, c))
        self.assertEqual(tuple(fbs.shape), (rank, c))

        a_s = manual_attention(fbs, sf.transpose(0, 1), module.support_q, module.support_k, module.support_v, module.heads)
        a_q = manual_attention(fbq, qp.transpose(0, 1), module.query_q, module.query_k, module.query_v, module.heads)
        f_b = torch.cat((a_s, a_q), dim=0)
        f_t = manual_attention(f_b, f_b, module.joint_q, module.joint_k, module.joint_v, module.heads)
        f_ts, f_tq = f_t[:rank], f_t[rank:]
        mb = f_ts @ f_tq.transpose(0, 1)
        ref = fbs @ fbq.transpose(0, 1)
        row = softmax_dot_mean(fbs @ sf)
        col = softmax_dot_mean(fbq @ qp)
        transport = solver(1.0 - mb, row, col, module.mu)
        loss = ((mb * transport - ref).square()).sum()

        torch.testing.assert_close(out["mb"], mb)
        torch.testing.assert_close(out["reference"], ref)
        torch.testing.assert_close(out["transport"], transport)
        torch.testing.assert_close(out["loss_be"], loss)
        # Paired U/Vh: the raw pre-attention reference is diag(S[:rank]).
        torch.testing.assert_close(out["reference"], torch.diag(s[:rank]), rtol=1e-10, atol=1e-10)

        # Eq. 8 W* = Mb * T, never renormalized to a coupling.
        matched = diag["matched"]
        torch.testing.assert_close(matched, mb * transport)
        self.assertFalse(torch.allclose(matched.sum(), torch.ones_like(matched.sum())))
        self.assertFalse(torch.allclose(matched, transport))

    def test_nine_independent_heads_and_initializer(self):
        calls = []

        def init(weight):
            calls.append(tuple(weight.shape))
            with torch.no_grad():
                weight.fill_(float(len(calls)))

        module = make_module(initializer=init)
        linears = [m for m in module.children() if isinstance(m, nn.Linear)]
        self.assertEqual(len(linears), 9)
        self.assertTrue(all(m.bias is None for m in linears))
        self.assertTrue(all(tuple(m.weight.shape) == (4, 4) for m in linears))
        self.assertTrue(all(m.weight.requires_grad for m in linears))
        self.assertEqual(len(calls), 9)
        self.assertEqual([m.weight[0, 0].item() for m in linears], [float(i) for i in range(1, 10)])
        self.assertEqual(sum(p.numel() for p in module.parameters()), 9 * 4 * 4)

        xavier = make_module(initializer=xavier_uniform_head_initializer)
        self.assertTrue(all(torch.isfinite(m.weight).all() for m in xavier.children() if isinstance(m, nn.Linear)))

    def test_no_implicit_normalization_and_sum_attention(self):
        module = make_module()
        support, query, mask = data()
        out = module(support, query, mask)
        out2 = module(2.0 * support, 2.0 * query, mask)
        torch.testing.assert_close(
            torch.diag(out2["reference"]),
            4.0 * torch.diag(out["reference"]),
            rtol=1e-10,
            atol=1e-10,
        )

        c = module.channels
        sp = support.reshape(c, -1)
        sf = sp[:, mask.reshape(-1)]
        qp = query.reshape(c, -1)
        u, s, vh = torch.linalg.svd(qp.transpose(0, 1) @ sf, full_matrices=False)
        rank = min(module.prototypes, u.shape[1], vh.shape[0])
        fbs = vh[:rank, :] @ sf.transpose(0, 1)
        a1 = equation_3_attention(
            fbs, sf.transpose(0, 1), q_proj=module.support_q, k_proj=module.support_k, v_proj=module.support_v, heads=1
        )
        sf_rows = sf.transpose(0, 1)
        a2 = equation_3_attention(
            fbs, torch.cat((sf_rows, sf_rows), dim=0), q_proj=module.support_q, k_proj=module.support_k, v_proj=module.support_v, heads=1
        )
        torch.testing.assert_close(a2, 2.0 * a1, rtol=1e-10, atol=1e-10)

    def test_non_square_production_channels_forward(self):
        # C, support-fg count, and query-pixel count are all different.  This
        # catches the C x N vs N x C attention-context interface bug.
        torch.manual_seed(19)
        c = 256
        support = torch.randn(c, 3, 4, dtype=DT).requires_grad_(True)
        query = torch.randn(c, 2, 3, dtype=DT).requires_grad_(True)
        mask = torch.zeros(3, 4, dtype=torch.bool)
        mask[0, 0] = True
        mask[0, 2] = True
        mask[1, 1] = True
        mask[2, 3] = True
        mask[2, 0] = True
        module = make_module(channels=c, prototypes=2, heads=1)
        out = module(support, query, mask)
        self.assertEqual(out["diagnostics"]["rank"], 2)
        self.assertEqual(out["diagnostics"]["support_foreground_pixels"], 5)
        self.assertEqual(out["diagnostics"]["support_pixels"], 12)
        self.assertEqual(out["diagnostics"]["query_pixels"], 6)
        self.assertEqual(tuple(out["mb"].shape), (2, 2))
        self.assertEqual(tuple(out["reference"].shape), (2, 2))
        self.assertEqual(tuple(out["transport"].shape), (2, 2))
        out["loss_be"].backward()
        self.assertTrue(torch.isfinite(support.grad).all())
        self.assertTrue(torch.isfinite(query.grad).all())

    def test_no_epsilon_rank_threshold(self):
        torch.manual_seed(11)
        c = 6
        basis = torch.randn(c, 2, dtype=DT)
        support = (basis @ torch.randn(2, 4, dtype=DT)).reshape(c, 2, 2)
        query = (basis @ torch.randn(2, 4, dtype=DT)).reshape(c, 2, 2)
        mask = torch.ones(2, 2, dtype=torch.bool)
        module = make_module(channels=c, prototypes=3, heads=1)
        out = module(support, query, mask)
        self.assertEqual(out["diagnostics"]["rank"], 3)
        self.assertEqual(tuple(out["mb"].shape), (3, 3))
        self.assertLess(torch.diag(out["reference"])[2].abs().item(), 1e-10)

    def test_mask_and_input_validation(self):
        module = make_module()
        support, query, mask = data()
        with self.assertRaises(ValueError):
            module(support, query, torch.ones(2, 2, dtype=torch.bool))
        with self.assertRaises(ValueError):
            module(support, query, mask.to(torch.int64))
        with self.assertRaises(ValueError):
            module(support, query, torch.zeros_like(mask))
        with self.assertRaises(ValueError):
            module(support, query[:3], mask)
        bad = support.clone()
        bad[0, 0, 0] = float("nan")
        with self.assertRaises(ValueError):
            module(bad, query, mask)
        with self.assertRaises(ValueError):
            module(support.double(), query.float(), mask)

    def test_normalizer_contract_and_strict_positive_solver(self):
        with self.assertRaises(ValueError):
            validate_unit_mass(torch.tensor([1.1, -0.1], dtype=DT))
        with self.assertRaises(ValueError):
            validate_unit_mass(torch.tensor([0.5, 0.6], dtype=DT))
        with self.assertRaises(ValueError):
            validate_unit_mass(torch.tensor([float("nan"), 1.0], dtype=DT))

        raw = torch.tensor([[1.0, 2.0], [3.0, 4.0], [-1.0, -2.0]], dtype=DT)
        self.assertAlmostEqual(softmax_dot_mean(raw).sum().item(), 1.0)
        self.assertAlmostEqual(squared_score_energy(raw).sum().item(), 1.0)
        with self.assertRaises(ValueError):
            l1_dot_mean(raw)
        pos = torch.tensor([[1.0, 2.0], [3.0, 4.0], [0.5, 0.5]], dtype=DT)
        self.assertAlmostEqual(l1_dot_mean(pos).sum().item(), 1.0)

        support, query, mask = data()
        with self.assertRaises(ValueError):
            make_module(normalizer=lambda r: torch.ones(2, dtype=DT))(support, query, mask)
        with self.assertRaises(ValueError):
            make_module(normalizer=lambda r: torch.tensor([1.1, -0.1, 0.0], dtype=DT))(support, query, mask)
        with self.assertRaises(ValueError):
            make_module(normalizer=lambda r: torch.tensor([1.0, 0.0, 0.0], dtype=DT))(support, query, mask)

    def test_solver_protocol_cost_and_fixed_detach_gradients(self):
        record = {}

        def fake_solver(cost, row, col, mu):
            record["cost"] = cost.detach().clone()
            record["row"] = row.detach().clone()
            record["col"] = col.detach().clone()
            record["mu"] = mu
            return torch.outer(row, col)

        support, query, mask = data()
        module = make_module(transport_solver=fake_solver)
        out = module(support, query, mask)
        diag = out["diagnostics"]
        rank = diag["rank"]
        self.assertEqual(record["mu"], module.mu)
        self.assertEqual(tuple(record["cost"].shape), (rank, rank))
        torch.testing.assert_close(record["cost"], 1.0 - out["mb"])
        self.assertAlmostEqual(record["row"].sum().item(), 1.0)
        self.assertAlmostEqual(record["col"].sum().item(), 1.0)

        support = support.clone().requires_grad_(True)
        query = query.clone().requires_grad_(True)
        module = make_module(transport_for_loss=transport_fixed_detach)
        out = module(support, query, mask)
        self.assertFalse(out["diagnostics"]["transport_loss"].requires_grad)
        self.assertTrue(out["transport"].requires_grad)
        out["loss_be"].backward()
        self.assertIsNotNone(support.grad)
        self.assertIsNotNone(query.grad)
        self.assertTrue(torch.isfinite(support.grad).all())
        self.assertTrue(torch.isfinite(query.grad).all())
        for linear in [m for m in module.children() if isinstance(m, nn.Linear)]:
            self.assertIsNotNone(linear.weight.grad)
            self.assertTrue(torch.isfinite(linear.weight.grad).all())

    def test_live_svd_hook_and_canonical_pairing(self):
        calls = []

        def svd_hook(matrix, full_matrices=False):
            calls.append(tuple(matrix.shape))
            return torch.linalg.svd(matrix, full_matrices=full_matrices)

        module = make_module(svd_fn=svd_hook)
        support, query, mask = data()
        module(support, query, mask)
        module(support, query, mask)
        self.assertEqual(len(calls), 2)

        torch.manual_seed(5)
        matrix = torch.randn(5, 4, dtype=DT)
        u, s, vh = canonical_paired_svd(matrix)
        self.assertTrue(torch.allclose(u[:, :4] @ torch.diag(s) @ vh, matrix))
        pivots = u[:, :4][u[:, :4].abs().argmax(dim=0), torch.arange(4)]
        self.assertTrue(bool((pivots >= 0).all()))
        mb, cost, matched = equation_8(u[:, :4].transpose(0, 1), u[:, :4].transpose(0, 1), torch.ones(4, 4, dtype=DT))
        self.assertTrue(torch.allclose(mb, mb.transpose(0, 1)))
        self.assertTrue(torch.allclose(cost, 1.0 - mb))
        self.assertTrue(torch.allclose(matched, mb))
        self.assertAlmostEqual(equation_9(torch.stack((matched, matched)), torch.stack((matched, matched))).item(), 0.0)


if __name__ == "__main__":
    unittest.main()
