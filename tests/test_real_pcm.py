"""Unit tests for the reconstructed RealPCM prototype correlation module.

CPU-only; run from the repository root::

    .venv-xpu212/bin/python -m unittest discover -s tests \
        -p 'test_real_pcm.py'
"""

import json
import math
import unittest
from typing import cast
from unittest import mock

import torch
from torch.nn import functional as F

from pmcr.reproduction.pcm import RealPCM

CHANNELS = 8
HEIGHT = 4
WIDTH = 4


def _features(shots=1, channels=CHANNELS, height=HEIGHT, width=WIDTH, seed=0, scale=1.0):
    generator = torch.Generator().manual_seed(seed)
    return scale * torch.randn(shots, channels, height, width, generator=generator)


def _mask(shots=1, height=HEIGHT, width=WIDTH, block=3):
    mask = torch.zeros(shots, height, width)
    mask[:, :block, :block] = 1.0
    return mask


def _module(**kwargs):
    kwargs.setdefault("channels", CHANNELS)
    kwargs.setdefault("prototypes", 16)
    return RealPCM(**kwargs)


def _forward_with_captured_basis(module, support, query, mask, numerics):
    """Run one forward and record the native detached SVD basis it used."""
    captured = {}
    original = module._pixel_bases

    def record(affinity):
        result = original(affinity)
        captured["u"], captured["s"], captured["vh"] = result
        return result

    with mock.patch.object(module, "_pixel_bases", record), \
            mock.patch.object(module, "numerics", numerics):
        loss = module(support, query, mask)["loss_be"]
    return loss, captured


def _explicit_cosine_oracle(module, support, query, mask, basis):
    """Explicit raw forward with the archived cosine-marginal N, on a captured basis."""
    _, channels, height, width = support.shape
    foreground = module._foreground_mask(mask[0], (height, width))
    fs = support[0].reshape(channels, height * width)[:, foreground]
    fq = query[0].reshape(channels, height * width)
    u, singular_values, vh = basis["u"], basis["s"], basis["vh"]
    effective, _ = module._effective_rank(
        singular_values, (fq.shape[1], fs.shape[1]), fs.shape[1], fq.shape[1]
    )
    ps = vh[:effective] @ fs.transpose(0, 1)
    pq = u[:, :effective].transpose(0, 1) @ fq.transpose(0, 1)

    def attention(prototypes, tokens, lin_q, lin_k, lin_v):
        weights = torch.sigmoid(
            lin_q(prototypes) @ lin_k(tokens).transpose(0, 1) / math.sqrt(channels)
        )
        return weights @ lin_v(tokens)

    attention_support = attention(
        ps, fs.transpose(0, 1), module.q_support, module.k_support, module.v_support
    )
    attention_query = attention(
        pq, fq.transpose(0, 1), module.q_query, module.k_query, module.v_query
    )
    joint = torch.cat((attention_support, attention_query), dim=0)
    attention_joint = attention(
        joint, joint, module.q_joint, module.k_joint, module.v_joint
    )
    mb = attention_joint[:effective] @ attention_joint[effective:].transpose(0, 1)
    reference = ps @ pq.transpose(0, 1)
    log_row = F.log_softmax(
        (F.normalize(ps, dim=1, eps=1e-6)
         @ F.normalize(fs.transpose(0, 1), dim=1, eps=1e-6).transpose(0, 1)).mean(1),
        dim=0,
    )
    log_col = F.log_softmax(
        (F.normalize(pq, dim=1, eps=1e-6)
         @ F.normalize(fq.transpose(0, 1), dim=1, eps=1e-6).transpose(0, 1)).mean(1),
        dim=0,
    )
    transport = module._sinkhorn(1.0 - mb, log_row.exp(), log_col.exp(),
                                 log_marginals=(log_row, log_col))
    loss = (mb * transport - reference).pow(2).sum()
    return loss, log_row, log_col, effective


def _archived_counterfactual_loss(module, support, query, mask):
    """Native raw forward with only N substituted, as the archived harness did."""
    captured = {}
    inputs = {}
    original_pixel_bases = module._pixel_bases
    original_forward = module.forward
    native_solver = module._sinkhorn

    def record(affinity):
        result = original_pixel_bases(affinity)
        captured["u"], captured["s"], captured["vh"] = result
        return result

    def capture_forward(shot_support, shot_query, shot_mask):
        inputs.update(support=shot_support, query=shot_query, mask=shot_mask)
        return original_forward(shot_support, shot_query, shot_mask)

    def cosine_solver(cost, unused_row, unused_col, **unused_kwargs):
        shot_support = inputs["support"]
        shot_query = inputs["query"]
        shot_mask = inputs["mask"]
        channels, height, width = shot_support.shape[1:]
        selected = module._foreground_mask(shot_mask[0], (height, width))
        fs = shot_support[0].reshape(channels, height * width)[:, selected]
        fq = shot_query[0].reshape(channels, height * width)
        effective, _ = module._effective_rank(
            captured["s"], (fq.shape[1], fs.shape[1]), fs.shape[1], fq.shape[1]
        )
        ps = captured["vh"][:effective] @ fs.transpose(0, 1)
        pq = captured["u"][:, :effective].transpose(0, 1) @ fq.transpose(0, 1)
        log_row = F.log_softmax(
            (F.normalize(ps, dim=1, eps=1e-6)
             @ F.normalize(fs.transpose(0, 1), dim=1, eps=1e-6).transpose(0, 1)).mean(1),
            dim=0,
        )
        log_col = F.log_softmax(
            (F.normalize(pq, dim=1, eps=1e-6)
             @ F.normalize(fq.transpose(0, 1), dim=1, eps=1e-6).transpose(0, 1)).mean(1),
            dim=0,
        )
        row, col = log_row.exp(), log_col.exp()
        if not all(tensor.requires_grad for tensor in (cost, log_row, log_col)):
            raise RuntimeError("counterfactual detached a live input")
        return native_solver(cost, row, col, log_marginals=(log_row, log_col))

    with mock.patch.object(module, "forward", capture_forward), \
            mock.patch.object(module, "_sinkhorn", cosine_solver), \
            mock.patch.object(module, "_pixel_bases", record), \
            mock.patch.object(module, "numerics", "raw"):
        loss = module(support, query, mask)["loss_be"]
    return loss, captured


class ForwardContractTest(unittest.TestCase):
    def test_forward_returns_scalar_loss_and_json_safe_diagnostics(self):
        module = _module()
        support = _features(shots=2, seed=1)
        query = _features(shots=1, seed=2)
        masks = _mask(shots=2)
        outputs = module(support, query, masks)

        self.assertIsInstance(outputs, dict)
        self.assertEqual(set(outputs), {"loss_be", "diagnostics"})
        loss = outputs["loss_be"]
        self.assertTrue(torch.is_tensor(loss))
        self.assertEqual(loss.dim(), 0)
        self.assertTrue(loss.requires_grad)

        diagnostics = outputs["diagnostics"]
        # Must serialise: only plain scalar/list values, never tensors.
        json.dumps(diagnostics)
        for value in diagnostics.values():
            if isinstance(value, list):
                for entry in value:
                    self.assertIsInstance(entry, (int, float, bool))
            else:
                self.assertIsInstance(value, (int, float, bool, str))
        self.assertEqual(diagnostics["numerics"], "rms_cosine")
        self.assertEqual(diagnostics["num_shots"], 2)
        self.assertEqual(len(diagnostics["effective_s"]), 2)
        self.assertEqual(len(diagnostics["fg_count"]), 2)
        self.assertTrue(all(0 <= residual <= module.tolerance
                            for residual in diagnostics["residual"]))
        # Marginal feasibility is not the prototype's squared Frobenius loss.
        self.assertGreater(float(loss.detach()), sum(diagnostics["residual"]))

    def test_loss_is_sum_over_shots_not_average(self):
        module = _module()
        support = _features(shots=2, seed=3)
        query = _features(shots=1, seed=4)
        masks = _mask(shots=2)

        combined = module(support, query, masks)["loss_be"]
        first = module(support[0:1], query, masks[0:1])["loss_be"]
        second = module(support[1:2], query, masks[1:2])["loss_be"]
        torch.testing.assert_close(combined, first + second, rtol=1e-5, atol=1e-6)

    def test_loss_is_permutation_invariant_over_shots(self):
        module = _module()
        support = _features(shots=2, seed=5)
        query = _features(shots=1, seed=6)
        masks = _mask(shots=2)
        straight = module(support, query, masks)["loss_be"]
        flipped = module(
            support.flip(0), query, masks.flip(0)
        )["loss_be"]
        torch.testing.assert_close(straight, flipped, rtol=1e-5, atol=1e-6)

    def test_rejects_unrecognised_numerics_and_bad_shapes(self):
        with self.assertRaises(ValueError):
            RealPCM(channels=CHANNELS, numerics="stabilized")
        module = _module()
        query = _features(shots=1)
        masks = _mask()
        with self.assertRaises(ValueError):
            module(_features(shots=2), query, masks)
        with self.assertRaises(ValueError):
            module(_features(shots=1, channels=4), query, masks)
        with self.assertRaises(ValueError):
            module(_features(shots=1), query, _mask(shots=2))

    def test_nonfinite_inputs_rejected_in_rms_mode(self):
        module = _module()
        bad = _features(shots=1)
        bad[0, 0, 0, 0] = float("nan")
        with self.assertRaises(ValueError):
            module(bad, _features(shots=1), _mask())

    def test_mask_device_mismatch_fails_explicitly_before_pooling(self):
        with self.assertRaisesRegex(ValueError, "masks and features must share a device"):
            _module()(_features(), _features(), _mask().to("meta"))

    def test_nonbinary_masks_are_rejected(self):
        for invalid_value in (0.5, -1.0, float("nan")):
            mask = _mask()
            mask[0, 0, 0] = invalid_value
            with self.subTest(value=invalid_value), self.assertRaisesRegex(ValueError, "binary 0/1"):
                _module()(_features(), _features(), mask)


class ForegroundMaskTest(unittest.TestCase):
    def test_mask_is_pooled_to_feature_geometry(self):
        module = _module()
        # A single foreground pixel in an 8x8 mask lands in exactly one 4x4 cell.
        sparse = torch.zeros(1, 8, 8)
        sparse[0, 0, 0] = 1.0
        outputs = module(_features(shots=1), _features(shots=1), sparse)
        self.assertEqual(outputs["diagnostics"]["fg_count"], [1])

        # A fully foreground 4x4 mask keeps all feature pixels.
        outputs = module(_features(shots=1), _features(shots=1), torch.ones(1, 4, 4))
        self.assertEqual(outputs["diagnostics"]["fg_count"], [16])

    def test_empty_foreground_is_rejected(self):
        module = _module()
        with self.assertRaises(ValueError):
            module(_features(shots=1), _features(shots=1), torch.zeros(1, 4, 4))


class GradientTest(unittest.TestCase):
    def test_features_and_all_nine_projections_get_finite_nonzero_grads(self):
        module = _module()
        support = _features(shots=1, seed=7).requires_grad_(True)
        query = _features(shots=1, seed=8).requires_grad_(True)
        masks = _mask(shots=1, block=3)  # 9 foreground pixels -> S reaches 8
        outputs = module(support, query, masks)
        self.assertEqual(outputs["diagnostics"]["effective_s"], [8])
        outputs["loss_be"].backward()

        for name, tensor in (("support", support), ("query", query)):
            grad = tensor.grad
            self.assertIsNotNone(grad, name)
            assert grad is not None
            self.assertTrue(torch.isfinite(grad).all(), name)
            self.assertGreater(float(grad.abs().sum()), 0.0, name)

        projections = [
            module.q_support, module.k_support, module.v_support,
            module.q_query, module.k_query, module.v_query,
            module.q_joint, module.k_joint, module.v_joint,
        ]
        self.assertEqual(len(projections), 9)
        for projection in projections:
            grad = projection.weight.grad
            self.assertIsNotNone(grad)
            assert grad is not None
            self.assertTrue(torch.isfinite(grad).all())
            self.assertGreater(float(grad.abs().sum()), 0.0)

    def test_constant_features_are_rank_one_and_stable(self):
        module = _module()
        support = torch.full((1, CHANNELS, HEIGHT, WIDTH), 0.7).requires_grad_(True)
        query = torch.full((1, CHANNELS, HEIGHT, WIDTH), 1.3).requires_grad_(True)
        outputs = module(support, query, _mask(shots=1))
        self.assertEqual(outputs["diagnostics"]["rank"], [1])
        self.assertTrue(torch.isfinite(outputs["loss_be"]))
        outputs["loss_be"].backward()
        support_grad = support.grad
        query_grad = query.grad
        assert support_grad is not None and query_grad is not None
        self.assertTrue(torch.isfinite(support_grad).all())
        self.assertTrue(torch.isfinite(query_grad).all())

    def test_zero_features_fail_instead_of_faking_prototypes(self):
        module = _module()
        with self.assertRaises(RuntimeError):
            module(
                torch.zeros(1, CHANNELS, HEIGHT, WIDTH),
                torch.zeros(1, CHANNELS, HEIGHT, WIDTH),
                _mask(shots=1),
            )

    def test_live_reference_gradient_flows_when_transport_is_zeroed(self):
        module = _module()
        support = _features(shots=1, seed=9).requires_grad_(True)
        query = _features(shots=1, seed=10).requires_grad_(True)
        original = module._sinkhorn
        module._sinkhorn = lambda cost, row_marginal, col_marginal, **kwargs: torch.zeros_like(cost)
        try:
            loss = module(support, query, _mask(shots=1))["loss_be"]
            loss.backward()
        finally:
            module._sinkhorn = original
        # Loss is now ||0 - Ref||^2, so any gradient proves Ref stayed live.
        support_grad = support.grad
        query_grad = query.grad
        assert support_grad is not None and query_grad is not None
        self.assertGreater(float(support_grad.abs().sum()), 0.0)
        self.assertGreater(float(query_grad.abs().sum()), 0.0)


class BasesAndStateTest(unittest.TestCase):
    def test_svd_bases_are_detached_but_raw_projections_are_live(self):
        module = _module()
        support = _features(shots=1, seed=11)
        query = _features(shots=1, seed=12)
        affinity = query.reshape(CHANNELS, -1).transpose(0, 1) @ support.reshape(
            CHANNELS, -1
        )[:, :9]
        u, singular_values, vh = module._pixel_bases(affinity)
        self.assertFalse(u.requires_grad)
        self.assertFalse(vh.requires_grad)
        self.assertFalse(singular_values.requires_grad)
        # Deterministic canonical sign: largest-magnitude U entry is non-negative.
        for column in range(u.shape[1]):
            pivot = int(u[:, column].abs().argmax())
            self.assertGreaterEqual(float(u[pivot, column]), 0.0)

    def test_state_dict_is_deterministic_and_reloadable(self):
        torch.manual_seed(123)
        first = _module()
        torch.manual_seed(123)
        second = _module()
        self.assertEqual(
            {k: tuple(v.shape) for k, v in first.state_dict().items()},
            {k: tuple(v.shape) for k, v in second.state_dict().items()},
        )
        for key, value in first.state_dict().items():
            self.assertTrue(torch.equal(value, second.state_dict()[key]), key)

        support = _features(shots=1, seed=13)
        query = _features(shots=1, seed=14)
        masks = _mask(shots=1)
        reference = first(support, query, masks)["loss_be"]
        reloaded = _module()
        reloaded.load_state_dict(first.state_dict())
        torch.testing.assert_close(
            reloaded(support, query, masks)["loss_be"], reference, rtol=0.0, atol=0.0
        )


class SinkhornTest(unittest.TestCase):
    def test_negative_cost_is_legal(self):
        module = _module()
        cost = -torch.ones(4, 4)
        row = torch.full((4,), 0.25)
        col = torch.full((4,), 0.25)
        transport = module._sinkhorn(cost, row, col)
        self.assertTrue(torch.isfinite(transport).all())
        torch.testing.assert_close(transport.sum(dim=1), row, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(transport.sum(dim=0), col, rtol=1e-5, atol=1e-5)

    def test_strict_marginal_tolerance_raises_instead_of_renormalising(self):
        generator = torch.Generator().manual_seed(99)
        cost = torch.randn(6, 6, generator=generator)
        row = torch.softmax(torch.randn(6, generator=generator), dim=0)
        col = torch.softmax(torch.randn(6, generator=generator), dim=0)

        # A sharp kernel with a single iteration cannot meet the strict L1 bound.
        too_few_iterations = _module(epsilon=0.001, sinkhorn_iterations=1)
        with self.assertRaises(RuntimeError):
            too_few_iterations._sinkhorn(cost, row, col)

        # The converged solve of the same problem is accepted (no silent rescue).
        transport = _module()._sinkhorn(cost, row, col)
        self.assertTrue(torch.isfinite(transport).all())

    def test_live_log_marginals_avoid_underflow_backward_nan(self):
        module = _module()
        cost = torch.tensor([[.2, .1, .3], [.4, .2, .1], [.3, .1, .2]], requires_grad=True)
        row_scores = torch.tensor([1000., 0., -1000.], requires_grad=True)
        col_scores = torch.tensor([-1000., 0., 1000.], requires_grad=True)
        logs = (row_scores.log_softmax(0), col_scores.log_softmax(0))
        row, col = logs[0].exp(), logs[1].exp()
        self.assertEqual(int((row == 0).sum()), 2)
        with self.assertRaisesRegex(ValueError, "supply live logs"):
            module._sinkhorn(cost, row, col)
        transport = module._sinkhorn(cost, row, col, log_marginals=logs)
        loss = ((1-cost)*transport - torch.eye(3)*.2).square().sum()
        gradients = torch.autograd.grad(loss, (cost, row_scores, col_scores))
        self.assertTrue(all(bool(torch.isfinite(g).all()) for g in gradients))
        expected = torch.zeros_like(cost)
        expected[0, 2] = -1.4
        torch.testing.assert_close(gradients[0], expected, atol=2e-5, rtol=2e-5)
        torch.testing.assert_close(gradients[1], torch.zeros_like(row_scores))
        torch.testing.assert_close(gradients[2], torch.zeros_like(col_scores))

    def test_log_solver_matches_legacy_values_and_end_to_end_gradients(self):
        module = _module()

        def run(with_logs):
            cost = torch.tensor([[.2, .1, .3], [.4, .2, .1], [.3, .1, .2]],
                                dtype=torch.float64, requires_grad=True)
            rs = torch.tensor([.2, -.3, .1], dtype=torch.float64, requires_grad=True)
            cs = torch.tensor([.3, 0., -.1], dtype=torch.float64, requires_grad=True)
            if with_logs:
                logs = (rs.log_softmax(0), cs.log_softmax(0))
                transport = module._sinkhorn(cost, logs[0].exp(), logs[1].exp(), log_marginals=logs)
            else:
                # Independent old arithmetic, not another call to the new helper.
                log_kernel = -cost / module.epsilon
                log_row, log_col = rs.softmax(0).log(), cs.softmax(0).log()
                a, b = torch.zeros_like(rs), torch.zeros_like(cs)
                for _ in range(module.sinkhorn_iterations):
                    a = log_row - torch.logsumexp(log_kernel+b[None, :], 1)
                    b = log_col - torch.logsumexp(log_kernel+a[:, None], 0)
                transport = (log_kernel+a[:, None]+b[None, :]).exp()
            loss = ((1-cost)*transport-torch.eye(3, dtype=cost.dtype)*.2).square().sum()
            return transport.detach(), torch.autograd.grad(loss, (cost, rs, cs))

        old, old_gradients = run(False)
        new, new_gradients = run(True)
        torch.testing.assert_close(old, new, atol=1e-12, rtol=1e-12)
        for old_gradient, new_gradient in zip(old_gradients, new_gradients, strict=True):
            torch.testing.assert_close(old_gradient, new_gradient, atol=1e-12, rtol=1e-12)
        self.assertGreater(float(new_gradients[1].abs().sum()), 1e-5)
        self.assertGreater(float(new_gradients[2].abs().sum()), 1e-5)

    def test_global_cost_offset_does_not_change_log_transport_or_gradient(self):
        module = _module()
        logs = (torch.tensor([.2, -.3, .1]).log_softmax(0),
                torch.tensor([.3, 0., -.1]).log_softmax(0))
        costs = [torch.zeros(3, 3, requires_grad=True),
                 torch.full((3, 3), -34934964., requires_grad=True)]
        values, gradients = [], []
        for cost in costs:
            transport = module._sinkhorn(cost, logs[0].exp(), logs[1].exp(), log_marginals=logs)
            values.append(transport.detach())
            gradients.append(torch.autograd.grad(transport.square().sum(), cost)[0])
            torch.testing.assert_close(transport.sum(1), logs[0].exp(), atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(transport.sum(0), logs[1].exp(), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(values[0], values[1], atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(gradients[0], gradients[1], atol=1e-6, rtol=1e-6)

    def test_log_marginal_contract_rejects_invalid_inputs_without_repair(self):
        module = _module()
        cost = torch.zeros(3, 3)
        logs = (torch.tensor([.2, -.3, .1]).log_softmax(0),
                torch.tensor([.3, 0., -.1]).log_softmax(0))
        row, col = logs[0].exp(), logs[1].exp()
        for bad_logs in ((logs[0][:2], logs[1]), (logs[0].double(), logs[1]),
                         (logs[0]-.1, logs[1]), (logs[0].to('meta'), logs[1])):
            with self.assertRaises(ValueError):
                module._sinkhorn(cost, row, col, log_marginals=bad_logs)
        with self.assertRaises(RuntimeError):
            module._sinkhorn(cost, row, col,
                             log_marginals=(torch.full_like(logs[0], float('nan')), logs[1]))
        with self.assertRaisesRegex(ValueError, "disagree"):
            module._sinkhorn(cost, row.flip(0), col, log_marginals=logs)

    def test_raw_forward_passes_live_logs_through_capture_wrappers(self):
        from pmcr.reproduction.diagnose import _method_capture
        from pmcr.reproduction.diagnose_be import capture_live_sinkhorn

        module = _module(numerics="raw")
        support = (0.1*_features(seed=19)).requires_grad_(True)
        query = (0.1*_features(seed=20)).requires_grad_(True)
        with _method_capture(module) as captured, capture_live_sinkhorn(module) as live:
            output = module(support, query, _mask())
        self.assertEqual(captured['sinkhorn_calls'], 1)
        self.assertEqual(live['calls'], 1)
        self.assertTrue(live['transport'].requires_grad)
        gradients = torch.autograd.grad(output['loss_be'], (support, query))
        self.assertTrue(all(bool(torch.isfinite(g).all()) for g in gradients))
        self.assertNotIn('_sinkhorn', vars(module))

    def test_raw_numerics_is_diagnostic_and_does_not_normalise(self):
        module = _module(numerics="raw")
        support = 0.1 * _features(shots=1, seed=19)
        query = 0.1 * _features(shots=1, seed=20)
        outputs = module(support, query, _mask(shots=1))
        self.assertEqual(outputs["diagnostics"]["numerics"], "raw")
        self.assertTrue(torch.isfinite(outputs["loss_be"]))

        # Raw mode must not apply any L2/RMS normalisation to the recorded norms,
        # so scaling the shared inputs scales the raw attention norm.
        scaled = module(support * 2.0, query, _mask(shots=1))
        ratio = (
            scaled["diagnostics"]["attention_raw_norm_support"][0]
            / outputs["diagnostics"]["attention_raw_norm_support"][0]
        )
        self.assertGreater(ratio, 1.5)


class AttentionPolicyTest(unittest.TestCase):
    def test_rms_vectors_keep_norm_sqrt_channels(self):
        module = _module()
        vector = torch.randn(6, CHANNELS)
        normalised = module._rms_norm(vector)
        expected = CHANNELS ** 0.5
        torch.testing.assert_close(
            normalised.norm(dim=-1),
            torch.full((6,), expected),
            rtol=1e-5,
            atol=1e-4,
        )

    def test_raw_attention_scales_with_context_but_rms_cancels_amplitude(self):
        module = _module()
        prototype = torch.randn(1, CHANNELS)
        token = torch.randn(1, CHANNELS)
        single = module._attention(
            prototype, token, module.q_support, module.k_support, module.v_support
        )
        repeated = module._attention(
            prototype,
            token.repeat(20, 1),
            module.q_support,
            module.k_support,
            module.v_support,
        )
        # No context division: repeating the same token grows the raw weighted sum.
        self.assertGreater(
            float(repeated.detach().norm()), 5.0 * float(single.detach().norm())
        )
        # RMS normalisation brings both back to norm sqrt(C).
        expected = CHANNELS ** 0.5
        torch.testing.assert_close(
            module._rms_norm(single).norm(), torch.tensor(expected), rtol=1e-4, atol=1e-4
        )
        torch.testing.assert_close(
            module._rms_norm(repeated).norm(), torch.tensor(expected), rtol=1e-4, atol=1e-4
        )

    def test_sixteen_prototype_capability_at_production_channels(self):
        module = RealPCM(channels=256, prototypes=16)
        support = torch.randn(1, 256, 5, 5, generator=torch.Generator().manual_seed(21))
        query = torch.randn(1, 256, 5, 5, generator=torch.Generator().manual_seed(22))
        mask = torch.zeros(1, 5, 5)
        mask[:, :4, :4] = 1.0  # 16 foreground feature pixels
        outputs = module(support, query, mask)
        self.assertEqual(outputs["diagnostics"]["effective_s"], [16])
        self.assertTrue(torch.isfinite(outputs["loss_be"]))


class RawCosineMarginalsModeTest(unittest.TestCase):
    """The new diagnostic mode must reproduce the archived counterfactual exactly."""

    @staticmethod
    def _inputs():
        support = (0.1 * _features(shots=1, seed=31)).requires_grad_(True)
        query = (0.1 * _features(shots=1, seed=32)).requires_grad_(True)
        return support, query, _mask(shots=1)

    def test_forward_and_gradients_match_explicit_cosine_oracle(self):
        torch.manual_seed(210)
        module = _module(prototypes=4, numerics="raw_cosine_marginals")
        parameters = list(module.parameters())
        support, query, mask = self._inputs()

        loss, basis = _forward_with_captured_basis(
            module, support, query, mask, "raw_cosine_marginals"
        )
        self.assertEqual(basis["u"].shape[0], HEIGHT * WIDTH)
        self.assertEqual(basis["vh"].shape, (9, 9))
        self.assertEqual(basis["s"].shape, (9,))
        for value in basis.values():
            self.assertFalse(value.requires_grad)
        self.assertTrue(loss.requires_grad)
        self.assertTrue(torch.isfinite(loss.detach()))
        gradients = torch.autograd.grad(loss, [support, query, *parameters])
        self.assertEqual(len(gradients), 11)

        oracle_support, oracle_query, oracle_mask = self._inputs()
        oracle_loss, _, _, effective = _explicit_cosine_oracle(
            module, oracle_support, oracle_query, oracle_mask, basis
        )
        self.assertEqual(effective, 4)
        torch.testing.assert_close(
            loss.detach(), oracle_loss.detach(), rtol=1e-6, atol=1e-8
        )
        oracle_gradients = torch.autograd.grad(
            oracle_loss, [oracle_support, oracle_query, *parameters]
        )
        for gradient, expected in zip(gradients, oracle_gradients, strict=True):
            torch.testing.assert_close(gradient, expected, rtol=1e-5, atol=1e-7)
        for gradient in gradients:
            self.assertTrue(torch.isfinite(gradient).all())
            self.assertGreater(float(gradient.abs().sum()), 0.0)

    def test_matches_archived_solver_substitution_counterfactual(self):
        torch.manual_seed(211)
        module = _module(prototypes=4, numerics="raw_cosine_marginals")
        parameters = list(module.parameters())
        support, query, mask = self._inputs()

        counterfactual_loss, counterfactual_basis = _archived_counterfactual_loss(
            module, support, query, mask
        )
        new_loss, new_basis = _forward_with_captured_basis(
            module, support, query, mask, "raw_cosine_marginals"
        )
        for key in ("u", "s", "vh"):
            torch.testing.assert_close(
                new_basis[key], counterfactual_basis[key], rtol=0.0, atol=1e-7
            )
        torch.testing.assert_close(
            new_loss.detach(), counterfactual_loss.detach(), rtol=1e-6, atol=1e-8
        )
        new_gradients = torch.autograd.grad(new_loss, [support, query, *parameters])
        counterfactual_gradients = torch.autograd.grad(
            counterfactual_loss, [support, query, *parameters]
        )
        for gradient, expected in zip(new_gradients, counterfactual_gradients, strict=True):
            torch.testing.assert_close(gradient, expected, rtol=1e-5, atol=1e-7)

    def test_live_positive_cosine_marginals_on_native_axes(self):
        torch.manual_seed(212)
        module = _module(prototypes=4, numerics="raw_cosine_marginals")
        support, query, mask = self._inputs()
        calls = []
        native_solver = module._sinkhorn

        def recording_solver(cost, row_marginal, col_marginal, **kwargs):
            transport = native_solver(cost, row_marginal, col_marginal, **kwargs)
            calls.append({
                "row": row_marginal,
                "col": col_marginal,
                "log_marginals": kwargs.get("log_marginals"),
                "transport": transport,
            })
            return transport

        with mock.patch.object(module, "_sinkhorn", recording_solver):
            loss, basis = _forward_with_captured_basis(
                module, support, query, mask, "raw_cosine_marginals"
            )

        self.assertEqual(len(calls), 1)
        call = calls[0]
        self.assertIsNotNone(call["log_marginals"])
        log_row, log_col = call["log_marginals"]
        for probability in (call["row"], call["col"]):
            self.assertTrue(torch.isfinite(probability).all())
            self.assertTrue((probability > 0).all())
            self.assertTrue(probability.requires_grad)
        torch.testing.assert_close(log_row.exp(), call["row"], rtol=0.0, atol=0.0)
        torch.testing.assert_close(log_col.exp(), call["col"], rtol=0.0, atol=0.0)
        self.assertTrue(call["transport"].requires_grad)

        _, oracle_log_row, oracle_log_col, _ = _explicit_cosine_oracle(
            module, support, query, mask, basis
        )
        torch.testing.assert_close(
            log_row.detach(), oracle_log_row.detach(), rtol=1e-6, atol=1e-8
        )
        torch.testing.assert_close(
            log_col.detach(), oracle_log_col.detach(), rtol=1e-6, atol=1e-8
        )
        self.assertTrue(torch.isfinite(loss.detach()))

    def test_legacy_numerics_forward_and_gradients_are_unchanged(self):
        # Signatures captured from the pre-change implementation, fixed seeds.
        pinned = {
            "rms_cosine": {
                "scale": 1.0, "module_seed": 101,
                "loss": 2.5883851051330566,
                "support": 2.8966851234436035,
                "query": 3.493320941925049,
                "q_support.weight": 0.0050452412106096745,
                "k_support.weight": 0.005842553451657295,
                "v_support.weight": 0.04328407719731331,
                "q_query.weight": 0.0069256797432899475,
                "k_query.weight": 0.006329021416604519,
                "v_query.weight": 0.04084695875644684,
                "q_joint.weight": 0.0381585955619812,
                "k_joint.weight": 0.05604461207985878,
                "v_joint.weight": 0.02798817679286003,
            },
            "raw": {
                "scale": 0.1, "module_seed": 102,
                "loss": 0.08400135487318039,
                "support": 1.998100757598877,
                "query": 2.1244630813598633,
                "q_support.weight": 9.562035847920924e-05,
                "k_support.weight": 0.00011124112643301487,
                "v_support.weight": 0.07217823714017868,
                "q_query.weight": 0.0002573613019194454,
                "k_query.weight": 0.00018248760898131877,
                "v_query.weight": 0.07491408288478851,
                "q_joint.weight": 0.0011328968685120344,
                "k_joint.weight": 0.0008732013520784676,
                "v_joint.weight": 0.0917869508266449,
            },
        }
        for numerics, expected in pinned.items():
            with self.subTest(numerics=numerics):
                torch.manual_seed(expected["module_seed"])
                module = _module(prototypes=4, numerics=numerics)
                support = (
                    expected["scale"] * _features(shots=1, seed=31)
                ).requires_grad_(True)
                query = (
                    expected["scale"] * _features(shots=1, seed=32)
                ).requires_grad_(True)
                loss = module(support, query, _mask(shots=1))["loss_be"]
                gradients = torch.autograd.grad(
                    loss, [support, query, *module.parameters()]
                )
                names = ["support", "query"] + [
                    name for name, _ in module.named_parameters()
                ]
                torch.testing.assert_close(
                    loss.detach(), torch.tensor(expected["loss"]),
                    rtol=1e-6, atol=1e-9,
                )
                for name, gradient in zip(names, gradients, strict=True):
                    torch.testing.assert_close(
                        torch.tensor(float(gradient.abs().sum())),
                        torch.tensor(expected[name]),
                        rtol=1e-5, atol=1e-9, msg=name,
                    )


class FaninInitializationTest(unittest.TestCase):
    def test_scales_only_three_value_projections_with_exact_multipliers(self):
        torch.manual_seed(301)
        module = _module(prototypes=8, numerics="raw_cosine_marginals")
        before = {
            name: parameter.detach().clone()
            for name, parameter in module.named_parameters()
        }
        trainable = {
            name: parameter.requires_grad
            for name, parameter in module.named_parameters()
        }

        metadata = module.initialize_value_fanin_(grid_tokens=1024)
        self.assertEqual(metadata["policy"], "context-fanin-v1")
        self.assertEqual(metadata["grid_tokens"], 1024)
        self.assertEqual(metadata["joint_tokens"], 16)
        multipliers = metadata["multipliers"]
        self.assertEqual(
            set(multipliers),
            {"v_support.weight", "v_query.weight", "v_joint.weight"},
        )
        for value in multipliers.values():
            self.assertIsInstance(value, float)
            self.assertTrue(math.isfinite(value))
        json.dumps(metadata)

        expected = {
            "v_support.weight": 1.0 / math.sqrt(1024),
            "v_query.weight": 1.0 / math.sqrt(1024),
            "v_joint.weight": 1.0 / math.sqrt(2 * 8),
        }
        for name, multiplier in expected.items():
            self.assertEqual(multipliers[name], multiplier, name)
        for name, parameter in module.named_parameters():
            if name in expected:
                torch.testing.assert_close(
                    parameter.detach(), before[name] * expected[name],
                    rtol=0.0, atol=0.0,
                )
            else:
                self.assertTrue(torch.equal(parameter.detach(), before[name]), name)
            self.assertEqual(parameter.requires_grad, trainable[name], name)

    def test_validation_happens_before_any_mutation(self):
        for numerics in ("rms_cosine", "raw"):
            module = _module(numerics=numerics)
            before = {
                name: parameter.detach().clone()
                for name, parameter in module.named_parameters()
            }
            with self.assertRaisesRegex(ValueError, "raw_cosine_marginals"):
                module.initialize_value_fanin_()
            for name, parameter in module.named_parameters():
                self.assertTrue(torch.equal(parameter.detach(), before[name]), name)

        module = _module(numerics="raw_cosine_marginals")
        before = {
            name: parameter.detach().clone()
            for name, parameter in module.named_parameters()
        }
        for bad in (0, -1, 1.5, True, "1024"):
            with self.subTest(grid_tokens=bad), \
                    self.assertRaisesRegex(ValueError, "positive integer"):
                module.initialize_value_fanin_(grid_tokens=cast(int, bad))
            for name, parameter in module.named_parameters():
                self.assertTrue(torch.equal(parameter.detach(), before[name]), name)


if __name__ == "__main__":
    unittest.main()
