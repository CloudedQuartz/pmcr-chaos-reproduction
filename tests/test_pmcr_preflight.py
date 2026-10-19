"""CPU-only checks for the preflight per-head relative-update audit.

These exercise ``pmcr.reproduction.preflight._audit``/``_install_prestep`` on a
tiny CPU ``PMCRALPNet`` only; the XPU gate run is launched separately.
"""
import math
import types
import unittest

import torch

import pmcr.reproduction.preflight as preflight
from pmcr.encoder import TinyEncoder
from pmcr.reproduction.ablation_model import PMCRALPNet

_CHANNELS = 8
_FEATURE = (4, 4)
_LR = 1e-3
_WD = 5e-4
_MOMENTUM = 0.9
_HEAD = "pcm.q_support.weight"


def _model():
    return PMCRALPNet(
        TinyEncoder(_CHANNELS), arm="both", channels=_CHANNELS,
        feature_size=_FEATURE, pcm_numerics="rms_cosine",
    )


def _grads(model, value=0.1):
    for parameter in model.parameters():
        parameter.grad = torch.full_like(parameter, value)


def _current():
    support = torch.zeros(1, _CHANNELS, *_FEATURE)
    query = torch.zeros(1, _CHANNELS, *_FEATURE)
    support.grad = torch.ones_like(support)
    query.grad = torch.ones_like(query)
    return {"features": (support, query)}


def _fixture():
    model = _model()
    optimizer = torch.optim.SGD(
        model.parameters(), lr=_LR, momentum=_MOMENTUM, weight_decay=_WD)
    _grads(model)
    head = model.pcm.q_support.weight
    head.data.fill_(10.0)
    head.grad = torch.ones_like(head)
    return model, optimizer, head


class PreflightAuditTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_schema_and_feature_capture_guards_hold(self):
        model, optimizer, _head = _fixture()
        observed = {name for name, _p in model.named_parameters()
                    if name.startswith(("pcm.", "crr."))}
        self.assertEqual(observed, preflight.EXPECTED_HEADS)
        record = preflight._audit(optimizer, model, _current(), 1, _LR)
        self.assertEqual(record["grad_failures"], [])
        self.assertEqual(set(record["feature_grad_norms"]), {"support", "query"})
        self.assertTrue(math.isfinite(record["encoder_aggregate"]["grad_norm"]))
        self.assertGreater(record["encoder_aggregate"]["grad_norm"], 0.0)

    def test_q_support_relative_update_uses_parameter_norm(self):
        model, optimizer, _head = _fixture()
        record = preflight._audit(optimizer, model, _current(), 1, _LR)
        expected = _LR * (1.0 + _WD * 10.0) / 10.0
        got = record["head_relative_updates"][_HEAD]
        self.assertTrue(math.isclose(got, expected, rel_tol=1e-6))
        # A gradient-norm denominator would give lr*(1+wd*10), ten times larger.
        self.assertFalse(math.isclose(got, _LR * (1.0 + _WD * 10.0), rel_tol=1e-6))

    def test_existing_momentum_buffer_is_read_not_mutated(self):
        model, optimizer, head = _fixture()
        buffer = torch.full_like(head, 2.0)
        optimizer.state[head]["momentum_buffer"] = buffer
        snapshot = buffer.clone()
        record = preflight._audit(optimizer, model, _current(), 1, _LR)
        expected = _LR * (_MOMENTUM * 2.0 + 1.0 + _WD * 10.0) / 10.0
        got = record["head_relative_updates"][_HEAD]
        self.assertTrue(math.isclose(got, expected, rel_tol=1e-6))
        self.assertFalse(math.isclose(got, _LR * 2.805, rel_tol=1e-6))
        torch.testing.assert_close(buffer, snapshot, rtol=0, atol=0)

    def test_zero_head_grad_aborts_step_before_parameter_update(self):
        model, optimizer, _head = _fixture()
        zeroed = model.pcm.k_support.weight
        zeroed.grad = torch.zeros_like(zeroed)
        before = {name: p.detach().clone() for name, p in model.named_parameters()}
        collector = {"current": _current(), "per_step": []}
        controller = types.SimpleNamespace(step=0, optimizer=optimizer)
        preflight._install_prestep(collector, model, controller)
        with self.assertRaises(RuntimeError):
            optimizer.step()
        self.assertIn("pcm.k_support.weight:zero_grad",
                      collector["per_step"][-1]["grad_failures"])
        for name, parameter in model.named_parameters():
            torch.testing.assert_close(parameter, before[name], rtol=0, atol=0)
        self.assertNotIn(zeroed, optimizer.state)


if __name__ == "__main__":
    unittest.main()
