"""CPU-only tests for the counterfactual PMCR score audit.

These tests exercise the real production ALP classifier through a tiny encoder,
one BatchNorm, and a fake CRR that swaps channels, so raw query features
classify correctly while CRR-refined features fail.  No XPU is required.  Run
from the repository root::

    .venv-xpu212/bin/python -m unittest discover -s tests \
        -p 'test_pmcr_diagnose_scores.py'
"""

from __future__ import annotations

import unittest
from unittest import mock

import torch
from torch import nn

from pmcr.reproduction.ablation_model import PMCRALPNet
from pmcr.reproduction.crr import RealCRR
from pmcr.reproduction.diagnose import (
    crr_state_hash,
    load_diagnostic_model,
    snapshot_state,
)
from pmcr.reproduction.diagnose_scores import (
    BN_STATES,
    COMPONENT_CONTROLS,
    SCORE_CELLS,
    audit_bn_state,
    build_parser,
)
from pmcr.reproduction.model import AdaptiveLocalPrototypeModule


class _TinyEncoder(nn.Module):
    """[B,3,8,8] images -> [B,2,2,2] features with one BatchNorm."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 2, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm2d(2)
        self.pool = nn.AdaptiveAvgPool2d((2, 2))
        with torch.no_grad():
            self.conv.weight.zero_()
            self.conv.weight[0, 0, 0, 0] = 1.0
            self.conv.weight[1, 1, 0, 0] = 1.0

    def forward(self, images):
        return self.pool(self.bn(self.conv(images)))


class _ChannelSwapCRR(RealCRR):
    """Stand-in CRR head with the production memory/valid/private-RNG contract."""

    def __init__(self):
        super().__init__(channels=2, feature_size=(2, 2), seed=7, max_shots=1)

    def forward(self, support_features, query_features, support_masks, bank_class_id: int):
        return {
            "features": query_features.flip(1),
            "centroids": query_features.new_zeros(1),
            "diagnostics": {},
        }


def _tiny_model():
    model = PMCRALPNet(_TinyEncoder(), channels=2, feature_size=(2, 2), seed=7)
    model.crr = _ChannelSwapCRR()
    model.eval()
    return model


def _tiny_spec():
    images = torch.zeros(1, 3, 8, 8)
    images[:, 0, :, :4] = 1.0
    images[:, 1, :, 4:] = 1.0
    mask = torch.zeros(1, 8, 8)
    mask[:, :, :4] = 1.0
    return {
        "class_id": 1,
        "fingerprint": "tiny-episode",
        "provenance": {"support_patient_id": "10", "query_patient_id": "11"},
        "support_images": images,
        "support_masks": mask,
        "query_image": images.clone(),
        "query_mask": mask.long(),
    }


def _assert_module_state_restored(model, before):
    modules = dict(model.named_modules())
    after = snapshot_state(model)
    assert after["training"] == before["training"]
    for name, buffers in before["bn_buffers"].items():
        for buffer_name, value in buffers.items():
            assert torch.equal(getattr(modules[name], buffer_name), value)


class DiagnoseScoresTests(unittest.TestCase):
    def test_audit_runs_four_cells_with_exact_replay_and_restored_state(self):
        for bn_state in BN_STATES:
            with self.subTest(bn_state=bn_state):
                _check_four_cells(bn_state)

    def test_audit_restores_hooks_and_state_when_classifier_forward_fails(self):
        _check_failure_cleanup()

    def test_replay_mismatch_stops_interpretation(self):
        model = _tiny_model()
        before = snapshot_state(model)
        original = AdaptiveLocalPrototypeModule.forward
        calls = 0

        def altered(classifier, *args, **kwargs):
            nonlocal calls
            calls += 1
            output = original(classifier, *args, **kwargs)
            return output + 1.0 if calls == 4 else output

        with (mock.patch.object(AdaptiveLocalPrototypeModule, "forward", altered),
              self.assertRaisesRegex(RuntimeError, "cached replay disagrees")):
            audit_bn_state(model, _tiny_spec(), "cpu", "bn_batch_stats")
        _assert_module_state_restored(model, before)
        self.assertFalse(model.classifier._forward_pre_hooks)
        self.assertNotIn("_prototype_score", model.classifier.__dict__)

    def test_cached_feature_mutation_stops_interpretation(self):
        model = _tiny_model()
        before = snapshot_state(model)
        original = AdaptiveLocalPrototypeModule.forward
        calls = 0

        def altered(classifier, *args, **kwargs):
            nonlocal calls
            calls += 1
            output = original(classifier, *args, **kwargs)
            if calls == 2:
                args[1].add_(1.0)
            return output

        with (mock.patch.object(AdaptiveLocalPrototypeModule, "forward", altered),
              self.assertRaisesRegex(RuntimeError, "cached feature digest changed")):
            audit_bn_state(model, _tiny_spec(), "cpu", "bn_batch_stats")
        _assert_module_state_restored(model, before)
        self.assertFalse(model.classifier._forward_pre_hooks)
        self.assertNotIn("_prototype_score", model.classifier.__dict__)


class ComponentControlTests(unittest.TestCase):
    def test_cli_selects_only_predeclared_component_controls(self):
        args = build_parser().parse_args([
            "--experiment-spec", "fixture-spec", "--reference-report", "fixture-reference",
            "--output-dir", "fixture-output", "--component-controls",
        ])
        self.assertTrue(args.component_controls)
        self.assertEqual(set(COMPONENT_CONTROLS), {"pcm_101", "crr_011"})
        self.assertEqual({value[0] for value in COMPONENT_CONTROLS.values()}, {"101", "011"})
        self.assertTrue(all(len(value[1]) == 64 for value in COMPONENT_CONTROLS.values()))

    def test_component_loader_validates_arm_seed_step_shots_and_dice(self):
        common = {"processed": "fixture", "seed": 1234, "fold": 0,
                  "novel_class": 2, "setting": 1}
        for name, arm in (("pcm_101", "pcm"), ("crr_011", "crr")):
            config = {"arm": arm, "global_step": 2000, "seed": 1234, "shots": 1,
                      "checkpoint_config": {"dice_enabled": True}}
            model = mock.Mock()
            with (mock.patch("pmcr.reproduction.diagnose.reseed"),
                  mock.patch("pmcr.reproduction.__main__.load_pmcr_evaluation_model",
                             return_value=(model, config))):
                restored, provenance = load_diagnostic_model(name, "fixture", common, None, "cpu")
                self.assertIs(restored, model)
                self.assertEqual(provenance["arm"], arm)
                for key, value in (("arm", "baseline"), ("global_step", 100),
                                   ("seed", 42), ("shots", 2),
                                   ("checkpoint_config", {"dice_enabled": False})):
                    with (mock.patch("pmcr.reproduction.__main__.load_pmcr_evaluation_model",
                                     return_value=(model, {**config, key: value})),
                          self.assertRaisesRegex(ValueError, "checkpoint identity")):
                        load_diagnostic_model(name, "fixture", common, None, "cpu")


def _check_four_cells(bn_state):
    model = _tiny_model()
    spec = _tiny_spec()
    before = snapshot_state(model)
    before_crr = crr_state_hash(model)

    result = audit_bn_state(model, spec, "cpu", bn_state)

    assert set(result["cells"]) == set(SCORE_CELLS)
    assert result["cells"]["raw_eval"]["metrics"]["dice"] == 1.0
    assert result["cells"]["raw_train"]["metrics"]["dice"] == 1.0
    assert result["cells"]["refined_eval"]["metrics"]["dice"] == 0.0
    assert result["cells"]["refined_train"]["metrics"]["dice"] == 0.0
    for cell in SCORE_CELLS:
        assert result["cells"][cell]["margins"]["gt_foreground"]["count"] == 32
        assert result["cells"][cell]["margins"]["gt_background"]["count"] == 32
        assert result["cells"][cell]["prototypes"]["background"]["count"] >= 1
        assert result["cells"][cell]["prototypes"]["foreground"]["count"] >= 1
    assert result["prototypes"]["calls"] == 2
    assert result["replay"]["matches"] is True
    assert result["replay"]["max_abs_error"] <= 1e-5
    assert result["raw_refined_bitwise_equal"] is False
    assert result["classifier"]["child_module_count"] == 0
    assert result["invariants"]["cached_features_unchanged"] is True
    assert (result["invariants"]["cache_sha256_before"]
            == result["invariants"]["cache_sha256_after"])
    assert result["invariants"]["features_require_grad"] is False

    _assert_module_state_restored(model, before)
    assert crr_state_hash(model) == before_crr
    assert all(parameter.grad is None for parameter in model.parameters())


def _check_failure_cleanup():
    model = _tiny_model()
    spec = _tiny_spec()
    before = snapshot_state(model)
    before_crr = crr_state_hash(model)

    def exploding_forward(self, *args, **kwargs):
        raise RuntimeError("injected classifier failure")

    case = unittest.TestCase()
    with mock.patch.object(AdaptiveLocalPrototypeModule, "forward", exploding_forward), \
            case.assertRaisesRegex(RuntimeError, "injected classifier failure"):
        audit_bn_state(model, spec, "cpu", "bn_batch_stats")

    assert len(getattr(model.classifier, "_forward_pre_hooks", {})) == 0
    assert "_prototype_score" not in model.classifier.__dict__
    _assert_module_state_restored(model, before)
    assert crr_state_hash(model) == before_crr
    assert all(parameter.grad is None for parameter in model.parameters())
