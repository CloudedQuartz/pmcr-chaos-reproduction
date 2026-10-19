"""Read-only counterfactual score audit for the frozen PMCR factorial endpoints.

This module is a diagnostic-only follow-up to the original ``pmcr_diagnose.json``
probe.  It does not train, take an optimizer step, write a checkpoint, update the
CRR bank, touch a held-out patient volume, or change any method/recipe decision.
It runs the exact production ``PMCRALPNet`` forward for the two factorial
endpoints (``baseline_001`` and ``full_111``) over the same six frozen training
episodes (two per base class 1/3/4) under exactly two BN states:

* ``eval_bn_stored``  -- ``model.eval()`` (stored BN statistics);
* ``bn_batch_stats``  -- ``model.eval()`` then only ``_BatchNorm.training=True``.

Each encoder forward is cached once, and the *production* ALP classifier is
re-run on those cached features in four counterfactual cells: raw pre-CRR vs
CRR-refined query features x ``classifier.train(False)`` (eval-window pooling)
vs ``classifier.train(True)`` (8x8 train-grid pooling).  The refined/eval cell is
asserted ``allclose`` to the production logits at ``atol=rtol=1e-5``; any
mismatch stops interpretation.  The output is one fresh JSON report and the
result is a counterfactual diagnostic about the internal representation, never a
method or benchmark claim.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from unittest import mock

import torch
from torch.nn import functional as F

from .diagnose import (
    CHECKPOINT_STEP,
    HELD_QUERY_IDS,
    HELD_SUPPORT_ID,
    ORIGINAL_PROBE_SHA256,
    _core_source_paths,
    _release,
    _validate_completion_reference,
    _validate_spec,
    _VolumeGuard,
    build_diagnostic_episodes,
    check_output_dir,
    crr_state_hash,
    foreground_metrics,
    freeze_episodes,
    hash_paths,
    load_diagnostic_model,
    restore_state,
    sampler_tensors_hash,
    set_forward_mode,
    snapshot_state,
)
from .model import AdaptiveLocalPrototypeModule
from .train import _sha256_file, resolve_device

__all__ = [
    "BN_STATES",
    "SCORE_CELLS",
    "audit_bn_state",
    "build_parser",
    "main",
    "run_score_audit",
]

#: BN states audited; every one starts from ``model.eval()`` and only BN is toggled.
BN_STATES = ("eval_bn_stored", "bn_batch_stats")
FEATURE_KINDS = ("raw", "refined")
POOLING_MODES = ("eval", "train")
SCORE_CELLS = tuple(f"{kind}_{pooling}" for kind in FEATURE_KINDS for pooling in POOLING_MODES)
CACHE_KEYS = ("support", "raw", "refined", "foreground", "background")
MODEL_NAMES = ("baseline_001", "full_111")
# Fixed controls, pinned to train_done records in the preserved factorial journal.
COMPONENT_CONTROLS = {
    "pcm_101": ("101", "12e3bff055c7c5f855ef58511f6f090ec40102476be4faaa5a0b5f134a06a255"),
    "crr_011": ("011", "8b16b0fa921f796c531b2baf29fbbb926c543e9f3c8c378906078a3121b9d6d7"),
}
REPORT_NAME = "pmcr_diagnose_scores.json"
REPLAY_ATOL = 1e-5
REPLAY_RTOL = 1e-5


def _tensor_digest(tensors):
    digest = hashlib.sha256()
    for tensor in tensors:
        array = tensor.detach().to("cpu").contiguous()
        digest.update(f"{tuple(array.shape)}:{array.dtype}".encode())
        digest.update(array.numpy().tobytes())
    return digest.hexdigest()


def _prototype_stats(prototypes):
    norms = prototypes.detach().float().norm(dim=1)
    return {
        "count": int(prototypes.shape[0]),
        "channels": int(prototypes.shape[1]),
        "norm_mean": float(norms.mean()),
        "norm_std": float(norms.std(unbiased=False)),
        "norm_min": float(norms.min()),
        "norm_max": float(norms.max()),
    }


def _margin_stats(logits, query_mask):
    margin = (logits[:, 1] - logits[:, 0]).detach().reshape(-1)
    target = (query_mask == 1).reshape(-1)
    stats = {}
    for label, selection in (("gt_foreground", target), ("gt_background", ~target)):
        values = margin[selection]
        if values.numel():
            stats[label] = {
                "count": int(values.numel()),
                "mean": float(values.mean()),
                "min": float(values.min()),
                "max": float(values.max()),
                "positive_fraction": float((values > 0).float().mean()),
            }
        else:
            stats[label] = {"count": 0, "mean": None, "min": None, "max": None,
                            "positive_fraction": None}
    return stats


def audit_bn_state(model, spec, device, bn_state):
    """One production forward plus four cached-feature classifier rescore cells.

    The classifier call is captured through a temporary positional-argument
    pre-hook; prototypes are captured through a temporary ``_prototype_score``
    wrapper. Hooks/patches and BN state are restored in ``finally``, including
    failures; CRR state is audited without any restoration writes.
    """
    if bn_state not in BN_STATES:
        raise ValueError(f"unknown BN state {bn_state!r}")
    classifier = model.classifier
    if not isinstance(classifier, AdaptiveLocalPrototypeModule):
        raise TypeError("production classifier must be an AdaptiveLocalPrototypeModule")
    if list(classifier.children()):
        raise RuntimeError("AdaptiveLocalPrototypeModule has child modules; mode isolation invalid")

    support = spec["support_images"].to(device)
    support_masks = spec["support_masks"].to(device)
    query = spec["query_image"].to(device)
    query_mask = spec["query_mask"].to(device)
    bank_class_id = int(spec["class_id"]) - 1

    state = snapshot_state(model)
    captured: dict = {}
    prototype_calls: list = []
    result: dict = {}

    def capture(_module, args):
        captured["args"] = tuple(args)

    original_score = classifier._prototype_score

    def wrapped_score(prototypes, query_features):
        output = original_score(prototypes, query_features)
        prototype_calls.append(prototypes.detach().clone())
        return output

    handle = classifier.register_forward_pre_hook(capture)
    try:
        set_forward_mode(model, bn_state)
        with torch.inference_mode():
            with mock.patch.object(classifier, "_prototype_score", wrapped_score):
                outputs = model(support, support_masks, query, bank_class_id=bank_class_id,
                                compute_auxiliary=False)
            handle.remove()
            if len(prototype_calls) != 2:
                raise RuntimeError("production classifier must call the prototype scorer twice")
            production_prototypes = tuple(prototype_calls)
            args = captured.get("args")
            if args is None or len(args) != 4:
                raise RuntimeError("classifier call was not captured with four positional args")
            captured_support, captured_query, captured_foreground, captured_background = args
            if not torch.equal(captured_support, outputs["support_features"]):
                raise RuntimeError("captured support features differ from the model outputs")
            if not torch.equal(captured_query, outputs["refined_query_features"]):
                raise RuntimeError("captured query features differ from the refined model outputs")
            if any(argument is query_mask for argument in args):
                raise RuntimeError("query ground truth reached the classifier call")
            features = outputs["support_features"]
            reconstructed_foreground = F.interpolate(
                support_masks.to(features.dtype).unsqueeze(1), size=features.shape[-2:],
                mode="bilinear", align_corners=False,
            )[:, 0]
            if not torch.equal(captured_foreground, reconstructed_foreground):
                raise RuntimeError("captured foreground mask does not match its reconstruction")
            if not torch.equal(captured_background, 1 - reconstructed_foreground):
                raise RuntimeError("captured background mask does not match its reconstruction")

            cache = {
                "support": captured_support.detach().clone(),
                "raw": outputs["query_features"].detach().clone(),
                "refined": captured_query.detach().clone(),
                "foreground": captured_foreground.detach().clone(),
                "background": captured_background.detach().clone(),
            }
            frozen = {key: value.clone() for key, value in cache.items()}
            digest_before = _tensor_digest([cache[key] for key in CACHE_KEYS])
            raw_refined_equal = torch.equal(cache["raw"], cache["refined"])

            cells: dict = {}
            logits_by_cell: dict = {}
            for kind in FEATURE_KINDS:
                for pooling in POOLING_MODES:
                    training = pooling == "train"
                    classifier.train(training)
                    prototype_calls.clear()
                    with mock.patch.object(classifier, "_prototype_score", wrapped_score):
                        feature_logits = classifier(cache["support"], cache[kind],
                                                    cache["foreground"], cache["background"])
                    if len(prototype_calls) != 2:
                        raise RuntimeError("rescored classifier must call the prototype scorer twice")
                    logits = F.interpolate(feature_logits, size=query.shape[-2:],
                                           mode="bilinear", align_corners=False)
                    cell = f"{kind}_{pooling}"
                    cells[cell] = {
                        "features": kind,
                        "classifier_training": training,
                        "metrics": foreground_metrics(logits, query_mask),
                        "margins": _margin_stats(logits, query_mask),
                        "prototypes": {
                            "background": _prototype_stats(prototype_calls[0]),
                            "foreground": _prototype_stats(prototype_calls[1]),
                        },
                    }
                    logits_by_cell[cell] = logits

            replay_logits = logits_by_cell["refined_eval"]
            difference = (replay_logits - outputs["logits"]).abs()
            max_abs_error = float(difference.max())
            max_rel_error = float((difference / outputs["logits"].abs().clamp_min(1e-12)).max())
            replay_matches = bool(torch.allclose(replay_logits, outputs["logits"],
                                                 atol=REPLAY_ATOL, rtol=REPLAY_RTOL))
            if not replay_matches:
                raise RuntimeError(
                    "refined/eval cached replay disagrees with production logits: "
                    f"max_abs_error={max_abs_error}")

            digest_after = _tensor_digest([cache[key] for key in CACHE_KEYS])
            if digest_before != digest_after:
                raise RuntimeError("cached feature digest changed during classifier rescoring")
            for key in CACHE_KEYS:
                if not torch.equal(frozen[key], cache[key]):
                    raise RuntimeError(f"cached {key} features changed during classifier rescoring")

            result = {
                "bn_state": bn_state,
                "classifier": {
                    "type": type(classifier).__name__,
                    "child_module_count": 0,
                    "captured_argument_count": len(args),
                },
                "prototypes": {
                    "calls": len(production_prototypes),
                    "background": _prototype_stats(production_prototypes[0]),
                    "foreground": _prototype_stats(production_prototypes[1]),
                },
                "cells": cells,
                "replay": {
                    "cell": "refined_eval",
                    "atol": REPLAY_ATOL,
                    "rtol": REPLAY_RTOL,
                    "max_abs_error": max_abs_error,
                    "max_rel_error": max_rel_error,
                    "matches": replay_matches,
                },
                "raw_refined_bitwise_equal": raw_refined_equal,
                "invariants": {
                    "captured_support_matches_outputs": True,
                    "captured_refined_query_matches_outputs": True,
                    "captured_foreground_matches_reconstruction": True,
                    "captured_background_matches_reconstruction": True,
                    "query_ground_truth_absent_from_classifier_call": True,
                    "prototype_capture_calls": len(production_prototypes),
                    "cached_features_unchanged": True,
                    "cache_sha256_before": digest_before,
                    "cache_sha256_after": digest_after,
                    "bn_buffers_and_training_flags_restored": True,
                    "crr_state_unchanged": True,
                    "forward_pre_hook_removed": True,
                    "prototype_score_patch_restored": "_prototype_score" not in classifier.__dict__,
                    "features_require_grad": any(value.requires_grad for value in cache.values()),
                },
            }
    finally:
        handle.remove()
        restore_state(model, state)
    if handle.id in classifier._forward_pre_hooks:
        raise RuntimeError("classifier capture hook was not removed")
    if "_prototype_score" in classifier.__dict__:
        raise RuntimeError("temporary prototype-score patch was not removed")
    if any(module.training != state["training"][name]
           for name, module in model.named_modules()):
        raise RuntimeError("module training flags were not restored")
    return result


def run_score_audit(spec_path, reference_report, output_dir, device_name, *,
                    device_resolver=resolve_device, component_controls=False):
    """Execute the frozen read-only score audit and write one exclusive JSON report."""
    spec_file = Path(spec_path)
    spec_sha_before = _sha256_file(spec_file)
    reference_path = Path(reference_report)
    reference_sha_before = _sha256_file(reference_path)
    if reference_sha_before != ORIGINAL_PROBE_SHA256:
        raise ValueError("reference report SHA does not match the authorized original probe")
    try:
        reference = json.loads(reference_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"could not read reference report {reference_path}: {error}") from error
    try:
        common = _validate_spec(json.loads(spec_file.read_text(encoding="utf-8")))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"could not read experiment spec {spec_file}: {error}") from error
    if device_name != "xpu":
        raise ValueError("this audit requires explicit XPU execution; no CPU fallback")
    device = device_resolver(device_name)
    if device.type != "xpu":
        raise RuntimeError("device resolver did not return XPU; refusing CPU fallback")
    target_dir = check_output_dir(output_dir)

    root = spec_file.resolve().parent
    model_names = tuple(COMPONENT_CONTROLS) if component_controls else MODEL_NAMES
    checkpoints = {
        "initial_ssl": Path(common["ssl_init"]),
        "baseline_001": root / "cell-001" / CHECKPOINT_STEP,
        "full_111": root / "cell-111" / CHECKPOINT_STEP,
    }
    if component_controls:
        checkpoints.update({name: root / f"cell-{cell}" / CHECKPOINT_STEP
                            for name, (cell, _sha) in COMPONENT_CONTROLS.items()})
    for name, path in checkpoints.items():
        if not path.is_file():
            raise FileNotFoundError(f"{name} checkpoint not found: {path}")
    manifest_path = Path(common["processed"]) / "manifest.json"
    core_paths = _core_source_paths()
    runtime_paths = core_paths + [Path(__file__).resolve()]
    checkpoints_before = hash_paths(checkpoints.values())
    if component_controls:
        for name, (_cell, sha) in COMPONENT_CONTROLS.items():
            if checkpoints_before[str(checkpoints[name])] != sha:
                raise ValueError(f"component checkpoint SHA differs from factorial train record: {name}")
    manifest_before = _sha256_file(manifest_path)
    source_before = hash_paths(core_paths)
    runtime_before = hash_paths(runtime_paths)
    if checkpoints_before[str(checkpoints["initial_ssl"])] != common["ssl_init_sha256"]:
        raise ValueError("initial SSL source SHA does not match the experiment specification")
    if manifest_before != common["dataset_manifest_sha256"]:
        raise ValueError("dataset manifest SHA does not match the experiment specification")

    from .data import ChaosVolumes

    guard = _VolumeGuard(ChaosVolumes(common["processed"]), HELD_QUERY_IDS + (HELD_SUPPORT_ID,))
    _sampler, episodes = build_diagnostic_episodes(
        guard, fold=int(common["fold"]), novel_class=int(common["novel_class"]),
        setting=int(common["setting"]), seed=int(common["seed"]))
    specs = freeze_episodes(episodes)
    tensors_before = sampler_tensors_hash(specs)
    guard.assert_no_held()
    reference_checkpoints = {name: checkpoints[name] for name in ("initial_ssl", *MODEL_NAMES)}
    _validate_completion_reference(reference, common, spec_sha_before, reference_checkpoints,
                                   checkpoints_before, source_before, specs)

    models: dict = {}
    for name in model_names:
        model, provenance = load_diagnostic_model(name, checkpoints[name], common, guard, device)
        before = crr_state_hash(model)
        if not component_controls and before != reference["models"][name]["crr_state_hash"]:
            raise RuntimeError(f"CRR state differs from the original probe for {name}")
        episode_reports = []
        for spec in specs:
            bn_states = {
                bn_state: audit_bn_state(model, spec, device, bn_state)
                for bn_state in BN_STATES
            }
            episode_reports.append({
                "fingerprint": spec["fingerprint"],
                "class_id": int(spec["class_id"]),
                "provenance": spec["provenance"],
                "bn_states": bn_states,
            })
        after = crr_state_hash(model)
        if before != after:
            raise RuntimeError(f"CRR memory/validity/RNG changed during the score audit for {name}")
        models[name] = {
            "provenance": provenance,
            "crr_state_hash": before,
            "crr_state_unchanged": True,
            "parameters_have_no_grad": not any(
                parameter.grad is not None for parameter in model.parameters()),
            "episodes": episode_reports,
        }
        del model
        _release(device)
    guard.assert_no_held()

    audits = [audit for model in models.values() for episode in model["episodes"]
              for audit in episode["bn_states"].values()]
    checks = {
        "experiment_spec_sha256_unchanged": _sha256_file(spec_file) == spec_sha_before,
        "reference_report_sha256_unchanged": _sha256_file(reference_path) == reference_sha_before,
        "checkpoint_sha256_unchanged": hash_paths(checkpoints.values()) == checkpoints_before,
        "dataset_manifest_sha256_unchanged": _sha256_file(manifest_path) == manifest_before,
        "core_source_sha256_unchanged": hash_paths(core_paths) == source_before,
        "runtime_source_sha256_unchanged": hash_paths(runtime_paths) == runtime_before,
        "held_volume_get_absent": not guard.held_get_calls,
        "output_dir_was_fresh": True,
        "frozen_episode_tensors_unchanged": sampler_tensors_hash(specs) == tensors_before,
        "reference_episode_order_paired": True,
        "expected_model_forward_count": len(audits) == len(model_names) * len(specs) * len(BN_STATES),
        "cached_features_unchanged_in_every_forward": all(
            audit["invariants"]["cached_features_unchanged"] for audit in audits),
        "refined_eval_replay_matched": all(audit["replay"]["matches"] for audit in audits),
        "prototype_capture_calls_are_two": all(
            audit["invariants"]["prototype_capture_calls"] == 2 for audit in audits),
        "forward_pre_hook_removed": all(
            audit["invariants"]["forward_pre_hook_removed"] for audit in audits),
        "prototype_score_patch_restored": all(
            audit["invariants"]["prototype_score_patch_restored"] for audit in audits),
        "bn_buffers_and_training_flags_restored": all(
            audit["invariants"]["bn_buffers_and_training_flags_restored"] for audit in audits),
        "crr_state_unchanged": all(
            audit["invariants"]["crr_state_unchanged"] for audit in audits),
        "query_ground_truth_absent_from_classifier_call": all(
            audit["invariants"]["query_ground_truth_absent_from_classifier_call"]
            for audit in audits),
        "features_have_no_grad": not any(
            audit["invariants"]["features_require_grad"] for audit in audits),
        "parameters_have_no_grad": all(
            model["parameters_have_no_grad"] for model in models.values()),
    }
    if not all(value for value in checks.values()):
        raise RuntimeError(f"read-only score audit invariant failed: {checks}")

    report = {
        "kind": "pmcr-counterfactual-score-audit",
        "claim": ("COUNTERFACTUAL diagnostic only; cached-feature classifier rescoring at the two "
                  "frozen endpoints, no training, no checkpoint selection, no recipe change"),
        "interpretation": ("internal raw-vs-CRR-refined and eval-vs-train-pool comparisons on "
                           "cached features; not a method result, not a benchmark, and not on its "
                           "own evidence of root cause"),
        "limits": [
            "cached-feature rescoring holds encoder features fixed and cannot separate "
            "encoder-level from classifier-level effects",
            "raw/refined query features coincide only when that checkpoint has CRR disabled",
            "episodes are fold training patients, not a patient-disjoint validation set",
            "cell differences are diagnostic contrasts, not benchmark or method evidence",
        ],
        "experiment_spec": str(spec_file),
        "experiment_spec_sha256": spec_sha_before,
        "reference_report": {"path": str(reference_path), "sha256": reference_sha_before},
        "resolved_device": str(device),
        "common_config": common,
        "method": {"path": str(Path(__file__).resolve()), "sha256": _sha256_file(Path(__file__))},
        "checkpoints": {
            name: {"path": str(path), "sha256": checkpoints_before[str(path)]}
            for name, path in checkpoints.items()
        },
        "dataset_manifest": {"path": str(manifest_path), "sha256": manifest_before},
        "core_source_sha256": source_before,
        "runtime_source_sha256": runtime_before,
        "sampler": {
            "seed": int(common["seed"]),
            "tensors_sha256": tensors_before,
            "training_patient_get_ids": sorted(set(guard.get_calls), key=int),
            "fingerprints": [spec["fingerprint"] for spec in specs],
        },
        "cell_definitions": {
            "raw_eval": "cached pre-CRR query features, classifier.train(False)",
            "raw_train": "cached pre-CRR query features, classifier.train(True)",
            "refined_eval": "cached CRR-refined query features, classifier.train(False)",
            "refined_train": "cached CRR-refined query features, classifier.train(True)",
            "pooling": "classifier.eval_window=2 vs classifier.train_grid=8 local prototype pooling",
        },
        "scope": {
            "episode_source": "fold training patients only (2 per base class 1/3/4)",
            "forwards": list(BN_STATES),
            "models": list(model_names),
            "component_controls": component_controls,
            "model_forwards": len(audits),
            "classifier_rescores_per_forward": len(SCORE_CELLS),
            "classifier_rescores_total": len(audits) * len(SCORE_CELLS),
            "initial_ssl_model_loaded": False,
            "optimizer_steps": 0,
            "checkpoint_writes": 0,
            "bank_updates": 0,
            "held_query_access": False,
            "query_ground_truth_used_for_classifier": False,
            "query_ground_truth_used_for_metrics": True,
        },
        "models": models,
        "checks": checks,
    }
    serialized = json.dumps(report, indent=2, sort_keys=True, allow_nan=False)
    try:
        with open(target_dir / REPORT_NAME, "x", encoding="utf-8") as handle:
            handle.write(serialized)
    except OSError as error:
        raise OSError(f"could not write exclusive score-audit report: {error}") from error
    return report


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-spec", required=True,
                        help="factorial experiment_spec.json (defines the common source)")
    parser.add_argument("--reference-report", required=True,
                        help="original pmcr_diagnose.json the audit is paired against")
    parser.add_argument("--output-dir", required=True,
                        help="fresh directory for the single exclusive JSON report")
    parser.add_argument("--component-controls", action="store_true",
                        help="audit fixed PCM-only101 and CRR-only011 endpoints instead of001/111")
    parser.add_argument("--device", default="xpu",
                        help="torch device; xpu is resolved strictly with no CPU fallback")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        report = run_score_audit(args.experiment_spec, args.reference_report,
                                 args.output_dir, args.device,
                                 component_controls=args.component_controls)
    except (OSError, ValueError, RuntimeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    print(json.dumps({"report_path": str(Path(args.output_dir) / REPORT_NAME),
                      "checks": report["checks"]}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
