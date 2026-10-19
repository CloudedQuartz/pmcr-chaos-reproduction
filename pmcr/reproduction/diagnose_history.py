"""Read-only native training-episode gradient audit for the frozen PMCR arms.

This module runs the real ``model.forward`` under ``model.train()`` for one
support/query episode and reports the implemented weighted-loss gradients plus
their relation to the two logit-margin probes.  It never calls ``backward``, an
optimizer, ``update_memory`` or a checkpoint writer, and it never accumulates
``param.grad``.

Reading of the report:

* Native weighted terms are ``ce = losses['segmentation']`` (the production
  cross-entropy is already divided by the class count), ``be = 0.5 *
  losses['pcm']`` only when the arm enables PCM, and ``dice =
  losses['dice']``.  A baseline arm must not synthesise an artificial BE term:
  its BE gradient entry is ``None``.
* ``-dot(g_margin, g_term)`` is the directional derivative of the margin
  along the negative implemented loss-gradient direction. For BE that
  direction includes the *detached* SVD bases produced inside the real PCM
  solver, so it is not a true finite-difference gradient of the composed BE
  loss.
* The Euclidean direction is not a momentum/weight-decay SGD update, and the
  audit is local: it describes the current episode graph, not causal history.

State handling: BN buffers, module modes and the CRR bank/private RNG are
snapshotted before the forward and checked by the shared ``restore_state``
helper *after* all autograd has finished, so no buffer write can bump a version
counter of a live graph.  CRR state is audited, never written.  Parameters are
not restored here; the caller owns whole-model hashing before/after.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from collections.abc import Iterable, Mapping, Sequence
from contextlib import nullcontext
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch

from .diagnose import (
    HELD_QUERY_IDS,
    HELD_SUPPORT_ID,
    ORIGINAL_PROBE_SHA256,
    _core_source_paths,
    _method_capture,
    _release,
    _validate_completion_reference,
    _VolumeGuard,
    build_diagnostic_episodes,
    check_output_dir,
    foreground_metrics,
    freeze_episodes,
    hash_paths,
    reconstruct_geometry,
    restore_state,
    sampler_tensors_hash,
    snapshot_state,
)
from .diagnose import _validate_spec as _validate_experiment_spec
from .losses import ablation_loss
from .train import _sha256_file, capture_rng_state, resolve_device, restore_rng_state

PCM_WEIGHT = 0.5
BE_TOLERANCE = 1e-4
TERM_ORDER = ("ce", "be", "dice")


def _active(value: Any) -> bool:
    return value is not None and bool(getattr(value, "requires_grad", False))


def _validate_spec(spec: Any) -> None:
    required = ("support_images", "support_masks", "query_image", "query_mask",
                "class_id", "fingerprint")
    missing = [name for name in required if not hasattr(spec, name)]
    if missing:
        raise ValueError(f"spec is missing {missing}")
    if not isinstance(spec.fingerprint, str) or not spec.fingerprint:
        raise ValueError("spec.fingerprint must be a non-empty string")
    class_id = spec.class_id
    if isinstance(class_id, bool) or not isinstance(class_id, int) or not 1 <= class_id <= 4:
        raise ValueError("spec.class_id must be a stable organ index 1..4")
    for name in ("support_images", "query_image"):
        value = getattr(spec, name)
        if not isinstance(value, torch.Tensor) or value.ndim != 4:
            raise ValueError(f"spec.{name} must be an [N,C,H,W] tensor")
    for name in ("support_masks", "query_mask"):
        value = getattr(spec, name)
        if not isinstance(value, torch.Tensor) or value.ndim != 3:
            raise ValueError(f"spec.{name} must be an [N,H,W] tensor")
        if name == "query_mask" and value.dtype != torch.long:
            raise ValueError("spec.query_mask must be torch.long")
        if not bool(((value == 0) | (value == 1)).all()):
            raise ValueError(f"spec.{name} must contain only binary 0/1 values")


def _margin_losses(logits: torch.Tensor, query_mask: torch.Tensor) -> dict[str, torch.Tensor | None]:
    """Foreground/background margin probes: mean(logit1 - logit0) on GT pixels."""
    if logits.ndim != 4 or logits.shape[1] != 2:
        raise ValueError("logits must be a [N,2,H,W] tensor")
    delta = logits[:, 1] - logits[:, 0]
    if tuple(query_mask.shape) != tuple(delta.shape):
        raise ValueError("query_mask must match the logits' [N,H,W] shape")
    foreground, background = query_mask == 1, query_mask == 0
    return {
        "foreground": delta[foreground].mean() if bool(foreground.any()) else None,
        "background": (-delta)[background].mean() if bool(background.any()) else None,
    }


def _native_terms(losses: dict[str, torch.Tensor],
                  pcm_enabled: bool) -> dict[str, torch.Tensor | None]:
    return {
        "ce": losses["segmentation"],
        "be": PCM_WEIGHT * losses["pcm"] if pcm_enabled else None,
        "dice": losses["dice"],
    }


def _encoder_groups(named_parameters: Sequence[tuple[str, Any]]) -> dict[str, list[str]]:
    """Named subsets; full-encoder reductions are always reported at top level."""
    names = [name for name, _ in named_parameters]
    groups: dict[str, list[str]] = {}
    projection = [name for name in names
                  if name == "local_conv" or name.startswith("local_conv.")]
    if projection:
        groups["projection"] = projection
    blocks = {int(match.group(1)) for name in names
              if (match := re.match(r"backbone\.layer4\.(\d+)\.", name))}
    if blocks:
        groups["last_resnet_block"] = [name for name in names
                                      if name.startswith(f"backbone.layer4.{max(blocks)}.")]
    return groups


def _resolve_group_indices(members: str | Iterable[str], names: Sequence[str]) -> list[int]:
    if isinstance(members, str):
        return [position for position, name in enumerate(names)
                if name == members or name.startswith(members + ".")]
    index = {name: position for position, name in enumerate(names)}
    member_list = list(members)
    unknown = [member for member in member_list if member not in index]
    if unknown:
        raise KeyError(f"group references unknown parameters {unknown}")
    return [index[member] for member in member_list]


def _dot(left: Sequence[Any], right: Sequence[Any], indices: Sequence[int]) -> float:
    """Streaming dot product over tensor tuples; never flattens the parameters."""
    parts = []
    for position in indices:
        first, second = left[position], right[position]
        if first is not None and second is not None:
            parts.append((first * second).sum())
    result = float(torch.stack(parts).sum()) if parts else 0.0
    if not math.isfinite(result):
        raise RuntimeError("non-finite gradient reduction")
    return result


def _norm(grads: Sequence[Any] | None, indices: Sequence[int]) -> float | None:
    if grads is None:
        return None
    return math.sqrt(max(0.0, _dot(grads, grads, indices)))


def _sum_norm(gradients, indices):
    parts = []
    for position in indices:
        vectors = [grads[position] for grads in gradients
                   if grads is not None and grads[position] is not None]
        if vectors:
            combined = vectors[0]
            for vector in vectors[1:]:
                combined = combined + vector
            parts.append(combined.square().sum())
    squared = float(torch.stack(parts).sum()) if parts else 0.0
    if not math.isfinite(squared):
        raise RuntimeError("non-finite combined gradient norm")
    return math.sqrt(max(0.0, squared))


def gradient_summary(terms: dict[str, Any], margins: dict[str, Any],
                     named_parameters: Iterable[tuple[str, Any]],
                     groups: Mapping[str, str | Iterable[str]] | None = None) -> dict[str, Any]:
    """Report encoder-loss gradient norms and margin directional derivatives.

    ``terms`` maps weighted native term names (``ce``/``be``/``dice``) to scalar
    tensors; ``be`` is ``None`` for a baseline arm.  ``margins`` maps probe names
    to scalar tensors.  Gradients are taken with ``torch.autograd.grad`` only
    and are freed as soon as their reductions are computed.
    """
    named = list(named_parameters)
    names = [name for name, _ in named]
    params = [parameter for _, parameter in named]
    if not params:
        raise ValueError("named_parameters must not be empty")
    if len(set(names)) != len(names):
        raise ValueError("named_parameters names must be unique")
    for name, parameter in named:
        if not isinstance(parameter, torch.Tensor) or not parameter.requires_grad:
            raise ValueError(f"parameter {name!r} must be a differentiable tensor")

    term_items = list(terms.items())
    margin_items = list(margins.items())
    for label, value in (*term_items, *margin_items):
        if isinstance(value, torch.Tensor) and not bool(torch.isfinite(value.detach()).all()):
            raise RuntimeError(f"non-finite loss or margin: {label}")
    active_terms = [name for name, value in term_items if _active(value)]
    active_margins = [label for label, value in margin_items if _active(value)]
    last_active_term = active_terms[-1] if active_terms else None
    last_active_margin = active_margins[-1] if active_margins else None

    term_grads: dict[str, tuple[Any, ...] | None] = {}
    for name, value in term_items:
        if name not in active_terms:
            term_grads[name] = None
            continue
        retain = bool(active_margins) or name != last_active_term
        term_grads[name] = torch.autograd.grad(value, params, retain_graph=retain,
                                               allow_unused=True)

    index_sets: dict[str, list[int]] = {"all": list(range(len(params)))}
    for label, members in (groups or {}).items():
        index_sets[label] = _resolve_group_indices(members, names)

    bundles: dict[str, dict[str, Any]] = {}
    for label, indices in index_sets.items():
        norms = {name: _norm(grads, indices) for name, grads in term_grads.items()}
        present = [grads for grads in term_grads.values() if grads is not None]
        total_norm = _sum_norm(present, indices)
        segmentation_norm = _sum_norm([term_grads.get("ce"), term_grads.get("dice")], indices)
        dots = {}
        for left, right in combinations(TERM_ORDER, 2):
            first, second = term_grads.get(left), term_grads.get(right)
            dots[(left, right)] = (None if first is None or second is None
                                   else _dot(first, second, indices))
        bundles[label] = {"indices": indices, "norms": norms, "dots": dots,
                          "total_norm": total_norm, "segmentation_norm": segmentation_norm}

    margin_reports: dict[str, dict[str, dict[str, Any]]] = {}
    for label, value in margin_items:
        grads = None
        if _active(value):
            grads = torch.autograd.grad(value, params,
                                        retain_graph=(label != last_active_margin),
                                        allow_unused=True)
        entries: dict[str, dict[str, Any]] = {}
        for set_label, bundle in bundles.items():
            indices = bundle["indices"]
            direction: dict[str, float | None] = {}
            for term in TERM_ORDER:
                other = term_grads.get(term)
                direction[term] = (None if grads is None or other is None
                                   else -_dot(grads, other, indices))
            segmentation = [entry for term, entry in direction.items()
                            if term in ("ce", "dice") and entry is not None]
            available = [entry for entry in direction.values() if entry is not None]
            entries[set_label] = {
                "norm": _norm(grads, indices),
                "direction": direction,
                "sum_segmentation": sum(segmentation) if segmentation else None,
                "total": sum(available) if available else None,
            }
        margin_reports[label] = entries
        grads = None  # free each margin gradient as soon as its summary is built

    def relations(bundle: dict[str, Any]) -> dict[str, float | None]:
        norms, dots = bundle["norms"], bundle["dots"]
        be = norms.get("be")
        segmentation_norm = bundle["segmentation_norm"]
        ratio = (be / segmentation_norm
                 if be is not None and segmentation_norm > 0.0 else None)
        cosine: dict[str, float | None] = {}
        for left, right in (("be", "ce"), ("be", "dice")):
            first, second = norms.get(left), norms.get(right)
            dot_value = dots.get((left, right), dots.get((right, left)))
            if (first is None or second is None or dot_value is None
                    or first == 0.0 or second == 0.0):
                cosine[f"cosine_{left}_{right}"] = None
            else:
                cosine[f"cosine_{left}_{right}"] = dot_value / (first * second)
        cosine_segmentation = None
        if be is not None and be > 0.0 and segmentation_norm > 0.0:
            cosine_segmentation = sum(
                dots.get(pair) or 0.0 for pair in (("ce", "be"), ("be", "dice"))
            ) / (be * segmentation_norm)
        return {"be_over_ce_plus_dice": ratio,
                "segmentation_norm": segmentation_norm,
                "cosine_be_segmentation": cosine_segmentation, **cosine}

    all_bundle = bundles["all"]
    return {
        "terms": all_bundle["norms"],
        "total_norm": all_bundle["total_norm"],
        **relations(all_bundle),
        "margins": {label: entries["all"] for label, entries in margin_reports.items()},
        "groups": {
            label: {
                "n_parameters": len(bundle["indices"]),
                "terms": bundle["norms"],
                "total_norm": bundle["total_norm"],
                **relations(bundle),
                "margins": {margin: entries[label]
                            for margin, entries in margin_reports.items()},
            }
            for label, bundle in bundles.items() if label != "all"
        },
    }


def _scan_report(value: Any, path: str = "report") -> dict[str, list[str]]:
    tensors: list[str] = []
    non_finite: list[str] = []

    def walk(item: Any, where: str) -> None:
        if isinstance(item, torch.Tensor):
            tensors.append(where)
        elif isinstance(item, dict):
            for key, child in item.items():
                walk(child, f"{where}.{key}")
        elif isinstance(item, (list, tuple)):
            for position, child in enumerate(item):
                walk(child, f"{where}[{position}]")
        elif isinstance(item, float) and not math.isfinite(item):
            non_finite.append(where)

    walk(value, path)
    return {"tensors": tensors, "non_finite": non_finite}


def _bn_state_restored(model: Any, state: dict[str, Any]) -> bool:
    modules = dict(model.named_modules())
    for name, buffers in state["bn_buffers"].items():
        module = modules.get(name)
        if module is None:
            return False
        for buffer_name, value in buffers.items():
            if not torch.equal(getattr(module, buffer_name), value):
                return False
    return True


def audit_training_episode(model: Any, spec: Any, device: Any, *,
                           decompose_pcm: bool = False) -> dict[str, Any]:
    """Run one native training episode read-only and return a plain-python report.

    The model's forward is called in training mode with
    ``bank_class_id=spec.class_id - 1`` and ``compute_auxiliary=True``; PCM
    geometry is captured with the real solver's instance wrappers when the arm
    enables PCM, and the reconstructed BE is asserted against the native BE.
    """
    if isinstance(spec, Mapping):
        spec = SimpleNamespace(**spec)
    _validate_spec(spec)
    if decompose_pcm and not model.pcm_enabled:
        raise ValueError("BE decomposition requires an active PCM arm")
    if torch.is_inference_mode_enabled() or not torch.is_grad_enabled():
        raise RuntimeError("training-gradient audit requires a grad-enabled context")
    torch_device = torch.device(device)
    support_images = spec.support_images.to(torch_device)
    support_masks = spec.support_masks.to(torch_device)
    query_image = spec.query_image.to(torch_device)
    query_mask = spec.query_mask.to(torch_device)

    state = snapshot_state(model)
    encoder_parameters = list(model.encoder.named_parameters())
    groups = _encoder_groups(encoder_parameters)
    versions = [int(parameter._version) for _, parameter in encoder_parameters]
    report: dict[str, Any] | None = None
    be_core = None
    live_context = nullcontext(None)
    if decompose_pcm:
        from . import diagnose_be as be_core
        live_context = be_core.capture_live_sinkhorn(model.pcm)
    model.train()
    try:
        context = _method_capture(model.pcm) if model.pcm_enabled else nullcontext(None)
        with context as store, live_context as live_store:
            outputs = model(
                support_images, support_masks, query_image,
                bank_class_id=int(spec.class_id) - 1, compute_auxiliary=True,
            )
        logits = outputs["logits"]
        losses = ablation_loss(outputs, query_mask, pcm_enabled=bool(model.pcm_enabled),
                               dice_enabled=True)
        native_terms = _native_terms(losses, bool(model.pcm_enabled))
        expected_total = losses["segmentation"] + losses["dice"]
        if model.pcm_enabled:
            expected_total = expected_total + PCM_WEIGHT * losses["pcm"]
        if not bool(torch.allclose(losses["total"], expected_total, atol=1e-6, rtol=1e-6)):
            raise RuntimeError("weighted components do not match native training total")
        margins = _margin_losses(logits, query_mask)
        decomposition = None
        if be_core is not None:
            if store is None or live_store is None or native_terms["be"] is None:
                raise RuntimeError("BE decomposition is missing native live geometry")
            components, component_geometry = be_core.build_be_components(
                model.pcm, outputs, support_masks, store, live_store)
            decomposition = be_core.decomposition_summary(
                components, native_terms["be"], margins, encoder_parameters, groups=groups)
            decomposition["geometry"] = component_geometry
        gradients = gradient_summary(native_terms, margins, encoder_parameters, groups=groups)
        geometry = None
        be_difference = None
        if model.pcm_enabled:
            geometry = reconstruct_geometry(
                model.pcm, outputs["support_features"].detach(),
                outputs["query_features"].detach(), support_masks, store,
            )
            be_difference = abs(geometry["weighted_be"] - float(losses["pcm"].detach()))
            if not bool(torch.isfinite(losses["pcm"])) or be_difference > BE_TOLERANCE:
                raise RuntimeError(
                    f"native PCM BE does not match the reconstructed geometry: {be_difference}")
        report = {
            "fingerprint": str(spec.fingerprint),
            "class_id": int(spec.class_id),
            "device": str(torch_device),
            "pcm_enabled": bool(model.pcm_enabled),
            "crr_enabled": bool(getattr(model, "crr_enabled", False)),
            "losses": {
                "ce": float(losses["segmentation"].detach()),
                "be": (float(losses["pcm"].detach()) * PCM_WEIGHT
                       if model.pcm_enabled else None),
                "dice": float(losses["dice"].detach()),
                "total": float(losses["total"].detach()),
            },
            "margins": {label: (None if value is None else float(value.detach()))
                        for label, value in margins.items()},
            "metrics": foreground_metrics(logits.detach(), query_mask),
            "gradients": gradients,
            "pcm_geometry": geometry,
            "checks": {
                "parameter_grads_created": False,
                "parameter_versions_unchanged": True,
                "bn_restored": True,
                "crr_unchanged": True,
                "pcm_be_match_abs_diff": be_difference,
                "finite": True,
                "tensors": [],
                "non_finite": [],
            },
        }
        if decomposition is not None:
            report["be_decomposition"] = decomposition
    finally:
        # All autograd is finished, so restoring BN buffers cannot bump the
        # version counter of a live graph; CRR is audited, never written.
        restore_state(model, state)

    assert report is not None
    created = [name for name, parameter in encoder_parameters if parameter.grad is not None]
    versions_unchanged = ([int(parameter._version) for _, parameter in encoder_parameters]
                          == versions)
    bn_restored = _bn_state_restored(model, state)
    crr = getattr(model, "crr", None)
    crr_unchanged = True
    if crr is not None and state["crr"] is not None:
        crr_unchanged = (
            torch.equal(crr.memory, state["crr"]["memory"])
            and torch.equal(crr.valid, state["crr"]["valid"])
            and torch.equal(crr._generator.get_state(), state["crr"]["rng"])
        )
    if created:
        raise RuntimeError(f"param.grad was created during a read-only episode: {created}")
    if not versions_unchanged:
        raise RuntimeError("encoder parameter version counters changed during the episode")
    if not bn_restored:
        raise RuntimeError("BN buffers were not restored after the episode")
    if not crr_unchanged:
        raise RuntimeError("CRR memory/validity/private RNG changed during the episode")

    scan = _scan_report(report)
    if scan["tensors"]:
        raise RuntimeError(f"report contains tensors at {scan['tensors']}")
    if scan["non_finite"]:
        raise RuntimeError(f"report contains non-finite values at {scan['non_finite']}")
    report["checks"].update({
        "parameter_grads_created": bool(created),
        "parameter_versions_unchanged": bool(versions_unchanged),
        "bn_restored": bool(bn_restored),
        "crr_unchanged": bool(crr_unchanged),
        "finite": not scan["non_finite"],
        "tensors": scan["tensors"],
        "non_finite": scan["non_finite"],
    })
    return report


HISTORY_ARMS = {"baseline_001": ("001", "baseline"), "pcm_101": ("101", "pcm")}
HISTORY_STEPS = (0, 100, 2000)
HISTORY_REPORT = "pmcr_diagnose_history.json"
BE_REPORT = "pmcr_diagnose_be.json"
HISTORY_REFERENCE_SHA = "9f00c5f2f5ead0468fb192e253f05dc0e88699c21df6fbfaccad6171a4266158"
FINAL_PCM_SHA = "12e3bff055c7c5f855ef58511f6f090ec40102476be4faaa5a0b5f134a06a255"


def _value_digest(value):
    """Content hash of persistent tensor state or the existing RNG payload."""
    digest = hashlib.sha256()

    def visit(item):
        if isinstance(item, torch.Tensor):
            digest.update(f"tensor:{item.dtype}:{tuple(item.shape)}:".encode())
            digest.update(item.detach().cpu().contiguous().numpy().tobytes())
        elif isinstance(item, dict):
            digest.update(b"dict:")
            for key in sorted(item):
                digest.update(json.dumps(key).encode())
                visit(item[key])
        elif isinstance(item, (list, tuple)):
            digest.update(f"sequence:{len(item)}:".encode())
            for child in item:
                visit(child)
        else:
            digest.update(json.dumps(item, sort_keys=True, allow_nan=False).encode())

    visit(value)
    return digest.hexdigest()


def _validate_history_identity(payload, config, name, step, common):
    if name not in HISTORY_ARMS or step not in HISTORY_STEPS:
        raise ValueError("history arm/step is outside the predefined probe")
    saved = config["checkpoint_config"]
    if (config["arm"] != HISTORY_ARMS[name][1] or config["global_step"] != step
            or config["seed"] != common["seed"] or config["shots"] != 1
            or saved.get("dice_enabled") is not True or saved.get("steps") != 2000
            or saved.get("device") != "xpu"
            or payload.get("source_sha256") != common["ssl_init_sha256"]
            or payload.get("gradient_convention") != "finite-check-before-step-no-clip"):
        raise ValueError(f"history checkpoint identity mismatch: {name} at {step}")
    stream_hash = payload.get("episode_hash")
    if not isinstance(stream_hash, str) or len(stream_hash) != 64:
        raise ValueError("history checkpoint lacks its training episode-stream hash")


def _assert_native_replay(actual, expected, label="native", *, rtol=1e-5, atol=1e-5):
    """Require native outputs to replay, without comparing new diagnostic fields."""
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or actual.keys() != expected.keys():
            raise RuntimeError(f"native replay key mismatch: {label}")
        for key, value in expected.items():
            _assert_native_replay(actual[key], value, f"{label}.{key}", rtol=rtol, atol=atol)
    elif isinstance(expected, bool) or expected is None:
        if actual is not expected:
            raise RuntimeError(f"native replay mismatch: {label}")
    elif isinstance(expected, int):
        if type(actual) is not int or actual != expected:
            raise RuntimeError(f"native replay count mismatch: {label}")
    elif isinstance(expected, float):
        if (not isinstance(actual, (int, float)) or not math.isfinite(actual)
                or not math.isclose(actual, expected, rel_tol=rtol, abs_tol=atol)):
            raise RuntimeError(f"native replay numeric mismatch: {label}")
    elif actual != expected:
        raise RuntimeError(f"native replay mismatch: {label}")


def _validate_native_history_reference(reference, common, spec_sha, checkpoint_shas,
                                       runtime_shas, specs):
    if (reference.get("kind") != "pmcr-native-training-history-gradient-diagnostic"
            or reference.get("common_config") != common
            or reference.get("experiment_spec", {}).get("sha256") != spec_sha
            or reference.get("scope", {}).get("model_forwards") != 36
            or not reference.get("checks")
            or not all(value is True for value in reference["checks"].values())):
        raise ValueError("BE decomposition requires the successful native history report")
    if reference.get("checkpoint_sha256") != checkpoint_shas:
        raise ValueError("BE decomposition checkpoints differ from the native history report")
    sampler = reference.get("sampler", {})
    if (sampler.get("tensors_sha256") != sampler_tensors_hash(specs)
            or sampler.get("fingerprints") != [spec["fingerprint"] for spec in specs]):
        raise ValueError("BE decomposition episodes differ from native history")
    for path, sha in reference["runtime_source_sha256"].items():
        if (Path(path).name not in ("diagnose.py", "diagnose_history.py")
                and runtime_shas.get(path) != sha):
            raise ValueError(f"production source differs from native history: {path}")
    initial = reference["initial_encoder_sha256"]
    if set(initial) != set(HISTORY_ARMS) or len(set(initial.values())) != 1:
        raise ValueError("native history did not verify identical initial encoders")


def _load_history_model(path, name, step, common, volumes, device):
    from .__main__ import build_evaluation_model, resolve_pmcr_evaluation_config
    from .ablation_model import build_ablation_model
    from .augment import reseed
    from .fit import PCM_NUMERICS, read_checkpoint
    from .model import COCOResNet101Encoder

    payload = read_checkpoint(path)
    config = resolve_pmcr_evaluation_config(
        payload, fold=common["fold"], novel_class=common["novel_class"], setting=common["setting"])
    _validate_history_identity(payload, config, name, step, common)
    reseed(common["seed"])

    def factory(weights_path, target_device):
        if weights_path is not None:
            raise ValueError("history restoration must not load external weights")
        return build_ablation_model(arm=config["arm"], pcm_numerics=PCM_NUMERICS,
                                    device=target_device, seed=config["seed"], shots=config["shots"])

    adapted = {**payload, "split": payload["protocol"]["split"]}
    model = build_evaluation_model(adapted, config, processed=common["processed"],
                                   volumes=volumes, device=device, model_factory=factory)
    encoder = model.encoder
    if not isinstance(encoder, COCOResNet101Encoder):
        raise TypeError("history restoration requires the full COCO ResNet101 encoder")
    encoder.coco_sha256 = (payload.get("source") or {}).get("coco_sha256")
    provenance = {"arm": config["arm"], "step": step, "seed": config["seed"],
                  "source_sha256": payload["source_sha256"],
                  "training_episode_stream_sha256": payload["episode_hash"]}
    return model, provenance


def run_history_audit(spec_path, reference_report, output_dir, device_name, *,
                      decompose_pcm=False, history_reference=None):
    """Fixed native history (36) or PCM-only BE decomposition (18); never optimize."""
    if decompose_pcm != (history_reference is not None):
        raise ValueError("--decompose-pcm and --history-reference must be supplied together")
    spec_file, ref_file = Path(spec_path), Path(reference_report)
    history_file = Path(history_reference) if history_reference is not None else None
    native_reference = None
    if history_file is not None:
        if _sha256_file(history_file) != HISTORY_REFERENCE_SHA:
            raise ValueError("BE history reference differs from the verified native report")
        try:
            native_reference = json.loads(history_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError(f"could not read native history reference: {error}") from error
    spec_sha, ref_sha = _sha256_file(spec_file), _sha256_file(ref_file)
    if ref_sha != ORIGINAL_PROBE_SHA256:
        raise ValueError("history reference differs from the authorized original probe")
    try:
        common = _validate_experiment_spec(json.loads(spec_file.read_text(encoding="utf-8")))
        reference = json.loads(ref_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"could not read history inputs: {error}") from error
    if device_name != "xpu":
        raise ValueError("history probe requires explicit XPU; no CPU fallback")
    device = resolve_device(device_name)
    if device.type != "xpu":
        raise RuntimeError("history resolver did not return XPU")
    target = check_output_dir(output_dir)
    root = spec_file.resolve().parent
    refs = {"initial_ssl": Path(common["ssl_init"]),
            "baseline_001": root / "cell-001" / "checkpoint-00002000.pt",
            "full_111": root / "cell-111" / "checkpoint-00002000.pt"}
    history = {(name, step): root / f"cell-{cell}" / f"checkpoint-{step:08d}.pt"
               for name, (cell, _arm) in HISTORY_ARMS.items() for step in HISTORY_STEPS}
    paths = list(dict.fromkeys([*refs.values(), *history.values()]))
    checkpoint_shas = hash_paths(paths)
    if checkpoint_shas[str(history[("pcm_101", 2000)])] != FINAL_PCM_SHA:
        raise ValueError("PCM endpoint differs from its factorial train record")
    core = _core_source_paths()
    runtime = [*core, Path(__file__).resolve()]
    if decompose_pcm:
        runtime.append(Path(__file__).with_name("diagnose_be.py").resolve())
    core_shas, runtime_shas = hash_paths(core), hash_paths(runtime)
    manifest = Path(common["processed"]) / "manifest.json"
    manifest_sha = _sha256_file(manifest)
    if (manifest_sha != common["dataset_manifest_sha256"]
            or checkpoint_shas[str(refs["initial_ssl"])] != common["ssl_init_sha256"]):
        raise ValueError("history source/dataset differs from the factorial specification")
    from .data import ChaosVolumes

    guard = _VolumeGuard(ChaosVolumes(common["processed"]), HELD_QUERY_IDS + (HELD_SUPPORT_ID,))
    _sampler, episodes = build_diagnostic_episodes(
        guard, fold=common["fold"], novel_class=common["novel_class"],
        setting=common["setting"], seed=common["seed"])
    specs = freeze_episodes(episodes)
    tensors_sha = sampler_tensors_hash(specs)
    _validate_completion_reference(reference, common, spec_sha, refs,
                                   checkpoint_shas, core_shas, specs)
    guard.assert_no_held()
    if native_reference is not None:
        _validate_native_history_reference(native_reference, common, spec_sha,
                                           checkpoint_shas, runtime_shas, specs)
    arms = ("pcm_101",) if decompose_pcm else tuple(HISTORY_ARMS)
    models, initial_encoder = {}, {}
    streams = {step: [] for step in HISTORY_STEPS}
    forwards = 0
    for name in arms:
        stages = {}
        for step in HISTORY_STEPS:
            path = history[(name, step)]
            print(f"history {name} step {step}: loading", flush=True)
            model, provenance = _load_history_model(path, name, step, common, guard, device)
            before = _value_digest(model.state_dict())
            if native_reference is not None:
                expected_stage = native_reference["models"][name][str(step)]
                if before != expected_stage["persistent_state_sha256"]:
                    raise RuntimeError("restored model differs from native history state")
            if step == 0:
                initial_encoder[name] = _value_digest(model.encoder.state_dict())
            streams[step].append(provenance["training_episode_stream_sha256"])
            results = []
            for index, spec in enumerate(specs):
                rng = capture_rng_state()
                rng_sha = _value_digest(rng)
                try:
                    result = audit_training_episode(model, spec, device,
                                                    decompose_pcm=decompose_pcm)
                    if native_reference is not None:
                        expected_episode = native_reference["models"][name][str(step)]["episodes"][index]
                        if result["fingerprint"] != expected_episode["fingerprint"]:
                            raise RuntimeError("native history episode order changed")
                        for field in ("losses", "margins", "metrics", "gradients"):
                            _assert_native_replay(result[field], expected_episode[field],
                                                  field, rtol=1e-4 if field == "gradients" else 1e-5)
                    if _value_digest(capture_rng_state()) != rng_sha:
                        raise RuntimeError("global RNG changed during a gradient episode")
                finally:
                    restore_rng_state(rng)
                if _value_digest(model.state_dict()) != before:
                    raise RuntimeError("persistent model state changed during gradient diagnosis")
                if any(parameter.grad is not None for parameter in model.parameters()):
                    raise RuntimeError("parameter gradients accumulated during diagnosis")
                result["provenance"] = spec["provenance"]
                results.append(result)
                forwards += 1
                print(f"history {name} step {step}: episode {index + 1}/6 complete", flush=True)
            stages[str(step)] = {"provenance": provenance, "path": str(path),
                                 "checkpoint_sha256": checkpoint_shas[str(path)],
                                 "persistent_state_sha256": before, "episodes": results}
            del model
            _release(device)
        models[name] = stages
    guard.assert_no_held()
    expected_initial = (set(native_reference["initial_encoder_sha256"].values())
                        if native_reference is not None else set())
    checks = {
        f"exactly_{18 if decompose_pcm else 36}_training_forwards": forwards == (18 if decompose_pcm else 36),
        "initial_encoder_weights_identical": len(set(initial_encoder.values()) | expected_initial) == 1,
        "training_streams_match_verified_comparator": all(
            len(set(values)) == 1 and (native_reference is None or values[0] ==
                native_reference["models"]["baseline_001"][str(step)]["provenance"]["training_episode_stream_sha256"])
            for step, values in streams.items()),
        "spec_sha256_unchanged": _sha256_file(spec_file) == spec_sha,
        "reference_sha256_unchanged": _sha256_file(ref_file) == ref_sha,
        "checkpoint_sha256_unchanged": hash_paths(paths) == checkpoint_shas,
        "runtime_source_sha256_unchanged": hash_paths(runtime) == runtime_shas,
        "manifest_sha256_unchanged": _sha256_file(manifest) == manifest_sha,
        "frozen_episode_tensors_unchanged": sampler_tensors_hash(specs) == tensors_sha,
        "held_volume_get_absent": not guard.held_get_calls,
        "persistent_model_state_unchanged_after_every_episode": True,
        "global_rng_unchanged_and_restored_after_every_episode": True,
        "no_parameter_grad_accumulation": True,
    }
    if native_reference is not None:
        checks.update({
            "native_history_reference_sha256_unchanged": _sha256_file(history_file) == HISTORY_REFERENCE_SHA,
            "native_model_states_match_verified_history": True,
            "native_losses_metrics_margins_gradients_replayed": True,
        })
    if not all(checks.values()):
        raise RuntimeError(f"history audit invariant failed: {checks}")
    report = {
        "kind": ("pmcr-native-training-be-decomposition-diagnostic" if decompose_pcm
                 else "pmcr-native-training-history-gradient-diagnostic"),
        "claim": "read-only training-episode diagnosis; no optimizer or method change",
        "limits": ["Euclidean gradient directions are not momentum/decay SGD updates",
                   "BE autograd uses detached SVD bases, not full composed finite differences",
                   "local directional derivatives do not establish historical causality",
                   "six repeated training episodes are not independent validation replicates"],
        "experiment_spec": {"path": str(spec_file), "sha256": spec_sha},
        "reference_report": {"path": str(ref_file), "sha256": ref_sha},
        "predeclared_readout": {
            "history": "Compare all six paired episodes at fixed 0/100/2000; no checkpoint selection",
            "local_opposition": "BE margin derivative <0 while CE+Dice derivative >0",
            "local_direction_flip": "CE+Dice margin derivative >0 but native-total derivative <0",
            "relative_magnitude": "Report ||gBE||/||gCE+gDice|| separately; >1 is not itself harm",
            "non_opposition": "Nonnegative BE margin direction does not establish historical safety",
            "causality": "Neither a directional flip nor temporal association proves training causality",
        },
        "common_config": common, "resolved_device": str(device),
        "checkpoint_sha256": checkpoint_shas, "runtime_source_sha256": runtime_shas,
        "dataset_manifest": {"path": str(manifest), "sha256": manifest_sha},
        "initial_encoder_sha256": initial_encoder,
        "sampler": {"tensors_sha256": tensors_sha,
                    "fingerprints": [spec["fingerprint"] for spec in specs],
                    "training_patient_get_ids": sorted(set(guard.get_calls), key=int)},
        "scope": {"arms": list(arms), "steps": list(HISTORY_STEPS),
                  "model_forwards": forwards, "optimizer_steps": 0, "bank_updates": 0,
                  "checkpoint_writes": 0, "held_query_access": False,
                  "gradient_parameters": "all encoder parameters; named subsets also reported"},
        "models": models, "checks": checks,
    }
    if native_reference is not None:
        report["native_history_reference"] = {"path": str(history_file), "sha256": HISTORY_REFERENCE_SHA}
        report["predeclared_readout"] = {
            "reference_pressure": "Reference energy dominates signed BE-gradient projection and adverse FG directions",
            "coupling_pressure": "Coupled/cross gradients dominate adverse FG directions; reference-only explanation insufficient",
            "scalar_only": "Large reference scalar with small gradient does not explain native BE pressure",
            "cancellation": "Use signed projections and additive residual, not largest component norm",
            "limits": "Keep detached SVD fixed; neither causality nor normalization repair is established",
        }
    filename = BE_REPORT if decompose_pcm else HISTORY_REPORT
    serialized = json.dumps(report, indent=2, sort_keys=True, allow_nan=False)
    try:
        with open(target / filename, "x", encoding="utf-8") as handle:
            handle.write(serialized)
    except OSError as error:
        raise OSError(f"could not write exclusive history report: {error}") from error
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-spec", required=True)
    parser.add_argument("--reference-report", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="xpu")
    parser.add_argument("--decompose-pcm", action="store_true")
    parser.add_argument("--history-reference")
    args = parser.parse_args(argv)
    try:
        report = run_history_audit(args.experiment_spec, args.reference_report,
                                   args.output_dir, args.device,
                                   decompose_pcm=args.decompose_pcm,
                                   history_reference=args.history_reference)
    except (OSError, ValueError, RuntimeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    filename = BE_REPORT if args.decompose_pcm else HISTORY_REPORT
    print(json.dumps({"report_path": str(Path(args.output_dir) / filename),
                      "checks": report["checks"]}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
