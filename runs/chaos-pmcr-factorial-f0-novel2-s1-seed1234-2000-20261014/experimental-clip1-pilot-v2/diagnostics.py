"""Residual-VJP adjudication of the expanded PMCR BE additivity rejection.

Read-only artifact helper for ``experimental-clip1-pilot-v2``.  It never edits
production code, never relaxes a tolerance, never recomputes component
gradients, and never writes ``param.grad`` or optimizer state
(``model_gradient_changed`` is always false).

The caller supplies the exact forward's live weighted matrix ``A`` and raw
reference matrix ``R`` (never reconstructed diagnostic substitutes), the active weighted native scalar ``0.5 * outputs['loss_be']``
and the same ``named_parameters`` used by
``pmcr.reproduction.diagnose_be.decomposition_summary``.  The scientific
question is whether the *mathematical* joint VJP chain rule

    0.5 * ||A - R||^2  ->  J_A^T (A - R) + J_R^T (R - A)

reproduces the native backward inside the *original* additivity bound even
though the expanded component decomposition rejected in float32.  That
hypothesis is measured, never assumed.

Contract:

* all inputs share one live autograd graph and one device; no ``.cpu()``,
  ``.to()`` or device fallback and no host copy;
* the forward identity ``0.5 * (A - R).square().sum() == native`` is checked
  bitwise and strictly; a mismatch fails closed as ``not_adjudicated``;
* gradients are reduced on-device in float64 (precision widening only), every
  gradient is checked finite before any sum (no NaN masking), ``None`` counts
  as zero, and both per-group and per-parameter comparisons use the immutable
  production bound ``ADD_ATOL + ADD_RTOL * ||native||_2``;
* statuses: ``verified_no_rejection`` (expanded report has no failed check and
  the VJP matches), ``adjudicated_expanded_backward_discrepancy`` (expanded
  report rejects but the VJP matches; the original rejection is preserved,
  never relabelled as a pass), ``not_adjudicated`` (forward/VJP/finiteness
  failure: the caller MUST stop; no exception-based loss repair).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from contextlib import contextmanager
import json
import math
import sys
from typing import Any

import torch

__all__ = ["capture_exact_be_nodes", "residual_vjp_adjudication", "ADD_ATOL", "ADD_RTOL"]

# Immutable copies of pmcr.reproduction.diagnose_be._ADD_ATOL / _ADD_RTOL.
ADD_ATOL = 1e-5
ADD_RTOL = 1e-4
DEFAULT_GROUPS = {"encoder": "encoder", "pcm_heads": "pcm"}


@contextmanager
def capture_exact_be_nodes(pcm):
    """Observe one shot's actual return frame without changing model arithmetic.

    Profiling is scoped to this thread and exact method code object. No frame,
    tensor or return value is mutated; no second matrix computation is used.
    An existing profiler is rejected rather than overwritten. Callers must
    discard captured graph references after their read-only autograd work.
    """
    previous = sys.getprofile()
    if previous is not None:
        raise RuntimeError("exact-node capture requires no existing profiler")
    code = pcm._forward_shot.__func__.__code__
    captured = {"calls": 0, "profiler_restored": False,
                "source": {"qualname": code.co_qualname, "file": code.co_filename,
                           "first_line": code.co_firstlineno}}

    def observe(frame, event, result):
        if event != "return" or frame.f_code is not code:
            return
        captured["calls"] += 1
        if captured["calls"] != 1:
            raise RuntimeError("exact-node capture permits only one shot")
        values = frame.f_locals
        if not isinstance(result, tuple) or len(result) != 2 or result[0] is not values.get("loss"):
            raise RuntimeError("shot did not return its captured loss node")
        for name in ("weighted", "reference", "loss", "mb", "cost", "transport"):
            value = values.get(name)
            if not isinstance(value, torch.Tensor):
                raise RuntimeError(f"missing exact forward node: {name}")
            captured[name] = value
        captured["return_loss_identity_verified"] = True

    sys.setprofile(observe)
    try:
        yield captured
    finally:
        sys.setprofile(previous)
        captured["profiler_restored"] = sys.getprofile() is previous


def _resolve_group_indices(members: Any, names: Sequence[str]) -> list[int]:
    """Mirror diagnose_history._resolve_group_indices: prefix or explicit list."""
    if isinstance(members, str):
        return [position for position, name in enumerate(names)
                if name == members or name.startswith(members + ".")]
    index = {name: position for position, name in enumerate(names)}
    member_list = list(members)
    unknown = [member for member in member_list if member not in index]
    if unknown:
        raise KeyError(f"group references unknown parameters {unknown}")
    return [index[member] for member in member_list]


def _scan_plain(value: Any, path: str = "expanded_report") -> tuple[list[str], list[str]]:
    tensors: list[str] = []
    non_finite: list[str] = []

    def walk(item: Any, where: str) -> None:
        if isinstance(item, torch.Tensor):
            tensors.append(where)
        elif isinstance(item, Mapping):
            for key, child in item.items():
                walk(child, f"{where}.{key}")
        elif isinstance(item, (list, tuple)):
            for position, child in enumerate(item):
                walk(child, f"{where}[{position}]")
        elif isinstance(item, float) and not math.isfinite(item):
            non_finite.append(where)

    walk(value, path)
    return tensors, non_finite


def _failed_checks(value: Any, path: str = "expanded_report") -> list[str]:
    failed: list[str] = []

    def walk(item: Any, where: str) -> None:
        if isinstance(item, Mapping):
            for key, child in item.items():
                if key == "ok" and child is False:
                    failed.append(where)
                walk(child, f"{where}.{key}")
        elif isinstance(item, (list, tuple)):
            for position, child in enumerate(item):
                walk(child, f"{where}[{position}]")

    walk(value, path)
    return failed


def _expanded_view(expanded_report: Any) -> tuple[Mapping[str, Any], list[str], str]:
    """Accept a production report mapping or an exception carrying ``.report``."""
    if isinstance(expanded_report, Mapping):
        payload: Mapping[str, Any] = expanded_report
        failures: list[str] = []
        source = "report"
    elif isinstance(getattr(expanded_report, "report", None), Mapping):
        payload = expanded_report.report
        failures = [str(item) for item in (getattr(expanded_report, "failures", None) or ())]
        source = "exception_report"
    else:
        raise TypeError("expanded_report must be a mapping or carry a .report mapping")
    tensors, non_finite = _scan_plain(payload)
    if tensors or non_finite:
        raise ValueError(f"expanded report must be plain finite JSON: "
                         f"tensors={tensors}, non_finite={non_finite}")
    try:
        json.dumps(payload, allow_nan=False, sort_keys=True)
    except (TypeError, ValueError) as error:
        raise ValueError(f"expanded report must be plain JSON: {error}") from error
    if not failures:
        failures = _failed_checks(payload)
    return payload, failures, source


def _norm(grads: Sequence[Any] | None, indices: Sequence[int]) -> float:
    """On-device float64 L2 norm; None entries count as zero, no host copy."""
    if grads is None:
        return 0.0
    parts = [grads[position].detach().double().square().sum()
             for position in indices if grads[position] is not None]
    return math.sqrt(float(torch.stack(parts).sum())) if parts else 0.0


def _difference_norm(native: Sequence[Any], vjp: Sequence[Any],
                     indices: Sequence[int]) -> float:
    parts = []
    for position in indices:
        left, right = native[position], vjp[position]
        if left is None and right is None:
            continue
        difference = right if left is None else left if right is None else left - right
        parts.append(difference.detach().double().square().sum())
    return math.sqrt(float(torch.stack(parts).sum())) if parts else 0.0


def residual_vjp_adjudication(
    weightedA: torch.Tensor,
    referenceR: torch.Tensor,
    native_weighted_BE: torch.Tensor,
    named_parameters: Iterable[tuple[str, torch.Tensor]],
    expanded_report: Any,
    groups: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Adjudicate the expanded additivity rejection with the live joint VJP.

    Returns a plain finite report whose ``status`` is one of
    ``verified_no_rejection`` / ``adjudicated_expanded_backward_discrepancy`` /
    ``not_adjudicated``.  Raises ``ValueError`` for malformed inputs/report and
    ``RuntimeError`` for non-finite input tensors; it never relaxes a bound.
    """
    _, expanded_failures, source = _expanded_view(expanded_report)
    for label, value in (("weightedA", weightedA), ("referenceR", referenceR)):
        if not isinstance(value, torch.Tensor) or value.ndim != 2:
            raise ValueError(f"{label} must be a matrix tensor")
        if not bool(value.requires_grad):
            raise ValueError(f"{label} must require grad on the live graph")
    if weightedA.shape != referenceR.shape:
        raise ValueError("weightedA and referenceR must share one shape")
    if (not isinstance(native_weighted_BE, torch.Tensor)
            or native_weighted_BE.ndim != 0 or not bool(native_weighted_BE.requires_grad)):
        raise ValueError("native_weighted_BE must be an active weighted scalar")
    for label, value in (("weightedA", weightedA), ("referenceR", referenceR),
                         ("native_weighted_BE", native_weighted_BE)):
        if not bool(torch.isfinite(value.detach()).all()):
            raise RuntimeError(f"non-finite {label}")
    named = [(name, parameter) for name, parameter in named_parameters]
    if not named:
        raise ValueError("named_parameters must not be empty")
    names = [name for name, _ in named]
    params = [parameter for _, parameter in named]
    if len(set(names)) != len(names) or len({id(parameter) for parameter in params}) != len(params):
        raise ValueError("named_parameters names and tensors must be unique")
    for value in (referenceR, native_weighted_BE):
        if value.device != weightedA.device or value.dtype != weightedA.dtype:
            raise ValueError("all objective nodes must share one device and dtype")
    if weightedA.dtype not in (torch.float32, torch.float64):
        raise ValueError("only float32/float64 objective nodes are supported")
    for name, parameter in named:
        if not isinstance(parameter, torch.Tensor) or not bool(parameter.requires_grad):
            raise ValueError(f"parameter {name!r} must be a differentiable tensor")
        if parameter.device != weightedA.device:
            raise ValueError(f"parameter {name!r} must stay on {weightedA.device}; "
                             "no device fallback is permitted")
        if parameter.grad is not None:
            raise ValueError("read-only adjudication requires initially unset parameter gradients")

    index_sets: dict[str, list[int]] = {"all": list(range(len(names)))}
    for label, members in (groups if groups is not None else DEFAULT_GROUPS).items():
        if label == "all":
            raise ValueError("the all-parameters scope must not be overridden")
        index_sets[label] = _resolve_group_indices(members, names)

    report: dict[str, Any] = {
        "diagnostic": "residual_vjp_adjudication",
        "model_gradient_changed": False,
        "thresholds": {"absolute_tolerance": ADD_ATOL, "relative_tolerance": ADD_RTOL},
        "device": str(weightedA.device),
        "dtypes": {"weightedA": str(weightedA.dtype), "referenceR": str(referenceR.dtype),
                   "native_weighted_BE": str(native_weighted_BE.dtype)},
        "expanded_report": {"source": source, "failed_checks": list(expanded_failures),
                            "rejection_preserved": bool(expanded_failures)},
        "checks": {"forward_identity": None, "gradients_finite": None,
                   "residual_vjp_all_scopes": None},
        "groups": {}, "parameters": {}, "offenders": [], "failures": [], "status": None,
    }
    forward_value = 0.5 * (weightedA - referenceR).square().sum()
    forward_ok = bool(forward_value.detach() == native_weighted_BE.detach())
    report["forward_identity"] = {
        "bitwise_equal": forward_ok,
        "absolute_error": float((forward_value.detach().double()
                                 - native_weighted_BE.detach().double()).abs()),
    }
    report["checks"]["forward_identity"] = forward_ok
    if not forward_ok:
        report["status"] = "not_adjudicated"
        report["failures"] = ["forward_identity"]
        return report

    if any(not (path == "gradient_additivity" or path.endswith(".gradient_additivity"))
           for path in expanded_failures):
        report["status"] = "not_adjudicated"
        report["failures"] = ["expanded_rejection_is_not_only_gradient_additivity"]
        return report

    # Exact node provenance plus these cotangents establishes the actual local
    # objective coefficient/connectivity. Equal scalar values alone do not.
    residual = (weightedA - referenceR).detach()
    node_grads = torch.autograd.grad(native_weighted_BE, (weightedA, referenceR),
                                     retain_graph=True, allow_unused=True)
    node_ok = (node_grads[0] is not None and node_grads[1] is not None
               and torch.equal(node_grads[0], residual)
               and torch.equal(node_grads[1], -residual))
    report["node_connectivity"] = {"native_none": [g is None for g in node_grads],
                                  "exact_residual_cotangents": node_ok}
    if not node_ok:
        report["status"] = "not_adjudicated"
        report["failures"] = ["exact_objective_node_cotangents"]
        return report

    native_grads = torch.autograd.grad(
        native_weighted_BE, params, retain_graph=True, allow_unused=True)
    # One joint VJP returns ONE gradient per input parameter, not one gradient
    # tuple per output. Summing separately rounded VJPs would defeat this check.
    combined = torch.autograd.grad(
        outputs=(weightedA, referenceR), inputs=params,
        grad_outputs=(residual, -residual),
        retain_graph=True, allow_unused=True)
    report["parameter_none_masks"] = {
        "native": [g is None for g in native_grads],
        "vjp": [g is None for g in combined]}
    if report["parameter_none_masks"]["native"] != report["parameter_none_masks"]["vjp"]:
        report["status"] = "not_adjudicated"
        report["failures"] = ["parameter_connectivity_mismatch"]
        return report

    offenders = [f"native:{name}" for name, grad in zip(names, native_grads, strict=True)
                 if grad is not None and not bool(torch.isfinite(grad.detach()).all())]
    offenders += [f"vjp:{name}" for name, grad in zip(names, combined, strict=True)
                  if grad is not None and not bool(torch.isfinite(grad.detach()).all())]
    if offenders:
        report["status"] = "not_adjudicated"
        report["failures"] = ["non_finite_gradient"]
        report["offenders"] = offenders
        return report
    report["checks"]["gradients_finite"] = True

    def compare(indices: Sequence[int]) -> dict[str, Any]:
        native_norm = _norm(native_grads, indices)
        error = _difference_norm(native_grads, combined, indices)
        tolerance = ADD_ATOL + ADD_RTOL * native_norm
        if not all(math.isfinite(value) for value in (native_norm, error, tolerance)):
            raise RuntimeError("non-finite residual-VJP norm or tolerance")
        return {"native_norm": native_norm, "absolute_error": error,
                "tolerance": tolerance, "ok": bool(error <= tolerance)}

    for label, indices in index_sets.items():
        report["groups"][label] = compare(indices)
    for position, name in enumerate(names):
        report["parameters"][name] = compare([position])
    report["offenders"] = [f"groups[{label}]" for label, entry in report["groups"].items()
                           if not entry["ok"]]
    report["offenders"] += [name for name, entry in report["parameters"].items()
                            if not entry["ok"]]
    residual_ok = not report["offenders"]
    report["checks"]["residual_vjp_all_scopes"] = residual_ok
    if not residual_ok:
        report["status"] = "not_adjudicated"
        report["failures"] = ["residual_vjp_mismatch"]
    elif not expanded_failures:
        report["status"] = "verified_no_rejection"
    else:
        report["status"] = "adjudicated_expanded_backward_discrepancy"
    report["parameter_grads_untouched"] = all(parameter.grad is None for parameter in params)
    return report
