"""Native weighted-BE component decomposition for the read-only PMCR audit.

The supervised objective weights the reconstructed PMCR loss by ``0.5``
(``PCM_WEIGHT`` in ``diagnose_history`` and ``pcm_weight=0.5`` in ``losses``),
so the weighted native BE is ``0.5 * outputs['loss_be']`` as produced by the
real ``RealPCM`` branch.  With ``A = (1 - cost) * transport == Mb (x) T`` and
``R`` the cosine of the live post-SVD projections built from the solver's
detached bases, the implemented loss splits exactly as

    0.5 * ||A - R||_F^2 = 0.5 * ||R||_F^2 + 0.5 * ||A||_F^2 - <A, R>

i.e. ``reference = 0.5 ||R||^2``, ``coupled = 0.5 ||A||^2`` and
``cross = -<A, R>``.  CE/2 and Dice keep their native terms untouched.

Scientific caveats (deliberate, not fixable here):

* ``R`` rests on the SVD bases the solver detaches, so the decomposition is the
  derivative of the implemented loss, not a finite difference of a composed
  loss that differentiates the SVD.
* every gradient here is Euclidean and local to the current episode graph; it
  is not a momentum/weight-decay SGD update and does not establish causal
  historical effects.
* gradients are one-shot per graph: ``diagnose_history.gradient_summary`` can
  run afterwards only because every ``autograd.grad`` call below uses
  ``retain_graph=True``.

Read-only contract: no ``backward``, optimizer, ``param.grad`` accumulation,
BN-buffer/module/parameter or checkpoint writes.  Buffers are restored by the
parent *after* all autograd has finished.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from contextlib import contextmanager
from typing import Any
from unittest import mock

import torch
from torch.nn import functional as F

from .diagnose_history import _dot, _norm, _resolve_group_indices, _scan_report
from .pcm import _NORM_EPS

__all__ = ["build_be_components", "capture_live_sinkhorn", "decomposition_summary",
           "DecompositionAdditivityError"]

BE_WEIGHT = 0.5
_COMPONENT_ATOL = 1e-4
_COMPONENT_RTOL = 1e-5
_ADD_ATOL = 1e-5
_ADD_RTOL = 1e-4


class DecompositionAdditivityError(RuntimeError):
    """Diagnostic v2: retain the checked report without relaxing rejection."""

    diagnostic_version = 2

    def __init__(self, report: dict[str, Any], failures: Iterable[str]):
        self.report = report
        self.failures = tuple(sorted(failures))
        super().__init__(f"BE decomposition additivity failed: {list(self.failures)}")


@contextmanager
def capture_live_sinkhorn(pcm: Any):
    """Capture the live ``cost`` and returned ``transport`` of one ``_sinkhorn``.

    Only the instance's ``_sinkhorn`` is patched (``mock.patch.object``), so the
    wrapper nests inside ``diagnose._method_capture``: the outer wrapper is
    called as the bound original and the captured tensors stay attached to the
    autograd graph (never detached).  Exactly one call is required on normal
    exit, and the previous instance attribute/method is restored even when the
    body raises.  Yields ``{"cost", "transport", "calls"}``.
    """
    original = getattr(pcm, "_sinkhorn", None)
    if not callable(original):
        raise TypeError("pcm._sinkhorn must be callable")
    store: dict[str, Any] = {"calls": 0}

    def sinkhorn(cost, row_marginal, col_marginal, **kwargs):
        transport = original(cost, row_marginal, col_marginal, **kwargs)
        store["cost"] = cost
        store["transport"] = transport
        store["calls"] += 1
        return transport

    with mock.patch.object(pcm, "_sinkhorn", sinkhorn):
        yield store
    if store["calls"] != 1 or "cost" not in store or "transport" not in store:
        raise RuntimeError(
            f"expected exactly one live sinkhorn capture, observed {store['calls']}"
        )


def build_be_components(
    pcm: Any,
    outputs: Mapping[str, Any],
    support_masks: torch.Tensor,
    basis_store: Mapping[str, Any],
    live_store: Mapping[str, Any],
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Recompute the weighted BE components from the captured live tensors.

    Mirrors ``RealPCM._forward_shot`` exactly (same ``_NORM_EPS``, effective
    rank and projection/normalisation order) on the *live* support/query
    features, so all three returned component tensors keep every autograd edge
    through ``Mb``, the Sinkhorn transport and the pre-attention prototypes.
    ``R`` uses the detached SVD bases recorded by ``_method_capture``.

    One-shot only (one support shot).  The components are asserted against the
    native weighted BE ``0.5 * outputs['loss_be']`` (abs 1e-4, rtol 1e-5);
    non-finite or mismatching values are rejected.  Returns
    ``(components, geometry)`` where ``geometry`` contains plain python scalars
    only and ``components`` is the caller's autograd payload.
    """
    missing = [key for key in ("support_features", "query_features", "loss_be")
               if key not in outputs]
    if missing:
        raise ValueError(f"outputs is missing {missing}")
    support_batch, query_batch = outputs["support_features"], outputs["query_features"]
    if (not isinstance(support_batch, torch.Tensor) or support_batch.ndim != 4
            or support_batch.shape[0] != 1):
        raise ValueError("BE component recomputation is one-shot only")
    if (not isinstance(query_batch, torch.Tensor) or query_batch.ndim != 4
            or query_batch.shape[0] != 1
            or tuple(query_batch.shape[1:]) != tuple(support_batch.shape[1:])):
        raise ValueError("query features must match the single support feature map")
    if (not isinstance(support_masks, torch.Tensor) or support_masks.ndim != 3
            or support_masks.shape[0] != 1):
        raise ValueError("support_masks must be a single [1, H, W] batch")
    missing = [key for key in ("u", "s", "vh") if key not in basis_store]
    if missing:
        raise ValueError(f"basis store is missing {missing}")
    missing = [key for key in ("cost", "transport") if key not in live_store]
    if missing:
        raise ValueError(f"live sinkhorn store is missing {missing}")

    support, query = support_batch[0], query_batch[0]
    channels, height, width = support.shape
    n_pixels = height * width
    foreground = pcm._foreground_mask(support_masks[0], (height, width))
    n_fg = int(foreground.sum())
    if n_fg == 0:
        raise ValueError("support mask selects no foreground at feature resolution")
    support_raw = support.reshape(channels, n_pixels)[:, foreground]
    query_raw = query.reshape(channels, n_pixels)
    effective, _rank = pcm._effective_rank(
        basis_store["s"], (n_pixels, n_fg), n_fg, n_pixels
    )
    u, vh = basis_store["u"], basis_store["vh"]
    if vh.shape[0] < effective or u.shape[1] < effective:
        raise ValueError("captured SVD bases do not cover the effective rank")

    # The four live lines of RealPCM._forward_shot (Eqs. 1-2 + Eq. 9 target).
    support_proto = vh[:effective] @ support_raw.transpose(0, 1)
    query_proto = u[:, :effective].transpose(0, 1) @ query_raw.transpose(0, 1)
    reference = F.normalize(support_proto, dim=-1, eps=_NORM_EPS) @ F.normalize(
        query_proto, dim=-1, eps=_NORM_EPS
    ).transpose(0, 1)
    weighted = (1.0 - live_store["cost"]) * live_store["transport"]
    if tuple(reference.shape) != tuple(weighted.shape):
        raise ValueError("recomputed R and captured A shapes disagree")
    for label, value in (("R", reference), ("A", weighted)):
        if not bool(torch.isfinite(value.detach()).all()):
            raise RuntimeError(f"non-finite {label} in BE component recomputation")

    components = {
        "reference": 0.5 * reference.pow(2).sum(),
        "coupled": 0.5 * weighted.pow(2).sum(),
        "cross": -(weighted * reference).sum(),
    }
    total = components["reference"] + components["coupled"] + components["cross"]
    loss_be = outputs["loss_be"]
    if not isinstance(loss_be, torch.Tensor) or loss_be.ndim != 0:
        raise ValueError("outputs['loss_be'] must be a scalar tensor")
    native = BE_WEIGHT * loss_be
    if (not bool(torch.isfinite(native.detach()))
            or not bool(torch.isfinite(total.detach()))):
        raise RuntimeError("non-finite native or recomputed weighted BE")
    if not bool(torch.allclose(total.detach(), native.detach(),
                               atol=_COMPONENT_ATOL, rtol=_COMPONENT_RTOL)):
        raise RuntimeError(
            "recomputed BE components do not match the native weighted BE: "
            f"total={float(total.detach())} native={float(native.detach())}"
        )

    inner = float((weighted * reference).sum().detach())
    a_norm = float(weighted.norm().detach())
    r_norm = float(reference.norm().detach())
    geometry = {
        "effective_rank": int(effective),
        "foreground_pixels": n_fg,
        "query_pixels": n_pixels,
        "r_norm": r_norm,
        "r_l1": float(reference.abs().sum().detach()),
        "a_norm": a_norm,
        "a_l1": float(weighted.abs().sum().detach()),
        "alignment": (inner / (a_norm * r_norm)
                      if a_norm > 0.0 and r_norm > 0.0 else None),
        "transport_mass": float(live_store["transport"].sum().detach()),
    }
    return components, geometry


def decomposition_summary(
    components: Mapping[str, torch.Tensor],
    native_be: torch.Tensor,
    margins: Mapping[str, torch.Tensor | None],
    named_parameters: Iterable[tuple[str, torch.Tensor]],
    groups: Mapping[str, str | Iterable[str]] | None = None,
) -> dict[str, Any]:
    """Stream component gradients against the weighted native BE and margins.

    ``native_be`` must be the active weighted scalar ``0.5 * outputs['loss_be']``
    (baseline arms are out of scope).  Every gradient uses ``allow_unused=True``
    and ``retain_graph=True``: the graph survives for the parent's original
    ``gradient_summary``.  Per full-encoder set and named group the report gives
    each component's gradient norm, signed projection fraction
    ``<gComp, gBE> / ||gBE||^2``, cosine with ``gBE`` and FG/BG margin direction
    ``-<gMargin, gComp>``, plus the native BE norm/directions.  Additivity is
    checked (L2 abs 1e-5 + rtol 1e-4; directional values against a numeric
    bound) and violations raise, as do non-finite values; the returned report is
    plain nested python with no tensors.  Under strong cancellation interpret
    ``cancellation.residual_over_*`` rather than ``max_component_norm``.

    Component gradients are streamed and freed after each reduction, the
    accumulated sum exists only in local variables, and ``param.grad``,
    optimizer and model state are never touched.
    """
    if (not isinstance(native_be, torch.Tensor) or native_be.ndim != 0
            or not bool(native_be.requires_grad)):
        raise ValueError(
            "decomposition_summary requires an active weighted native BE; "
            "baseline arms are out of scope"
        )
    if not bool(torch.isfinite(native_be.detach())):
        raise RuntimeError("non-finite weighted native BE")
    named = list(named_parameters)
    names = [name for name, _ in named]
    params = [parameter for _, parameter in named]
    if not params:
        raise ValueError("named_parameters must not be empty")
    if len(set(names)) != len(names):
        raise ValueError("named_parameters names must be unique")
    for label, parameter in named:
        if not isinstance(parameter, torch.Tensor) or not bool(parameter.requires_grad):
            raise ValueError(f"parameter {label!r} must be a differentiable tensor")

    component_items = list(components.items())
    if not component_items:
        raise ValueError("components must not be empty")
    for label, value in component_items:
        if (not isinstance(value, torch.Tensor) or value.ndim != 0
                or not bool(value.requires_grad)):
            raise ValueError(f"component {label!r} must be an active scalar tensor")
        if not bool(torch.isfinite(value.detach())):
            raise RuntimeError(f"non-finite component: {label}")
    margin_items = list(margins.items())
    for label, value in margin_items:
        if value is not None and (not isinstance(value, torch.Tensor) or value.ndim != 0):
            raise ValueError(f"margin {label!r} must be a scalar tensor or None")
        if isinstance(value, torch.Tensor) and not bool(torch.isfinite(value.detach())):
            raise RuntimeError(f"non-finite margin: {label}")

    g_native: Any = torch.autograd.grad(
        native_be, params, retain_graph=True, allow_unused=True)
    margin_grads: dict[str, tuple[Any, ...] | None] = {
        label: (torch.autograd.grad(value, params, retain_graph=True, allow_unused=True)
                if value is not None and bool(value.requires_grad) else None)
        for label, value in margin_items
    }
    index_sets: dict[str, list[int]] = {"all": list(range(len(params)))}
    for label, members in (groups or {}).items():
        index_sets[label] = _resolve_group_indices(members, names)

    def directions(indices: Sequence[int], grads: Sequence[Any]) -> dict[str, float | None]:
        result: dict[str, float | None] = {}
        for label, _ in margin_items:
            margin_grad = margin_grads.get(label)
            result[label] = (-_dot(margin_grad, grads, indices)
                             if margin_grad is not None else None)
        return result

    def reduction(indices: Sequence[int], grads: Sequence[Any]) -> dict[str, Any]:
        native_norm = _norm(g_native, indices) or 0.0
        norm = _norm(grads, indices) or 0.0
        projected = _dot(grads, g_native, indices)
        return {
            "norm": norm,
            "signed_projection_fraction": (projected / native_norm ** 2
                                           if native_norm > 0.0 else None),
            "cosine_with_native": (projected / (norm * native_norm)
                                   if norm > 0.0 and native_norm > 0.0 else None),
            "direction": directions(indices, grads),
        }

    per_set: dict[str, dict[str, Any]] = {}
    for label, indices in index_sets.items():
        per_set[label] = {
            "native_norm": _norm(g_native, indices) or 0.0,
            "native_direction": directions(indices, g_native),
            "components": {},
            "component_norms": [],
        }

    accumulated: Any = [None] * len(params)
    for label, value in component_items:
        grads = torch.autograd.grad(value, params, retain_graph=True, allow_unused=True)
        component_value = float(value.detach())
        for set_label, indices in index_sets.items():
            entry = reduction(indices, grads)
            entry["value"] = component_value
            per_set[set_label]["components"][label] = entry
            per_set[set_label]["component_norms"].append(entry["norm"])
        for position, grad in enumerate(grads):
            if grad is not None:
                total = accumulated[position]
                accumulated[position] = grad if total is None else total + grad
        del grads  # free each component gradient tuple after its reductions

    def gradient_additivity(indices: Sequence[int]) -> dict[str, Any]:
        difference = []
        for total_grad, native_grad in zip(accumulated, g_native, strict=True):
            if total_grad is None:
                difference.append(None if native_grad is None else -native_grad)
            elif native_grad is None:
                difference.append(total_grad)
            else:
                difference.append(total_grad - native_grad)
        absolute = _norm(difference, indices) or 0.0
        native_norm = _norm(g_native, indices) or 0.0
        tolerance = _ADD_ATOL + _ADD_RTOL * native_norm
        return {
            "absolute_error": absolute,
            "relative_error": absolute / native_norm if native_norm > 0.0 else None,
            "tolerance": tolerance,
            "ok": bool(absolute <= tolerance),
        }

    def directional_additivity(entry: dict[str, Any]) -> dict[str, Any]:
        report: dict[str, Any] = {}
        for label, _ in margin_items:
            native_value = entry["native_direction"][label]
            if native_value is None:
                report[label] = {"absolute_error": None, "bound": None, "ok": True}
                continue
            values = [component["direction"][label]
                      for component in entry["components"].values()
                      if component["direction"][label] is not None]
            total = sum(values) if values else 0.0
            error = abs(total - native_value)
            bound = _ADD_ATOL + _ADD_RTOL * (abs(native_value)
                                             + sum(abs(value) for value in values))
            report[label] = {"absolute_error": error, "bound": bound,
                             "ok": bool(error <= bound)}
        return report

    def cancellation(entry: dict[str, Any]) -> dict[str, Any]:
        norms = entry["component_norms"]
        norm_sum = sum(norms)
        max_norm = max(norms) if norms else 0.0
        return {
            "component_norm_sum": norm_sum,
            "max_component_norm": max_norm,
            "residual_native_norm": entry["native_norm"],
            "residual_over_component_sum": (entry["native_norm"] / norm_sum
                                            if norm_sum > 0.0 else None),
            "residual_over_max_component": (entry["native_norm"] / max_norm
                                            if max_norm > 0.0 else None),
        }

    def block(entry: dict[str, Any], indices: Sequence[int],
              with_value: bool = False) -> dict[str, Any]:
        native = {"norm": entry["native_norm"], "direction": entry["native_direction"]}
        if with_value:
            native["value"] = float(native_be.detach())
        return {
            "native": native,
            "components": entry["components"],
            "checks": {
                "gradient_additivity": gradient_additivity(indices),
                "directional_additivity": directional_additivity(entry),
            },
            "cancellation": cancellation(entry),
        }

    report: dict[str, Any] = {
        "native_be": float(native_be.detach()),
        **block(per_set["all"], index_sets["all"], with_value=True),
    }
    scalar_sum = sum(entry["value"] for entry in per_set["all"]["components"].values())
    scalar_error = abs(scalar_sum - report["native_be"])
    scalar_tolerance = _ADD_ATOL + _ADD_RTOL * abs(report["native_be"])
    report["checks"]["scalar_additivity"] = {
        "absolute_error": scalar_error,
        "tolerance": scalar_tolerance,
        "ok": bool(scalar_error <= scalar_tolerance),
    }
    report["groups"] = {
        label: {"n_parameters": len(index_sets[label]),
                **block(per_set[label], index_sets[label])}
        for label in index_sets if label != "all"
    }

    failures: list[str] = []
    if not report["checks"]["gradient_additivity"]["ok"]:
        failures.append("gradient_additivity")
    if not report["checks"]["scalar_additivity"]["ok"]:
        failures.append("scalar_additivity")
    for label, entry in report["checks"]["directional_additivity"].items():
        if not entry["ok"]:
            failures.append(f"directional_additivity[{label}]")
    for group_label, group in report["groups"].items():
        if not group["checks"]["gradient_additivity"]["ok"]:
            failures.append(f"groups[{group_label}].gradient_additivity")
        for label, entry in group["checks"]["directional_additivity"].items():
            if not entry["ok"]:
                failures.append(f"groups[{group_label}].directional_additivity[{label}]")

    scan = _scan_report(report)
    if scan["tensors"]:
        raise RuntimeError(f"decomposition report contains tensors at {scan['tensors']}")
    if scan["non_finite"]:
        raise RuntimeError(
            f"decomposition report contains non-finite values at {scan['non_finite']}"
        )
    if failures:
        raise DecompositionAdditivityError(report, failures)

    g_native = None             # free cached gradient tuples before returning
    accumulated = None
    margin_grads.clear()
    return report
