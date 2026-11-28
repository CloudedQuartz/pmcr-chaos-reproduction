"""Torch/XPU execution for paired-gt-v1 offline trajectory telemetry.

The plan is verified before this module is imported by the CLI.  This module
runs after training has ended.  It reads checkpoint files and episode archives
read-only, builds one PCM-on-structured model, and for each matched checkpoint:

* PCM-off loads the trained author state and restores the frozen/untrained PCM
  head constructed by the factory role/seed;
* PCM-on loads the learned full model, including the trained PCM head;
* a training-mode agreement forward records the adapted/raw losses, transport
  diagnostics and shared-encoder gradients;
* separate eval-mode logits produce Eq.15 CE and query foreground Dice only
  after the logits exist.

There is no trainer, optimizer, backward, bank update, held-out data, retry or
repair.  State, module modes, gradients and RNG are restored and verified after
every training-mode and evaluation-mode forward.
"""
from __future__ import annotations

import importlib.util
import math
import random
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))


def _load_path_module(name: str, path: Path):
    existing = sys.modules.get(name)
    if existing is not None:
        return existing
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {name} from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


telemetry = _load_path_module("paired_gt_telemetry_plan_module", HERE / "telemetry.py")
training = _load_path_module("paired_gt_telemetry_training", HERE / "training.py")
paired_plan_module = _load_path_module(
    "paired_gt_telemetry_paired_plan_exec", HERE / "plan.py"
)

CASE_SCHEMA = telemetry.CASE_SCHEMA
SUMMARY_SCHEMA = telemetry.SUMMARY_SCHEMA
FAILURE_SCHEMA = telemetry.FAILURE_SCHEMA
INPUT_SCHEMA = telemetry.INPUT_SCHEMA
MAX_BYTES = telemetry.MAX_BYTES
MIN_DEFINED_NORM = telemetry.MIN_DEFINED_NORM
TIMELINE = telemetry.TIMELINE
EPISODE_INDICES = telemetry.EPISODE_INDICES


class TelemetryError(RuntimeError):
    """Base error for offline telemetry."""


class TelemetryFatal(TelemetryError):
    """A fail-stop provenance, resource or state condition."""

    def __init__(
        self,
        message: str,
        *,
        classification: str = "implementation",
        stage: str | None = None,
        details: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.classification = classification
        self.stage = stage
        self.details = dict(details or {})


class StateRestoreError(TelemetryError):
    """The model/RNG/mode/gradient state could not be restored exactly."""


def _fatal(
    message: str,
    *,
    classification: str = "implementation",
    stage: str | None = None,
    details: Mapping[str, Any] | None = None,
) -> TelemetryFatal:
    return TelemetryFatal(
        message, classification=classification, stage=stage, details=details
    )


def _require(condition: bool, message: str, *, stage: str = "checkpoint") -> None:
    if not condition:
        raise _fatal(message, classification="provenance", stage=stage)


def _require_sha(value: Any, name: str) -> str:
    if not isinstance(value, str) or len(value) != 64:
        raise _fatal(
            f"{name} must be a 64-character SHA-256 string",
            classification="provenance",
            stage="checkpoint",
        )
    try:
        int(value, 16)
    except ValueError as error:
        raise _fatal(
            f"{name} is not hexadecimal", classification="provenance", stage="checkpoint"
        ) from error
    return value


def _json_float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _metric_unavailable(reason: str, *, undefined_kind: str = "undefined") -> dict[str, Any]:
    return {
        "available": False,
        "value": None,
        "reason": reason,
        "undefined_kind": undefined_kind,
    }


def _metric(value: Any, reason: str = "") -> dict[str, Any]:
    number = _json_float(value)
    if number is None:
        return _metric_unavailable(reason or "non-finite or non-numeric value")
    return {"available": True, "value": number}


def _tensor_metric(value: torch.Tensor, name: str) -> dict[str, Any]:
    if not torch.is_tensor(value) or value.numel() != 1:
        return _metric_unavailable(f"{name} is not a scalar tensor")
    return _metric(value.detach().cpu().item(), f"{name} is non-finite")


def _state_sha256(state: Mapping[str, Any]) -> str:
    return training.state_dict_sha256(state)


def _sha256_file(path: str | Path) -> str:
    return telemetry.sha256_file(path)


def _write_exclusive(path: str | Path, payload: Mapping[str, Any]) -> None:
    telemetry.write_json_exclusive(path, payload)


# --------------------------------------------------------------------------- #
# Model state layout and strict loading                                       #
# --------------------------------------------------------------------------- #


def split_model_state(
    state: Mapping[str, torch.Tensor],
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Split a PMCR model state into author-export and PCM sub-states.

    The author keys are returned in the base ``FewShotSeg`` layout used by the
    checkpoint ``upstream_model`` (``encoder.*`` and ``cls_unit.*``).  The PCM
    keys are returned in ``PaperPCM.state_dict`` layout.  Any other key is
    rejected; CRR must be absent.
    """
    author: dict[str, torch.Tensor] = {}
    pcm: dict[str, torch.Tensor] = {}
    for key, value in state.items():
        if key.startswith("few_shot_seg.encoder.pcm."):
            pcm[key[len("few_shot_seg.encoder.pcm.") :]] = value
        elif key.startswith("few_shot_seg.encoder.encoder."):
            author["encoder." + key[len("few_shot_seg.encoder.encoder.") :]] = value
        elif key.startswith("few_shot_seg.cls_unit."):
            author["cls_unit." + key[len("few_shot_seg.cls_unit.") :]] = value
        else:
            raise ValueError(f"unexpected model state key {key!r}")
    return author, pcm


def author_to_model_state(
    author_state: Mapping[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    mapped: dict[str, torch.Tensor] = {}
    for key, value in author_state.items():
        if key.startswith("encoder."):
            mapped["few_shot_seg.encoder.encoder." + key[len("encoder.") :]] = value
        elif key.startswith("cls_unit."):
            mapped["few_shot_seg." + key] = value
        else:
            raise ValueError(f"unexpected author state key {key!r}")
    return mapped


def pcm_to_model_state(
    pcm_state: Mapping[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    return {f"few_shot_seg.encoder.pcm.{key}": value for key, value in pcm_state.items()}


def _clone_state_cpu(
    state: Mapping[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Keep restoration snapshots on CPU so the XPU peak is not doubled."""
    return {name: value.detach().cpu().clone() for name, value in state.items()}


def _pcm_module(model: nn.Module) -> nn.Module:
    pcm = getattr(model, "pcm", None)
    if not isinstance(pcm, nn.Module):
        raise _fatal("model does not expose a PCM module", classification="implementation")
    return pcm


def initial_pcm_state(model: nn.Module) -> dict[str, torch.Tensor]:
    return _clone_state_cpu(_pcm_module(model).state_dict())


def reset_pcm_state(model: nn.Module, state: Mapping[str, torch.Tensor]) -> str:
    pcm = _pcm_module(model)
    try:
        pcm.load_state_dict(state, strict=True)
    except Exception as error:
        raise _fatal(
            f"failed to restore the frozen initial PCM head: {type(error).__name__}: {error}",
            classification="state",
            stage="pcm_head",
        ) from error
    digest = training.pcm_state_sha256(model)
    if digest != _state_sha256(state):
        raise _fatal(
            "restored PCM head hash differs from the captured initial head",
            classification="state",
            stage="pcm_head",
        )
    return str(digest)


def load_off_state(
    model: nn.Module,
    payload: Mapping[str, Any],
    frozen_pcm_state: Mapping[str, torch.Tensor],
) -> dict[str, str]:
    """Load a PCM-off checkpoint author and restore the frozen untrained head."""
    author = payload.get("upstream_model")
    if not isinstance(author, Mapping):
        raise _fatal("PCM-off checkpoint lacks upstream_model", classification="provenance")
    try:
        mapped = author_to_model_state(author)
    except ValueError as error:
        raise _fatal(str(error), classification="provenance", stage="off_load") from error
    model_keys = set(model.state_dict())
    pcm_keys = {key for key in model_keys if key.startswith("few_shot_seg.encoder.pcm.")}
    expected = model_keys - pcm_keys
    if set(mapped) != expected:
        raise _fatal(
            "PCM-off author keys differ from the telemetry model's author keys",
            classification="provenance",
            stage="off_load",
            details={
                "missing": sorted(expected - set(mapped))[:10],
                "unexpected": sorted(set(mapped) - expected)[:10],
            },
        )
    try:
        result = model.load_state_dict(mapped, strict=False)
    except Exception as error:
        raise _fatal(
            f"strict PCM-off author load failed: {type(error).__name__}: {error}",
            classification="provenance",
            stage="off_load",
        ) from error
    if result.unexpected_keys or set(result.missing_keys) != pcm_keys:
        raise _fatal(
            "PCM-off author load left an unexpected missing/unexpected key set",
            classification="provenance",
            stage="off_load",
            details={
                "unexpected": list(result.unexpected_keys),
                "missing": list(result.missing_keys),
            },
        )
    expected_author = _state_sha256(author)
    actual_author = training.author_state_sha256(model)
    if actual_author != expected_author:
        raise _fatal(
            "PCM-off loaded author state hash differs from the checkpoint",
            classification="provenance",
            stage="off_load",
        )
    pcm_digest = reset_pcm_state(model, frozen_pcm_state)
    pcm_head_digest = training.pcm_head_sha256(model)
    return {
        "author_state_sha256": str(actual_author),
        "pcm_state_sha256": pcm_digest,
        "pcm_head_sha256": pcm_head_digest,
        "head_state": "frozen-untrained",
    }


def load_on_state(model: nn.Module, payload: Mapping[str, Any]) -> dict[str, str]:
    """Strictly load the learned full PCM-on model state."""
    state = payload.get("model")
    if not isinstance(state, Mapping):
        raise _fatal("PCM-on checkpoint lacks model state", classification="provenance")
    try:
        result = model.load_state_dict(state, strict=True)
    except Exception as error:
        raise _fatal(
            f"strict PCM-on full-model load failed: {type(error).__name__}: {error}",
            classification="provenance",
            stage="on_load",
        ) from error
    if result.unexpected_keys or result.missing_keys:
        raise _fatal(
            "PCM-on full-model load reported unexpected or missing keys",
            classification="provenance",
            stage="on_load",
        )
    expected_full = _state_sha256(state)
    actual_full = training.full_state_sha256(model)
    if actual_full != expected_full:
        raise _fatal(
            "PCM-on loaded full-model state hash differs from the checkpoint",
            classification="provenance",
            stage="on_load",
        )
    return {
        "author_state_sha256": str(training.author_state_sha256(model)),
        "pcm_state_sha256": str(training.pcm_state_sha256(model)),
        "pcm_head_sha256": str(training.pcm_head_sha256(model)),
        "full_state_sha256": str(actual_full),
        "head_state": "learned",
    }


# --------------------------------------------------------------------------- #
# Modes, gradients and RNG                                                    #
# --------------------------------------------------------------------------- #


def snapshot_modes(model: nn.Module) -> dict[str, bool]:
    return {name: bool(module.training) for name, module in model.named_modules()}


def set_all_modes(model: nn.Module, training_flag: bool) -> None:
    for module in model.modules():
        module.training = bool(training_flag)


def restore_modes(model: nn.Module, snapshot: Mapping[str, bool]) -> None:
    modules = dict(model.named_modules())
    if set(modules) != set(snapshot):
        raise StateRestoreError("module set differs from the mode snapshot")
    for name, module in modules.items():
        module.training = bool(snapshot[name])


def modes_equal(model: nn.Module, snapshot: Mapping[str, bool]) -> bool:
    return snapshot_modes(model) == dict(snapshot)


def _seed_common_stream(seed: int, rng_torch_mod: Any) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    rng_torch_mod.manual_seed(int(seed))
    xpu = getattr(rng_torch_mod, "xpu", None)
    if xpu is not None and xpu.is_available():
        xpu.manual_seed_all(int(seed))


def _restore_and_verify(
    model: nn.Module,
    *,
    base_state: Mapping[str, torch.Tensor],
    base_state_sha256: str,
    base_modes: Mapping[str, bool],
    base_grads: Mapping[str, torch.Tensor | None],
    rng_snapshot: Mapping[str, Any],
    rng_torch_mod: Any,
) -> dict[str, Any]:
    checks: dict[str, Any] = {}
    try:
        model.load_state_dict(base_state, strict=True)
        restore_modes(model, base_modes)
        training.restore_grads(model, base_grads)
        training.rng_restore(rng_snapshot, torch_mod=rng_torch_mod)
        checks["full_state_sha256"] = training.full_state_sha256(model)
        checks["full_state_restored"] = checks["full_state_sha256"] == base_state_sha256
        checks["modes_restored"] = modes_equal(model, base_modes)
        checks["grads_restored"] = training.grads_equal(model, base_grads)
        current_rng = training.rng_snapshot(
            "xpu" if rng_snapshot.get("torch_xpu") is not None else "cpu",
            torch_mod=rng_torch_mod,
            require_xpu=False,
        )
        checks["rng_restored"] = training.rng_equal(
            rng_snapshot, current_rng, torch_mod=rng_torch_mod
        )
    except Exception as error:
        raise StateRestoreError(
            f"state restore failed: {type(error).__name__}: {error}"
        ) from error
    if not all(
        checks[key]
        for key in ("full_state_restored", "modes_restored", "grads_restored", "rng_restored")
    ):
        raise StateRestoreError(f"state restore verification failed: {checks}")
    return checks


# --------------------------------------------------------------------------- #
# Metrics                                                                     #
# --------------------------------------------------------------------------- #


def _marginal_metric(vector: torch.Tensor) -> dict[str, Any]:
    value = vector.detach().to(device="cpu", dtype=torch.float64).reshape(-1)
    finite = bool(torch.isfinite(value).all())
    nonnegative = finite and bool((value >= 0).all())
    mass = _json_float(value.sum().item()) if finite else None
    sum_error = abs(mass - 1.0) if mass is not None else None
    result: dict[str, Any] = {
        "dtype": str(vector.dtype),
        "finite": finite,
        "nonnegative": nonnegative,
        "mass": mass,
        "max_sum_error": sum_error,
        "valid": bool(
            finite
            and nonnegative
            and sum_error is not None
            and sum_error <= 1e-6
        ),
        "min": _json_float(value.min().item()) if finite and value.numel() else None,
        "max": _json_float(value.max().item()) if finite and value.numel() else None,
        "entropy": None,
    }
    if finite and nonnegative:
        result["entropy"] = _json_float(
            (-torch.special.xlogy(value, value).sum()).item()
        )
    return result


def _rank_metric(matrix: torch.Tensor, name: str) -> dict[str, Any]:
    try:
        value = matrix.detach().to(device="cpu", dtype=torch.float64)
        if value.ndim != 2 or not bool(torch.isfinite(value).all()):
            return _metric_unavailable(f"{name} is not a finite 2-D matrix")
        singular = torch.linalg.svdvals(value)
        maximum = float(singular.max().item()) if singular.numel() else 0.0
        tolerance = (
            max(value.shape) * float(torch.finfo(torch.float64).eps) * maximum
            if maximum
            else 0.0
        )
        rank = int((singular > tolerance).sum().item())
        return {
            "available": True,
            "rank": rank,
            "shape": list(value.shape),
            "max_singular_value": maximum,
            "tolerance": tolerance,
            "policy": "count s > max(m,n) * eps(float64) * max_singular_value",
        }
    except Exception as error:
        if _is_fatal_error(error):
            raise
        return _metric_unavailable(
            f"{name} rank unavailable: {type(error).__name__}: {error}"
        )


def _svd_rank_metric(singular: torch.Tensor) -> dict[str, Any]:
    values = singular.detach().to(device="cpu", dtype=torch.float64).reshape(-1)
    if values.numel() == 0:
        return _metric_unavailable("SVD returned no singular values")
    if not bool(torch.isfinite(values).all()):
        return _metric_unavailable("singular values are non-finite")
    maximum = float(values.max().item())
    tolerance = maximum * values.numel() * float(torch.finfo(torch.float64).eps)
    return {
        "available": True,
        "numeric_rank": int((values > tolerance).sum().item()),
        "positive_count": int((values > 0).sum().item()),
        "max_singular_value": maximum,
        "min_singular_value": _json_float(values.min().item()),
        "tolerance": tolerance,
        "policy": "count s > max_s * numel * eps(float64)",
    }


def _transport_metric(
    transport: torch.Tensor,
    row: torch.Tensor,
    col: torch.Tensor,
) -> dict[str, Any]:
    plan64 = transport.detach().to(device="cpu", dtype=torch.float64)
    row64 = row.detach().to(device="cpu", dtype=torch.float64).reshape(-1)
    col64 = col.detach().to(device="cpu", dtype=torch.float64).reshape(-1)
    if (
        plan64.ndim != 2
        or row64.numel() != plan64.shape[0]
        or col64.numel() != plan64.shape[1]
    ):
        raise ValueError("transport plan/marginal shapes are inconsistent")
    finite = bool(torch.isfinite(plan64).all())
    nonnegative = finite and bool((plan64 >= 0).all())
    row_residual = None
    col_residual = None
    outer_l1 = None
    outer_max = None
    mass = None
    entropy = None
    if finite:
        row_residual = _json_float((plan64.sum(1) - row64).abs().sum().item())
        col_residual = _json_float((plan64.sum(0) - col64).abs().sum().item())
        mass = _json_float(plan64.sum().item())
        outer = row64[:, None] * col64[None, :]
        deviation = plan64 - outer
        outer_l1 = _json_float(deviation.abs().sum().item())
        outer_max = _json_float(deviation.abs().max().item())
    if finite and nonnegative:
        entropy = _json_float(
            (-torch.special.xlogy(plan64, plan64).sum()).item()
        )
    return {
        "dtype": str(transport.dtype),
        "finite": finite,
        "nonnegative": nonnegative,
        "mass": mass,
        "row_l1_residual": row_residual,
        "col_l1_residual": col_residual,
        "outer_product_l1_deviation": outer_l1,
        "outer_product_max_abs_deviation": outer_max,
        "min": _json_float(plan64.min().item()) if finite else None,
        "max": _json_float(plan64.max().item()) if finite else None,
        "entropy": entropy,
        "rank": _rank_metric(transport, "transport plan"),
        "deviation_policy": "raw L1 and max-abs from row_i * col_j; no threshold or ranking",
    }


def _gradient_norm(
    gradients: Sequence[torch.Tensor | None],
    parameters: Sequence[torch.Tensor],
    floor: float,
) -> dict[str, Any]:
    total = torch.zeros((), dtype=torch.float64)
    used = 0
    for gradient, parameter in zip(gradients, parameters):
        if gradient is None:
            continue
        if gradient.shape != parameter.shape:
            raise ValueError("gradient shape differs from parameter")
        if not bool(torch.isfinite(gradient).all()):
            return _metric_unavailable(
                "gradient contains non-finite values", undefined_kind="nonfinite"
            )
        used += 1
        total = total + gradient.detach().to("cpu", dtype=torch.float64).square().sum()
    if used == 0:
        return _metric_unavailable(
            "loss has no path to any shared encoder parameter", undefined_kind="no_path"
        )
    if not bool(torch.isfinite(total)):
        return _metric_unavailable(
            "squared gradient sum is non-finite", undefined_kind="nonfinite"
        )
    norm = float(torch.sqrt(total).item())
    if not math.isfinite(norm):
        return _metric_unavailable("gradient norm is non-finite", undefined_kind="nonfinite")
    if norm < floor:
        return _metric_unavailable(
            f"gradient norm is below the explicit floor {floor:g}",
            undefined_kind="below_floor",
        )
    return {"available": True, "value": norm, "used_parameters": used}


def _gradient_cosine(
    first: Sequence[torch.Tensor | None],
    second: Sequence[torch.Tensor | None],
    first_norm: Mapping[str, Any],
    second_norm: Mapping[str, Any],
    floor: float,
    *,
    first_label: str,
    second_label: str,
) -> dict[str, Any]:
    if not first_norm.get("available") or not second_norm.get("available"):
        reasons = []
        if not first_norm.get("available"):
            reasons.append(f"{first_label} gradient norm: {first_norm.get('reason')}")
        if not second_norm.get("available"):
            reasons.append(f"{second_label} gradient norm: {second_norm.get('reason')}")
        return _metric_unavailable(
            "cosine undefined because " + "; ".join(reasons)
        )
    dot = torch.zeros((), dtype=torch.float64)
    for a, b in zip(first, second):
        if a is None or b is None:
            continue
        if not bool(torch.isfinite(a).all()) or not bool(torch.isfinite(b).all()):
            return _metric_unavailable(
                "gradient contains non-finite values", undefined_kind="nonfinite"
            )
        dot = dot + a.detach().to("cpu", dtype=torch.float64).mul(
            b.detach().to("cpu", dtype=torch.float64)
        ).sum()
    denominator = float(first_norm["value"]) * float(second_norm["value"])
    if not math.isfinite(denominator) or denominator <= 0.0:
        return _metric_unavailable(
            "gradient cosine denominator is not positive and finite"
        )
    value = float(dot.item()) / denominator
    if not math.isfinite(value):
        return _metric_unavailable(
            "gradient cosine is non-finite", undefined_kind="nonfinite"
        )
    return {"available": True, "value": value}


def _shared_encoder_parameters(model: nn.Module) -> tuple[torch.Tensor, ...]:
    bridge = getattr(model, "encoder_bridge", None)
    encoder = getattr(bridge, "encoder", None) if bridge is not None else None
    if not isinstance(encoder, nn.Module):
        raise TypeError("cannot identify the shared encoder parameters")
    parameters = tuple(encoder.parameters())
    if not parameters:
        raise ValueError("shared encoder has no parameters")
    return parameters


def _agreement_metrics(
    model: nn.Module,
    outputs: Mapping[str, Any],
    target: torch.Tensor,
    *,
    coefficient: float,
    stream_seed: int,
    device: str,
) -> dict[str, Any]:
    if not isinstance(outputs, Mapping):
        raise TypeError("model forward did not return a mapping")
    missing = [key for key in ("logits", "loss_be", "pcm") if key not in outputs]
    if missing:
        raise KeyError(f"model output lacks {missing}")
    logits = outputs["logits"]
    if not torch.is_tensor(logits) or logits.ndim != 4 or logits.shape[1] < 2:
        raise ValueError("logits must be [N,C,H,W] with at least two classes")
    if logits.device.type != device:
        raise RuntimeError("logits are not on the required device")
    pcm_output = outputs["pcm"]
    if not isinstance(pcm_output, Mapping):
        raise TypeError("training-mode forward did not expose the PCM mapping")
    training.validate_pcm_forward(dict(outputs), arm="on")
    diagnostics = pcm_output.get("diagnostics")
    if not isinstance(diagnostics, Mapping):
        raise TypeError("PCM output lacks diagnostics")
    transport = pcm_output.get("transport")
    mb = pcm_output.get("mb")
    reference = pcm_output.get("reference")
    row = diagnostics.get("row_marginal")
    col = diagnostics.get("col_marginal")
    if not all(torch.is_tensor(value) for value in (transport, mb, reference, row, col)):
        raise ValueError("PCM output lacks transport/mb/reference/marginals")

    adapted_tensor = training.adapted_pcm.adapted_pcm_loss(pcm_output)
    adapted = _tensor_metric(adapted_tensor, "adapted agreement loss")
    if not adapted["available"]:
        raise ValueError("adapted agreement loss is non-finite")
    raw = _tensor_metric(outputs["loss_be"], "raw Eq.9")
    raw_finite = bool(raw["available"])

    # Segmentation gradient is a post-forward diagnostic.  It uses the target
    # only after the model logits exist; the target is never a model input.
    gradients: dict[str, Any]
    try:
        probabilities = logits.softmax(dim=1).permute(0, 2, 3, 1)
        target_onehot = training.one_hot_target(
            target, logits.shape[1], ignore_index=255
        )
        segmentation_tensor = training.categorical_mean_ce(
            probabilities, target_onehot
        )
        parameters = _shared_encoder_parameters(model)
        grads_adapted = torch.autograd.grad(
            adapted_tensor,
            parameters,
            retain_graph=True,
            allow_unused=True,
            create_graph=False,
        )
        grads_segmentation = torch.autograd.grad(
            segmentation_tensor,
            parameters,
            retain_graph=raw_finite,
            allow_unused=True,
            create_graph=False,
        )
        grads_raw = (
            torch.autograd.grad(
                outputs["loss_be"],
                parameters,
                retain_graph=False,
                allow_unused=True,
                create_graph=False,
            )
            if raw_finite
            else None
        )
        adapted_norm = _gradient_norm(grads_adapted, parameters, MIN_DEFINED_NORM)
        segmentation_norm = _gradient_norm(
            grads_segmentation, parameters, MIN_DEFINED_NORM
        )
        raw_norm = (
            _gradient_norm(grads_raw, parameters, MIN_DEFINED_NORM)
            if grads_raw is not None
            else _metric_unavailable("raw Eq.9 is non-finite; no raw gradient computed")
        )
        gradients = {
            "status": "completed",
            "scope": "shared encoder parameters only",
            "parameters": [
                name
                for name, _ in model.encoder_bridge.encoder.named_parameters()
            ],
            "min_defined_norm": MIN_DEFINED_NORM,
            "adapted_norm": adapted_norm,
            "raw_norm": raw_norm,
            "segmentation_norm": segmentation_norm,
            "cosine_adapted_vs_segmentation": _gradient_cosine(
                grads_adapted,
                grads_segmentation,
                adapted_norm,
                segmentation_norm,
                MIN_DEFINED_NORM,
                first_label="adapted",
                second_label="segmentation",
            ),
            "cosine_raw_vs_adapted": (
                _gradient_cosine(
                    grads_raw,
                    grads_adapted,
                    raw_norm,
                    adapted_norm,
                    MIN_DEFINED_NORM,
                    first_label="raw",
                    second_label="adapted",
                )
                if grads_raw is not None
                else _metric_unavailable("raw Eq.9 gradient is unavailable")
            ),
            "cosine_raw_vs_segmentation": (
                _gradient_cosine(
                    grads_raw,
                    grads_segmentation,
                    raw_norm,
                    segmentation_norm,
                    MIN_DEFINED_NORM,
                    first_label="raw",
                    second_label="segmentation",
                )
                if grads_raw is not None
                else _metric_unavailable("raw Eq.9 gradient is unavailable")
            ),
            "segmentation_gradient_note": (
                "post-forward training-only diagnostic; target used only after logits "
                "exist and never passed to the model"
            ),
        }
    except Exception as error:
        if _is_fatal_error(error):
            raise
        gradients = {
            **_unsupported_record(error, "agreement_gradient"),
            "scope": "shared encoder parameters only",
            "note": (
                "agreement loss and transport diagnostics remain valid; only the "
                "gradient diagnostic is unavailable"
            ),
        }

    try:
        transport_metric = _transport_metric(transport, row, col)
        transport_block: Any = transport_metric
        marginals_block: Any = {
            "row": _marginal_metric(row),
            "col": _marginal_metric(col),
        }
        ranks_block: Any = {
            "pcm_effective_rank": diagnostics.get("rank"),
            "transport_plan": transport_metric["rank"],
            "svd_singular": _svd_rank_metric(diagnostics["singular_values"])
            if torch.is_tensor(diagnostics.get("singular_values"))
            else _metric_unavailable("PCM diagnostics lack singular values"),
            "prototype_mb": _rank_metric(mb, "mb"),
            "prototype_reference": _rank_metric(reference, "reference"),
        }
        transport_status = {"status": "completed"}
    except Exception as error:
        if _is_fatal_error(error):
            raise
        transport_block = None
        marginals_block = None
        ranks_block = None
        transport_status = _unsupported_record(error, "transport_metrics")

    return {
        "status": "completed",
        "mode": "train",
        "adapted": adapted["value"],
        "adapted_available": True,
        "raw_eq9": raw,
        "coefficient": float(coefficient),
        "transport_status": transport_status,
        "transport": transport_block,
        "marginals": marginals_block,
        "ranks": ranks_block,
        "gradients": gradients,
        "dtypes": {
            "logits": str(logits.dtype),
            "pcm_mb": str(mb.dtype),
            "transport": str(transport.dtype),
            "row_marginal": str(row.dtype),
        },
        "transport_labels": {
            "normalizer_name": diagnostics.get("normalizer_name"),
            "svd_fn_name": diagnostics.get("svd_fn_name"),
            "transport_for_loss_name": diagnostics.get("transport_for_loss_name"),
        },
        "stream_seed": int(stream_seed),
        "checkpoint_rng_used": False,
        "labels_used_after_logits": True,
        "target_never_model_input": True,
    }


def _segmentation_metrics(
    logits: torch.Tensor,
    target: torch.Tensor,
) -> dict[str, Any]:
    if not torch.is_tensor(logits) or logits.ndim != 4:
        raise ValueError("eval logits must be [N,C,H,W]")
    if not torch.is_tensor(target) or target.ndim != 3:
        raise ValueError("target must be [N,H,W]")
    if logits.shape[0] != 1 or target.shape[0] != 1:
        raise ValueError("telemetry supports batch size 1")
    if logits.shape[1] < 2:
        raise ValueError("segmentation logits must have at least two classes")
    if logits.shape[-2:] != target.shape[-2:]:
        raise ValueError("logits and target spatial sizes differ")
    if bool((target < 0).any()) or bool((target >= logits.shape[1]).any()):
        raise ValueError("target class indices are outside the logits class range")
    if not bool(torch.isin(target, torch.tensor([0, 1], device=target.device)).all()):
        raise ValueError("target must contain only binary 0/1 class indices")
    probabilities = logits.softmax(dim=1).permute(0, 2, 3, 1)
    target_onehot = training.one_hot_target(target, logits.shape[1], ignore_index=255)
    ce_tensor = training.categorical_mean_ce(probabilities, target_onehot)
    ce = _json_float(ce_tensor.detach().cpu().item())
    if ce is None:
        raise ValueError("segmentation CE is non-finite")
    predicted = logits.argmax(dim=1)
    predicted_fg = predicted == 1
    target_fg = target == 1
    true_positive = int((predicted_fg & target_fg).sum().item())
    predicted_count = int(predicted_fg.sum().item())
    target_count = int(target_fg.sum().item())
    denominator = predicted_count + target_count
    if denominator == 0:
        numerator = 0
        dice = 1.0
    else:
        numerator = 2 * true_positive
        dice = float(numerator) / float(denominator)
    if not math.isfinite(dice):
        raise ValueError("query Dice is non-finite")
    return {
        "status": "completed",
        "mode": "eval",
        "ce": ce,
        "ce_definition": "Eq.15 categorical spatial-mean CE / C",
        "dice": dice,
        "dice_numerator": numerator,
        "dice_denominator": denominator,
        "dice_true_positive": true_positive,
        "predicted_foreground_pixels": predicted_count,
        "target_foreground_pixels": target_count,
        "dice_convention": (
            "foreground hard Dice on argmax class 1: 2*TP/(predicted_fg+target_fg); "
            "both-empty -> 1.0, empty-vs-nonempty -> 0.0; no epsilon"
        ),
        "labels_used_after_logits": True,
        "target_never_model_input": True,
        "training_mode_agreement_separate": True,
    }


# --------------------------------------------------------------------------- #
# Checkpoint loading and binding                                              #
# --------------------------------------------------------------------------- #


def checkpoint_paths(plan: Mapping[str, Any], arm: str, step: int) -> tuple[Path, Path]:
    layout = plan["checkpoint_layout"]
    run = Path(layout[f"{arm}_run"])
    checkpoint = run / "checkpoints" / f"step-{int(step):04d}.pt"
    sidecar = run / "checkpoints" / f"step-{int(step):04d}.json"
    return checkpoint, sidecar


def validate_checkpoint_binding(
    payload: Mapping[str, Any],
    sidecar: Mapping[str, Any],
    *,
    plan: Mapping[str, Any],
    arm: str,
    step: int,
    checkpoint_sha256: str,
    sidecar_sha256: str,
    checkpoint_path: str | Path,
    sidecar_path: str | Path,
    expected_teacher_state_sha256: str | None = None,
) -> dict[str, Any]:
    """Strictly validate one checkpoint against the telemetry plan and sidecar."""
    _require(isinstance(payload, Mapping), "checkpoint payload is not a mapping")
    _require(isinstance(sidecar, Mapping), "checkpoint sidecar is not a mapping")
    paired = plan["paired_plan"]
    _require(payload.get("format") == telemetry.CHECKPOINT_FORMAT, "checkpoint format differs")
    _require(payload.get("arm") == arm, "checkpoint arm differs")
    _require(bool(payload.get("pcm_enabled")) == (arm == "on"), "checkpoint PCM flag differs")
    _require(payload.get("step") == step, "checkpoint step differs")
    _require(payload.get("seed") == paired["seed"], "checkpoint seed differs")
    _require(
        payload.get("source_sha256") == paired["source_sha256"],
        "checkpoint source SHA-256 differs from the paired plan",
    )
    _require(
        payload.get("protocol_sha256") == paired["protocol_sha256"],
        "checkpoint protocol SHA-256 differs from the paired plan",
    )
    _require(
        payload.get("manifest", {}).get("sha256") == plan["manifest"]["sha256"],
        "checkpoint manifest SHA-256 differs",
    )
    _require(
        payload.get("manifest", {}).get("canonical_sha256")
        == plan["manifest"]["canonical_sha256"],
        "checkpoint manifest canonical SHA-256 differs",
    )
    _require(
        payload.get("teacher", {}).get("sha256") == plan["teacher"]["sha256"],
        "checkpoint teacher SHA-256 differs",
    )
    _require(
        payload.get("teacher", {}).get("state_key") == plan["teacher"]["state_key"],
        "checkpoint teacher state key differs",
    )
    _require(
        payload.get("coco", {}).get("sha256") == plan["coco"]["sha256"],
        "checkpoint COCO SHA-256 differs",
    )

    recipe = payload.get("recipe")
    _require(isinstance(recipe, Mapping), "checkpoint lacks its recipe")
    _require(
        payload.get("recipe_sha256") == telemetry.canonical_sha256(recipe),
        "checkpoint recipe hash differs from its contents",
    )
    _require(
        recipe.get("plan_sha256") == paired["plan_sha256"],
        "checkpoint recipe names a different paired plan",
    )
    _require(recipe.get("arm") == arm, "checkpoint recipe arm differs")
    _require(
        recipe.get("pcm_enabled") == (arm == "on"),
        "checkpoint recipe PCM flag differs",
    )
    _require(
        recipe.get("choices") == plan["choices_on"],
        "checkpoint recipe choices differ from the frozen on choices",
    )
    _require(
        recipe.get("protocol") == paired["training_protocol"],
        "checkpoint recipe training protocol differs from the paired plan",
    )
    _require(
        recipe.get("initialization") == plan["initialization"],
        "checkpoint recipe initialization differs",
    )
    _require(
        recipe.get("manifest") == plan["paired_plan"]["manifest"],
        "checkpoint recipe manifest differs",
    )
    _require(
        recipe.get("teacher", {}).get("sha256") == plan["teacher"]["sha256"],
        "checkpoint recipe teacher differs",
    )
    _require(
        recipe.get("coco", {}).get("sha256") == plan["coco"]["sha256"],
        "checkpoint recipe COCO differs",
    )
    if expected_teacher_state_sha256 is not None:
        _require(
            recipe.get("teacher_state_sha256") == expected_teacher_state_sha256,
            "checkpoint teacher state hash differs from the live teacher state",
        )

    config = payload.get("config")
    _require(isinstance(config, Mapping), "checkpoint lacks config")
    _require(config.get("arm") == arm, "checkpoint config arm differs")
    _require(config.get("pcm_enabled") == (arm == "on"), "checkpoint config PCM flag differs")
    _require(config.get("device") == "xpu", "checkpoint was not produced on XPU")
    _require(config.get("seed") == paired["seed"], "checkpoint config seed differs")
    _require(config.get("steps") == paired["steps"], "checkpoint config steps differ")
    _require(
        config.get("optimizer") == plan["paired_plan"]["training_protocol"]["optimizer"],
        "checkpoint config optimizer differs from the paired protocol",
    )
    _require(
        config.get("scheduler") == plan["paired_plan"]["training_protocol"]["scheduler"],
        "checkpoint config scheduler differs from the paired protocol",
    )
    _require(
        recipe.get("calibration", {}).get("coefficient")
        == plan["protocol"]["lambda_coefficient"],
        "checkpoint recipe loss coefficient differs from the telemetry protocol",
    )
    recipe_bindings_raw = recipe.get("episode_bindings")
    _require(
        isinstance(recipe_bindings_raw, list),
        "checkpoint recipe lacks its complete episode bindings",
    )
    recipe_bindings = [dict(item) for item in recipe_bindings_raw]
    _require(
        len(recipe_bindings) == int(plan["manifest"]["count"]),
        "checkpoint recipe episode binding count differs from the frozen stream",
    )
    recipe_bindings_sha256 = telemetry.canonical_sha256(recipe_bindings)
    _require(
        recipe.get("episode_bindings_sha256") == recipe_bindings_sha256,
        "checkpoint recipe episode binding digest is inconsistent",
    )
    _require(
        recipe_bindings_sha256 == plan["manifest"]["episode_bindings_sha256"],
        "checkpoint recipe episode bindings differ from the frozen telemetry stream",
    )
    archive_hashes_sha256 = paired_plan_module.archive_mapping_digest(recipe_bindings)
    order_sha256 = paired_plan_module.episode_order_digest(recipe_bindings)
    _require(
        archive_hashes_sha256 == plan["manifest"]["archive_hashes_sha256"],
        "checkpoint recipe archive-hash mapping differs from the frozen manifest",
    )
    _require(
        order_sha256 == plan["manifest"]["order_sha256"],
        "checkpoint recipe episode order differs from the frozen manifest",
    )
    initial_state = recipe.get("initial_state")
    _require(
        isinstance(initial_state, Mapping),
        "checkpoint recipe lacks its frozen initial-state binding",
    )
    initialization = paired["initialization"]
    _require(
        initial_state.get("probe_author_state_sha256")
        == initialization["probe_author_state_sha256"],
        "checkpoint recipe probe author hash is missing or differs",
    )
    _require(
        initial_state.get("probe_pcm_head_sha256")
        == initialization["probe_pcm_head_sha256"],
        "checkpoint recipe probe PCM-head hash is missing or differs",
    )
    if arm == "on":
        _require(
            initial_state.get("probe_pcm_head_match") is True,
            "PCM-on checkpoint recipe lacks a positive probe PCM-head match",
        )

    optimizer = payload.get("optimizer")
    scheduler = payload.get("scheduler")
    rng = payload.get("rng")
    _require(
        isinstance(optimizer, Mapping) and "param_groups" in optimizer,
        "checkpoint optimizer state is incomplete",
    )
    _require(
        isinstance(scheduler, Mapping) and "last_epoch" in scheduler,
        "checkpoint scheduler state is incomplete",
    )
    _require(isinstance(rng, Mapping), "checkpoint RNG state is missing")
    _require_sha(payload.get("rng_digest"), "checkpoint RNG digest")
    _require_sha(sidecar.get("rng_digest"), "checkpoint sidecar RNG digest")

    _require(payload.get("next_episode_index") == step, "checkpoint next episode index differs")
    next_bindings = plan["manifest"]["checkpoint_next_episode_bindings"]
    expected_next = next_bindings.get(str(step))
    _require(isinstance(expected_next, Mapping), "checkpoint lacks an expected next-episode binding")
    _require(
        expected_next.get("index") == step,
        "expected next-episode binding index differs",
    )
    _require(
        payload.get("next_episode_path") == expected_next.get("path"),
        "checkpoint next episode path differs from the frozen manifest stream",
    )
    _require(
        payload.get("next_episode_sha256") == expected_next.get("sha256"),
        "checkpoint next episode SHA-256 differs from the frozen manifest stream",
    )
    counts = payload.get("counts")
    _require(isinstance(counts, Mapping), "checkpoint lacks counts")
    _require(counts.get("steps_completed") == step, "checkpoint completed-step count differs")
    _require(counts.get("optimizer_steps") == step, "checkpoint optimizer-step count differs")
    _require(payload.get("resume_supported") is False, "checkpoint unexpectedly supports resume")
    _require(payload.get("evaluation_started") is False, "checkpoint unexpectedly started evaluation")

    _require(sidecar.get("schema") == telemetry.SIDECAR_SCHEMA, "checkpoint sidecar schema differs")
    _require(sidecar.get("arm") == arm, "checkpoint sidecar arm differs")
    _require(sidecar.get("pcm_enabled") == (arm == "on"), "checkpoint sidecar PCM flag differs")
    _require(sidecar.get("step") == step, "checkpoint sidecar step differs")
    _require(
        sidecar.get("next_episode_index") == payload.get("next_episode_index"),
        "checkpoint sidecar next episode index differs",
    )
    _require(
        sidecar.get("next_episode_path") == payload.get("next_episode_path"),
        "checkpoint sidecar next episode path differs",
    )
    _require(sidecar.get("seed") == paired["seed"], "checkpoint sidecar seed differs")
    _require(
        sidecar.get("source_sha256") == paired["source_sha256"],
        "checkpoint sidecar source SHA-256 differs",
    )
    _require(
        sidecar.get("protocol_sha256") == paired["protocol_sha256"],
        "checkpoint sidecar protocol SHA-256 differs",
    )
    _require(
        sidecar.get("recipe_sha256") == payload.get("recipe_sha256"),
        "checkpoint sidecar recipe SHA-256 differs",
    )
    _require(
        sidecar.get("manifest_sha256") == plan["manifest"]["sha256"],
        "checkpoint sidecar manifest SHA-256 differs",
    )
    _require(
        sidecar.get("manifest_canonical_sha256") == plan["manifest"]["canonical_sha256"],
        "checkpoint sidecar manifest canonical SHA-256 differs",
    )
    _require(
        sidecar.get("teacher_sha256") == plan["teacher"]["sha256"],
        "checkpoint sidecar teacher SHA-256 differs",
    )
    _require(
        sidecar.get("checkpoint_sha256") == checkpoint_sha256,
        "checkpoint sidecar file SHA-256 differs",
    )
    _require(
        sidecar.get("readback_sha256") == checkpoint_sha256,
        "checkpoint sidecar readback SHA-256 differs",
    )
    _require(
        Path(str(sidecar.get("checkpoint_path"))).resolve()
        == Path(checkpoint_path).resolve(),
        "checkpoint sidecar path differs from the loaded path",
    )
    _require(sidecar.get("saved_payload_verified") is True, "checkpoint readback was not verified")
    _require(
        sidecar.get("state_unchanged_while_serializing") is True,
        "checkpoint state changed while serializing",
    )
    _require(
        sidecar.get("counts") == counts,
        "checkpoint sidecar counts differ from the payload",
    )
    _require(
        sidecar.get("rng_digest") == payload.get("rng_digest"),
        "checkpoint sidecar RNG digest differs",
    )
    _require(
        sidecar.get("resume_supported") is False,
        "checkpoint sidecar unexpectedly supports resume",
    )
    _require(
        sidecar.get("evaluation_started") is False,
        "checkpoint sidecar unexpectedly started evaluation",
    )

    verification = payload.get("state_verification")
    _require(isinstance(verification, Mapping), "checkpoint lacks state verification")
    _require(
        verification.get("state_unchanged_while_serializing") is True,
        "checkpoint payload state changed while serializing",
    )
    _require(
        verification.get("state_before_sha256") == verification.get("state_after_sha256"),
        "checkpoint payload state hashes differ before/after serialization",
    )
    model_state = payload.get("model")
    _require(isinstance(model_state, Mapping), "checkpoint lacks model state")
    _require(
        verification.get("model_state_sha256") == _state_sha256(model_state),
        "checkpoint model state hash differs",
    )
    upstream = payload.get("upstream_model")
    _require(isinstance(upstream, Mapping), "checkpoint lacks upstream_model")
    _require(
        verification.get("author_state_sha256") == _state_sha256(upstream),
        "checkpoint author state hash differs",
    )
    pcm_model = payload.get("pcm_model")
    try:
        author_from_model, pcm_from_model = split_model_state(model_state)
    except ValueError as error:
        raise _fatal(
            f"checkpoint model state layout is incompatible: {error}",
            classification="provenance",
            stage="checkpoint",
        ) from error
    _require(
        set(author_from_model) == set(upstream),
        "checkpoint model author keys differ from upstream_model",
    )
    _require(
        _state_sha256(author_from_model) == _state_sha256(upstream),
        "checkpoint model author tensors differ from upstream_model",
    )
    if arm == "off":
        _require(pcm_model is None, "PCM-off checkpoint unexpectedly has pcm_model")
        _require(verification.get("pcm_state_sha256") is None, "PCM-off checkpoint has a PCM hash")
        _require(verification.get("pcm_head_sha256") is None, "PCM-off checkpoint has a PCM head hash")
        _require(not pcm_from_model, "PCM-off checkpoint unexpectedly contains PCM state")
    else:
        _require(isinstance(pcm_model, Mapping), "PCM-on checkpoint lacks pcm_model")
        _require(
            verification.get("pcm_state_sha256") == _state_sha256(pcm_model),
            "checkpoint PCM state hash differs",
        )
        _require_sha(verification.get("pcm_head_sha256"), "checkpoint PCM head hash")
        if step == 0:
            _require(
                verification.get("pcm_head_sha256")
                == initialization["probe_pcm_head_sha256"],
                "step-0 PCM head differs from the frozen probe head binding",
            )
        _require(
            set(pcm_from_model) == set(pcm_model),
            "checkpoint model PCM keys differ from pcm_model",
        )
        _require(
            _state_sha256(pcm_from_model) == _state_sha256(pcm_model),
            "checkpoint model PCM tensors differ from pcm_model",
        )
    for key in (
        "model_state_sha256",
        "author_state_sha256",
        "pcm_state_sha256",
        "pcm_head_sha256",
        "parameter_sha256",
        "buffer_sha256",
    ):
        _require(
            sidecar.get(key) == verification.get(key),
            f"checkpoint sidecar {key} differs from the payload",
        )

    return {
        "status": "loaded",
        "arm": arm,
        "step": step,
        "checkpoint_path": str(Path(checkpoint_path).resolve()),
        "sidecar_path": str(Path(sidecar_path).resolve()),
        "checkpoint_sha256": checkpoint_sha256,
        "sidecar_sha256": sidecar_sha256,
        "model_state_sha256": verification.get("model_state_sha256"),
        "author_state_sha256": verification.get("author_state_sha256"),
        "pcm_state_sha256": verification.get("pcm_state_sha256"),
        "pcm_head_sha256": verification.get("pcm_head_sha256"),
        "parameter_sha256": verification.get("parameter_sha256"),
        "buffer_sha256": verification.get("buffer_sha256"),
        "recipe_sha256": payload.get("recipe_sha256"),
        "recipe_episode_bindings_sha256": recipe_bindings_sha256,
        "archive_hashes_sha256": archive_hashes_sha256,
        "order_sha256": order_sha256,
        "source_sha256": payload.get("source_sha256"),
        "protocol_sha256": payload.get("protocol_sha256"),
        "manifest_sha256": plan["manifest"]["sha256"],
        "manifest_canonical_sha256": plan["manifest"]["canonical_sha256"],
        "teacher_sha256": plan["teacher"]["sha256"],
        "teacher_state_sha256": recipe.get("teacher_state_sha256"),
        "coco_sha256": plan["coco"]["sha256"],
        "seed": int(payload["seed"]),
        "next_episode_index": int(payload["next_episode_index"]),
        "next_episode_path": payload.get("next_episode_path"),
        "next_episode_sha256": payload.get("next_episode_sha256"),
        "counts": dict(counts),
        "rng_digest": payload.get("rng_digest"),
        "saved_payload_verified": True,
        "state_unchanged_while_serializing": True,
    }


def load_checkpoint_files(
    plan: Mapping[str, Any],
    arm: str,
    step: int,
    *,
    expected_teacher_state_sha256: str | None = None,
) -> dict[str, Any]:
    checkpoint, sidecar_path = checkpoint_paths(plan, arm, step)
    base = {
        "arm": arm,
        "step": step,
        "checkpoint_path": str(checkpoint),
        "sidecar_path": str(sidecar_path),
    }
    if not checkpoint.exists() and not sidecar_path.exists():
        return {**base, "status": "missing", "reason": "checkpoint and sidecar are absent"}
    if not checkpoint.exists() or not sidecar_path.exists():
        return {
            **base,
            "status": "missing",
            "reason": "incomplete checkpoint/sidecar pair",
        }
    if checkpoint.is_symlink() or sidecar_path.is_symlink():
        raise _fatal("checkpoint or sidecar is a symlink; refusing", classification="provenance")
    if not checkpoint.is_file() or not sidecar_path.is_file():
        raise _fatal("checkpoint or sidecar is not a regular file", classification="provenance")
    checkpoint_before = _sha256_file(checkpoint)
    sidecar_before = _sha256_file(sidecar_path)
    try:
        sidecar = telemetry.read_json(sidecar_path)
    except Exception as error:
        raise _fatal(
            f"checkpoint sidecar is not valid JSON: {type(error).__name__}: {error}",
            classification="provenance",
            stage="checkpoint",
        ) from error
    try:
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    except Exception as error:
        raise _fatal(
            f"checkpoint could not be loaded with weights_only=True: "
            f"{type(error).__name__}: {error}",
            classification="provenance",
            stage="checkpoint",
        ) from error
    checkpoint_after = _sha256_file(checkpoint)
    sidecar_after = _sha256_file(sidecar_path)
    if checkpoint_before != checkpoint_after:
        raise _fatal(
            "checkpoint file changed while being read; refusing",
            classification="provenance",
            stage="checkpoint",
        )
    if sidecar_before != sidecar_after:
        raise _fatal(
            "checkpoint sidecar changed while being read; refusing",
            classification="provenance",
            stage="checkpoint",
        )
    record = validate_checkpoint_binding(
        payload,
        sidecar,
        plan=plan,
        arm=arm,
        step=step,
        checkpoint_sha256=checkpoint_before,
        sidecar_sha256=sidecar_before,
        checkpoint_path=checkpoint,
        sidecar_path=sidecar_path,
        expected_teacher_state_sha256=expected_teacher_state_sha256,
    )
    return {"status": "loaded", "record": record, "payload": payload}


# --------------------------------------------------------------------------- #
# Case execution                                                              #
# --------------------------------------------------------------------------- #


def _unsupported_record(error: BaseException, phase: str) -> dict[str, Any]:
    classification = training.classify_failure(error)
    return {
        "status": "unsupported",
        "phase": phase,
        "classification": classification,
        "error": {"type": type(error).__name__, "message": str(error)},
    }


def _is_fatal_error(error: BaseException) -> bool:
    """Fail-stop resource, guard and provenance errors, including device OOM.

    Torch XPU/CUDA OOM is a ``RuntimeError`` subclass rather than ``MemoryError``.
    Use the shared training classifier so a real device OOM is never downgraded
    to a per-case ``unsupported`` row and allowed to continue into eval or later
    episodes.  Bare/unrelated ``RuntimeError`` messages do not match.
    """
    if isinstance(error, (TelemetryFatal, StateRestoreError)):
        return True
    if isinstance(error, telemetry.ProvenanceError):
        return True
    oom_type = getattr(torch, "OutOfMemoryError", None)
    if isinstance(oom_type, type) and isinstance(error, oom_type):
        return True
    try:
        classification = training.classify_failure(error)
    except Exception:  # noqa: BLE001 - classification must not mask the failure
        classification = "implementation"
    if classification in ("resource", "guard", "provenance"):
        return True
    fatal_types = (
        training.MemoryStatsError,
        training.BudgetExceededError,
        training.DeadlineExceededError,
        training.SourceIntegrityError,
        training.ProbeInitialStateError,
        MemoryError,
        OSError,
    )
    return isinstance(error, fatal_types)


def _failure_classification(error: BaseException) -> str:
    """Classify with the shared classifier, preserving typed device OOM as resource."""
    oom_type = getattr(torch, "OutOfMemoryError", None)
    if isinstance(oom_type, type) and isinstance(error, oom_type):
        return "resource"
    return training.classify_failure(error)


def _guard_metrics(guard: Any) -> dict[str, int]:
    try:
        return training.require_allocator_metrics(getattr(guard, "last_metrics", None))
    except Exception as error:
        raise _fatal(
            f"allocator peak metrics are unavailable: {type(error).__name__}: {error}",
            classification="guard",
            stage="memory",
        ) from error


def run_case(
    model: nn.Module,
    episode: Mapping[str, Any],
    *,
    arm: str,
    step: int,
    plan: Mapping[str, Any],
    base_state: Mapping[str, torch.Tensor],
    base_state_sha256: str,
    base_modes: Mapping[str, bool],
    base_grads: Mapping[str, torch.Tensor | None],
    checkpoint_record: Mapping[str, Any],
    guard: Any,
    device: str,
    rng_torch_mod: Any,
    require_xpu: bool,
) -> dict[str, Any]:
    """Run one training-mode agreement forward and one eval segmentation forward."""
    episode_index = int(episode["index"])
    episodes_by_index = {int(item["index"]): item for item in plan["episodes"]}
    if episode_index not in episodes_by_index:
        raise _fatal(
            f"episode {episode_index} is not in the frozen telemetry plan",
            classification="provenance",
            stage="episode",
        )
    stream_seed = telemetry.episode_stream_seed(
        int(plan["paired_plan"]["seed"]), episode_index
    )
    rng_before = training.rng_snapshot(
        device, torch_mod=rng_torch_mod, require_xpu=require_xpu
    )
    support = episode["support"]
    query = episode["query"]
    mask = episode["mask"]
    target = episode["target"]
    episode_class_id = int(episode.get("class_id", episodes_by_index[episode_index]["class_id"]))
    if episode_class_id != int(episodes_by_index[episode_index]["class_id"]):
        raise _fatal(
            "loaded episode class metadata differs from the frozen episode record",
            classification="provenance",
            stage="episode",
        )

    if training.full_state_sha256(model) != base_state_sha256:
        raise _fatal("model state differs from the checkpoint base state", classification="state")
    if not training.grads_equal(model, base_grads):
        raise _fatal("parameter gradients differ from the checkpoint base state", classification="state")
    if not modes_equal(model, base_modes):
        raise _fatal("module training modes differ from the checkpoint base state", classification="state")
    used_pcm_sha256 = training.pcm_state_sha256(model)

    agreement: dict[str, Any]
    segmentation: dict[str, Any]
    reasons: list[dict[str, Any]] = []
    restore_records: dict[str, Any] = {}

    try:
        _seed_common_stream(stream_seed, rng_torch_mod)
        set_all_modes(model, True)
        guard("before_agreement_forward", step)
        with torch.enable_grad():
            # CRR is off, so the semantic class id is metadata only.  Passing
            # None keeps every non-mask label out of the model inputs.
            outputs = model(support, query, mask, class_id=None)
        guard("after_agreement_forward", step)
        agreement = _agreement_metrics(
            model,
            outputs,
            target,
            coefficient=float(plan["protocol"]["lambda_coefficient"]),
            stream_seed=stream_seed,
            device=device,
        )
        # Drop the live graph before the state restore and eval forward.
        del outputs
        guard("after_agreement_metrics", step)
    except Exception as error:
        if _is_fatal_error(error):
            raise
        agreement = {
            **_unsupported_record(error, "agreement"),
            "mode": "train",
            "adapted": None,
            "adapted_available": False,
            "raw_eq9": _metric_unavailable("agreement forward did not complete"),
            "stream_seed": int(stream_seed),
            "checkpoint_rng_used": False,
            "labels_used_after_logits": True,
        }
        reasons.append(agreement)
    finally:
        try:
            restore_records["agreement"] = _restore_and_verify(
                model,
                base_state=base_state,
                base_state_sha256=base_state_sha256,
                base_modes=base_modes,
                base_grads=base_grads,
                rng_snapshot=rng_before,
                rng_torch_mod=rng_torch_mod,
            )
        except Exception as error:
            raise _fatal(
                f"agreement state restore failed: {type(error).__name__}: {error}",
                classification="state",
                stage="agreement_restore",
            ) from error

    try:
        _seed_common_stream(stream_seed, rng_torch_mod)
        set_all_modes(model, False)
        guard("before_eval_forward", step)
        with torch.no_grad():
            eval_outputs = model(support, query, mask, class_id=None)
            logits = eval_outputs["logits"] if isinstance(eval_outputs, Mapping) else None
        guard("after_eval_forward", step)
        # Labels are used only here, after the eval logits exist.
        segmentation = _segmentation_metrics(logits, target)
        del eval_outputs, logits
    except Exception as error:
        if _is_fatal_error(error):
            raise
        segmentation = {
            **_unsupported_record(error, "segmentation"),
            "mode": "eval",
            "ce": None,
            "dice": None,
            "labels_used_after_logits": True,
            "target_never_model_input": True,
        }
        reasons.append(segmentation)
    finally:
        try:
            restore_records["segmentation"] = _restore_and_verify(
                model,
                base_state=base_state,
                base_state_sha256=base_state_sha256,
                base_modes=base_modes,
                base_grads=base_grads,
                rng_snapshot=rng_before,
                rng_torch_mod=rng_torch_mod,
            )
        except Exception as error:
            raise _fatal(
                f"evaluation state restore failed: {type(error).__name__}: {error}",
                classification="state",
                stage="eval_restore",
            ) from error

    agreement_ok = agreement.get("status") == "completed"
    segmentation_ok = segmentation.get("status") == "completed"
    if agreement_ok and segmentation_ok:
        status = "completed"
    elif agreement_ok or segmentation_ok:
        status = "partial"
    else:
        status = "unsupported"

    return {
        "schema": CASE_SCHEMA,
        "status": status,
        "arm": arm,
        "step": int(step),
        "episode_index": episode_index,
        "checkpoint": dict(checkpoint_record),
        "episode": {
            key: episodes_by_index[episode_index][key]
            for key in (
                "index",
                "path",
                "resolved_path",
                "manifest_path",
                "bytes",
                "sha256",
                "class_id",
                "support_patient",
                "query_patient",
                "stage",
            )
        },
        "agreement": agreement,
        "segmentation": segmentation,
        "state_restoration": {
            **restore_records,
            "base_full_state_sha256": base_state_sha256,
            "restored_after_agreement": True,
            "restored_after_evaluation": True,
        },
        "stream": {
            "seed": int(stream_seed),
            "policy": (
                "reseed Python/NumPy/torch CPU/XPU from SHA256(seed:role:episode_index); "
                "same stream for both arms; pre-episode snapshot restored"
            ),
            "checkpoint_rng_used": False,
            "paired_arm_equal_stream": True,
        },
        "label_exposure": {
            "episode_class_id_metadata": episode_class_id,
            "class_id_passed_to_model": False,
            "target_passed_to_model": False,
            "support_mask_is_only_label_input": True,
            "target_used_only_after_agreement_logits_for_gradient_diagnostic": True,
            "target_used_only_after_eval_logits_for_ce_and_dice": True,
        },
        "head_state": {
            "off": "frozen-untrained factory role/seed PCM head",
            "on": "learned checkpoint PCM head",
            "arm_value": "frozen-untrained" if arm == "off" else "learned",
            "pcm_state_sha256_used": used_pcm_sha256,
            "checkpoint_pcm_state_sha256": checkpoint_record.get("pcm_state_sha256"),
        },
        "peak_metrics": _guard_metrics(guard),
        "reasons": reasons,
        "no_optimizer_step": True,
        "no_backward": True,
        "no_bank_update": True,
    }


# --------------------------------------------------------------------------- #
# Orchestration                                                               #
# --------------------------------------------------------------------------- #


def _input_integrity(plan: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "schema": INPUT_SCHEMA,
        "plan_sha256": plan["plan_sha256"],
        "source_sha256": plan["source_sha256"],
        "episode_metadata_sha256": plan["episode_metadata_sha256"],
        "paired_plan": plan["paired_plan"],
        "probe_plan": {
            key: plan["probe_plan"][key]
            for key in (
                "path",
                "file_sha256",
                "plan_sha256",
                "source_sha256",
                "episode_metadata_sha256",
                "episode_indices",
            )
        },
        "manifest": plan["manifest"],
        "teacher": plan["teacher"],
        "coco": plan["coco"],
        "checkpoint_layout": plan["checkpoint_layout"],
        "episodes": [
            {
                "index": item["index"],
                "sha256": item["sha256"],
                "bytes": item["bytes"],
                "class_id": item["class_id"],
                "support_patient": item["support_patient"],
                "query_patient": item["query_patient"],
            }
            for item in plan["episodes"]
        ],
        "hash_access": (
            "checkpoint/sidecar and episode archive bytes are hashed before use; "
            "no array decoding occurs before the bound hash checks"
        ),
        "written_before_model_construction": True,
    }


def _source_integrity(plan: Mapping[str, Any], source_check: Callable[[], bool] | None) -> dict[str, Any]:
    if source_check is None:
        return {
            "schema": "pmcr-paired-gt-telemetry-source-integrity-v1",
            "source_sha256": plan["source_sha256"],
            "sources_unchanged": None,
            "reason": "source check not supplied",
        }
    try:
        unchanged = bool(source_check())
    except Exception as error:
        raise _fatal(
            f"source integrity check failed: {type(error).__name__}: {error}",
            classification="provenance",
            stage="source",
        ) from error
    if not unchanged:
        raise _fatal(
            "source hashes changed during telemetry",
            classification="provenance",
            stage="source",
        )
    return {
        "schema": "pmcr-paired-gt-telemetry-source-integrity-v1",
        "source_sha256": plan["source_sha256"],
        "sources_unchanged": True,
    }


def _execution_safety(
    guard: Any,
    plan: Mapping[str, Any],
    extra: Mapping[str, Any] | None = None,
    *,
    strict: bool = True,
) -> dict[str, Any]:
    try:
        metrics = _guard_metrics(guard)
        metrics_error = None
    except Exception as error:
        if strict:
            raise
        metrics = None
        metrics_error = f"{type(error).__name__}: {error}"
    payload = {
        "schema": "pmcr-paired-gt-telemetry-safety-v1",
        "max_bytes": int(plan["execution"]["max_bytes"]),
        "checks": int(getattr(guard, "checks", 0)),
        "last_stage": getattr(guard, "last_stage", None),
        "last_step": getattr(guard, "last_step", None),
        "metrics": metrics,
        "metrics_error": metrics_error,
        "peak_scope": "per-process XPU allocator peaks; not a hard shared-device cap",
        "fallback": "none",
        "retry": "none",
        "repair": "none",
        "empty_cache": False,
    }
    if extra:
        payload.update(dict(extra))
    return payload


def execute_timeline(
    plan: Mapping[str, Any],
    *,
    output: str | Path,
    guard: Any,
    model_factory: Callable[[], nn.Module],
    checkpoint_reader: Callable[[str, int], Mapping[str, Any]],
    episode_loader: Callable[[Mapping[str, Any], str], Mapping[str, Any]],
    device: str = "xpu",
    require_xpu: bool = True,
    rng_torch_mod: Any = torch,
    source_check: Callable[[], bool] | None = None,
    model_metadata: Mapping[str, Any] | None = None,
    reset_peak_memory: Callable[[], Any] | None = None,
) -> dict[str, Any]:
    """Execute all observed matched checkpoints; no retry or resume."""
    telemetry.validate_plan_document(plan)
    if list(plan["timeline"]) != list(TIMELINE):
        raise _fatal("telemetry timeline differs", classification="provenance")
    if list(plan["episode_indices"]) != list(EPISODE_INDICES):
        raise _fatal("telemetry episode indices differ", classification="provenance")
    output_path = Path(output)
    if output_path.exists() or output_path.is_symlink():
        raise FileExistsError(f"refusing to reuse telemetry output directory {output_path}")
    output_path.mkdir(parents=True, exist_ok=False)
    _write_exclusive(output_path / "input-integrity.json", _input_integrity(plan))

    started = time.monotonic()
    frozen_pcm_sha: str | None = None
    frozen_pcm_head_sha: str | None = None
    teacher_author_sha: str | None = None
    rng_process: Mapping[str, Any] | None = None
    checkpoint_status: dict[int, dict[str, Any]] = {}
    cases: list[dict[str, Any]] = []
    head_identity: dict[str, Any] = {
        "initial_pcm_head_sha256": None,
        "initial_pcm_state_sha256": None,
        "on_step0_pcm_head_sha256": None,
        "on_step0_pcm_state_sha256": None,
        "off_step0_author_sha256": None,
        "on_step0_author_sha256": None,
        "same_initial_pcm_head": None,
        "same_initial_pcm_state": None,
        "same_step0_author_state": None,
        "crosscheck": "step-0 checkpoint comparison",
    }
    current: dict[str, Any] = {"step": None, "arm": None, "episode_index": None}
    episodes_by_index = {int(item["index"]): item for item in plan["episodes"]}
    process_rng_restore_record: dict[str, Any] | None = None

    def _restore_process_rng() -> dict[str, Any]:
        nonlocal rng_process
        record: dict[str, Any] = {
            "attempted": rng_process is not None,
            "restored": None,
            "error": None,
        }
        if rng_process is None:
            record["restored"] = True
            return record
        snapshot = rng_process
        try:
            training.rng_restore(snapshot, torch_mod=rng_torch_mod)
            current_rng = training.rng_snapshot(
                device, torch_mod=rng_torch_mod, require_xpu=require_xpu
            )
            if not training.rng_equal(
                snapshot, current_rng, torch_mod=rng_torch_mod
            ):
                raise StateRestoreError("process RNG state differs after restore")
        except Exception as error:  # noqa: BLE001 - record restore failure, do not mask
            record["restored"] = False
            record["error"] = {
                "type": type(error).__name__,
                "message": str(error),
            }
            return record
        rng_process = None
        record["restored"] = True
        return record

    try:
        if source_check is not None and not source_check():
            raise _fatal("source hashes changed before telemetry", classification="provenance")
        if reset_peak_memory is not None:
            reset_peak_memory()
        guard("before_model", 0)
        model = model_factory()
        guard("after_model", 0)
        frozen_pcm = initial_pcm_state(model)
        frozen_pcm_sha = _state_sha256(frozen_pcm)
        frozen_pcm_head_sha = training.pcm_head_sha256(model)
        if frozen_pcm_head_sha is None:
            raise _fatal(
                "telemetry model does not expose the frozen PCM head hash",
                classification="state",
            )
        teacher_author_sha = training.author_state_sha256(model)
        if teacher_author_sha is None:
            raise _fatal(
                "telemetry model does not expose the author state",
                classification="implementation",
            )
        head_identity["initial_pcm_head_sha256"] = frozen_pcm_head_sha
        head_identity["initial_pcm_state_sha256"] = frozen_pcm_sha
        guard("after_initial_head", 0)
        rng_process = training.rng_snapshot(
            device, torch_mod=rng_torch_mod, require_xpu=require_xpu
        )
        for step in plan["timeline"]:
            step = int(step)
            current["step"] = step
            current["arm"] = None
            current["episode_index"] = None
            guard("before_checkpoints", step)
            off_handle = checkpoint_reader("off", step)
            on_handle = checkpoint_reader("on", step)
            off_status = (
                dict(off_handle["record"])
                if off_handle.get("status") == "loaded"
                else dict(off_handle)
            )
            on_status = (
                dict(on_handle["record"])
                if on_handle.get("status") == "loaded"
                else dict(on_handle)
            )
            checkpoint_status[step] = {"off": off_status, "on": on_status}
            if off_handle.get("status") != "loaded" or on_handle.get("status") != "loaded":
                # Both arms are required.  Do not run one arm alone and do not
                # fabricate a paired row.
                continue

            _require(
                off_status.get("recipe_episode_bindings_sha256")
                == on_status.get("recipe_episode_bindings_sha256"),
                "PCM-off and PCM-on recipe episode bindings differ",
            )
            _require(
                off_status.get("archive_hashes_sha256")
                == on_status.get("archive_hashes_sha256"),
                "PCM-off and PCM-on archive-hash bindings differ",
            )
            _require(
                off_status.get("order_sha256") == on_status.get("order_sha256"),
                "PCM-off and PCM-on episode order bindings differ",
            )
            _require(
                off_status.get("next_episode_path") == on_status.get("next_episode_path")
                and off_status.get("next_episode_sha256")
                == on_status.get("next_episode_sha256"),
                "PCM-off and PCM-on next-episode bindings differ",
            )

            if step == 0:
                on_step0_head = _require_sha(
                    on_status.get("pcm_head_sha256"), "PCM-on step-0 PCM head"
                )
                on_step0_state = _require_sha(
                    on_status.get("pcm_state_sha256"), "PCM-on step-0 PCM state"
                )
                off_step0_author = _require_sha(
                    off_status.get("author_state_sha256"),
                    "PCM-off step-0 author state",
                )
                on_step0_author = _require_sha(
                    on_status.get("author_state_sha256"),
                    "PCM-on step-0 author state",
                )
                head_identity.update(
                    {
                        "on_step0_pcm_head_sha256": on_step0_head,
                        "on_step0_pcm_state_sha256": on_step0_state,
                        "off_step0_author_sha256": off_step0_author,
                        "on_step0_author_sha256": on_step0_author,
                        "same_initial_pcm_head": (
                            on_step0_head == frozen_pcm_head_sha
                        ),
                        "same_initial_pcm_state": on_step0_state == frozen_pcm_sha,
                        "same_step0_author_state": (
                            off_step0_author == on_step0_author
                        ),
                    }
                )
                _require(
                    off_step0_author == teacher_author_sha,
                    "PCM-off step-0 author state differs from the frozen teacher",
                )
                _require(
                    on_step0_author == teacher_author_sha,
                    "PCM-on step-0 author state differs from the frozen teacher",
                )
                _require(
                    head_identity["same_step0_author_state"] is True,
                    "PCM-off and PCM-on step-0 author states differ",
                )
                _require(
                    head_identity["same_initial_pcm_head"] is True,
                    "PCM-on step-0 PCM head differs from the frozen probe/factory head",
                )
                _require(
                    head_identity["same_initial_pcm_state"] is True,
                    "PCM-on step-0 PCM state differs from the factory role/seed initial state",
                )

            for arm, handle in (("off", off_handle), ("on", on_handle)):
                current["arm"] = arm
                current["episode_index"] = None
                payload = handle["payload"]
                record = handle["record"]
                if arm == "off":
                    loaded = load_off_state(model, payload, frozen_pcm)
                else:
                    loaded = load_on_state(model, payload)
                _require(
                    loaded["author_state_sha256"] == record["author_state_sha256"],
                    f"{arm} loaded author state differs from the checkpoint",
                )
                if arm == "on":
                    _require(
                        loaded["pcm_state_sha256"] == record["pcm_state_sha256"],
                        "PCM-on loaded PCM state differs from the checkpoint",
                    )
                    _require(
                        loaded["pcm_head_sha256"] == record["pcm_head_sha256"],
                        "PCM-on loaded PCM head differs from the checkpoint",
                    )
                else:
                    _require(
                        loaded["pcm_state_sha256"] == frozen_pcm_sha,
                        "PCM-off loaded PCM head differs from the frozen initial head",
                    )
                    _require(
                        loaded["pcm_head_sha256"] == frozen_pcm_head_sha,
                        "PCM-off loaded PCM head hash differs from the frozen initial head",
                    )
                base_state = _clone_state_cpu(model.state_dict())
                base_state_sha256 = training.state_dict_sha256(base_state)
                base_modes = snapshot_modes(model)
                base_grads = training.snapshot_grads(model)
                guard("after_checkpoint_load", step)
                for episode_index in plan["episode_indices"]:
                    current["episode_index"] = int(episode_index)
                    binding = episodes_by_index[int(episode_index)]
                    loaded_episode = episode_loader(binding, device)
                    if not isinstance(loaded_episode, Mapping):
                        raise _fatal(
                            "episode loader did not return a mapping",
                            classification="implementation",
                            stage="episode",
                        )
                    missing = [
                        key
                        for key in ("support", "query", "mask", "target")
                        if key not in loaded_episode
                    ]
                    if missing:
                        raise _fatal(
                            f"episode loader lacks {missing}",
                            classification="implementation",
                            stage="episode",
                        )
                    loaded_episode = {
                        **dict(loaded_episode),
                        "index": int(episode_index),
                        "class_id": int(binding["class_id"]),
                    }
                    case = run_case(
                        model,
                        loaded_episode,
                        arm=arm,
                        step=step,
                        plan=plan,
                        base_state=base_state,
                        base_state_sha256=base_state_sha256,
                        base_modes=base_modes,
                        base_grads=base_grads,
                        checkpoint_record=record,
                        guard=guard,
                        device=device,
                        rng_torch_mod=rng_torch_mod,
                        require_xpu=require_xpu,
                    )
                    cases.append(case)
                    case_path = (
                        output_path
                        / "cases"
                        / f"step-{step:04d}"
                        / f"{arm}-episode-{int(episode_index):04d}.json"
                    )
                    _write_exclusive(case_path, case)
                    guard("after_case", step)
                if training.full_state_sha256(model) != base_state_sha256:
                    raise _fatal(
                        f"{arm} model state changed after its episode block",
                        classification="state",
                        stage="after_arm",
                    )
                if not training.grads_equal(model, base_grads):
                    raise _fatal(
                        f"{arm} gradients changed after its episode block",
                        classification="state",
                        stage="after_arm",
                    )
                if not modes_equal(model, base_modes):
                    raise _fatal(
                        f"{arm} module modes changed after its episode block",
                        classification="state",
                        stage="after_arm",
                    )
            if source_check is not None and not source_check():
                raise _fatal(
                    "source hashes changed during telemetry", classification="provenance"
                )
            guard("after_step", step)

        if source_check is not None and not source_check():
            raise _fatal(
                "source hashes changed before the telemetry summary",
                classification="provenance",
            )
        process_rng_restore_record = _restore_process_rng()
        if process_rng_restore_record.get("restored") is not True:
            restore_error = process_rng_restore_record.get("error") or {}
            raise _fatal(
                "process RNG restore failed: "
                f"{restore_error.get('type')}: {restore_error.get('message')}",
                classification="state",
                stage="process_rng_restore",
            )
        summary = telemetry.summarize_timeline(
            plan,
            checkpoint_status=checkpoint_status,
            cases=cases,
            initial_pcm_sha256=frozen_pcm_sha,
            initial_pcm_head_sha256=frozen_pcm_head_sha,
        )
        summary["head_identity"] = head_identity
        summary["model_metadata"] = dict(model_metadata or {})
        summary["execution"] = {
            "elapsed_seconds": float(time.monotonic() - started),
            "cases_written": len(cases),
            "checkpoints_observed": [
                step
                for step in plan["timeline"]
                if checkpoint_status.get(step, {}).get("off", {}).get("status") == "loaded"
                and checkpoint_status.get(step, {}).get("on", {}).get("status") == "loaded"
            ],
            "checkpoints_unobserved": [
                step
                for step in plan["timeline"]
                if not (
                    checkpoint_status.get(step, {}).get("off", {}).get("status") == "loaded"
                    and checkpoint_status.get(step, {}).get("on", {}).get("status") == "loaded"
                )
            ],
            "retry": False,
            "resume": False,
            "repair": False,
            "no_selection": True,
        }
        source_record = _source_integrity(plan, source_check)
        safety_record = _execution_safety(
            guard, plan, {"model": dict(model_metadata or {})}
        )
        # Publish the successful summary last, after every required safety and
        # process-RNG check has completed.
        _write_exclusive(output_path / "source-integrity.json", source_record)
        _write_exclusive(output_path / "execution-safety.json", safety_record)
        _write_exclusive(output_path / "summary.json", summary)
        return summary
    except BaseException as error:
        root_error = error
        seen_causes: set[int] = set()
        while True:
            cause = getattr(root_error, "__cause__", None)
            if cause is None or id(cause) in seen_causes:
                break
            seen_causes.add(id(cause))
            root_error = cause
        original_error = {
            "type": type(root_error).__name__,
            "message": str(root_error),
        }
        if root_error is not error:
            original_error["caught_type"] = type(error).__name__
            original_error["caught_message"] = str(error)
        if isinstance(error, TelemetryFatal):
            fatal = error
            classification = fatal.classification
        elif isinstance(error, (StateRestoreError, telemetry.ProvenanceError)):
            fatal = _fatal(
                str(error),
                classification=(
                    "state" if isinstance(error, StateRestoreError) else "provenance"
                ),
            )
            classification = fatal.classification
        elif _is_fatal_error(error):
            fatal = _fatal(
                f"{type(error).__name__}: {error}",
                classification=_failure_classification(error),
            )
            classification = fatal.classification
        else:
            fatal = _fatal(
                f"{type(error).__name__}: {error}",
                classification=_failure_classification(error),
            )
            classification = fatal.classification
        if process_rng_restore_record is None:
            process_rng_restore_record = _restore_process_rng()
        failure = {
            "schema": FAILURE_SCHEMA,
            "status": "failed",
            "classification": classification,
            "error": original_error,
            "fatal_error": {
                "type": type(fatal).__name__,
                "message": str(fatal),
                "classification": fatal.classification,
                "stage": fatal.stage,
            },
            "stage": fatal.stage,
            "last_case": dict(current),
            "plan_sha256": plan.get("plan_sha256"),
            "source_sha256": plan.get("source_sha256"),
            "episode_metadata_sha256": plan.get("episode_metadata_sha256"),
            "cases_completed": len(cases),
            "process_rng_restore": dict(process_rng_restore_record),
            "retry_performed": False,
            "resume_supported": False,
            "repair_performed": False,
            "selection_performed": False,
            "heldout_data": False,
            "evaluation_started": False,
            "training_performed": False,
            "elapsed_seconds": float(time.monotonic() - started),
        }

        def _write_best_effort(path: str | Path, payload: Mapping[str, Any]) -> None:
            try:
                _write_exclusive(path, payload)
            except Exception:  # noqa: BLE001, S110 - independent failure artifacts
                pass

        _write_best_effort(output_path / "failure.json", failure)
        try:
            source_record = _source_integrity(plan, source_check)
        except Exception as source_error:  # noqa: BLE001 - record, do not mask
            source_record = {
                "schema": "pmcr-paired-gt-telemetry-source-integrity-v1",
                "source_sha256": plan.get("source_sha256"),
                "sources_unchanged": False,
                "error": {
                    "type": type(source_error).__name__,
                    "message": str(source_error),
                },
            }
        _write_best_effort(output_path / "source-integrity.json", source_record)
        try:
            safety_record = _execution_safety(
                guard, plan, {"failure": failure}, strict=False
            )
        except Exception as safety_error:  # noqa: BLE001 - record, do not mask
            safety_record = {
                "schema": "pmcr-paired-gt-telemetry-safety-v1",
                "metrics": None,
                "metrics_error": (
                    f"{type(safety_error).__name__}: {safety_error}"
                ),
                "fallback": "none",
                "retry": "none",
                "repair": "none",
                "empty_cache": False,
            }
        _write_best_effort(output_path / "execution-safety.json", safety_record)
        try:
            partial = telemetry.summarize_timeline(
                plan,
                checkpoint_status=checkpoint_status,
                cases=cases,
                initial_pcm_sha256=frozen_pcm_sha,
                initial_pcm_head_sha256=frozen_pcm_head_sha,
            )
            partial["status"] = "failed"
            partial["failure"] = failure
            partial["head_identity"] = head_identity
            _write_best_effort(output_path / "summary.json", partial)
        except Exception:  # noqa: BLE001, S110 - summary is best effort on failure
            pass
        raise fatal from error


# --------------------------------------------------------------------------- #
# Production wrappers                                                         #
# --------------------------------------------------------------------------- #


def build_production_model(plan: Mapping[str, Any]) -> tuple[nn.Module, dict[str, Any], str]:
    paired = plan["paired_plan"]
    training_protocol = paired["training_protocol"]
    protocol_values = dict(training_protocol["protocol"])
    protocol_values.pop("execution_protocol", None)
    protocol = training.ExecutionProtocol(**protocol_values)
    choices = dict(paired["choices_on"])
    model = training.build_model(
        choices,
        protocol,
        pcm_enabled=True,
        crr_enabled=False,
        stage="gt",
        coco_weights=plan["coco"]["path"],
        coco_sha256=plan["coco"]["sha256"],
        teacher=plan["teacher"]["path"],
        teacher_sha256=plan["teacher"]["sha256"],
        teacher_state_key=plan["teacher"]["state_key"],
        initialization_seed=int(paired["seed"]),
    )
    precision_record = training.install_precision_policy(
        model, protocol_values, choices
    )
    expected_teacher = training.teacher_state_sha256(
        plan["teacher"]["path"],
        plan["teacher"]["sha256"],
        plan["teacher"]["state_key"],
    )
    actual_teacher = training.author_state_sha256(model)
    if actual_teacher != expected_teacher:
        raise _fatal(
            "built author state does not equal the live teacher upstream_model state",
            classification="provenance",
            stage="model",
        )
    probe_initial_state = training.verify_probe_initial_state(
        model, paired, pcm_enabled=True
    )
    model.to("xpu")
    model_record = {
        **precision_record,
        "precision_policy": precision_record,
        "probe_initial_state": probe_initial_state,
        "teacher_state_sha256": expected_teacher,
    }
    return model, model_record, expected_teacher


def production_episode_loader(
    binding: Mapping[str, Any], device: str
) -> dict[str, Any]:
    support, query, mask, target = training.load_episode_tensors(binding, device)
    return {
        "support": support,
        "query": query,
        "mask": mask,
        "target": target,
        "class_id": int(binding["class_id"]),
    }


def _production_source_check(plan: Mapping[str, Any]) -> Callable[[], bool]:
    def check() -> bool:
        if telemetry.source_hashes() != plan["sources"]:
            return False
        live_paired_sources = paired_plan_module.source_hashes()
        return (
            paired_plan_module.source_manifest_sha256(live_paired_sources)
            == plan["paired_plan"]["source_sha256"]
        )
    return check


def main_execute(
    plan: Mapping[str, Any],
    *,
    output: str | Path,
    deadline_utc: str,
) -> int:
    if not hasattr(torch, "xpu") or not torch.xpu.is_available():
        raise SystemExit("XPU is explicitly required for offline telemetry; no CPU fallback")
    telemetry.validate_plan_document(plan)
    output_path = Path(output)
    if output_path.exists() or output_path.is_symlink():
        raise FileExistsError(f"refusing to reuse telemetry output directory {output_path}")
    off_run = Path(plan["checkpoint_layout"]["off_run"])
    on_run = Path(plan["checkpoint_layout"]["on_run"])
    for name, path in (("off", off_run), ("on", on_run)):
        if not path.is_dir():
            raise SystemExit(f"required {name} training run directory is missing: {path}")
    guard = training.ExecutionGuard(
        deadline_utc, max_bytes=int(plan["execution"]["max_bytes"])
    )
    if guard.seconds_remaining() <= 0.0:
        raise training.DeadlineExceededError(
            f"wall deadline {guard.wall_deadline_utc.isoformat()} is exhausted "
            "before the output directory is created"
        )
    guard("before_telemetry", 0)
    guard("before_model_build", 0)
    expected_teacher_holder: dict[str, str] = {}
    model_metadata: dict[str, Any] = {
        "device": "xpu",
        "teacher_state_sha256": None,
        "initial_pcm_head_sha256": None,
        "initial_pcm_state_sha256": None,
        "precision_policy": None,
        "probe_initial_state": None,
        "off_head_state": "frozen-untrained factory role/seed PCM head",
        "on_head_state": "learned checkpoint PCM head",
        "head_state_caveat": plan["head_state_caveat"],
    }

    def model_factory() -> nn.Module:
        model, model_record, built_teacher = build_production_model(plan)
        expected_teacher_holder["value"] = built_teacher
        initial = initial_pcm_state(model)
        model_metadata.update(
            {
                "teacher_state_sha256": built_teacher,
                "initial_pcm_head_sha256": training.pcm_head_sha256(model),
                "initial_pcm_state_sha256": _state_sha256(initial),
                "precision_policy": model_record.get("precision_policy"),
                "probe_initial_state": model_record.get("probe_initial_state"),
            }
        )
        return model

    def checkpoint_reader(arm: str, step: int) -> Mapping[str, Any]:
        expected_teacher = expected_teacher_holder.get("value")
        if expected_teacher is None:
            raise _fatal(
                "checkpoint requested before the built teacher state was bound",
                classification="provenance",
                stage="model",
            )
        return load_checkpoint_files(
            plan,
            arm,
            step,
            expected_teacher_state_sha256=expected_teacher,
        )

    summary = execute_timeline(
        plan,
        output=output,
        guard=guard,
        model_factory=model_factory,
        checkpoint_reader=checkpoint_reader,
        episode_loader=production_episode_loader,
        device="xpu",
        require_xpu=True,
        rng_torch_mod=torch,
        source_check=_production_source_check(plan),
        model_metadata=model_metadata,
        reset_peak_memory=torch.xpu.reset_peak_memory_stats,
    )
    return 0 if summary.get("status") == "completed" else 1
