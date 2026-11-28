"""Zero-update, separately selectable preflight for real training episode 54.

The real path is XPU-only and uses the frozen source-bound teacher, episode,
PCM-on candidate, adapted loss and probe PrecisionPolicy.  It performs a full
forward, computes the adapted total (always with raw Eq.9 computed by the
existing wrapper), and obtains ``torch.autograd.grad``.  It never creates an
optimizer, never updates bank memory, and restores model/BN/RNG/gradient state
even on fatal failure.

The core function is dependency-injected so the focused CPU test file can use a
tiny synthetic model and synthetic episode tensors.  That is a test fixture, not
a substitute for the real XPU preflight.
"""
from __future__ import annotations

import contextlib
import math
import random
import sys
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import training
from torch import nn

from equation_pmcr.safety import ExecutionGuard

PLAN_SCHEMA = "pmcr-paired-gt-plan-v1"
PREFLIGHT_SCHEMA = "pmcr-paired-gt-preflight-v1"
PREFLIGHT_FAILURE_SCHEMA = "pmcr-paired-gt-preflight-failure-v1"
MAX_BYTES = 4 * 1024**3
STATE_RESTORE_KEYS = (
    "model_state_restored",
    "training_mode_restored",
    "rng_restored",
    "grads_restored",
)
STRUCTURAL_ZERO_UPDATE_BASIS = (
    "structural: this path constructs no optimizer and calls no optimizer.step "
    "or bank update; the zero is not independent mutation-counter evidence"
)
INPUT_DOMAIN_REJECTION_SITES = frozenset(
    {
        ("equation_pmcr.losses", "_validate_one_hot"),
        ("equation_pmcr.model", "_class_id_from"),
        ("equation_pmcr.model", "_refined_query"),
        ("equation_pmcr.model", "_validate_mask"),
        ("equation_pmcr.pcm", "_check_2d"),
        ("equation_pmcr.pcm", "_check_feature"),
        ("equation_pmcr.pcm", "validate_unit_mass"),
        ("equation_pmcr.transport", "_validate_cost_and_plan"),
        ("equation_pmcr.transport", "_validate_marginal"),
    }
)


class PreflightAborted(RuntimeError):
    """A fatal preflight failure with a complete record; no retry is performed."""

    def __init__(self, record: Mapping[str, Any]):
        super().__init__(record.get("error", {}).get("message", "preflight aborted"))
        self.record = dict(record)


class PreflightInputDomainRejection(ValueError):
    """An expected input/domain rejection from an existing validated component."""


class PreflightPlanExpectationMismatch(RuntimeError):
    """A frozen-plan bound expectation differs from the observed episode."""


def _state_sha(state: Mapping[str, Any]) -> str:
    return training.state_dict_sha256(state)


def _clone_state_cpu(
    state: Mapping[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Snapshot state on CPU with its original dtype, never as a second XPU copy."""
    snapshot: dict[str, torch.Tensor] = {}
    for name, value in state.items():
        if not torch.is_tensor(value):
            raise TypeError(f"state entry {name!r} is not a tensor")
        cloned = value.detach().cpu().clone()
        if cloned.dtype != value.dtype:
            raise RuntimeError(
                f"CPU state snapshot changed dtype for {name!r}: "
                f"{value.dtype} -> {cloned.dtype}"
            )
        snapshot[name] = cloned
    return snapshot


def _state_restored(record: Mapping[str, Any]) -> bool:
    """Derive restoration status from the recorded checks, never from ``status``."""
    state = record.get("state")
    if not isinstance(state, Mapping):
        return False
    if state.get("restore_failed") is True or state.get("restore_errors"):
        return False
    return all(state.get(key) is True for key in STATE_RESTORE_KEYS)


def _preflight_assertions(record: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "optimizer_created": False,
        "optimizer_step_called": False,
        "bank_updated": False,
        "bank_update_called": False,
        "training_budget_consumed": 0,
        "state_restored": _state_restored(record),
        "zero_update_basis": STRUCTURAL_ZERO_UPDATE_BASIS,
    }


def _structural_update_record() -> dict[str, Any]:
    return {
        "optimizer_constructed": False,
        "optimizer_step_calls": 0,
        "bank_update_calls": 0,
        "basis": STRUCTURAL_ZERO_UPDATE_BASIS,
    }


def _memory_accounting_record() -> dict[str, Any]:
    """Describe snapshot and graph choices that affect preflight peak memory."""
    return {
        "state_snapshot": "detached CPU clones of parameters and buffers; original dtype",
        "state_snapshot_on_xpu": False,
        "retained_graph": True,
        "dual_autograd": True,
        "autograd_grad_calls": 2,
        "peak_may_exceed_real_training": True,
        "equivalence_claimed": False,
        "note": (
            "The preflight retains the forward graph across the adapted-loss "
            "connectivity gradient and then calls autograd again for the total "
            "(dual autograd), so its XPU peak may exceed a real training step. "
            "Parameters and buffers are snapshotted as detached CPU clones to "
            "avoid a full XPU state clone, but preflight memory is not claimed "
            "equivalent to training."
        ),
    }


def _exception_frames(error: BaseException) -> list[tuple[str, str]]:
    frames: list[tuple[str, str]] = []
    trace = error.__traceback__
    while trace is not None:
        code = trace.tb_frame.f_code
        frames.append((str(trace.tb_frame.f_globals.get("__name__", "")), code.co_name))
        trace = trace.tb_next
    return frames


def _is_raw_eq9_wrapper_rejection(error: BaseException) -> bool:
    """Recognise the exact raw Eq.9 scalar contract by provenance and name."""
    if not isinstance(error, ValueError):
        return False
    if str(error) != "pcm.loss_be loss must be finite and floating":
        return False
    return any(
        module == "equation_pmcr.model" and name == "_scalar_loss"
        for module, name in _exception_frames(error)
    )


def _translate_forward_error(error: BaseException) -> BaseException:
    if _is_raw_eq9_wrapper_rejection(error):
        return training.RawEq9WrapperLimit(
            "the existing PCM wrapper failed closed on a non-finite raw "
            f"Eq.9 scalar: {error}; this is a wrapper limitation, not "
            "evidence that the adapted objective failed"
        )
    typed = (
        training.PrecisionPolicyInputError,
        training.CastBackToleranceError,
        training.SolverPlanError,
    )
    frames = _exception_frames(error)
    if (
        isinstance(error, ValueError)
        and not isinstance(error, typed)
        and frames
        and frames[-1] in INPUT_DOMAIN_REJECTION_SITES
    ):
        return PreflightInputDomainRejection(str(error))
    return error


def _classify_failure(
    error: BaseException,
    *,
    precision_metrics: Mapping[str, Any] | None = None,
) -> str:
    if isinstance(error, PreflightPlanExpectationMismatch):
        return "plan_expectation"
    if isinstance(error, PreflightInputDomainRejection):
        return "input_domain"
    return training.classify_failure(error, precision_metrics=precision_metrics)


def _error_record(
    error: BaseException,
    precision_metrics: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Record typed error details without letting diagnostics mask the failure."""
    record: dict[str, Any] = {
        "type": type(error).__name__,
        "message": str(error),
    }
    if isinstance(error, training.PrecisionPolicyInputError):
        record["code"] = getattr(error, "code", None)
        record["marginal"] = getattr(error, "marginal", None)
    if precision_metrics is not None:
        try:
            record["precision_policy_metrics"] = training._json_safe(
                dict(precision_metrics)
            )
        except Exception as caught:  # noqa: BLE001 - diagnostics must not mask failure
            record["precision_policy_metrics"] = {
                "available": False,
                "error": f"{type(caught).__name__}: {caught}",
            }
    return record


def _probe_initial_state(
    model: Any,
    plan_doc: Mapping[str, Any],
) -> dict[str, Any] | None:
    """Apply the verified plan's probe binding before any XPU transfer/forward.

    A verified plan always carries the initialization binding.  The ``None``
    branch only keeps synthetic wrapper fixtures that substitute an unverified
    plan document usable; it is never reached for a plan accepted by
    ``verify_plan_document``.  A plan-shaped document that omits the binding is
    still rejected by the training helper rather than silently skipped.
    """
    if (
        not isinstance(plan_doc.get("initialization"), Mapping)
        and plan_doc.get("schema") is None
    ):
        return None
    return training.verify_probe_initial_state(model, plan_doc, pcm_enabled=True)


def _validated_deadline_utc(value: str) -> datetime:
    """Validate the launch deadline with stdlib parsing before any output path is used."""
    if not isinstance(value, str):
        raise TypeError(f"deadline_utc must be an ISO-8601 string, got {value!r}")
    text = value.strip()
    if text.endswith(("Z", "z")):
        text = text[:-1] + "+00:00"
    try:
        moment = datetime.fromisoformat(text)
    except ValueError as error:
        raise ValueError(
            f"deadline_utc must be an ISO-8601 datetime, got {value!r}"
        ) from error
    if moment.tzinfo is None or moment.utcoffset() is None:
        raise ValueError(f"deadline_utc must be timezone-aware UTC, got {value!r}")
    moment = moment.astimezone(UTC)
    if moment <= datetime.now(UTC):
        raise ValueError(f"deadline_utc is already exhausted: {value!r}")
    return moment


def _expected_positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def _changed_state_entries(
    before: Mapping[str, torch.Tensor], after: Mapping[str, torch.Tensor]
) -> list[str]:
    changed = []
    for name in sorted(before):
        left = before[name].detach().cpu()
        right = after[name].detach().cpu()
        if left.dtype != right.dtype or not torch.equal(left, right):
            changed.append(name)
    return changed


def _parameter_groups(
    model: nn.Module,
) -> tuple[list[tuple[str, nn.Parameter]], list[tuple[str, nn.Parameter]]]:
    encoder: list[tuple[str, nn.Parameter]] = []
    pcm: list[tuple[str, nn.Parameter]] = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if name.startswith(training.PCM_PREFIX):
            pcm.append((name, parameter))
        elif name.startswith("few_shot_seg.encoder.") and not name.startswith(
            training.CRR_PREFIX
        ):
            encoder.append((name, parameter))
    return encoder, pcm


def _connectivity_group(
    named_grads: Sequence[tuple[str, torch.Tensor | None]],
) -> dict[str, Any]:
    missing = [name for name, grad in named_grads if grad is None]
    return {
        "parameters": len(named_grads),
        "connected": len(named_grads) - len(missing),
        "missing": missing,
    }


def _grad_norm(grads: Sequence[torch.Tensor | None]) -> float | None:
    used = [grad for grad in grads if grad is not None]
    if not used:
        return None
    total = torch.zeros((), dtype=torch.float64)
    for grad in used:
        total = total + grad.detach().to(device="cpu", dtype=torch.float64).square().sum()
    value = float(total.sqrt().item())
    return value if math.isfinite(value) else None


def _guard_record(guard: Any) -> dict[str, Any]:
    return {
        "available": guard is not None,
        "checks": int(getattr(guard, "checks", 0)),
        "last_stage": getattr(guard, "last_stage", None),
        "last_step": getattr(guard, "last_step", None),
        "max_bytes": getattr(guard, "max_bytes", None),
        "metrics": getattr(guard, "last_metrics", None),
    }


def run_preflight_core(
    model: nn.Module,
    episode: Mapping[str, Any],
    *,
    guard: Any,
    coefficient: float,
    seed: int,
    device: str | torch.device = "cpu",
    torch_mod: Any = torch,
    require_xpu_rng: bool = False,
    require_latent_one: bool = True,
    expected_latent_foreground_pixels: int | None = None,
    expected_rank: int | None = None,
    adapted_loss_fn: Callable[[Mapping[str, Any]], torch.Tensor] = training.adapted_pcm.adapted_pcm_loss,
    segmentation_fn: Callable[..., torch.Tensor] = training.categorical_mean_ce,
) -> dict[str, Any]:
    """Run one zero-update preflight and restore state on every exit path."""
    latent_expected = (
        1 if require_latent_one else None
    ) if expected_latent_foreground_pixels is None else _expected_positive_int(
        expected_latent_foreground_pixels, "expected_latent_foreground_pixels"
    )
    rank_expected = (
        1 if require_latent_one else None
    ) if expected_rank is None else _expected_positive_int(expected_rank, "expected_rank")
    support = episode["support"]
    query = episode["query"]
    mask = episode["mask"]
    target = episode["target"]
    class_id = int(episode["class_id"])
    support_mask_positive = int((mask > 0).sum().item())
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not parameters:
        raise ValueError("preflight model has no trainable parameters")

    was_training = bool(model.training)
    training_flags_before = {
        name: bool(module.training) for name, module in model.named_modules()
    }
    state_before = _clone_state_cpu(model.state_dict())
    state_sha_before = _state_sha(state_before)
    grads_before = training.snapshot_grads(model)
    rng_before = training.rng_snapshot(
        device, torch_mod=torch_mod, require_xpu=require_xpu_rng
    )
    state_changed: list[str] = []
    error: BaseException | None = None
    record: dict[str, Any] = {
        "schema": PREFLIGHT_SCHEMA,
        "status": "failed",
        "seed": int(seed),
        "episode_index": int(episode.get("index", -1)),
        "episode_path": episode.get("path"),
        "episode_sha256": episode.get("sha256"),
        "class_id": class_id,
        "support_patient": episode.get("support_patient"),
        "query_patient": episode.get("query_patient"),
        "counts": {
            "optimizer_updates": 0,
            "bank_updates": 0,
            "forwards": 0,
            "autograd_grad_calls": 0,
        },
        "updates": _structural_update_record(),
        "retry_performed": False,
        "memory_accounting": _memory_accounting_record(),
        "expected": {
            "latent_foreground_pixels": latent_expected,
            "rank": rank_expected,
        },
        "observed": {
            "support_mask_positive_pixels": support_mask_positive,
            "support_mask_positive_pixels_basis": (
                "original episode support mask entries > 0"
            ),
            "support_mask_positive_pixels_is_plan_bound": False,
        },
        "state": {
            "trained_before": was_training,
            "snapshot_device": "cpu",
            "snapshot_detached": True,
            "snapshot_dtype_preserved": True,
            "snapshot_allocates_on_xpu": False,
            "restore_method": "model.load_state_dict(strict=True) from CPU snapshot",
            "state_sha256_before": state_sha_before,
            "rng_digest_before": training.rng_digest(rng_before),
            "gradients_untouched_before_restore": False,
            "changed_buffer_entries_before_restore": [],
            "model_state_restored": False,
            "training_mode_restored": False,
            "rng_restored": False,
            "grads_restored": False,
        },
    }
    try:
        model.train()
        if guard is not None:
            guard("before_preflight_forward", 1)
        with torch_mod.enable_grad():
            try:
                outputs = model(support, query, mask, class_id=class_id)
            except ValueError as error:
                translated = _translate_forward_error(error)
                if translated is error:
                    raise
                raise translated from error
        record["counts"]["forwards"] = 1
        if guard is not None:
            guard("after_preflight_forward", 1)
        if not isinstance(outputs, Mapping) or "logits" not in outputs:
            raise ValueError("preflight model did not return a logits mapping")
        logits = outputs["logits"]
        if not torch.is_tensor(logits):
            raise TypeError("preflight logits must be a tensor")
        if logits.ndim != 4:
            raise ValueError("preflight logits must be [N,C,H,W]")
        if not bool(torch.isfinite(logits).all()):
            raise training.NonFiniteError("preflight logits are non-finite")
        pcm = outputs.get("pcm")
        if not isinstance(pcm, Mapping):
            raise TypeError("preflight PCM-on forward lacks the PCM mapping")
        training.validate_pcm_forward(outputs, arm="on")
        features = outputs.get("features")
        if not isinstance(features, Mapping) or "latent_mask" not in features:
            raise ValueError("preflight output lacks the latent support mask")
        latent_mask = features["latent_mask"]
        if not torch.is_tensor(latent_mask):
            raise TypeError("latent mask is not a tensor")
        latent_foreground = int(latent_mask.sum().item())
        diagnostics = pcm.get("diagnostics")
        if not isinstance(diagnostics, Mapping):
            raise TypeError("preflight PCM output lacks diagnostics")
        rank = diagnostics.get("rank")
        projected_latent_support_foreground = diagnostics.get(
            "support_foreground_pixels"
        )
        record["observed"].update(
            {
                "latent_foreground_pixels": latent_foreground,
                "rank": rank,
                "projected_latent_support_foreground_pixels": (
                    projected_latent_support_foreground
                ),
                "projected_latent_support_foreground_source": (
                    "PCM diagnostics.support_foreground_pixels"
                ),
                "projected_latent_support_foreground_is_raw_support_mask": False,
                "projected_latent_support_foreground_definition": (
                    "support pixels selected by the projected latent mask; not "
                    "the original support-mask positive-pixel count"
                ),
                "logits_shape": list(logits.shape),
            }
        )
        if latent_expected is not None and latent_foreground != latent_expected:
            raise PreflightPlanExpectationMismatch(
                f"preflight episode latent foreground count is {latent_foreground}, "
                f"expected {latent_expected} from the frozen plan"
            )
        if rank_expected is not None and rank != rank_expected:
            raise PreflightPlanExpectationMismatch(
                f"preflight episode rank is {rank!r}, expected {rank_expected} "
                "from the frozen plan"
            )
        if (
            latent_expected == 1
            and rank_expected == 1
            and projected_latent_support_foreground != 1
        ):
            raise PreflightPlanExpectationMismatch(
                "preflight projected latent support foreground count is "
                f"{projected_latent_support_foreground!r}, expected 1 from the "
                "plan-derived latent-one check"
            )
        raw_eq9 = pcm.get("loss_be")
        if not torch.is_tensor(raw_eq9) or raw_eq9.numel() != 1:
            raise ValueError("preflight PCM output lacks scalar raw Eq.9")
        if not bool(torch.isfinite(raw_eq9)):
            raise training.RawEq9WrapperLimit(
                "raw Eq.9 overflowed in the existing wrapper; fail-closed wrapper "
                "limitation, not necessarily a failure of the adapted objective"
            )
        probabilities = logits.softmax(dim=1).permute(0, 2, 3, 1)
        target_onehot = training.one_hot_target(target, logits.shape[1], ignore_index=255)
        segmentation = segmentation_fn(probabilities, target_onehot)
        adapted = adapted_loss_fn(pcm)
        if not bool(torch.isfinite(segmentation)):
            raise training.NonFiniteError("preflight segmentation loss is non-finite")
        if not bool(torch.isfinite(adapted)):
            raise training.NonFiniteError("preflight adapted loss is non-finite")
        encoder_parameters, pcm_parameters = _parameter_groups(model)
        if not encoder_parameters:
            raise RuntimeError(
                "preflight model has no shared-encoder trainable parameters"
            )
        if not pcm_parameters:
            raise RuntimeError("preflight model has no PCM-head trainable parameters")
        if not bool(getattr(adapted, "requires_grad", False)) or adapted.grad_fn is None:
            raise RuntimeError(
                "preflight adapted loss has no autograd graph; segmentation "
                "connectivity cannot substitute for adapted-loss connectivity"
            )
        connectivity_parameters = encoder_parameters + pcm_parameters
        if guard is not None:
            guard("before_preflight_adapted_grad", 1)
        connectivity_grads = torch_mod.autograd.grad(
            adapted,
            [parameter for _, parameter in connectivity_parameters],
            retain_graph=True,
            allow_unused=True,
            create_graph=False,
        )
        if guard is not None:
            guard("after_preflight_adapted_grad", 1)
        record["counts"]["autograd_grad_calls"] = 1
        split = len(encoder_parameters)
        encoder_pairs = [
            (name, grad)
            for (name, _), grad in zip(
                encoder_parameters, connectivity_grads[:split], strict=True
            )
        ]
        pcm_pairs = [
            (name, grad)
            for (name, _), grad in zip(
                pcm_parameters, connectivity_grads[split:], strict=True
            )
        ]
        for name, grad in encoder_pairs + pcm_pairs:
            if grad is not None and not bool(torch.isfinite(grad).all()):
                raise training.NonFiniteError(
                    f"preflight adapted gradient for {name} is non-finite"
                )
        encoder_connectivity = _connectivity_group(encoder_pairs)
        pcm_connectivity = _connectivity_group(pcm_pairs)
        record["adapted_connectivity"] = {
            "shared_encoder": encoder_connectivity,
            "pcm_head": pcm_connectivity,
            "shared_encoder_connected": encoder_connectivity["connected"],
            "pcm_head_connected": pcm_connectivity["connected"],
            "zero_gradient_is_allowed": True,
            "basis": (
                "non-None entries of torch.autograd.grad(adapted, ...); "
                "gradient magnitude is not used as connectivity evidence"
            ),
            "zero_value_note": (
                "an exactly-zero normalized adapted loss, including rank 1, "
                "does not imply that the operands' absolute masses are zero"
            ),
        }
        if encoder_connectivity["connected"] == 0:
            raise RuntimeError(
                "preflight adapted loss is not connected to any shared-encoder "
                "parameter"
            )
        if pcm_connectivity["connected"] == 0:
            raise RuntimeError(
                "preflight adapted loss is not connected to any PCM-head parameter"
            )
        del connectivity_grads, encoder_pairs, pcm_pairs, connectivity_parameters
        total = segmentation + float(coefficient) * adapted
        if not bool(torch.isfinite(total)):
            raise training.NonFiniteError("preflight combined total is non-finite")
        record["losses"] = {
            "segmentation": float(segmentation.detach().cpu().item()),
            "adapted": float(adapted.detach().cpu().item()),
            "coefficient": float(coefficient),
            "total": float(total.detach().cpu().item()),
            "raw_eq9": float(raw_eq9.detach().cpu().item()),
            "raw_eq9_is_paper_eq9": True,
            "formula": "segmentation + coefficient * adapted",
        }
        if guard is not None:
            guard("before_preflight_grad", 1)
        grads = torch_mod.autograd.grad(
            total,
            parameters,
            retain_graph=False,
            allow_unused=True,
            create_graph=False,
        )
        record["counts"]["autograd_grad_calls"] += 1
        if guard is not None:
            guard("after_preflight_grad", 1)
        used_parameters = sum(1 for grad in grads if grad is not None)
        if used_parameters == 0:
            raise RuntimeError("preflight autograd.grad produced no gradients")
        for index, grad in enumerate(grads):
            if grad is not None and not bool(torch.isfinite(grad).all()):
                raise training.NonFiniteError(
                    f"preflight gradient {index} is non-finite"
                )
        norm = _grad_norm(grads)
        if norm is None:
            raise training.NonFiniteError("preflight gradient norm is non-finite")
        record["gradients"] = {
            "requested_parameters": len(parameters),
            "used_parameters": used_parameters,
            "norm": norm,
            "norm_scope": (
                "all trainable parameters (shared encoder, classifier and PCM head); "
                "not the encoder-only calibration gradient norm"
            ),
            "finite": True,
        }
        record["status"] = "completed"
    except BaseException as caught:  # noqa: BLE001 - terminal preflight failure is recorded
        error = caught
        precision_metrics = training.precision_policy_metrics(model)
        record["status"] = "failed"
        record["classification"] = _classify_failure(
            caught, precision_metrics=precision_metrics
        )
        record["error"] = _error_record(caught, precision_metrics)
    finally:
        restore_errors: list[str] = []
        restore_ok = {key: False for key in STATE_RESTORE_KEYS}
        try:
            current_state = model.state_dict()
            state_changed = _changed_state_entries(state_before, current_state)
            record["state"]["changed_buffer_entries_before_restore"] = state_changed
        except Exception as caught:  # noqa: BLE001 - restoration errors are collected, not hidden
            restore_errors.append(f"state observation: {type(caught).__name__}: {caught}")
        try:
            record["state"]["gradients_untouched_before_restore"] = training.grads_equal(
                model, grads_before
            )
        except Exception as caught:  # noqa: BLE001 - restoration errors are collected, not hidden
            restore_errors.append(
                f"gradient observation: {type(caught).__name__}: {caught}"
            )
        try:
            model.load_state_dict(state_before, strict=True)
            restore_ok["model_state_restored"] = True
        except Exception as caught:  # noqa: BLE001 - restoration errors are collected, not hidden
            restore_errors.append(f"model state restore: {type(caught).__name__}: {caught}")
        try:
            model.train(was_training)
            for name, module in model.named_modules():
                flag = training_flags_before.get(name)
                if flag is not None:
                    module.train(flag)
            restore_ok["training_mode_restored"] = True
        except Exception as caught:  # noqa: BLE001 - restoration errors are collected, not hidden
            restore_errors.append(f"training-mode restore: {type(caught).__name__}: {caught}")
        try:
            training.restore_grads(model, grads_before)
            restore_ok["grads_restored"] = True
        except Exception as caught:  # noqa: BLE001 - restoration errors are collected, not hidden
            restore_errors.append(f"gradient restore: {type(caught).__name__}: {caught}")
        try:
            training.rng_restore(
                rng_before, torch_mod=torch_mod
            )
            restore_ok["rng_restored"] = True
        except Exception as caught:  # noqa: BLE001 - restoration errors are collected, not hidden
            restore_errors.append(f"RNG restore: {type(caught).__name__}: {caught}")

        state_after = None
        try:
            state_after = _state_sha(model.state_dict())
        except Exception as caught:  # noqa: BLE001 - restoration errors are collected, not hidden
            restore_errors.append(f"state verification: {type(caught).__name__}: {caught}")
        rng_after = None
        try:
            rng_after = training.rng_snapshot(
                device, torch_mod=torch_mod, require_xpu=require_xpu_rng
            )
        except Exception as caught:  # noqa: BLE001 - restoration errors are collected, not hidden
            restore_errors.append(f"RNG verification: {type(caught).__name__}: {caught}")
        rng_digest_after = None
        rng_now_equal = False
        if rng_after is not None:
            try:
                rng_digest_after = training.rng_digest(rng_after)
            except Exception as caught:  # noqa: BLE001 - restoration errors are collected, not hidden
                restore_errors.append(
                    f"RNG digest verification: {type(caught).__name__}: {caught}"
                )
            try:
                rng_now_equal = training.rng_equal(
                    rng_before, rng_after, torch_mod=torch_mod
                )
            except Exception as caught:  # noqa: BLE001 - restoration errors are collected, not hidden
                restore_errors.append(
                    f"RNG equality verification: {type(caught).__name__}: {caught}"
                )
                rng_now_equal = False
        training_mode_mismatches: list[str] | None = None
        try:
            training_flags_after = {
                name: bool(module.training) for name, module in model.named_modules()
            }
            training_mode_mismatches = [
                name
                for name, flag in training_flags_before.items()
                if training_flags_after.get(name) != flag
            ]
        except Exception as caught:  # noqa: BLE001 - restoration errors are collected, not hidden
            restore_errors.append(
                f"training-mode verification: {type(caught).__name__}: {caught}"
            )
        try:
            grads_now_equal = training.grads_equal(model, grads_before)
        except Exception as caught:  # noqa: BLE001 - restoration errors are collected, not hidden
            restore_errors.append(
                f"gradient verification: {type(caught).__name__}: {caught}"
            )
            grads_now_equal = False

        record["state"].update(
            {
                "state_sha256_after": state_after,
                "rng_digest_after": rng_digest_after,
                "training_mode_mismatches": training_mode_mismatches,
                "model_state_restored": bool(
                    restore_ok["model_state_restored"]
                    and state_after is not None
                    and state_after == state_sha_before
                ),
                "training_mode_restored": bool(
                    restore_ok["training_mode_restored"]
                    and training_mode_mismatches == []
                ),
                "rng_restored": bool(
                    restore_ok["rng_restored"]
                    and rng_after is not None
                    and rng_now_equal
                ),
                "grads_restored": bool(
                    restore_ok["grads_restored"] and grads_now_equal
                ),
            }
        )
        if restore_errors:
            record["state"]["restore_errors"] = restore_errors
        restored = _state_restored(record)
        record["state"]["restore_failed"] = not restored
        if not restored:
            record["status"] = "failed"
            if record.get("classification") is None:
                record["classification"] = "state_restore"
            else:
                record["secondary_classification"] = "state_restore"
            if error is None:
                error = RuntimeError("preflight state restoration failed")
                record["error"] = {
                    "type": type(error).__name__,
                    "message": str(error),
                }
        record["guard"] = _guard_record(guard)
        record["updates"] = _structural_update_record()
        record["counts"]["optimizer_updates"] = 0
        record["counts"]["bank_updates"] = 0
    if error is not None:
        raise PreflightAborted(record) from error
    return record


def _preflight_failure_record(
    *,
    error: BaseException,
    episode: Mapping[str, Any] | None,
    guard: Any,
    source_sha256: str,
    protocol_sha256: str,
    precision_metrics: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "schema": PREFLIGHT_FAILURE_SCHEMA,
        "status": "failed",
        "classification": _classify_failure(
            error, precision_metrics=precision_metrics
        ),
        "error": _error_record(error, precision_metrics),
        "episode": None if episode is None else dict(episode),
        "counts": {
            "optimizer_updates": 0,
            "bank_updates": 0,
            "forwards": 0,
            "autograd_grad_calls": 0,
        },
        "updates": _structural_update_record(),
        "memory_accounting": _memory_accounting_record(),
        "source_sha256": source_sha256,
        "protocol_sha256": protocol_sha256,
        "guard": _guard_record(guard),
        "retry_performed": False,
        "resume_supported": False,
        "evaluation_started": False,
    }


def execute_preflight(
    plan_doc: Mapping[str, Any],
    output: str | Path,
    *,
    deadline_utc: str,
    manifest_sha256: str,
    manifest_canonical_sha256: str,
    seed: int,
    require_xpu: bool = True,
) -> dict[str, Any]:
    """Run the real zero-update XPU preflight for episode 54."""
    deadline_moment = _validated_deadline_utc(deadline_utc)
    plan_mod = training.load_sibling_module("paired_gt_plan", "plan.py")
    plan_mod.verify_plan_document(plan_doc)
    if manifest_sha256 != plan_doc["manifest"]["sha256"]:
        raise ValueError("--manifest-sha256 differs from the frozen plan")
    if manifest_canonical_sha256 != plan_doc["manifest"]["canonical_sha256"]:
        raise ValueError("--manifest-canonical-sha256 differs from the frozen plan")
    if seed != plan_doc["seed"]:
        raise ValueError("requested seed differs from the frozen plan")
    max_bytes = int(plan_doc["safety"]["max_bytes"])
    if max_bytes != MAX_BYTES:
        raise ValueError("frozen safety budget is not the required 4 GiB")
    if require_xpu and (not hasattr(torch, "xpu") or not torch.xpu.is_available()):
        raise RuntimeError("XPU is explicitly required; no CPU fallback is permitted")

    manifest_path = Path(plan_doc["manifest"]["path"])
    manifest, _ = plan_mod.load_manifest(
        manifest_path,
        expected_sha256=manifest_sha256,
        expected_canonical_sha256=manifest_canonical_sha256,
    )
    bindings = plan_mod.bind_episode_records(
        manifest, steps=int(plan_doc["preflight"]["episode_index"]) + 1
    )
    binding = bindings[int(plan_doc["preflight"]["episode_index"])]
    episode: dict[str, Any] = dict(binding)
    frozen_preflight = plan_doc["preflight"]
    expected_latent = _expected_positive_int(
        frozen_preflight["expected_latent_foreground_pixels"],
        "preflight.expected_latent_foreground_pixels",
    )
    expected_rank = _expected_positive_int(
        frozen_preflight["expected_rank"], "preflight.expected_rank"
    )
    plan_mod.verify_archive_files([binding])
    output_path = Path(output)
    if output_path.exists() or output_path.is_symlink():
        raise FileExistsError(f"refusing to reuse preflight output directory {output_path}")
    deadline_moment = _validated_deadline_utc(deadline_utc)
    output_path.mkdir(parents=True, exist_ok=False)
    source_sha = str(plan_doc["source_sha256"])
    protocol_sha = str(plan_doc["protocol_sha256"])
    guard = None
    model = None
    preflight_record = None
    try:
        torch.xpu.reset_peak_memory_stats()
        guard = ExecutionGuard(deadline_moment, max_bytes=max_bytes)
        guard("before_preflight_model", 1)
        protocol_values = dict(plan_doc["protocol"]["protocol"])
        protocol_values.pop("execution_protocol", None)
        from equation_pmcr.protocol import ExecutionProtocol

        protocol = ExecutionProtocol(**protocol_values)
        choices = dict(plan_doc["choices_on"])
        model = training.build_model(
            choices,
            protocol,
            pcm_enabled=True,
            crr_enabled=False,
            stage="gt",
            coco_weights=plan_doc["coco"]["path"],
            coco_sha256=plan_doc["coco"]["sha256"],
            teacher=plan_doc["teacher"]["path"],
            teacher_sha256=plan_doc["teacher"]["sha256"],
            teacher_state_key=plan_doc["teacher"]["state_key"],
            initialization_seed=int(plan_doc["seed"]),
        )
        precision_record = training.install_precision_policy(model, protocol_values, choices)
        probe_state = _probe_initial_state(model, plan_doc)
        expected_teacher = training.teacher_state_sha256(
            plan_doc["teacher"]["path"],
            plan_doc["teacher"]["sha256"],
            plan_doc["teacher"]["state_key"],
        )
        actual_teacher = (
            probe_state["author_state_sha256"]
            if probe_state is not None
            else training.author_state_sha256(model)
        )
        if actual_teacher != expected_teacher:
            raise RuntimeError("loaded author state does not equal the teacher upstream_model state")
        model.to("xpu")
        guard("after_preflight_model", 1)
        initial_state = {
            "model_state_sha256": training.full_state_sha256(model),
            "author_state_sha256": actual_teacher,
            "pcm_state_sha256": training.pcm_state_sha256(model),
            "pcm_head_sha256": (
                probe_state["pcm_head_sha256"]
                if probe_state is not None
                else training.pcm_head_sha256(model)
            ),
            "parameter_sha256": training.parameter_sha256(model),
            "buffer_sha256": training.buffer_sha256(model),
        }
        if probe_state is not None:
            initial_state.update(
                {
                    "probe_author_state_sha256": probe_state[
                        "probe_author_state_sha256"
                    ],
                    "probe_pcm_head_sha256": probe_state[
                        "probe_pcm_head_sha256"
                    ],
                    "probe_author_match": probe_state["probe_author_match"],
                    "probe_pcm_head_match": probe_state["probe_pcm_head_match"],
                    "preflight_trusted_alone": probe_state[
                        "preflight_trusted_alone"
                    ],
                }
            )
        support, query, mask, target = training.load_episode_tensors(binding, "xpu")
        episode.update(
            {
                "support": support,
                "query": query,
                "mask": mask,
                "target": target,
                "class_id": int(binding["class_id"]),
            }
        )
        random.seed(int(seed))
        np.random.seed(int(seed))
        torch.manual_seed(int(seed))
        torch.xpu.manual_seed_all(int(seed))
        record = run_preflight_core(
            model,
            episode,
            guard=guard,
            coefficient=float(plan_doc["calibration"]["coefficient"]),
            seed=int(seed),
            device="xpu",
            require_xpu_rng=True,
            expected_latent_foreground_pixels=expected_latent,
            expected_rank=expected_rank,
        )
        record["source_sha256"] = source_sha
        record["protocol_sha256"] = protocol_sha
        record["plan_sha256"] = plan_doc["plan_sha256"]
        record["environment"] = {
            "python": sys.version.split()[0],
            "numpy": str(np.__version__),
            "torch": str(torch.__version__),
        }
        record["initial_state"] = initial_state
        record["manifest"] = plan_doc["manifest"]
        record["coco"] = plan_doc["coco"]
        record["assertions"] = _preflight_assertions(record)
        record["updates"] = _structural_update_record()
        record["teacher"] = {
            **plan_doc["teacher"],
            "state_sha256": expected_teacher,
        }
        record["precision_policy"] = precision_record
        record["guard"] = _guard_record(guard)
        record["retry_performed"] = False
        record["resume_supported"] = False
        record["evaluation_started"] = False
        preflight_record = dict(record)
        sources_unchanged = plan_mod.source_hashes() == plan_doc["sources"]
        training.write_json_once(
            output_path / "source-integrity.json",
            {
                "source_sha256_before": source_sha,
                "source_sha256_after": plan_mod.source_manifest_sha256(plan_mod.source_hashes()),
                "sources_unchanged": sources_unchanged,
                "upstream_unchanged": plan_doc["upstream"] == plan_mod.audit_upstream(),
            },
        )
        if not sources_unchanged:
            raise training.SourceIntegrityError("source hashes changed during preflight")
        record["safety"] = {
            "schema": "pmcr-paired-gt-safety-v1",
            "max_bytes": max_bytes,
            "checks": getattr(guard, "checks", 0),
            "last_stage": getattr(guard, "last_stage", None),
            "last_step": getattr(guard, "last_step", None),
            "metrics": training.require_allocator_metrics(getattr(guard, "last_metrics", None)),
            "peak_scope": "per-process XPU allocator peaks; not a hard shared-device cap",
            "preflight_memory_accounting": _memory_accounting_record(),
        }
        training.write_json_once(
            output_path / "execution-safety.json",
            {**record["safety"], "arm": "preflight"},
        )
        training.write_json_exclusive(output_path / "preflight.json", record)
        return record
    except BaseException as error:
        if isinstance(error, PreflightAborted):
            record = dict(error.record)
            record["source_sha256"] = source_sha
            record["protocol_sha256"] = protocol_sha
            record["plan_sha256"] = plan_doc["plan_sha256"]
            record["manifest"] = plan_doc["manifest"]
            record["coco"] = plan_doc["coco"]
            record["assertions"] = _preflight_assertions(record)
            record["updates"] = _structural_update_record()
            if "initial_state" in locals():
                record["initial_state"] = initial_state
            record["teacher"] = plan_doc["teacher"]
            record["guard"] = _guard_record(guard)
            record["retry_performed"] = False
            record["resume_supported"] = False
            record["evaluation_started"] = False
        else:
            precision_metrics = training.precision_policy_metrics(model)
            if preflight_record is not None:
                record = dict(preflight_record)
                record["status"] = "failed"
                record["classification"] = _classify_failure(
                    error, precision_metrics=precision_metrics
                )
                record["error"] = _error_record(error, precision_metrics)
            else:
                record = _preflight_failure_record(
                    error=error,
                    episode=None if episode is None else {key: value for key, value in episode.items() if key not in ("support", "query", "mask", "target")},
                    guard=guard,
                    source_sha256=source_sha,
                    protocol_sha256=protocol_sha,
                    precision_metrics=precision_metrics,
                )
            record["source_sha256"] = source_sha
            record["protocol_sha256"] = protocol_sha
            record["plan_sha256"] = plan_doc["plan_sha256"]
            record["manifest"] = plan_doc["manifest"]
            record["coco"] = plan_doc["coco"]
            record["teacher"] = plan_doc["teacher"]
            record["assertions"] = _preflight_assertions(record)
            record["updates"] = _structural_update_record()
            record["retry_performed"] = False
            record["resume_supported"] = False
            record["evaluation_started"] = False
            if "initial_state" in locals():
                record["initial_state"] = initial_state
        with contextlib.suppress(Exception):
            training.write_json_once(
                output_path / "source-integrity.json",
                {
                    "source_sha256_before": source_sha,
                    "source_sha256_after": plan_mod.source_manifest_sha256(plan_mod.source_hashes()),
                    "sources_unchanged": plan_mod.source_hashes() == plan_doc["sources"],
                    "upstream_unchanged": plan_doc["upstream"] == plan_mod.audit_upstream(),
                },
            )
        training.write_json_once(output_path / "failure.json", record)
        training.write_json_once(output_path / "preflight.json", record)
        # failure.json and preflight.json above are the durable failure records.
        # The auxiliary allocator snapshot is best effort: its own write error
        # must never replace or hide the original preflight failure.
        with contextlib.suppress(Exception):
            training.write_json_once(
                output_path / "execution-safety.json",
                {
                    "schema": "pmcr-paired-gt-safety-v1",
                    "arm": "preflight",
                    "max_bytes": max_bytes,
                    "checks": getattr(guard, "checks", 0),
                    "last_stage": getattr(guard, "last_stage", None),
                    "last_step": getattr(guard, "last_step", None),
                    "metrics": getattr(guard, "last_metrics", None),
                    "peak_scope": "per-process XPU allocator peaks; not a hard shared-device cap",
                    "preflight_memory_accounting": _memory_accounting_record(),
                    "failure": record.get("classification"),
                },
            )
        raise
