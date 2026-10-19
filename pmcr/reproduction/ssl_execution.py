"""Opt-in strict SSL execution policy, checkpoint identity and canonical weighted CE.

The supervised PMCR profile (:mod:`pmcr.reproduction.execution`) owns its own
policy names and must stay untouched by SSL training.  This module owns the
separate SSL policy ``strict-deterministic-ssl-weighted-ignore-ce-v1``, its
metadata, the scoped runtime checks and the verified weighted/ignored
categorical objective used by the strict branch.

Verified operator
-----------------
``composite_binary_cross_entropy`` and its four input validators below are copied
verbatim from the independently CPU-verified operator candidate
``R/diagnostic-ssl-composite-ce-v1/binary_ce.py`` (12 mathematical CPU tests,
three probe-harness controls, native strict-XPU forward/gradient validation with
float64-oracle relative errors ``7.20e-8``/``6.83e-8``).
``tests/test_ssl_execution.py`` binds the copies back to that source with an AST
regression.

Scope
-----
Legacy execution stays unrecorded with respect to process-global flags and keeps
the native ``F.cross_entropy`` call sites and the existing checkpoint payload
shape.  Strict execution is opt-in, is never an author-equivalence or bitwise
cross-mode claim, and only changes *which implementation* performs the same
declared objective: weighted query cross-entropy with weights ``(0.05, 1.0)``
and the reference prototype-alignment cross-entropy that ignores label ``255``.
Query weights, the selected-target weight denominator, the per-shot alignment
coefficient, the ignore index and the skip-empty-shot rule are preserved exactly.
"""
from __future__ import annotations

import math
from contextlib import contextmanager

import torch
from torch.nn import functional as F

from .execution import (
    STRICT_EXECUTION_POLICY as _GT_STRICT_EXECUTION_POLICY,
    execution_context as _execution_context,
    require_execution_policy as _require_gt_execution_policy,
)

__all__ = [
    "LEGACY_SSL_EXECUTION_POLICY",
    "STRICT_SSL_EXECUTION_POLICY",
    "SSL_COMPOSITE_CE",
    "SSL_EXECUTION_POLICIES",
    "validate_ssl_execution_policy",
    "ssl_execution_policy_metadata",
    "ssl_execution_context",
    "require_ssl_execution_policy",
    "configure_ssl_model",
    "validate_ssl_checkpoint_execution_policy",
    "validate_ssl_scheduler_state",
    "ssl_cross_entropy",
]

#: Default SSL policy: no flags are recorded and the native CE call sites stay.
LEGACY_SSL_EXECUTION_POLICY = "legacy-unrecorded-flags-v1"
#: Opt-in strict SSL policy; separate from the supervised PMCR policy enum.
STRICT_SSL_EXECUTION_POLICY = "strict-deterministic-ssl-weighted-ignore-ce-v1"
#: CE implementation selected by the strict SSL policy.
SSL_COMPOSITE_CE = "composite-weighted-ignore255-ce-v1"
SSL_EXECUTION_POLICIES = (LEGACY_SSL_EXECUTION_POLICY, STRICT_SSL_EXECUTION_POLICY)

#: CE implementation recorded by the legacy policy and the model default.
NATIVE_CE_IMPLEMENTATION = "native"
#: ``model_recipe`` kind recorded by strict SSL checkpoints.
SSL_MODEL_RECIPE_KIND = "ssl-alpnet-reference-v1"
SSL_EXECUTION_PRECISION = "float32-float64-no-autocast"
#: Reference query class weights (background, foreground).
SSL_QUERY_WEIGHTS = (0.05, 1.0)
#: Reference alignment ignore index (the documented reference 255).
SSL_ALIGNMENT_IGNORE_INDEX = 255
SSL_ALIGNMENT_REDUCTION = "mean-over-valid-targets-per-shot"
#: Reference SGD/StepLR policy validated before a strict restore.
SSL_SCHEDULER_STEP_SIZE = 1000
SSL_SCHEDULER_GAMMA = 0.95
SSL_OPTIMIZER_INITIAL_LR = 0.001
SSL_OPTIMIZER_MOMENTUM = 0.9
SSL_OPTIMIZER_WEIGHT_DECAY = 0.0005


# -- verified weighted/ignored operator (verbatim copy, do not edit) ---------

_SUPPORTED_DTYPES = (torch.float32, torch.float64)
_IGNORE_INDEX = 255


def _validate_logits(logits: object) -> None:
    if not isinstance(logits, torch.Tensor):
        raise TypeError(f"logits must be a torch.Tensor, got {type(logits).__name__}")
    if not torch.is_floating_point(logits):
        raise TypeError(f"logits must be floating point, got {logits.dtype}")
    try:
        autocast_enabled = torch.is_autocast_enabled(logits.device.type)
    except RuntimeError:
        # Device types without an autocast dispatcher are treated as disabled.
        autocast_enabled = False
    if autocast_enabled:
        raise ValueError("composite CE is not valid under autocast on the logits device")
    if logits.dtype not in _SUPPORTED_DTYPES:
        raise TypeError(f"composite CE supports float32/float64 only, got {logits.dtype}")
    if logits.ndim != 4:
        raise ValueError(f"logits must be [N,2,H,W], got shape {tuple(logits.shape)}")
    if logits.shape[1] != 2:
        raise ValueError(f"binary composite CE requires C=2, got C={logits.shape[1]}")
    if logits.numel() == 0:
        raise ValueError("composite CE rejects empty logits")
    if not bool(torch.isfinite(logits).all()):
        raise ValueError("logits contains non-finite values")


def _validate_ignore_index(ignore_index: object) -> None:
    if ignore_index is None:
        return
    if isinstance(ignore_index, bool) or not isinstance(ignore_index, int):
        raise TypeError("ignore_index must be an int or None")
    if ignore_index != _IGNORE_INDEX:
        raise ValueError(f"only ignore_index={_IGNORE_INDEX} is supported")


def _validate_target(target: object, logits: torch.Tensor, ignore_index: int | None) -> torch.Tensor:
    if not isinstance(target, torch.Tensor):
        raise TypeError(f"target must be a torch.Tensor, got {type(target).__name__}")
    if target.dtype != torch.long:
        raise TypeError(f"target must be int64, got {target.dtype}")
    if target.ndim != 3:
        raise ValueError(f"target must be [N,H,W], got shape {tuple(target.shape)}")
    expected = (logits.shape[0], logits.shape[2], logits.shape[3])
    if tuple(target.shape) != expected:
        raise ValueError(f"target shape {tuple(target.shape)} does not match logits {expected}")
    if target.device != logits.device:
        raise ValueError("composite CE logits and target must share a device")
    if ignore_index is None:
        if not bool(((target == 0) | (target == 1)).all()):
            raise ValueError("target must contain only 0/1 when ignore_index is None")
        return torch.ones_like(target, dtype=torch.bool)
    if not bool(((target == 0) | (target == 1) | (target == ignore_index)).all()):
        raise ValueError(f"target must contain only 0/1/{ignore_index}")
    valid = target != ignore_index
    if not bool(valid.any()):
        raise ValueError("composite CE rejects an all-ignored target")
    return valid


def _validate_weight(weight: object, logits: torch.Tensor) -> torch.Tensor | None:
    if weight is None:
        return None
    if not isinstance(weight, torch.Tensor):
        raise TypeError(f"weight must be a torch.Tensor or None, got {type(weight).__name__}")
    if weight.dtype not in _SUPPORTED_DTYPES:
        raise TypeError(f"weight supports float32/float64 only, got {weight.dtype}")
    if weight.dtype != logits.dtype:
        raise TypeError("weight dtype must match the logits dtype")
    if weight.ndim != 1 or weight.numel() != 2:
        raise ValueError(f"weight must be a two-element 1D tensor, got shape {tuple(weight.shape)}")
    if weight.device != logits.device:
        raise ValueError("composite CE logits and weight must share a device")
    if weight.requires_grad:
        raise ValueError("weight must be a constant tensor that does not require grad")
    if not bool(torch.isfinite(weight).all()):
        raise ValueError("weight must be finite")
    if not bool((weight > 0).all()):
        raise ValueError("weight must be strictly positive")
    return weight


def composite_binary_cross_entropy(logits: torch.Tensor, target: torch.Tensor,
                                   weight: torch.Tensor | None = None,
                                   ignore_index: int | None = None) -> torch.Tensor:
    """Return the canonical mean categorical objective for two-class segmentation.

    ``logits`` is ``[N,2,H,W]`` float32/float64, ``target`` is ``[N,H,W]`` int64
    on the same device and contains ``0``/``1`` plus, only when
    ``ignore_index=255`` is explicit, ``255``.  ``weight`` is an optional
    two-element constant tensor with the logits dtype and device; both entries
    must be finite and strictly positive.  Ignored pixels contribute exactly
    zero to the value and exactly zero gradient, and at least one valid target
    is required (an all-ignored target is rejected instead of returning zero or
    NaN).
    """
    _validate_logits(logits)
    _validate_ignore_index(ignore_index)
    valid = _validate_target(target, logits, ignore_index)
    weight = _validate_weight(weight, logits)

    log_probabilities = F.log_softmax(logits, dim=1)
    selected = torch.where(target == 0, log_probabilities[:, 0], log_probabilities[:, 1])
    zero = log_probabilities.new_zeros(())
    selected = torch.where(valid, selected, zero)

    if weight is None:
        denominator = valid.sum().to(logits.dtype)
        if not bool(denominator > 0):
            raise ValueError("composite CE denominator must be positive")
        return -selected.sum() / denominator

    selected_weights = torch.where(target == 0, weight[0], weight[1])
    selected_weights = torch.where(valid, selected_weights, selected_weights.new_zeros(()))
    denominator = selected_weights.sum()
    if not bool(denominator > 0):
        raise ValueError("composite CE denominator must be positive")
    return -(selected * selected_weights).sum() / denominator


# -- policy names, metadata and scoped runtime checks ------------------------


def validate_ssl_execution_policy(name: str) -> str:
    if name not in SSL_EXECUTION_POLICIES:
        raise ValueError(f"unsupported SSL execution policy {name!r}")
    return name


def ssl_execution_policy_metadata(name: str) -> dict:
    """Return the exact, JSON-serializable execution identity of an SSL policy."""
    validate_ssl_execution_policy(name)
    if name == LEGACY_SSL_EXECUTION_POLICY:
        return {"name": name, "ce_implementation": NATIVE_CE_IMPLEMENTATION}
    return {
        "name": name,
        "ce_implementation": SSL_COMPOSITE_CE,
        "deterministic_algorithms": True,
        "warn_only": False,
        "precision": SSL_EXECUTION_PRECISION,
        "query_weights": list(SSL_QUERY_WEIGHTS),
        "alignment_ignore_index": SSL_ALIGNMENT_IGNORE_INDEX,
        "alignment_reduction": SSL_ALIGNMENT_REDUCTION,
    }


def require_ssl_execution_policy(name: str, device=None) -> None:
    """Verify the low-level physical flags under the SSL policy's own metadata."""
    validate_ssl_execution_policy(name)
    if name == LEGACY_SSL_EXECUTION_POLICY:
        return
    _require_gt_execution_policy(_GT_STRICT_EXECUTION_POLICY, device)


@contextmanager
def ssl_execution_context(name: str):
    """Scope the opt-in strict flags; direct controllers verify rather than switch them."""
    validate_ssl_execution_policy(name)
    if name == LEGACY_SSL_EXECUTION_POLICY:
        yield
        return
    with _execution_context(_GT_STRICT_EXECUTION_POLICY):
        yield


def configure_ssl_model(model, name: str):
    """Set the model's non-parameter CE-implementation attribute for a policy."""
    if not isinstance(model, torch.nn.Module):
        raise TypeError(f"configure_ssl_model requires a torch nn.Module, got {type(model).__name__}")
    metadata = ssl_execution_policy_metadata(name)
    model.ssl_ce_implementation = metadata["ce_implementation"]
    return model


def validate_ssl_checkpoint_execution_policy(payload: dict, name: str) -> None:
    """Validate all SSL execution identities without changing tensors or flags."""
    validate_ssl_execution_policy(name)
    if not isinstance(payload, dict):
        raise ValueError("SSL checkpoint payload is not a mapping")
    saved = payload.get("config")
    if not isinstance(saved, dict):
        raise ValueError("checkpoint is missing its run configuration")
    saved_policy = saved.get("execution_policy", LEGACY_SSL_EXECUTION_POLICY)
    if saved_policy != name:
        raise ValueError(
            f"checkpoint SSL execution policy {saved_policy!r} differs from this run's {name!r}"
        )
    recipe = payload.get("model_recipe")
    if name == STRICT_SSL_EXECUTION_POLICY:
        expected = ssl_execution_policy_metadata(name)
        if payload.get("execution_policy") != expected:
            raise ValueError("strict SSL execution-policy metadata is missing or different")
        if recipe != {"kind": SSL_MODEL_RECIPE_KIND, "execution_policy": expected}:
            raise ValueError("strict SSL checkpoint model recipe is missing or different")
    elif "execution_policy" in payload or (isinstance(recipe, dict) and "execution_policy" in recipe):
        raise ValueError("legacy SSL execution cannot consume strict execution metadata")


def validate_ssl_model_state(payload: dict, model) -> None:
    """Reject low-precision or mismatched strict checkpoint model tensors before load."""
    saved = payload.get("model")
    current = model.state_dict()
    if not isinstance(saved, dict) or set(saved) != set(current):
        raise ValueError("strict SSL checkpoint model state schema differs")
    for key, tensor in saved.items():
        if not isinstance(tensor, torch.Tensor):
            raise ValueError(f"strict SSL checkpoint model entry {key!r} is not a tensor")
        reference = current[key]
        if tuple(tensor.shape) != tuple(reference.shape) or tensor.dtype != reference.dtype:
            raise ValueError(f"strict SSL checkpoint model entry {key!r} mismatches its parameter")
        if tensor.is_floating_point() and tensor.dtype not in _SUPPORTED_DTYPES:
            raise ValueError(f"strict SSL checkpoint model entry {key!r} is low precision")


def _recursive_ssl_lr(epoch: int) -> float:
    """Reproduce StepLR's recursive decay bitwise; the closed form drifts after n>=6."""
    lr = SSL_OPTIMIZER_INITIAL_LR
    for _ in range(epoch // SSL_SCHEDULER_STEP_SIZE):
        lr = lr * SSL_SCHEDULER_GAMMA
    return lr


def validate_ssl_scheduler_state(payload: dict, scheduler, optimizer) -> None:
    """Validate the whole strict StepLR/SGD checkpoint identity without mutating it.

    Adapted from the reference supervised validator
    (:meth:`pmcr.reproduction.fit.PMCRController._validate_experimental_scheduler`)
    with two deliberate changes: the expected rate is computed by the scheduler's
    own recursive decay instead of ``initial * gamma ** n``, and optimizer entries
    are bound to the live optimizer's own serialized parameter lists: every saved
    group must match the reference group's schema and field values, including the
    ordered ``params`` list, so an equal-sized permutation cannot quietly reattach
    momentum to a different parameter and execution-affecting fields such as
    ``differentiable`` cannot drift.  Momentum buffers are then checked against the
    parameter each saved index refers to.
    """
    state = payload.get("scheduler")
    if not isinstance(state, dict) or set(state) != set(scheduler.state_dict()):
        raise ValueError("strict SSL checkpoint scheduler state is missing or has a different schema")
    epoch, count = state["last_epoch"], state["_step_count"]
    saved_epoch, saved_step = payload.get("scheduler_last_epoch"), payload.get("global_step")
    if any(type(value) is not int for value in (epoch, count, saved_epoch, saved_step)):
        raise ValueError("strict SSL checkpoint progress fields must be exact integers")
    if epoch < 0 or count != epoch + 1 or epoch != saved_epoch or epoch != saved_step:
        raise ValueError("strict SSL checkpoint scheduler progress differs")
    if state["step_size"] != SSL_SCHEDULER_STEP_SIZE or state["gamma"] != SSL_SCHEDULER_GAMMA:
        raise ValueError("strict SSL checkpoint scheduler recipe differs")
    for key in ("_is_initial", "_get_lr_called_within_step"):
        if type(state[key]) is not bool or state[key]:
            raise ValueError("strict SSL checkpoint was not saved between completed steps")
    saved_optimizer = payload.get("optimizer")
    if not isinstance(saved_optimizer, dict) or set(saved_optimizer) != {"state", "param_groups"}:
        raise ValueError("strict SSL checkpoint optimizer state is missing or malformed")
    groups = saved_optimizer["param_groups"]
    reference_groups = optimizer.state_dict()["param_groups"]
    if not isinstance(groups, list) or len(groups) != len(reference_groups):
        raise ValueError("strict SSL checkpoint optimizer group schema differs")
    ordered = [parameter for group in optimizer.param_groups for parameter in group["params"]]
    parameters = {index: parameter for index, parameter in enumerate(ordered)}
    for saved_group, reference_group in zip(groups, reference_groups):
        if not isinstance(saved_group, dict) or set(saved_group) != set(reference_group):
            raise ValueError("strict SSL checkpoint optimizer group schema differs")
        # Ordered identity: an equal-sized permutation must not silently reattach
        # momentum to a different parameter.  ``lr``/``initial_lr`` are validated
        # against the recursive schedule below instead of this fresh optimizer,
        # which has not stepped to the checkpoint's epoch yet.
        if saved_group["params"] != reference_group["params"]:
            raise ValueError("strict SSL checkpoint optimizer parameter order differs")
        for key in ("momentum", "dampening", "nesterov", "maximize", "weight_decay",
                    "foreach", "fused", "differentiable"):
            if key in reference_group and saved_group[key] != reference_group[key]:
                raise ValueError(f"strict SSL checkpoint optimizer group field differs: {key}")
    for key in ("base_lrs", "_last_lr"):
        rates = state[key]
        if not isinstance(rates, list) or len(rates) != len(groups):
            raise ValueError("strict SSL checkpoint scheduler rate schema differs")
        for index, value in enumerate(rates):
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError("strict SSL checkpoint scheduler rate is invalid")
            field = "initial_lr" if key == "base_lrs" else "lr"
            if value != groups[index].get(field):
                raise ValueError("strict SSL checkpoint scheduler and optimizer rates differ")
    expected_lr = _recursive_ssl_lr(epoch)
    for group in groups:
        if (group.get("initial_lr") != SSL_OPTIMIZER_INITIAL_LR or group.get("lr") != expected_lr
                or group.get("momentum") != SSL_OPTIMIZER_MOMENTUM
                or group.get("weight_decay") != SSL_OPTIMIZER_WEIGHT_DECAY
                or group.get("dampening") != 0 or group.get("nesterov") or group.get("maximize")):
            raise ValueError("strict SSL checkpoint reference SGD policy differs")
    saved_state = saved_optimizer["state"]
    if not isinstance(saved_state, dict):
        raise ValueError("strict SSL checkpoint optimizer state is malformed")
    for key, buffer in saved_state.items():
        if key not in parameters:
            raise ValueError("strict SSL checkpoint optimizer state refers to an unknown parameter")
        if not isinstance(buffer, dict) or set(buffer) != {"momentum_buffer"}:
            raise ValueError("strict SSL checkpoint optimizer state holds unexpected buffers")
        momentum = buffer["momentum_buffer"]
        parameter = parameters[key]
        if (not isinstance(momentum, torch.Tensor) or tuple(momentum.shape) != tuple(parameter.shape)
                or momentum.dtype != parameter.dtype):
            raise ValueError("strict SSL checkpoint momentum buffer does not match its parameter")
        if not bool(torch.isfinite(momentum).all()):
            raise ValueError("strict SSL checkpoint momentum buffer is not finite")


# -- implementation routing --------------------------------------------------


def ssl_cross_entropy(logits: torch.Tensor, target: torch.Tensor,
                      implementation: str = NATIVE_CE_IMPLEMENTATION,
                      weight: torch.Tensor | None = None,
                      ignore_index: int | None = None) -> torch.Tensor:
    """Route one categorical CE through the selected implementation.

    ``native`` calls ``F.cross_entropy`` with the caller's weights and ignore
    index, exactly as the legacy SSL sites did.  ``SSL_COMPOSITE_CE`` calls the
    verified weighted/ignored operator above.  Any other value is rejected
    instead of silently falling back.
    """
    if implementation == SSL_COMPOSITE_CE:
        return composite_binary_cross_entropy(logits, target, weight=weight, ignore_index=ignore_index)
    if implementation != NATIVE_CE_IMPLEMENTATION:
        raise ValueError(f"unsupported SSL CE implementation {implementation!r}")
    if ignore_index is None:
        return F.cross_entropy(logits, target, weight=weight)
    return F.cross_entropy(logits, target, weight=weight, ignore_index=ignore_index)
