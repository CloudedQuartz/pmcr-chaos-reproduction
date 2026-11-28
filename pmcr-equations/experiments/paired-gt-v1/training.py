"""Matched PCM-off / PCM-on GT training with exclusive trajectory checkpoints.

This is a fresh, isolated driver for one exploratory matched pair.  It does not
reuse the continuation-v1 driver (whose PCM gate is intentionally disabled), and
it does not call the probe's ``probe_episode`` (which restores BN state and
freezes/zeroes gradients).  The training loop keeps its own model, optimizer,
scheduler, RNG and graph state.

The only production execution is XPU.  The loop is dependency-injected so the
focused test file can exercise it with tiny synthetic CPU models and archives.
"""
from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import json
import math
import os
import random
import sys
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from equation_pmcr.factory import build_model
from equation_pmcr.losses import categorical_mean_ce, one_hot_target
from equation_pmcr.protocol import ExecutionProtocol
from equation_pmcr.safety import (
    REQUIRED_STATS,
    BudgetExceededError,
    DeadlineExceededError,
    ExecutionGuard,
    MemoryStatsError,
)
from equation_pmcr.transport import log_sinkhorn, transport_identity

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CHECKPOINT_FORMAT = "pmcr-paired-gt-checkpoint-v1"
FAILED_STATE_FORMAT = "pmcr-paired-gt-failed-state-v1"
RECIPE_SCHEMA = "pmcr-paired-gt-recipe-v1"
SUMMARY_SCHEMA = "pmcr-paired-gt-arm-summary-v1"
FAILURE_SCHEMA = "pmcr-paired-gt-failure-v1"
PCM_PREFIX = "few_shot_seg.encoder.pcm."
CRR_PREFIX = "few_shot_seg.encoder.crr."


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


adapted_pcm = _load_path_module(
    "paired_gt_adapted_pcm", ROOT / "experiments" / "adapted-pcm-v1" / "adapted_pcm_loss.py"
)
precision = _load_path_module(
    "paired_gt_precision_policy",
    ROOT / "experiments" / "pcm-ambiguity-probes-v1" / "precision_policy.py",
)
PrecisionPolicyInputError = precision.PrecisionPolicyInputError
CastBackToleranceError = precision.CastBackToleranceError
SolverPlanError = precision.SolverPlanError


class SourceIntegrityError(RuntimeError):
    """Live source hashes differ from the frozen plan; execution fails closed."""


class NonFiniteError(RuntimeError):
    """A loss, gradient or parameter was non-finite; no repair was attempted."""


class RawEq9WrapperLimit(NonFiniteError):
    """The existing wrapper failed closed on raw Eq.9; not an adapted-loss verdict."""


class TrainingAborted(RuntimeError):
    """A terminal failure whose record has already been written (no retry/resume)."""

    def __init__(self, record: Mapping[str, Any]):
        super().__init__(record.get("error", {}).get("message", "training aborted"))
        self.record = dict(record)


class ProbeInitialStateError(RuntimeError):
    """The built model's initialization differs from the frozen probe hashes."""


# --------------------------------------------------------------------------- #
# Small durable-artifact helpers                                              #
# --------------------------------------------------------------------------- #


def _sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()


def _json_safe(value: Any) -> Any:
    """Convert diagnostics into strict JSON without masking non-finite values."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if torch.is_tensor(value):
        return _json_safe(value.detach().cpu().tolist())
    return str(value)


def write_json_exclusive(path: str | Path, payload: Mapping[str, Any]) -> None:
    target = Path(path)
    if target.exists() or target.is_symlink():
        raise FileExistsError(f"refusing to overwrite {target}")
    with target.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def write_json_once(path: str | Path, payload: Mapping[str, Any]) -> None:
    try:
        write_json_exclusive(path, payload)
    except FileExistsError:
        return


def save_torch_exclusive(path: str | Path, payload: Mapping[str, Any]) -> str:
    target = Path(path)
    if target.exists() or target.is_symlink():
        raise FileExistsError(f"refusing to overwrite checkpoint {target}")
    with target.open("xb") as stream:
        torch.save(dict(payload), stream)
        stream.flush()
        os.fsync(stream.fileno())
    return _sha256_file(target)


# --------------------------------------------------------------------------- #
# State and RNG fingerprinting                                                #
# --------------------------------------------------------------------------- #


def state_dict_sha256(state: Mapping[str, Any]) -> str:
    digest = hashlib.sha256()
    for name in sorted(state):
        value = state[name]
        if not torch.is_tensor(value):
            raise TypeError(f"state entry {name!r} is not a tensor")
        tensor = value.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(str(tuple(tensor.shape)).encode("ascii"))
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def parameter_sha256(model: nn.Module) -> str:
    return state_dict_sha256({name: value for name, value in model.named_parameters()})


def buffer_sha256(model: nn.Module) -> str:
    return state_dict_sha256({name: value for name, value in model.named_buffers()})


def full_state_sha256(model: nn.Module) -> str:
    return state_dict_sha256(model.state_dict())


def author_state_sha256(model: Any) -> str | None:
    export = getattr(model, "export_upstream_state", None)
    if not callable(export):
        return None
    return state_dict_sha256(export())


def pcm_state_sha256(model: Any) -> str | None:
    pcm = getattr(model, "pcm", None)
    if pcm is None:
        return None
    return state_dict_sha256(pcm.state_dict())


def pcm_head_sha256(model: Any) -> str | None:
    """Probe-equivalent PCM hash: sorted named parameters only, no buffers."""
    pcm = getattr(model, "pcm", None)
    if pcm is None:
        return None
    parameters = {
        name: value for name, value in pcm.named_parameters()
    }
    return state_dict_sha256(parameters)


def _is_sha256_text(value: Any) -> bool:
    if not isinstance(value, str) or len(value) != 64:
        return False
    try:
        int(value, 16)
    except ValueError:
        return False
    return True


def expected_probe_initial_state(
    plan_doc: Mapping[str, Any],
) -> tuple[str, str]:
    """Return the frozen probe author and PCM-head hashes, failing closed."""
    initialization = plan_doc.get("initialization")
    calibration = plan_doc.get("calibration")
    if not isinstance(initialization, Mapping):
        raise ProbeInitialStateError(
            "frozen plan lacks the initialization probe-state binding"
        )
    if not isinstance(calibration, Mapping):
        raise ProbeInitialStateError(
            "frozen plan lacks the calibration probe-state binding"
        )
    expected_author = initialization.get("probe_author_state_sha256")
    expected_head = initialization.get("probe_pcm_head_sha256")
    if not _is_sha256_text(expected_author):
        raise ProbeInitialStateError(
            "frozen plan probe_author_state_sha256 is missing or malformed"
        )
    if not _is_sha256_text(expected_head):
        raise ProbeInitialStateError(
            "frozen plan probe_pcm_head_sha256 is missing or malformed"
        )
    if calibration.get("candidate_author_state_sha256") != expected_author:
        raise ProbeInitialStateError(
            "frozen plan author hash disagrees with the calibration record"
        )
    if calibration.get("candidate_pcm_head_sha256") != expected_head:
        raise ProbeInitialStateError(
            "frozen plan PCM-head hash disagrees with the calibration record"
        )
    if initialization.get("enforce_at_execution") is not True:
        raise ProbeInitialStateError(
            "frozen plan does not require probe-state enforcement at execution"
        )
    return expected_author, expected_head


def verify_probe_initial_state(
    model: Any,
    plan_doc: Mapping[str, Any],
    *,
    pcm_enabled: bool,
) -> dict[str, Any]:
    """Enforce both arms' probe initialization before any update is consumed.

    The PCM-off and PCM-on author states are compared to the same frozen probe
    hash, so they are equal to each other by transitivity.  The PCM-on arm must
    additionally reproduce the probe's PCM named-parameter hash.  The separate
    preflight is never accepted as a substitute for these checks.
    """
    expected_author, expected_head = expected_probe_initial_state(plan_doc)
    actual_author = author_state_sha256(model)
    if actual_author != expected_author:
        raise ProbeInitialStateError(
            "built author state does not equal the frozen probe author hash: "
            f"{actual_author} != {expected_author}"
        )
    actual_head = pcm_head_sha256(model)
    if pcm_enabled:
        if actual_head is None:
            raise ProbeInitialStateError(
                "PCM-on arm has no PCM named parameters to bind to the probe"
            )
        if actual_head != expected_head:
            raise ProbeInitialStateError(
                "built PCM-head state does not equal the frozen probe hash: "
                f"{actual_head} != {expected_head}"
            )
    elif actual_head is not None:
        raise ProbeInitialStateError(
            "PCM-off arm unexpectedly exposes PCM named parameters"
        )
    return {
        "author_state_sha256": actual_author,
        "pcm_head_sha256": actual_head,
        "probe_author_state_sha256": expected_author,
        "probe_pcm_head_sha256": expected_head,
        "probe_author_match": True,
        "probe_pcm_head_match": bool(pcm_enabled),
        "preflight_trusted_alone": False,
    }


def _numpy_rng_payload() -> dict[str, Any]:
    name, keys, pos, has_gauss, cached = np.random.get_state()
    return {
        "name": str(name),
        "keys": np.asarray(keys).tolist(),
        "pos": int(pos),
        "has_gauss": int(has_gauss),
        "cached_gaussian": float(cached),
    }


def rng_snapshot(
    device: str | torch.device = "cpu",
    *,
    torch_mod: Any = torch,
    np_mod: Any = np,
    require_xpu: bool = False,
) -> dict[str, Any]:
    device_type = torch.device(device).type
    xpu = getattr(torch_mod, "xpu", None)
    xpu_available = bool(xpu is not None and xpu.is_available())
    if require_xpu and (device_type != "xpu" or not xpu_available):
        raise MemoryStatsError("XPU RNG state is required but XPU is unavailable")
    payload: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": _numpy_rng_payload(),
        "torch": torch_mod.get_rng_state(),
        "xpu_available": xpu_available,
    }
    if xpu_available:
        payload["torch_xpu"] = list(xpu.get_rng_state_all())
    else:
        payload["torch_xpu"] = None
    return payload


def rng_restore(
    snapshot: Mapping[str, Any],
    *,
    torch_mod: Any = torch,
    np_mod: Any = np,
) -> None:
    random.setstate(snapshot["python"])
    numpy_state = snapshot["numpy"]
    np_mod.random.set_state(
        (
            str(numpy_state["name"]),
            np.asarray(numpy_state["keys"], dtype=np.uint32),
            int(numpy_state["pos"]),
            int(numpy_state["has_gauss"]),
            float(numpy_state["cached_gaussian"]),
        )
    )
    torch_mod.set_rng_state(snapshot["torch"])
    if snapshot.get("torch_xpu") is not None:
        xpu = getattr(torch_mod, "xpu", None)
        if xpu is None or not xpu.is_available():
            raise MemoryStatsError("XPU RNG snapshot cannot be restored: XPU unavailable")
        xpu.set_rng_state_all(snapshot["torch_xpu"])


def _numpy_state_equal(left: Mapping[str, Any], right: Mapping[str, Any]) -> bool:
    return all(
        left[key] == right[key]
        for key in ("name", "pos", "has_gauss", "cached_gaussian")
    ) and list(left["keys"]) == list(right["keys"])


def rng_equal(
    left: Mapping[str, Any],
    right: Mapping[str, Any],
    *,
    torch_mod: Any = torch,
) -> bool:
    if left.get("python") != right.get("python"):
        return False
    if not _numpy_state_equal(left.get("numpy", {}), right.get("numpy", {})):
        return False
    if not torch.equal(left["torch"], right["torch"]):
        return False
    left_xpu = left.get("torch_xpu")
    right_xpu = right.get("torch_xpu")
    if (left_xpu is None) != (right_xpu is None):
        return False
    if left_xpu is not None:
        if len(left_xpu) != len(right_xpu):
            return False
        if any(not torch.equal(a, b) for a, b in zip(left_xpu, right_xpu)):
            return False
    return True


def rng_digest(snapshot: Mapping[str, Any]) -> str:
    digest = hashlib.sha256()
    digest.update(repr(snapshot.get("python")).encode("utf-8"))
    digest.update(json.dumps(snapshot.get("numpy"), sort_keys=True).encode("utf-8"))
    digest.update(snapshot["torch"].detach().cpu().numpy().tobytes())
    xpu_state = snapshot.get("torch_xpu")
    if xpu_state is not None:
        for item in xpu_state:
            digest.update(item.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def clone_state(state: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {name: value.detach().clone() for name, value in state.items()}


def snapshot_grads(model: nn.Module) -> dict[str, torch.Tensor | None]:
    return {
        name: (None if parameter.grad is None else parameter.grad.detach().clone())
        for name, parameter in model.named_parameters()
    }


def restore_grads(model: nn.Module, snapshot: Mapping[str, torch.Tensor | None]) -> None:
    parameters = dict(model.named_parameters())
    if set(parameters) != set(snapshot):
        raise RuntimeError("gradient snapshot parameter set differs")
    for name, parameter in parameters.items():
        value = snapshot[name]
        parameter.grad = None if value is None else value.detach().clone()


def grads_equal(model: nn.Module, snapshot: Mapping[str, torch.Tensor | None]) -> bool:
    for name, parameter in model.named_parameters():
        expected = snapshot.get(name)
        if expected is None:
            if parameter.grad is not None:
                return False
        else:
            if parameter.grad is None or not torch.equal(parameter.grad, expected):
                return False
    return True


# --------------------------------------------------------------------------- #
# Loss, optimizer and forward validation                                      #
# --------------------------------------------------------------------------- #


def combined_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    pcm_output: Mapping[str, Any] | None,
    *,
    arm: str,
    coefficient: float,
    num_classes: int | None = None,
) -> dict[str, Any]:
    """Return the exact declared objective; Dice is never constructed.

    Off: ``CE/C``.  On: ``CE/C + coefficient * adapted_loss`` with the
    coefficient used as a direct multiplier (never 0.5 unless explicitly passed).
    Raw Eq.9 is read from the existing PCM wrapper and is never substituted for
    the adapted loss.
    """
    if arm not in ("off", "on"):
        raise ValueError("arm must be 'off' or 'on'")
    if not torch.is_tensor(logits) or logits.ndim != 4:
        raise ValueError("logits must be [N,C,H,W]")
    class_count = int(logits.shape[1])
    if num_classes is not None and num_classes != class_count:
        raise ValueError("logits class dimension differs from num_classes")
    probabilities = logits.softmax(dim=1).permute(0, 2, 3, 1)
    target_onehot = one_hot_target(target, class_count, ignore_index=255)
    segmentation = categorical_mean_ce(probabilities, target_onehot)
    if not bool(torch.isfinite(segmentation)):
        raise NonFiniteError("segmentation CE/C is non-finite")
    if arm == "off":
        if pcm_output is not None:
            raise ValueError("PCM output was supplied to the PCM-off arm")
        return {
            "total": segmentation,
            "segmentation": segmentation,
            "adapted": None,
            "raw_eq9": None,
            "coefficient": None,
            "formula": "segmentation",
        }
    if not isinstance(pcm_output, Mapping):
        raise TypeError("PCM-on arm requires the PaperPCM output mapping")
    if "loss_be" not in pcm_output:
        raise ValueError("PCM output lacks raw Eq.9 loss_be")
    raw_eq9 = pcm_output["loss_be"]
    if not torch.is_tensor(raw_eq9):
        raise TypeError("raw Eq.9 must be a tensor")
    if raw_eq9.numel() != 1:
        raise ValueError("raw Eq.9 must be a scalar tensor")
    if not bool(torch.isfinite(raw_eq9)):
        raise RawEq9WrapperLimit(
            "raw Eq.9 is non-finite in the existing wrapper; this fails closed and "
            "is a wrapper limitation, not evidence that the adapted objective failed"
        )
    adapted = adapted_pcm.adapted_pcm_loss(pcm_output)
    if not bool(torch.isfinite(adapted)):
        raise NonFiniteError("adapted PCM loss is non-finite")
    lambda_value = float(coefficient)
    if not math.isfinite(lambda_value) or lambda_value <= 0.0:
        raise ValueError("coefficient must be finite and positive")
    total = segmentation + lambda_value * adapted
    if not bool(torch.isfinite(total)):
        raise NonFiniteError("combined adapted total is non-finite")
    return {
        "total": total,
        "segmentation": segmentation,
        "adapted": adapted,
        "raw_eq9": raw_eq9.reshape(()),
        "coefficient": lambda_value,
        "formula": "segmentation + coefficient * adapted",
    }


def _loss_total(result: Any) -> tuple[torch.Tensor, dict[str, torch.Tensor | None]]:
    if isinstance(result, Mapping):
        if "total" not in result:
            raise ValueError("loss mapping must contain total")
        total = result["total"]
        components = {
            "segmentation": result.get("segmentation"),
            "adapted": result.get("adapted"),
            "raw_eq9": result.get("raw_eq9"),
        }
    else:
        total = result
        components = {"segmentation": None, "adapted": None, "raw_eq9": None}
    if not torch.is_tensor(total) or total.numel() != 1:
        raise ValueError("loss total must be a scalar tensor")
    total = total.reshape(())
    if not torch.is_floating_point(total) or not bool(torch.isfinite(total)):
        raise NonFiniteError("loss total is non-finite")
    for name, value in components.items():
        if value is None:
            continue
        if not torch.is_tensor(value) or value.numel() != 1:
            raise ValueError(f"loss component {name} must be a scalar tensor")
        if not bool(torch.isfinite(value)):
            raise NonFiniteError(f"loss component {name} is non-finite")
    return total, components


def validate_pcm_forward(outputs: Mapping[str, Any], *, arm: str) -> None:
    if arm == "off":
        return
    pcm = outputs.get("pcm")
    if not isinstance(pcm, Mapping):
        raise TypeError("PCM-on forward did not expose the PCM mapping")
    transport = pcm.get("transport")
    if not torch.is_tensor(transport):
        raise TypeError("PCM forward did not expose a transport plan")
    if not transport.requires_grad:
        raise RuntimeError(
            "unrolled PCM transport lost autograd before the loss; failing closed"
        )
    diagnostics = pcm.get("diagnostics")
    if not isinstance(diagnostics, Mapping):
        raise TypeError("PCM forward lacks diagnostics")
    if diagnostics.get("transport_for_loss_name") != "transport_identity":
        raise RuntimeError("PCM transport_for_loss is not the frozen unrolled identity")
    if diagnostics.get("normalizer_name") not in {"squared-score-energy", "squared_score_energy"}:
        raise RuntimeError("PCM normalizer differs from the frozen chosen candidate")
    if diagnostics.get("svd_fn_name") not in ("live_cpu64_native_svd", "native_svd"):
        # The frozen protocol uses CPU64 SVD; the wrapper name is authoritative.
        raise RuntimeError("PCM SVD wrapper differs from the frozen CPU64 native SVD")


def _author_parameter_and_pcm(
    model: nn.Module,
) -> tuple[list[tuple[str, nn.Parameter]], list[tuple[str, nn.Parameter]]]:
    author: list[tuple[str, nn.Parameter]] = []
    pcm: list[tuple[str, nn.Parameter]] = []
    for name, parameter in model.named_parameters():
        if name.startswith(PCM_PREFIX):
            pcm.append((name, parameter))
        elif name.startswith(CRR_PREFIX):
            raise RuntimeError("CRR parameters are present although CRR is disabled")
        else:
            author.append((name, parameter))
    pcm.sort(key=lambda item: item[0])
    return author, pcm


def make_optimizer(
    model: nn.Module,
    *,
    learning_rate: float = 0.001,
    momentum: float = 0.9,
    weight_decay: float = 0.0005,
) -> tuple[torch.optim.SGD, dict[str, Any]]:
    author, pcm = _author_parameter_and_pcm(model)
    if not author:
        raise ValueError("model has no author parameters")
    parameters = [parameter for _, parameter in author]
    parameters.extend(parameter for _, parameter in pcm)
    optimizer = torch.optim.SGD(
        parameters,
        lr=learning_rate,
        momentum=momentum,
        weight_decay=weight_decay,
    )
    record = {
        "name": "SGD",
        "learning_rate": learning_rate,
        "momentum": momentum,
        "weight_decay": weight_decay,
        "author_parameter_names": [name for name, _ in author],
        "pcm_parameter_names": [name for name, _ in pcm],
        "author_parameter_count": len(author),
        "pcm_parameter_count": len(pcm),
    }
    return optimizer, record


def make_scheduler(
    optimizer: torch.optim.Optimizer,
    *,
    step_size: int = 1000,
    gamma: float = 0.95,
) -> tuple[torch.optim.lr_scheduler.StepLR, dict[str, Any]]:
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=step_size, gamma=gamma
    )
    return scheduler, {"name": "StepLR", "step_size": step_size, "gamma": gamma}


def require_allocator_metrics(metrics: Mapping[str, Any] | None) -> dict[str, int]:
    if not isinstance(metrics, Mapping):
        raise MemoryStatsError("XPU allocator statistics are unavailable")
    result: dict[str, int] = {}
    for key in REQUIRED_STATS:
        value = metrics.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise MemoryStatsError(f"allocator statistic {key} is unavailable or malformed")
        result[key] = value
    return result


def load_sibling_module(name: str, filename: str):
    return _load_path_module(name, HERE / filename)


def install_precision_policy(
    model: Any,
    protocol: Mapping[str, Any],
    choices: Mapping[str, Any],
) -> dict[str, Any]:
    """Install the probe PrecisionPolicy on this instance after the clean build."""
    if choices.get("transport") != "standard-sinkhorn":
        raise ValueError("precision policy requires the frozen standard-sinkhorn track")
    if choices.get("transport_gradient") != "unrolled":
        raise ValueError("precision policy requires the frozen unrolled transport gradient")
    pcm = getattr(model, "pcm", None)
    if pcm is None:
        raise TypeError("PCM-on model does not expose a PCM module")
    old_solver = getattr(pcm, "transport_solver", None)
    if not callable(old_solver):
        raise TypeError("built PCM does not expose a callable transport_solver")
    old_name = getattr(old_solver, "__name__", None)
    if old_name != "live_cpu64_transport":
        raise ValueError(f"factory solver is not the frozen CPU64 wrapper: {old_name!r}")
    if getattr(pcm, "transport_for_loss", None) is not transport_identity:
        raise ValueError("factory transport_for_loss is not the frozen unrolled identity")
    if float(getattr(pcm, "mu", float("nan"))) != 0.1:
        raise ValueError("built PCM mu differs from the frozen 0.1")
    iterations = protocol.get("ot_iterations")
    tolerance = protocol.get("ot_tolerance")
    if iterations != 10000 or tolerance != 0.001:
        raise ValueError("protocol OT settings differ from the frozen probe settings")
    recipe_before = json.loads(json.dumps(getattr(model, "equation_recipe", {}), sort_keys=True))
    policy = precision.PrecisionPolicy(tolerance=tolerance, max_iter=iterations)
    if getattr(policy._solver, "func", None) is not log_sinkhorn:
        raise RuntimeError("precision policy does not wrap the frozen log_sinkhorn")
    pcm.transport_solver = policy
    recipe_after = json.loads(json.dumps(getattr(model, "equation_recipe", {}), sort_keys=True))
    if recipe_after != recipe_before:
        raise RuntimeError("precision-policy installation changed the equation recipe")
    return {
        "name": "PrecisionPolicy",
        "factory_solver_replaced": old_name,
        "solver": "log_sinkhorn",
        "ot_iterations": iterations,
        "ot_tolerance": tolerance,
        "transport_for_loss": "transport_identity",
        "scope": "numerical-interface-completion-not-mathematical-exactness",
        "fallback": "none",
        "normalization": False,
        "flooring": False,
        "clipping": False,
        "renormalization": False,
    }


def teacher_state_sha256(path: str | Path, expected_sha256: str, state_key: str) -> str:
    target = Path(path)
    if not target.is_file() or _sha256_file(target) != expected_sha256:
        raise RuntimeError("teacher checkpoint SHA-256 differs from the frozen value")
    payload = torch.load(target, map_location="cpu", weights_only=True)
    if not isinstance(payload, Mapping) or state_key not in payload:
        raise RuntimeError(f"teacher checkpoint lacks the explicit state key {state_key!r}")
    state = payload[state_key]
    if not isinstance(state, Mapping):
        raise TypeError("teacher state is not a mapping")
    return state_dict_sha256(state)


def _early_failure(
    output: Path,
    *,
    arm: str,
    pcm_enabled: bool,
    steps: int,
    error: BaseException,
    guard: Any,
    source_sha256: str,
    protocol_sha256: str,
    counts: Mapping[str, int] | None = None,
    precision_metrics: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    count_record = {
        "steps_completed": 0,
        "optimizer_steps": 0,
        "episodes_loaded": 0,
        "forwards": 0,
        "losses": 0,
        "backwards": 0,
        "bank_updates": 0,
        "checkpoints_saved": 0,
        "guard_checks": int(getattr(guard, "checks", 0)),
    }
    if counts is not None:
        for key in count_record:
            if key in counts:
                count_record[key] = int(counts[key])
    record = _failure_record(
        arm=arm,
        pcm_enabled=pcm_enabled,
        steps=steps,
        counts=count_record,
        guard=guard,
        error=error,
        source_sha256=source_sha256,
        protocol_sha256=protocol_sha256,
        last_episode=None,
        precision_metrics=precision_metrics,
    )
    write_json_once(output / "failure.json", record)
    write_json_once(
        output / "execution-safety.json",
        {
            "schema": "pmcr-paired-gt-safety-v1",
            "arm": arm,
            "max_bytes": getattr(guard, "max_bytes", None),
            "checks": getattr(guard, "checks", 0),
            "last_stage": getattr(guard, "last_stage", None),
            "last_step": getattr(guard, "last_step", None),
            "metrics": getattr(guard, "last_metrics", None),
            "peak_scope": "per-process XPU allocator peaks; not a hard shared-device cap",
            "failure": record["classification"],
        },
    )
    return record


@contextlib.contextmanager
def _deadline_alarm(guard: Any):
    """Arm the guard's best-effort main-thread SIGALRM when available.

    The alarm interrupts Python bytecode only; it does not preempt long-running
    native kernels.  The caller still needs the point-in-time guard checks and
    the parent process timeout.  Fake guards in focused tests have no
    ``deadline_alarm`` and are left untouched.
    """
    helper = getattr(guard, "deadline_alarm", None)
    if not callable(helper) or threading.current_thread() is not threading.main_thread():
        yield
        return
    with helper():
        yield


def execute_arm(
    plan_doc: Mapping[str, Any],
    arm: str,
    output: str | Path,
    *,
    deadline_utc: str,
    manifest_sha256: str,
    manifest_canonical_sha256: str,
    steps: int,
    seed: int,
    require_xpu: bool = True,
) -> dict[str, Any]:
    """Execute exactly one XPU arm from a verified frozen plan."""
    if arm not in ("off", "on"):
        raise ValueError("arm must be 'off' or 'on'")
    plan_mod = load_sibling_module("paired_gt_plan", "plan.py")
    plan_mod.verify_plan_document(plan_doc)
    if manifest_sha256 != plan_doc["manifest"]["sha256"]:
        raise ValueError("--manifest-sha256 differs from the frozen plan")
    if manifest_canonical_sha256 != plan_doc["manifest"]["canonical_sha256"]:
        raise ValueError("--manifest-canonical-sha256 differs from the frozen plan")
    if steps != plan_doc["steps"]:
        raise ValueError("requested update budget differs from the frozen plan")
    if seed != plan_doc["seed"]:
        raise ValueError("requested seed differs from the frozen plan")
    max_bytes = int(plan_doc["safety"]["max_bytes"])
    if max_bytes != 4 * 1024**3:
        raise ValueError("frozen safety budget is not the required 4 GiB")
    if require_xpu and (not hasattr(torch, "xpu") or not torch.xpu.is_available()):
        raise RuntimeError("XPU is explicitly required; no CPU fallback is permitted")

    manifest_path = Path(plan_doc["manifest"]["path"])
    manifest, _ = plan_mod.load_manifest(
        manifest_path,
        expected_sha256=manifest_sha256,
        expected_canonical_sha256=manifest_canonical_sha256,
    )
    bindings = plan_mod.bind_episode_records(manifest, steps=steps)
    if plan_mod.archive_mapping_digest(bindings) != plan_doc["manifest"]["archive_hashes_sha256"]:
        raise RuntimeError("live episode-record hash mapping differs from the frozen plan")
    if plan_mod.episode_order_digest(bindings) != plan_doc["manifest"]["order_sha256"]:
        raise RuntimeError("live episode order differs from the frozen plan")
    plan_mod.verify_archive_files(bindings)

    # Validate the deadline and bind the guard before consuming the output path.
    guard = ExecutionGuard(deadline_utc, max_bytes=max_bytes)
    if guard.seconds_remaining() <= 0.0:
        raise DeadlineExceededError(
            f"wall deadline {guard.wall_deadline_utc.isoformat()} is exhausted "
            "before the output directory is created"
        )

    output_path = Path(output)
    if output_path.exists() or output_path.is_symlink():
        raise FileExistsError(f"refusing to reuse arm output directory {output_path}")
    output_path.mkdir(parents=True, exist_ok=False)
    source_sha = str(plan_doc["source_sha256"])
    protocol_sha = str(plan_doc["protocol_sha256"])
    model = None
    summary = None
    try:
        write_json_once(
            output_path / "input-integrity.json",
            {
                "schema": "pmcr-paired-gt-input-integrity-v1",
                "arm": arm,
                "source_sha256": source_sha,
                "protocol_sha256": protocol_sha,
                "plan_sha256": plan_doc["plan_sha256"],
                "manifest": plan_doc["manifest"],
                "teacher": plan_doc["teacher"],
                "coco": plan_doc["coco"],
                "archives_verified": len(bindings),
                "archive_hashes_sha256": plan_doc["manifest"]["archive_hashes_sha256"],
                "order_sha256": plan_doc["manifest"]["order_sha256"],
                "hash_access": "file-byte SHA-256 only; no array decoding before this point",
            },
        )
        torch.xpu.reset_peak_memory_stats()
        guard("before_model", 0)
        protocol_values = dict(plan_doc["protocol"]["protocol"])
        protocol_values.pop("execution_protocol", None)
        protocol = ExecutionProtocol(**protocol_values)
        choices = dict(plan_doc["choices_on"])
        pcm_enabled = arm == "on"
        model = build_model(
            choices,
            protocol,
            pcm_enabled=pcm_enabled,
            crr_enabled=False,
            stage="gt",
            coco_weights=plan_doc["coco"]["path"],
            coco_sha256=plan_doc["coco"]["sha256"],
            teacher=plan_doc["teacher"]["path"],
            teacher_sha256=plan_doc["teacher"]["sha256"],
            teacher_state_key=plan_doc["teacher"]["state_key"],
            initialization_seed=int(plan_doc["seed"]),
        )
        precision_record = None
        if pcm_enabled:
            precision_record = install_precision_policy(model, protocol_values, choices)
        expected_teacher = teacher_state_sha256(
            plan_doc["teacher"]["path"],
            plan_doc["teacher"]["sha256"],
            plan_doc["teacher"]["state_key"],
        )
        actual_teacher = author_state_sha256(model)
        if actual_teacher != expected_teacher:
            raise RuntimeError("loaded author state does not equal the teacher upstream_model state")
        probe_initial_state = verify_probe_initial_state(
            model, plan_doc, pcm_enabled=pcm_enabled
        )
        model.to("xpu")
        guard("after_model", 0)
        config = {
            "arm": arm,
            "pcm_enabled": pcm_enabled,
            "crr_enabled": False,
            "dice_enabled": False,
            "augmentation": False,
            "device": "xpu",
            "batch_size": 1,
            "optimizer": dict(plan_doc["protocol"]["optimizer"]),
            "scheduler": dict(plan_doc["protocol"]["scheduler"]),
            "steps": steps,
            "seed": seed,
        }
        recipe = {
            "experiment": plan_doc["experiment"],
            "plan_sha256": plan_doc["plan_sha256"],
            "choices": choices,
            "protocol": plan_doc["protocol"],
            "calibration": plan_doc["calibration"],
            "teacher": plan_doc["teacher"],
            "teacher_state_sha256": expected_teacher,
            "coco": plan_doc["coco"],
            "manifest": plan_doc["manifest"],
            "initialization": plan_doc["initialization"],
            "precision_policy": precision_record,
            "preflight": plan_doc["preflight"],
            "limitations": plan_doc["limitations"],
            "initial_state": {
                **_state_hashes(model),
                "probe_author_state_sha256": probe_initial_state[
                    "probe_author_state_sha256"
                ],
                "probe_pcm_head_sha256": probe_initial_state[
                    "probe_pcm_head_sha256"
                ],
                "probe_author_match": True,
                "probe_pcm_head_match": probe_initial_state[
                    "probe_pcm_head_match"
                ],
                "preflight_trusted_alone": False,
            },
        }
        loss_fn = lambda outputs, target: combined_loss(
            outputs["logits"],
            target,
            outputs.get("pcm"),
            arm=arm,
            coefficient=float(plan_doc["calibration"]["coefficient"]),
        )
        source_check = lambda: plan_mod.source_hashes() == plan_doc["sources"]
        with _deadline_alarm(guard):
            summary = run_training_loop(
                model=model,
                loss_fn=loss_fn,
                bindings=bindings,
                output=output_path,
                arm=arm,
                pcm_enabled=pcm_enabled,
                steps=steps,
                seed=seed,
                checkpoint_steps=tuple(plan_doc["checkpoint_steps"]),
                guard=guard,
                recipe=recipe,
                protocol_sha256=protocol_sha,
                source_sha256=source_sha,
                manifest=plan_doc["manifest"],
                teacher={**plan_doc["teacher"], "state_sha256": expected_teacher},
                coco=plan_doc["coco"],
                config=config,
                device="xpu",
                require_xpu_rng=True,
                verify_saved_checkpoints=True,
                source_check=source_check,
                create_output=False,
                learning_rate=float(plan_doc["protocol"]["optimizer"]["learning_rate"]),
                momentum=float(plan_doc["protocol"]["optimizer"]["momentum"]),
                weight_decay=float(plan_doc["protocol"]["optimizer"]["weight_decay"]),
                step_size=int(plan_doc["protocol"]["scheduler"]["step_size"]),
                gamma=float(plan_doc["protocol"]["scheduler"]["gamma"]),
            )
        integrity = {
            "source_sha256_before": source_sha,
            "source_sha256_after": plan_mod.source_manifest_sha256(plan_mod.source_hashes()),
            "sources_unchanged": plan_mod.source_hashes() == plan_doc["sources"],
            "upstream_unchanged": plan_doc["upstream"] == plan_mod.audit_upstream(),
        }
        write_json_once(output_path / "source-integrity.json", integrity)
        if not integrity["sources_unchanged"] or not integrity["upstream_unchanged"]:
            raise SourceIntegrityError("source integrity check failed after training")
        return summary
    except BaseException as error:
        if isinstance(error, TrainingAborted):
            with contextlib.suppress(Exception):
                write_json_once(
                    output_path / "source-integrity.json",
                    {
                        "source_sha256_before": source_sha,
                        "source_sha256_after": plan_mod.source_manifest_sha256(plan_mod.source_hashes()),
                        "sources_unchanged": plan_mod.source_hashes() == plan_doc["sources"],
                        "upstream_unchanged": plan_doc["upstream"] == plan_mod.audit_upstream(),
                    },
                )
            raise
        completed_counts = None
        if summary is not None:
            completed_counts = {
                "steps_completed": int(summary.get("steps_completed", 0)),
                "optimizer_steps": int(summary.get("optimizer_steps", 0)),
                "episodes_loaded": int(summary.get("episodes_loaded", 0)),
                "forwards": int(summary.get("forwards", 0)),
                "losses": int(summary.get("losses", 0)),
                "backwards": int(summary.get("backwards", 0)),
                "bank_updates": int(summary.get("bank_updates", 0)),
                "checkpoints_saved": int(summary.get("checkpoints_saved", 0)),
                "guard_checks": int(summary.get("guard", {}).get("checks", 0)),
            }
        _early_failure(
            output_path,
            arm=arm,
            pcm_enabled=arm == "on",
            steps=steps,
            error=error,
            guard=guard,
            source_sha256=source_sha,
            protocol_sha256=protocol_sha,
            counts=completed_counts,
            precision_metrics=precision_policy_metrics(model),
        )
        raise


# --------------------------------------------------------------------------- #
# Episode loading (no augmentation)                                           #
# --------------------------------------------------------------------------- #


def _scalar(value: Any, name: str) -> Any:
    array = np.asarray(value)
    if array.size != 1:
        raise ValueError(f"{name} must be scalar")
    return array.reshape(()).item()


def _id_text(value: Any, name: str) -> str:
    if isinstance(value, np.ndarray):
        if value.size != 1:
            raise ValueError(f"{name} must be scalar")
        value = value.reshape(()).item()
    elif isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    text = str(value)
    if not text:
        raise ValueError(f"{name} must not be empty")
    return text


def verify_archive(binding: Mapping[str, Any]) -> str:
    path = Path(binding["resolved_path"])
    if not path.is_file():
        raise FileNotFoundError(f"missing episode archive: {path}")
    if path.stat().st_size != int(binding["bytes"]):
        raise RuntimeError(f"episode {binding['index']} byte count changed")
    digest = _sha256_file(path)
    if digest != binding["sha256"]:
        raise RuntimeError(f"episode {binding['index']} archive SHA-256 changed")
    return digest


def load_episode_tensors(
    binding: Mapping[str, Any],
    device: str | torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    verify_archive(binding)
    path = Path(binding["resolved_path"])
    with np.load(path, allow_pickle=False) as archive:
        missing = [key for key in ("support", "query", "mask", "target") if key not in archive.files]
        if missing:
            raise ValueError(f"episode {binding['index']} lacks {missing}")
        support = np.asarray(archive["support"])
        query = np.asarray(archive["query"])
        mask = np.asarray(archive["mask"])
        target = np.asarray(archive["target"])
        class_id = _scalar(archive["class_id"], "class_id") if "class_id" in archive.files else None
        support_patient = _id_text(archive["support_patient"], "support_patient") if "support_patient" in archive.files else None
        query_patient = _id_text(archive["query_patient"], "query_patient") if "query_patient" in archive.files else None
    if support.ndim != 4 or support.shape[:2] != (1, 3):
        raise ValueError("support must be [1,3,H,W]")
    if query.shape != support.shape:
        raise ValueError("query must match support")
    height, width = support.shape[-2:]
    if mask.shape != (1, height, width) or target.shape != (1, height, width):
        raise ValueError("mask and target must be [1,H,W]")
    if not np.isfinite(support).all() or not np.isfinite(query).all():
        raise ValueError("support/query contain non-finite values")
    if not np.isfinite(mask).all() or not np.isin(mask, (0, 1)).all():
        raise ValueError("mask must be finite and binary")
    if target.dtype.kind not in "iu":
        raise ValueError("target must contain integer class indices")
    if not np.isin(target, (0, 1)).all():
        raise ValueError("GT episode targets must be binary 0/1 class indices")
    if class_id is None or int(class_id) != int(binding["class_id"]):
        raise ValueError("episode class_id metadata differs from the manifest record")
    if support_patient is None or support_patient != binding["support_patient"]:
        raise ValueError("episode support_patient differs from the manifest record")
    if query_patient is None or query_patient != binding["query_patient"]:
        raise ValueError("episode query_patient differs from the manifest record")
    return (
        torch.as_tensor(support, dtype=torch.float32, device=device),
        torch.as_tensor(query, dtype=torch.float32, device=device),
        torch.as_tensor(mask, dtype=torch.bool, device=device),
        torch.as_tensor(target, dtype=torch.long, device=device),
    )


# --------------------------------------------------------------------------- #
# Checkpoint construction                                                     #
# --------------------------------------------------------------------------- #


def _state_hashes(model: nn.Module) -> dict[str, Any]:
    return {
        "model_state_sha256": full_state_sha256(model),
        "author_state_sha256": author_state_sha256(model),
        "pcm_state_sha256": pcm_state_sha256(model),
        "pcm_head_sha256": pcm_head_sha256(model),
        "parameter_sha256": parameter_sha256(model),
        "buffer_sha256": buffer_sha256(model),
    }


def _checkpoint_payload(
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler._LRScheduler,
    step: int,
    next_episode: Mapping[str, Any] | None,
    arm: str,
    pcm_enabled: bool,
    seed: int,
    config: Mapping[str, Any],
    recipe: Mapping[str, Any],
    recipe_sha256: str,
    source_sha256: str,
    protocol_sha256: str,
    manifest: Mapping[str, Any],
    teacher: Mapping[str, Any],
    coco: Mapping[str, Any],
    counts: Mapping[str, int],
    device: str | torch.device,
    require_xpu_rng: bool,
) -> dict[str, Any]:
    state_before = full_state_sha256(model)
    rng = rng_snapshot(device, require_xpu=require_xpu_rng)
    hashes = _state_hashes(model)
    payload: dict[str, Any] = {
        "format": CHECKPOINT_FORMAT,
        "arm": arm,
        "pcm_enabled": pcm_enabled,
        "step": int(step),
        "next_episode_index": int(step),
        "next_episode_path": None if next_episode is None else str(next_episode["path"]),
        "next_episode_sha256": None if next_episode is None else str(next_episode["sha256"]),
        "seed": int(seed),
        "config": dict(config),
        "recipe": dict(recipe),
        "recipe_sha256": recipe_sha256,
        "manifest": dict(manifest),
        "teacher": dict(teacher),
        "coco": dict(coco),
        "source_sha256": source_sha256,
        "protocol_sha256": protocol_sha256,
        "model": model.state_dict(),
        "upstream_model": model.export_upstream_state() if callable(getattr(model, "export_upstream_state", None)) else None,
        "pcm_model": model.pcm.state_dict() if getattr(model, "pcm", None) is not None else None,
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "rng": rng,
        "rng_digest": rng_digest(rng),
        "counts": dict(counts),
        "state_verification": {
            **hashes,
            "state_before_sha256": state_before,
            "state_after_sha256": full_state_sha256(model),
            "state_unchanged_while_serializing": True,
        },
        "resume_supported": False,
        "evaluation_started": False,
    }
    payload["state_verification"]["state_after_sha256"] = full_state_sha256(model)
    payload["state_verification"]["state_unchanged_while_serializing"] = (
        payload["state_verification"]["state_before_sha256"]
        == payload["state_verification"]["state_after_sha256"]
    )
    return payload


def _readback_checkpoint(path: Path, payload: Mapping[str, Any]) -> str:
    loaded = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(loaded, dict):
        raise TypeError("saved checkpoint is not a mapping")
    if loaded.get("format") != CHECKPOINT_FORMAT:
        raise RuntimeError("saved checkpoint format differs")
    for key in ("step", "arm", "seed", "source_sha256", "protocol_sha256"):
        if loaded.get(key) != payload.get(key):
            raise RuntimeError(f"saved checkpoint field {key} differs")
    verification = loaded.get("state_verification")
    if not isinstance(verification, Mapping):
        raise TypeError("saved checkpoint lacks state verification")
    if state_dict_sha256(loaded["model"]) != verification.get("model_state_sha256"):
        raise RuntimeError("saved model state hash differs on readback")
    upstream = loaded.get("upstream_model")
    if upstream is None:
        raise RuntimeError("saved checkpoint lacks upstream_model")
    if state_dict_sha256(upstream) != verification.get("author_state_sha256"):
        raise RuntimeError("saved author state hash differs on readback")
    pcm = loaded.get("pcm_model")
    pcm_enabled = bool(loaded.get("pcm_enabled"))
    if pcm_enabled and pcm is None:
        raise RuntimeError("saved PCM-on checkpoint lacks pcm_model")
    if not pcm_enabled and pcm is not None:
        raise RuntimeError("saved PCM-off checkpoint unexpectedly has pcm_model")
    if pcm is not None and state_dict_sha256(pcm) != verification.get("pcm_state_sha256"):
        raise RuntimeError("saved PCM state hash differs on readback")
    for key in ("optimizer", "scheduler", "rng", "model", "config"):
        if key not in loaded:
            raise RuntimeError(f"saved checkpoint lacks {key}")
    optimizer_payload = loaded["optimizer"]
    scheduler_payload = loaded["scheduler"]
    if not isinstance(optimizer_payload, Mapping) or "param_groups" not in optimizer_payload:
        raise RuntimeError("saved optimizer state is incomplete")
    if not isinstance(scheduler_payload, Mapping) or "last_epoch" not in scheduler_payload:
        raise RuntimeError("saved scheduler state is incomplete")
    if rng_digest(loaded["rng"]) != payload.get("rng_digest"):
        raise RuntimeError("saved RNG state differs on readback")
    return _sha256_file(path)


def save_checkpoint(
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler._LRScheduler,
    output: str | Path,
    step: int,
    next_episode: Mapping[str, Any] | None,
    arm: str,
    pcm_enabled: bool,
    seed: int,
    config: Mapping[str, Any],
    recipe: Mapping[str, Any],
    source_sha256: str,
    protocol_sha256: str,
    manifest: Mapping[str, Any],
    teacher: Mapping[str, Any],
    coco: Mapping[str, Any],
    counts: Mapping[str, int],
    device: str | torch.device,
    require_xpu_rng: bool,
    verify_saved: bool = True,
) -> dict[str, Any]:
    directory = Path(output) / "checkpoints"
    directory.mkdir(parents=True, exist_ok=True)
    checkpoint_path = directory / f"step-{int(step):04d}.pt"
    sidecar_path = directory / f"step-{int(step):04d}.json"
    if checkpoint_path.exists() or sidecar_path.exists():
        raise FileExistsError(f"refusing to reuse checkpoint step {step}")
    recipe_sha = canonical_sha256(recipe)
    payload = _checkpoint_payload(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        step=step,
        next_episode=next_episode,
        arm=arm,
        pcm_enabled=pcm_enabled,
        seed=seed,
        config=config,
        recipe=recipe,
        recipe_sha256=recipe_sha,
        source_sha256=source_sha256,
        protocol_sha256=protocol_sha256,
        manifest=manifest,
        teacher=teacher,
        coco=coco,
        counts=counts,
        device=device,
        require_xpu_rng=require_xpu_rng,
    )
    checkpoint_sha = save_torch_exclusive(checkpoint_path, payload)
    readback_sha = checkpoint_sha
    if verify_saved:
        readback_sha = _readback_checkpoint(checkpoint_path, payload)
        if readback_sha != checkpoint_sha:
            raise RuntimeError("checkpoint file SHA-256 changed during readback")
    # The payload is already durable and cannot be amended.  Only this sidecar
    # records the post-save readback result; it is written after readback.
    sidecar = {
        "schema": "pmcr-paired-gt-checkpoint-sidecar-v1",
        "arm": arm,
        "pcm_enabled": pcm_enabled,
        "step": int(step),
        "next_episode_index": payload["next_episode_index"],
        "next_episode_path": payload["next_episode_path"],
        "checkpoint_path": str(checkpoint_path.resolve()),
        "checkpoint_sha256": checkpoint_sha,
        "readback_sha256": readback_sha,
        "seed": int(seed),
        "source_sha256": source_sha256,
        "protocol_sha256": protocol_sha256,
        "recipe_sha256": recipe_sha,
        "manifest_sha256": manifest.get("sha256"),
        "manifest_canonical_sha256": manifest.get("canonical_sha256"),
        "teacher_sha256": teacher.get("sha256"),
        "model_state_sha256": payload["state_verification"]["model_state_sha256"],
        "author_state_sha256": payload["state_verification"]["author_state_sha256"],
        "pcm_state_sha256": payload["state_verification"]["pcm_state_sha256"],
        "pcm_head_sha256": payload["state_verification"]["pcm_head_sha256"],
        "parameter_sha256": payload["state_verification"]["parameter_sha256"],
        "buffer_sha256": payload["state_verification"]["buffer_sha256"],
        "state_unchanged_while_serializing": payload["state_verification"]["state_unchanged_while_serializing"],
        "saved_payload_verified": bool(verify_saved),
        "rng_digest": payload["rng_digest"],
        "rng_streams": {
            "python": True,
            "numpy": True,
            "torch_cpu": True,
            "torch_xpu": payload["rng"].get("torch_xpu") is not None,
        },
        "counts": dict(counts),
        "resume_supported": False,
        "evaluation_started": False,
    }
    write_json_exclusive(sidecar_path, sidecar)
    return sidecar


# --------------------------------------------------------------------------- #
# Failure records                                                             #
# --------------------------------------------------------------------------- #


_SOLVER_ERROR_TAGS = (
    "Sinkhorn did not converge within the explicit iteration budget",
    "Sinkhorn converged in float64 but the returned plan failed the explicit",
)


def precision_policy_metrics(model: Any) -> dict[str, Any] | None:
    """Read the active adapter's ``last_metrics`` without masking the failure."""
    try:
        if model is None:
            return None
        pcm = getattr(model, "pcm", None)
        solver = getattr(pcm, "transport_solver", None)
        if solver is None:
            return None
        value = getattr(solver, "last_metrics", None)
        if callable(value):
            value = value()
        if value is None:
            return None
        if not isinstance(value, Mapping):
            return {
                "available": False,
                "error": f"last_metrics is {type(value).__name__}, not a mapping",
            }
        return _json_safe(dict(value))
    except Exception as error:  # noqa: BLE001 - diagnostics must not mask the failure
        return {
            "available": False,
            "error": f"{type(error).__name__}: {error}",
        }


def _exception_chain(error: BaseException):
    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        yield current
        current = current.__cause__ or current.__context__


def _is_solver_tag(message: str) -> bool:
    return any(message.startswith(tag) for tag in _SOLVER_ERROR_TAGS)


def _has_solver_origin(exception: BaseException) -> bool:
    """True when ``log_sinkhorn`` is the deepest frame that raised."""
    traceback = exception.__traceback__
    if traceback is None:
        return False
    while traceback.tb_next is not None:
        traceback = traceback.tb_next
    frame = traceback.tb_frame
    return (
        frame.f_globals.get("__name__") == "equation_pmcr.transport"
        and frame.f_code.co_name == "log_sinkhorn"
    )


def _is_solver_failure(
    error: BaseException, metrics: Mapping[str, Any] | None
) -> bool:
    """True only for a genuine adapter/solver-origin failure.

    The adapter records ``failure='solver_error'`` only around the solver call
    and stores the same message on the exception it re-raises.  Requiring the
    metric tag, message equality, a known solver tag and a ``log_sinkhorn``
    deepest frame prevents an unrelated ``RuntimeError`` (or a stale metric)
    from being reclassified as a solver failure.  When no metrics are available
    (the preflight calls this classifier without them), the exception chain's
    ``log_sinkhorn`` frame plus the known tag are required instead; a bare
    RuntimeError is never enough.
    """
    if not isinstance(error, RuntimeError):
        return False
    chain = list(_exception_chain(error))
    if isinstance(metrics, Mapping):
        if metrics.get("failure") != "solver_error":
            return False
        recorded = metrics.get("message")
        candidates = [
            item
            for item in chain
            if str(item) == recorded and _is_solver_tag(str(item))
        ]
        if not candidates:
            return False
        return any(_has_solver_origin(item) for item in candidates)
    return any(
        _is_solver_tag(str(item)) and _has_solver_origin(item) for item in chain
    )


def classify_failure(
    error: BaseException,
    *,
    precision_metrics: Mapping[str, Any] | None = None,
) -> str:
    if isinstance(error, RawEq9WrapperLimit):
        return "raw_eq9_wrapper_limit"
    if isinstance(error, (SourceIntegrityError, ProbeInitialStateError)):
        return "provenance"
    if isinstance(error, NonFiniteError):
        return "nonfinite"
    if isinstance(error, (MemoryStatsError, BudgetExceededError, DeadlineExceededError)):
        return "guard"
    if isinstance(error, PrecisionPolicyInputError):
        return "transport_input"
    if isinstance(error, CastBackToleranceError):
        return "transport_castback"
    if isinstance(error, SolverPlanError):
        return "transport_plan"
    if isinstance(error, MemoryError):
        return "resource"
    if isinstance(error, OSError):
        return "os"
    if isinstance(error, KeyboardInterrupt):
        return "interrupted"
    if isinstance(error, RuntimeError) and "out of memory" in str(error).lower():
        # torch device OOM errors are RuntimeError subclasses, not MemoryError.
        return "resource"
    if type(error).__name__ == "ProvenanceError":
        return "provenance"
    if _is_solver_failure(error, precision_metrics):
        return "transport_solver"
    return "implementation"


def _guard_record(guard: Any) -> dict[str, Any]:
    return {
        "available": guard is not None,
        "checks": int(getattr(guard, "checks", 0)),
        "last_stage": getattr(guard, "last_stage", None),
        "last_step": getattr(guard, "last_step", None),
        "max_bytes": getattr(guard, "max_bytes", None),
        "metrics": getattr(guard, "last_metrics", None),
    }


def _failure_record(
    *,
    arm: str,
    pcm_enabled: bool,
    steps: int,
    counts: Mapping[str, int],
    guard: Any,
    error: BaseException,
    source_sha256: str,
    protocol_sha256: str,
    last_episode: Mapping[str, Any] | None,
    precision_metrics: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    completed = int(counts.get("optimizer_steps", 0))
    error_record: dict[str, Any] = {
        "type": type(error).__name__,
        "message": str(error),
    }
    if isinstance(error, PrecisionPolicyInputError):
        error_record["code"] = getattr(error, "code", None)
        error_record["marginal"] = getattr(error, "marginal", None)
    if precision_metrics is not None:
        error_record["precision_policy_metrics"] = _json_safe(
            dict(precision_metrics)
        )
    return {
        "schema": FAILURE_SCHEMA,
        "status": "failed",
        "arm": arm,
        "pcm_enabled": pcm_enabled,
        "requested_steps": int(steps),
        "steps_completed": int(counts.get("steps_completed", 0)),
        "optimizer_steps": completed,
        "partial": completed < int(steps),
        "counts": dict(counts),
        "classification": classify_failure(
            error, precision_metrics=precision_metrics
        ),
        "error": error_record,
        "guard": _guard_record(guard),
        "source_sha256": source_sha256,
        "protocol_sha256": protocol_sha256,
        "last_episode": None if last_episode is None else dict(last_episode),
        "next_episode_index": completed,
        "resume_supported": False,
        "retry_performed": False,
        "evaluation_started": False,
    }


def _save_failed_state(
    output: Path,
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    scheduler: Any,
    arm: str,
    pcm_enabled: bool,
    steps: int,
    counts: Mapping[str, int],
    device: str | torch.device,
    recipe: Mapping[str, Any],
    source_sha256: str,
    protocol_sha256: str,
    require_xpu_rng: bool,
) -> str:
    payload = {
        "format": FAILED_STATE_FORMAT,
        "status": "failed",
        "arm": arm,
        "pcm_enabled": pcm_enabled,
        "requested_steps": int(steps),
        "counts": dict(counts),
        "step": int(counts.get("optimizer_steps", 0)),
        "model": model.state_dict(),
        "upstream_model": model.export_upstream_state() if callable(getattr(model, "export_upstream_state", None)) else None,
        "pcm_model": model.pcm.state_dict() if getattr(model, "pcm", None) is not None else None,
        "optimizer": None if optimizer is None else optimizer.state_dict(),
        "scheduler": None if scheduler is None else scheduler.state_dict(),
        "rng": rng_snapshot(device, require_xpu=require_xpu_rng),
        "recipe": dict(recipe),
        "source_sha256": source_sha256,
        "protocol_sha256": protocol_sha256,
        "resume_supported": False,
        "evaluation_started": False,
    }
    return save_torch_exclusive(Path(output) / "failed-state.pt", payload)


# --------------------------------------------------------------------------- #
# Main training loop                                                          #
# --------------------------------------------------------------------------- #


def run_training_loop(
    *,
    model: nn.Module,
    loss_fn: Callable[[Mapping[str, Any], torch.Tensor], Any],
    bindings: Sequence[Mapping[str, Any]],
    output: str | Path,
    arm: str,
    pcm_enabled: bool,
    steps: int,
    seed: int,
    checkpoint_steps: Sequence[int],
    guard: Any,
    recipe: Mapping[str, Any],
    protocol_sha256: str,
    source_sha256: str,
    manifest: Mapping[str, Any],
    teacher: Mapping[str, Any],
    coco: Mapping[str, Any],
    config: Mapping[str, Any],
    device: str | torch.device = "cpu",
    torch_mod: Any = torch,
    require_xpu_rng: bool = False,
    verify_saved_checkpoints: bool = True,
    source_check: Callable[[], bool] | None = None,
    create_output: bool = True,
    learning_rate: float = 0.001,
    momentum: float = 0.9,
    weight_decay: float = 0.0005,
    step_size: int = 1000,
    gamma: float = 0.95,
) -> dict[str, Any]:
    """Run exactly one arm; no resume, retry, evaluation, or silent repair."""
    if arm not in ("off", "on"):
        raise ValueError("arm must be 'off' or 'on'")
    if bool(pcm_enabled) != (arm == "on"):
        raise ValueError("arm and pcm_enabled disagree")
    if arm == "off" and getattr(model, "pcm", None) is not None:
        raise ValueError("PCM-off arm model unexpectedly exposes a PCM module")
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
        raise ValueError("steps must be a positive integer; zero-episode success is forbidden")
    if len(bindings) < steps:
        raise ValueError(
            "the frozen episode stream is shorter than the requested updates; "
            "a zero/short run is not reported as completed"
        )
    checkpoint_steps = tuple(int(value) for value in checkpoint_steps)
    if checkpoint_steps != tuple(sorted(set(checkpoint_steps))):
        raise ValueError("checkpoint steps must be sorted and unique")
    if not checkpoint_steps or checkpoint_steps[0] != 0 or checkpoint_steps[-1] != steps:
        raise ValueError("checkpoint steps must start at 0 and end at the requested step")
    if any(value < 0 or value > steps for value in checkpoint_steps):
        raise ValueError("checkpoint steps must lie in [0, steps]")
    if source_check is not None and not source_check():
        raise SourceIntegrityError("source hashes differ from the frozen plan before training")

    output_path = Path(output)
    if create_output:
        if output_path.exists() or output_path.is_symlink():
            raise FileExistsError(f"refusing to reuse output directory {output_path}")
        output_path.mkdir(parents=True, exist_ok=False)
    elif not output_path.is_dir():
        raise FileNotFoundError(f"output directory does not exist: {output_path}")
    counts = {
        "steps_completed": 0,
        "optimizer_steps": 0,
        "episodes_loaded": 0,
        "forwards": 0,
        "losses": 0,
        "backwards": 0,
        "bank_updates": 0,
        "checkpoints_saved": 0,
        "guard_checks": 0,
    }
    started = time.monotonic()
    last_episode: dict[str, Any] | None = None
    steps_stream = None
    optimizer: torch.optim.Optimizer | None = None
    scheduler: Any = None
    recipe_document: dict[str, Any] = {}
    try:
        recipe_document = dict(recipe)
        (output_path / "checkpoints").mkdir(exist_ok=False)
        if (output_path / "recipe.json").exists():
            raise FileExistsError("refusing to reuse recipe.json")

        random.seed(seed)
        np.random.seed(seed)
        torch_mod.manual_seed(seed)
        if torch.device(device).type == "xpu":
            xpu = getattr(torch_mod, "xpu", None)
            if xpu is None or not xpu.is_available():
                raise MemoryStatsError("XPU execution requested but XPU is unavailable")
            xpu.manual_seed_all(seed)

        optimizer, optimizer_config = make_optimizer(
            model,
            learning_rate=learning_rate,
            momentum=momentum,
            weight_decay=weight_decay,
        )
        scheduler, scheduler_config = make_scheduler(
            optimizer, step_size=step_size, gamma=gamma
        )
        model.train()

        initial_hashes = _state_hashes(model)
        recipe_document = {
            **dict(recipe),
            "schema": RECIPE_SCHEMA,
            "arm": arm,
            "pcm_enabled": pcm_enabled,
            "crr_enabled": False,
            "dice_enabled": False,
            "augmentation": False,
            "steps": steps,
            "seed": seed,
            "device": str(device),
            "environment": {
                "python": sys.version.split()[0],
                "python_executable": sys.executable,
                "python_implementation": sys.implementation.name,
                "numpy": str(np.__version__),
                "torch": str(torch.__version__),
                "version_binding": (
                    "recorded only; exact interpreter and package versions are not "
                    "frozen or enforced"
                ),
            },
            "optimizer": optimizer_config,
            "scheduler": scheduler_config,
            "initial_state": {
                **dict(recipe.get("initial_state", {})),
                **initial_hashes,
            },
            "source_sha256": source_sha256,
            "protocol_sha256": protocol_sha256,
            "manifest": dict(manifest),
            "teacher": dict(teacher),
            "coco": dict(coco),
            "episode_bindings": [dict(item) for item in bindings[:steps]],
            "episode_bindings_sha256": canonical_sha256(
                [dict(item) for item in bindings[:steps]]
            ),
            "heldout_data": False,
            "evaluation_started": False,
            "retry": "none",
            "resume": "none",
        }
        write_json_exclusive(output_path / "recipe.json", recipe_document)
        if guard is not None:
            guard("before_training", 0)
            counts["guard_checks"] += 1
        save_checkpoint(
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            output=output_path,
            step=0,
            next_episode=bindings[0],
            arm=arm,
            pcm_enabled=pcm_enabled,
            seed=seed,
            config=config,
            recipe=recipe_document,
            source_sha256=source_sha256,
            protocol_sha256=protocol_sha256,
            manifest=manifest,
            teacher=teacher,
            coco=coco,
            counts=counts,
            device=device,
            require_xpu_rng=require_xpu_rng,
            verify_saved=verify_saved_checkpoints,
        )
        counts["checkpoints_saved"] += 1
        if guard is not None:
            guard("after_checkpoint", 0)
            counts["guard_checks"] += 1
        if source_check is not None and not source_check():
            raise SourceIntegrityError("source hashes changed while writing step 0")
        steps_stream = (output_path / "steps.jsonl").open("x", encoding="utf-8")
        for step in range(steps):
            binding = bindings[step]
            last_episode = dict(binding)
            verify_archive(binding)
            support, query, mask, target = load_episode_tensors(binding, device)
            counts["episodes_loaded"] += 1
            optimizer.zero_grad(set_to_none=True)
            if guard is not None:
                guard("before_forward", step)
                counts["guard_checks"] += 1
            try:
                outputs = model(support, query, mask, class_id=int(binding["class_id"]))
            except ValueError as error:
                text = str(error).lower()
                if arm == "on" and "pcm" in text and "finite" in text:
                    raise RawEq9WrapperLimit(
                        "the existing PCM wrapper failed closed on a non-finite raw "
                        f"Eq.9 scalar: {error}; this is a wrapper limitation, not "
                        "evidence that the adapted objective failed"
                    ) from error
                raise
            counts["forwards"] += 1
            if not isinstance(outputs, Mapping) or "logits" not in outputs:
                raise ValueError("model must return a mapping containing logits")
            validate_pcm_forward(outputs, arm=arm)
            result = loss_fn(outputs, target)
            total, components = _loss_total(result)
            counts["losses"] += 1
            if guard is not None:
                guard("after_loss", step)
                counts["guard_checks"] += 1
            total.backward()
            counts["backwards"] += 1
            seen_gradient = False
            for name, parameter in model.named_parameters():
                if parameter.grad is None:
                    continue
                seen_gradient = True
                if not bool(torch.isfinite(parameter.grad).all()):
                    raise NonFiniteError(f"gradient for {name} is non-finite")
            if not seen_gradient:
                raise RuntimeError("backward produced no parameter gradients")
            if guard is not None:
                guard("before_optimizer", step)
                counts["guard_checks"] += 1
            # Record the rate the optimizer is about to use, not the next rate
            # that scheduler.step() computes afterwards.
            learning_rate_used = float(optimizer.param_groups[0]["lr"])
            optimizer.step()
            counts["optimizer_steps"] += 1
            for name, parameter in model.named_parameters():
                if not bool(torch.isfinite(parameter).all()):
                    raise NonFiniteError(f"parameter {name} became non-finite after optimizer.step()")
            if bool(getattr(model, "bank_update_enabled", False)):
                raise RuntimeError("CRR bank update unexpectedly pending; CRR must be off")
            scheduler.step()
            counts["steps_completed"] += 1
            row = {
                "step": counts["steps_completed"],
                "optimizer_steps": counts["optimizer_steps"],
                "episode_index": int(binding["index"]),
                "episode_path": str(binding["path"]),
                "episode_sha256": str(binding["sha256"]),
                "class_id": int(binding["class_id"]),
                "support_patient": binding["support_patient"],
                "query_patient": binding["query_patient"],
                "loss": float(total.detach().cpu().item()),
                "segmentation": None if components["segmentation"] is None else float(components["segmentation"].detach().cpu().item()),
                "adapted": None if components["adapted"] is None else float(components["adapted"].detach().cpu().item()),
                "raw_eq9": None if components["raw_eq9"] is None else float(components["raw_eq9"].detach().cpu().item()),
                "coefficient": None if not isinstance(result, Mapping) else result.get("coefficient"),
                "learning_rate": learning_rate_used,
                "episodes_loaded": counts["episodes_loaded"],
                "forwards": counts["forwards"],
                "losses": counts["losses"],
                "backwards": counts["backwards"],
                "bank_updates": counts["bank_updates"],
                "elapsed_seconds": float(time.monotonic() - started),
            }
            steps_stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
            steps_stream.flush()
            os.fsync(steps_stream.fileno())
            if guard is not None:
                guard("after_update", step)
                counts["guard_checks"] += 1
            if step + 1 in checkpoint_steps:
                save_checkpoint(
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    output=output_path,
                    step=step + 1,
                    next_episode=bindings[step + 1] if step + 1 < len(bindings) else None,
                    arm=arm,
                    pcm_enabled=pcm_enabled,
                    seed=seed,
                    config=config,
                    recipe=recipe_document,
                    source_sha256=source_sha256,
                    protocol_sha256=protocol_sha256,
                    manifest=manifest,
                    teacher=teacher,
                    coco=coco,
                    counts=counts,
                    device=device,
                    require_xpu_rng=require_xpu_rng,
                    verify_saved=verify_saved_checkpoints,
                )
                counts["checkpoints_saved"] += 1
                if guard is not None:
                    guard("after_checkpoint", step + 1)
                    counts["guard_checks"] += 1
                if source_check is not None and not source_check():
                    raise SourceIntegrityError("source hashes changed during training")
        if steps_stream is not None:
            steps_stream.close()
            steps_stream = None
        if guard is not None:
            guard("final", steps)
            counts["guard_checks"] += 1
        if source_check is not None and not source_check():
            raise SourceIntegrityError("source hashes changed before the completed summary")
        if counts["steps_completed"] != steps or counts["optimizer_steps"] != steps:
            raise RuntimeError(
                "training did not complete the requested updates; refusing a false success"
            )
        if counts["bank_updates"] != 0:
            raise RuntimeError("CRR bank updates are forbidden in this experiment")
        guard_metrics = require_allocator_metrics(getattr(guard, "last_metrics", None)) if guard is not None else None
        summary = {
            "schema": SUMMARY_SCHEMA,
            "status": "completed",
            "arm": arm,
            "pcm_enabled": pcm_enabled,
            "steps_requested": steps,
            "steps_completed": counts["steps_completed"],
            "optimizer_steps": counts["optimizer_steps"],
            "episodes_loaded": counts["episodes_loaded"],
            "forwards": counts["forwards"],
            "losses": counts["losses"],
            "backwards": counts["backwards"],
            "bank_updates": counts["bank_updates"],
            "checkpoints_saved": counts["checkpoints_saved"],
            "checkpoints": [
                str((output_path / "checkpoints" / f"step-{value:04d}.pt").resolve())
                for value in checkpoint_steps
            ],
            "seed": seed,
            "device": str(device),
            "source_sha256": source_sha256,
            "protocol_sha256": protocol_sha256,
            "guard": _guard_record(guard),
            "guard_metrics": guard_metrics,
            "elapsed_seconds": float(time.monotonic() - started),
            "resume_supported": False,
            "evaluation_started": False,
            "heldout_data": False,
        }
        write_json_once(
            output_path / "execution-safety.json",
            {
                "schema": "pmcr-paired-gt-safety-v1",
                "arm": arm,
                "max_bytes": getattr(guard, "max_bytes", None),
                "checks": getattr(guard, "checks", 0),
                "last_stage": getattr(guard, "last_stage", None),
                "last_step": getattr(guard, "last_step", None),
                "metrics": guard_metrics,
                "peak_scope": "per-process XPU allocator peaks; not a hard shared-device cap",
            },
        )
        write_json_exclusive(output_path / "summary.json", summary)
        return summary
    except BaseException as error:
        if steps_stream is not None:
            with contextlib.suppress(Exception):
                steps_stream.close()
        failure = _failure_record(
            arm=arm,
            pcm_enabled=pcm_enabled,
            steps=steps,
            counts=counts,
            guard=guard,
            error=error,
            source_sha256=source_sha256,
            protocol_sha256=protocol_sha256,
            last_episode=last_episode,
            precision_metrics=precision_policy_metrics(model),
        )
        failure["failed_state_preservation"] = (
            "primary failure is durable; preservation outcome is recorded "
            "separately in failed-state.json"
        )
        # Persist the primary failure evidence before attempting the larger
        # failed-state serialization, which can block or fail under pressure.
        write_json_once(output_path / "failure.json", failure)
        preservation_error = None
        failed_state_sha = None
        try:
            failed_state_sha = _save_failed_state(
                output_path,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                arm=arm,
                pcm_enabled=pcm_enabled,
                steps=steps,
                counts=counts,
                device=device,
                recipe=recipe_document,
                source_sha256=source_sha256,
                protocol_sha256=protocol_sha256,
                require_xpu_rng=require_xpu_rng,
            )
        except Exception as preservation_failure:  # noqa: BLE001 - preservation must not mask the failure
            preservation_error = (
                f"{type(preservation_failure).__name__}: {preservation_failure}"
            )
        if failed_state_sha is not None:
            failure["failed_state_sha256"] = failed_state_sha
        if preservation_error is not None:
            failure["failed_state_error"] = preservation_error
        write_json_once(
            output_path / "failed-state.json",
            {
                "schema": "pmcr-paired-gt-failed-state-record-v1",
                "status": "failed" if preservation_error else "preserved",
                "failed_state_preserved": preservation_error is None,
                "failed_state_sha256": failed_state_sha,
                "error": preservation_error,
                "primary_failure_record": "failure.json",
                "resume_supported": False,
                "evaluation_started": False,
            },
        )
        write_json_once(
            output_path / "execution-safety.json",
            {
                "schema": "pmcr-paired-gt-safety-v1",
                "arm": arm,
                "max_bytes": getattr(guard, "max_bytes", None),
                "checks": getattr(guard, "checks", 0),
                "last_stage": getattr(guard, "last_stage", None),
                "last_step": getattr(guard, "last_step", None),
                "metrics": getattr(guard, "last_metrics", None),
                "peak_scope": "per-process XPU allocator peaks; not a hard shared-device cap",
                "failure": failure["classification"],
            },
        )
        raise TrainingAborted(failure) from error
    finally:
        with contextlib.suppress(Exception):
            if steps_stream is not None:
                steps_stream.close()
