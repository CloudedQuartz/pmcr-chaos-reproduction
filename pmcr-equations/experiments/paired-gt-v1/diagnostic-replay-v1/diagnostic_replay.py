"""Single, zero-update diagnostic replay plan for the failed PCM-on arm.

This module exists because the PCM-on arm failed on episode index 25 inside
``adapted_pcm_loss`` with an exactly-zero absolute-L1 mass.  It is **not** a
training continuation and **not** an exact pre-failure replay: the preserved
``failed-state.pt`` was written after the failing forward, so its BN buffers
already include that forward and its RNG state already includes whatever the
failing forward consumed.

The default path is plan-only and imports no Torch, NumPy, model, weights or
episode arrays.  Only file bytes are hashed.  ``--execute`` is explicit and
performs exactly one diagnostic forward, one adapted-loss re-evaluation on the
already-returned PCM mapping, and no backward, optimizer, scheduler, bank
update, repair, fallback, retry, resume or held-out evaluation.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.util
import json
import math
import os
import random
import sys
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
PAIRED = HERE.parent
ROOT = HERE.parents[2]

SCHEMA = "pmcr-paired-gt-diagnostic-replay-plan-v1"
OUTPUT_SCHEMA = "pmcr-paired-gt-diagnostic-replay-result-v1"
RESULT_TYPE = "diagnostic-only-not-training"
LABEL = (
    "single zero-update diagnostic forward from the post-failure checkpoint; "
    "not an exact pre-failure replay; not training"
)

TRAINING_PLAN_PATH = PAIRED / "frozen-plan-v3.json"
RUN_DIR = PAIRED / "runs" / "paired-v1" / "on"
FAILURE_PATH = RUN_DIR / "failure.json"
FAILED_STATE_RECORD_PATH = RUN_DIR / "failed-state.json"
CHECKPOINT_PATH = RUN_DIR / "failed-state.pt"
SOURCE_INTEGRITY_PATH = RUN_DIR / "source-integrity.json"
EXECUTION_SAFETY_PATH = RUN_DIR / "execution-safety.json"
EPISODE_PATH = (
    ROOT / "experiments" / "staged-v1" / "episodes-gt-v2" / "0025.npz"
)
TRAINING_SOURCE_PATH = PAIRED / "training.py"
PLAN_SOURCE_PATH = PAIRED / "plan.py"
ADAPTED_LOSS_PATH = ROOT / "experiments" / "adapted-pcm-v1" / "adapted_pcm_loss.py"
PRECISION_POLICY_PATH = (
    ROOT / "experiments" / "pcm-ambiguity-probes-v1" / "precision_policy.py"
)

MAX_BYTES = 4 * 1024**3
EPISODE_INDEX = 25
NEAR_ZERO = 1e-12
SATURATION_EPSILON = 1e-6
CAPTURE_TENSOR_BYTES = 16 * 1024**2
CAPTURE_TOTAL_BYTES = 64 * 1024**2
PROJECTION_NAMES = (
    "support_q",
    "support_k",
    "support_v",
    "query_q",
    "query_k",
    "query_v",
    "joint_q",
    "joint_k",
    "joint_v",
)

# Only these exact ValueError messages from the frozen adapted loss are treated
# as measured loss-domain outcomes.  OOM, guard/resource failures, unexpected
# exceptions and contract violations are re-raised so the caller records them
# in ``failures`` and leaves the loss-domain verdict undecidable.
ADAPTED_LOSS_DOMAIN_MESSAGES = (
    "pcm_output['mb'] contains non-finite values",
    "pcm_output['diagnostics']['transport_loss'] contains non-finite values",
    "matched contains non-finite values",
    "reference contains non-finite values",
    "matched absolute L1 mass is non-finite",
    "reference absolute L1 mass is non-finite",
    "matched must have a positive absolute L1 mass",
    "reference must have a positive absolute L1 mass",
    "adapted PCM loss is non-finite",
)

REQUIRED_TORCH_VERSION = "2.12.0+xpu"
REQUIRED_PYTHON_VERSION = "3.12"
EXPECTED_RUNTIME_VENV = ROOT.parent / "base" / ".venv-xpu212"
EXPECTED_RUNTIME_PYTHON = EXPECTED_RUNTIME_VENV / "bin" / "python"

# These reasons are deliberately narrower than the earlier text: the preserved
# checkpoint records RNG streams that are unchanged from earlier checkpoints,
# which does not establish that the failing forward consumed RNG.  Bitwise
# kernel determinism across the replay is likewise unproven.
NOT_EXACT_PREFAILURE_REPLAY_REASONS = (
    "failed-state.pt was written after the failing forward",
    (
        "BN buffers changed: the checkpoint was written after the failing "
        "forward and already includes it"
    ),
    (
        "RNG streams recorded in the checkpoint are unchanged from earlier "
        "checkpoints per passive inspection; this does not establish whether "
        "the failing forward consumed RNG"
    ),
    (
        "native kernel numerical determinism across the replay is unverified; "
        "floating transport metrics need not be bitwise identical"
    ),
    "this is one diagnostic forward, not training update 26",
)

TRAINING_PLAN_FILE_SHA256 = (
    "7a3a12fc8593e56948853dcffb25a8edddb5dda89f4c6d50152aa5cd0533555c"
)
TRAINING_PLAN_CANONICAL_SHA256 = (
    "696d179f9042b0f2249a6a45d8e5d0c5e261fd1cc85f4e81c14fbc3d7e270c57"
)
SOURCE_MANIFEST_SHA256 = (
    "7f23151e42ab1d02d68a920899028713a759dd421c763792038a7b6630c4b37e"
)
PROTOCOL_SHA256 = (
    "8272738ccfb8e2c6cfb38b66b625ff2a5d24d8f9fdf975b3c1461e1a3c639862"
)
TEACHER_SHA256 = (
    "27a2e6c5b00d70828ebca6cc026c2dcb298e2b2943fc4d78dca4de815bd96b28"
)
COCO_SHA256 = (
    "586e9e4e203fcbf17e1ad45533d8d33ab133fc762bf03101c5dd743995c08c0d"
)
MANIFEST_SHA256 = (
    "cd10d4817c664a9dd840f08cbfb86011b3fc277885523d1e7fde20852842ab3c"
)
MANIFEST_CANONICAL_SHA256 = (
    "6a6d7a4161c50e7c2b016286cfff07f4c5bd7e3e0e6f3f9fac56d4fe3a140f09"
)
ARCHIVE_HASHES_SHA256 = (
    "1d4edd64dfec37b4d8582bdfcdb48305dbe2f880355e6a107b50d2dfcfca9b46"
)
EPISODE_ORDER_SHA256 = (
    "5d3195adec606aecc43f0212da87a6f1de3988f71f3db923cca52679f9472c3d"
)
FAILURE_FILE_SHA256 = (
    "4af3dea218bb1c9ea132f2336d7dec07d7a432c39138c280cb2388ed9194964c"
)
FAILURE_CANONICAL_SHA256 = (
    "0d3be76a3dae68e95c0c07d245fd1c2578da7d5d630dac6d46c74248d68903f6"
)
FAILED_STATE_RECORD_SHA256 = (
    "235036a7fabd24360607883d715d2e8d87cec6add4a02c0486068d9e864847cd"
)
SOURCE_INTEGRITY_SHA256 = (
    "42460626331f563c2c9dc097f10860c992ffc7fa6b1d236f4eb1e0cac0374502"
)
EXECUTION_SAFETY_SHA256 = (
    "a054a5f09b3792e340eaeb59e8ef3f6eeb912fcfdd07bd77cbd10edad831b9be"
)
CHECKPOINT_SHA256 = (
    "60c646f55f46229a2d0c34da11c147305998f8f6c649c05629854aa3e945cfe9"
)
CHECKPOINT_BYTES = 414917687
EPISODE_SHA256 = (
    "38f5dea63b3c59710377c5f1f18001ae3a3fd59132a55fcf548f81fbc36a9681"
)
EPISODE_BYTES = 1254773

EXPECTED_FAILURE_COUNTS = {
    "backwards": 25,
    "bank_updates": 0,
    "checkpoints_saved": 2,
    "episodes_loaded": 26,
    "forwards": 26,
    "guard_checks": 104,
    "losses": 25,
    "optimizer_steps": 25,
    "steps_completed": 25,
}
EXPECTED_FAILED_STATE_COUNTS = dict(EXPECTED_FAILURE_COUNTS)

EXPECTED_MODEL_STATE_SHA256 = (
    "46b3daed3ccaedf616e1dea61ae8a082e57b1f6b65c37b89e61b761fc1eed849"
)
EXPECTED_AUTHOR_STATE_SHA256 = (
    "bb44bbfe0246042881bfcb1996e35f49f416a3fac54496da025ce78bf19a38e0"
)
EXPECTED_PCM_STATE_SHA256 = (
    "f2a9d205ed278fe9a8dcd8bee57c3427cdd2f5c396b0fa10b912cee9920b713c"
)
EXPECTED_PCM_HEAD_SHA256 = EXPECTED_PCM_STATE_SHA256
EXPECTED_PARAMETER_SHA256 = (
    "01ab14c857a4c9fd402a3b868e321ea9d78a3c859d89ffd54a1e28de3646c6b1"
)
EXPECTED_BUFFER_SHA256 = (
    "4ae1e91e5083681215da88decc7201d525c70292be8d9d24217c658a954e0d9e"
)
EXPECTED_BN_BUFFER_SHA256 = EXPECTED_BUFFER_SHA256
EXPECTED_STATE_ENTRIES = 672
EXPECTED_PARAMETER_ENTRIES = 342
EXPECTED_BUFFER_ENTRIES = 330
EXPECTED_OPTIMIZER_STATE_ENTRIES = 322
EXPECTED_OPTIMIZER_PARAM_COUNT = 342
EXPECTED_SCHEDULER_LAST_EPOCH = 25
EXPECTED_SCHEDULER_STEP_COUNT = 26
EXPECTED_RNG_DIGEST = (
    "fbe0747f182ff1e9168b6dabcff6122e5e067a51519031a53932fc8aa9b3375f"
)
EXPECTED_RNG_XPU_DIGEST = (
    "8af47981752664759da8eb88ecbd5e83227b5ca4fb5dfad76a839dbe2aea059e"
)

INITIAL_STATE = {
    "author_state_sha256": "4fc9e9c0d85fa2333e65a7c320e760edf558a3f94cb5640b9c4fd9d214cff5f8",
    "buffer_sha256": "1a9a489c4acd822b15a1e2625e6a68cf6f829c30066fc012932c77d99a724620",
    "model_state_sha256": "202683750d50bdeb3c780ecec634f5d2778c2e6048f2fd16b9c0c2b49b715d5b",
    "parameter_sha256": "bddf26a5718d9555370356bac5dec57577cd0654db6c2ddab4710a1733c449bd",
    "pcm_head_sha256": "8931d0d77b0735127bbd1d3f268dd82f1339ab3731143a1f295cad44155aa81b",
    "pcm_state_sha256": "8931d0d77b0735127bbd1d3f268dd82f1339ab3731143a1f295cad44155aa81b",
    "preflight_trusted_alone": False,
    "probe_author_match": True,
    "probe_author_state_sha256": "4fc9e9c0d85fa2333e65a7c320e760edf558a3f94cb5640b9c4fd9d214cff5f8",
    "probe_pcm_head_match": True,
    "probe_pcm_head_sha256": "8931d0d77b0735127bbd1d3f268dd82f1339ab3731143a1f295cad44155aa81b",
}
EXPECTED_CHECKPOINT_RECIPE = {
    "plan_sha256": TRAINING_PLAN_CANONICAL_SHA256,
    "experiment": "paired-gt-v1",
    "steps": 1000,
    "seed": 1234,
    "arm": "on",
    "pcm_enabled": True,
    "source_sha256": SOURCE_MANIFEST_SHA256,
    "protocol_sha256": PROTOCOL_SHA256,
}
EXPECTED_INITIAL_EPISODE = {
    "bytes": EPISODE_BYTES,
    "class_id": 4,
    "index": EPISODE_INDEX,
    "path": "0025.npz",
    "query_augment_seed": 732970268,
    "query_patient": "39",
    "rejected_draws": 0,
    "resolved_path": str(EPISODE_PATH),
    "sha256": EPISODE_SHA256,
    "stage": "gt",
    "support_augment_seed": 1806823699,
    "support_patient": "33",
}


class DiagnosticPlanError(RuntimeError):
    """The diagnostic plan or its canonical hash is malformed."""


class EvidenceIntegrityError(RuntimeError):
    """A frozen input, checkpoint, source or episode no longer matches the plan."""


class DiagnosticEnvironmentError(RuntimeError):
    """The interpreter/runtime identity or XPU environment is not the required one."""


class DiagnosticStateRestoreError(RuntimeError):
    """State/RNG/gradient/training-mode restoration failed and is fatal."""

    def __init__(self, message: str, record: Mapping[str, Any]):
        super().__init__(message)
        self.record = dict(record)


# --------------------------------------------------------------------------- #
# Small file / JSON helpers                                                   #
# --------------------------------------------------------------------------- #


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()


def _plan_sha256(document: Mapping[str, Any]) -> str:
    detached = dict(document)
    detached.pop("plan_sha256", None)
    return canonical_sha256(detached)


def _read_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as stream:
        return json.load(stream)


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return f"<{type(value).__name__}>"


def _bounded_text(value: Any, limit: int = 500) -> str:
    text = str(value)
    return text if len(text) <= limit else text[:limit] + "...[truncated]"


def _finite_float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _plan_initial_state(plan_doc: Mapping[str, Any]) -> dict[str, Any] | None:
    initial = plan_doc.get("initial_state")
    if isinstance(initial, Mapping):
        return dict(initial)
    failed_state = plan_doc.get("failed_state")
    if isinstance(failed_state, Mapping):
        fallback = failed_state.get("initial_state")
        if isinstance(fallback, Mapping):
            return dict(fallback)
    return None


def _capture_caps(observation_plan: Mapping[str, Any]) -> tuple[int, int]:
    """Return capture caps strictly bounded by the predeclared constants.

    Missing, non-integer, non-positive or oversized values fail closed even when
    the caller supplies a matching expected-plan hash; a hash only binds the
    document, it does not authorize a larger capture budget.
    """
    limits = {
        "capture_tensor_bytes": CAPTURE_TENSOR_BYTES,
        "capture_total_bytes": CAPTURE_TOTAL_BYTES,
    }
    values: dict[str, int] = {}
    for key, maximum in limits.items():
        value = observation_plan.get(key)
        if isinstance(value, bool) or not isinstance(value, int):
            raise DiagnosticPlanError(
                f"diagnostic plan {key} must be an integer, got {value!r}"
            )
        if value < 1 or value > maximum:
            raise DiagnosticPlanError(
                f"diagnostic plan {key}={value} is outside the predeclared "
                f"range 1..{maximum}"
            )
        values[key] = value
    if values["capture_tensor_bytes"] > values["capture_total_bytes"]:
        raise DiagnosticPlanError(
            "diagnostic plan per-tensor capture cap exceeds the total capture cap"
        )
    return values["capture_tensor_bytes"], values["capture_total_bytes"]


@contextlib.contextmanager
def _deadline_scope(guard: Any):
    helper = getattr(guard, "deadline_alarm", None)
    if not callable(helper):
        yield
        return
    with helper():
        yield


def _write_json_exclusive(path: str | Path, payload: Mapping[str, Any]) -> None:
    target = Path(path)
    if target.exists() or target.is_symlink():
        raise FileExistsError(f"refusing to overwrite {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    try:
        directory = os.open(target.parent, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def _reserve_output(path: str | Path, payload: Mapping[str, Any]) -> Path:
    target = Path(path)
    if target.exists() or target.is_symlink():
        raise FileExistsError(f"refusing to reuse output path {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(
        target,
        os.O_WRONLY | os.O_CREAT | os.O_EXCL,
        0o600,
    )
    try:
        text = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
        os.write(descriptor, text.encode("utf-8"))
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    return target


def _write_json_atomic(path: str | Path, payload: Mapping[str, Any]) -> None:
    target = Path(path)
    temporary = target.with_name(f".{target.name}.tmp.{os.getpid()}")
    if temporary.exists() or temporary.is_symlink():
        raise FileExistsError(f"temporary output already exists: {temporary}")
    with temporary.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, target)
    try:
        directory = os.open(target.parent, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def _verify_file(
    path: str | Path,
    expected_sha256: str,
    expected_bytes: int | None = None,
) -> dict[str, Any]:
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"missing frozen input: {target}")
    actual_bytes = target.stat().st_size
    if expected_bytes is not None and actual_bytes != int(expected_bytes):
        raise EvidenceIntegrityError(
            f"{target} byte count changed: {actual_bytes} != {expected_bytes}"
        )
    actual_sha = sha256_file(target)
    if actual_sha != expected_sha256:
        raise EvidenceIntegrityError(
            f"{target} SHA-256 changed: {actual_sha} != {expected_sha256}"
        )
    return {"path": str(target), "sha256": actual_sha, "bytes": actual_bytes}


def _assert_output_not_protected(
    path: str | Path,
    plan_doc: Mapping[str, Any],
    plan_path: str | Path | None = None,
) -> None:
    """Refuse an output that aliases the plan or any protected frozen input.

    The ``--plan`` path is protected explicitly even though the diagnostic plan
    does not normally list itself under ``paths``.  Reservation still uses
    ``O_EXCL``, so an existing output path is never overwritten.
    """
    target = Path(path).resolve()
    paths = plan_doc.get("paths")
    if not isinstance(paths, Mapping):
        raise DiagnosticPlanError("diagnostic plan lacks paths")
    protected: set[Path] = set()
    for value in paths.values():
        if isinstance(value, str):
            protected.add(Path(value).resolve())
    if plan_path is not None:
        protected.add(Path(plan_path).resolve())
    protected.add(Path(__file__).resolve())
    protected.add(TRAINING_PLAN_PATH.resolve())
    protected.add(CHECKPOINT_PATH.resolve())
    protected.add(EPISODE_PATH.resolve())
    protected.add(FAILURE_PATH.resolve())
    protected.add(FAILED_STATE_RECORD_PATH.resolve())
    if target in protected:
        raise EvidenceIntegrityError(f"refusing to overwrite a protected input: {target}")
    for protected_path in (CHECKPOINT_PATH.resolve(), EPISODE_PATH.resolve()):
        if target == protected_path:
            raise EvidenceIntegrityError(f"refusing to overwrite a protected input: {target}")


def _parse_deadline(value: str) -> str:
    text = value.strip()
    if text.endswith(("Z", "z")):
        text = text[:-1] + "+00:00"
    try:
        moment = datetime.fromisoformat(text)
    except ValueError as error:
        raise ValueError(f"--deadline-utc must be ISO-8601, got {value!r}") from error
    if moment.tzinfo is None or moment.utcoffset() is None:
        raise ValueError("--deadline-utc must be timezone-aware UTC")
    return moment.astimezone(UTC).isoformat()


def _runtime_identity() -> dict[str, Any]:
    """Return the live interpreter and Torch identity for a real execute."""
    import torch as torch_module

    torch_file = getattr(torch_module, "__file__", None)
    return {
        "executable": str(Path(sys.executable)),
        "resolved_executable": str(Path(sys.executable).resolve()),
        "prefix": str(Path(sys.prefix)),
        "resolved_prefix": str(Path(sys.prefix).resolve()),
        "python_version": (
            f"{sys.version_info.major}.{sys.version_info.minor}."
            f"{sys.version_info.micro}"
        ),
        "torch_version": str(torch_module.__version__),
        "torch_file": (
            None if torch_file is None else str(Path(torch_file).resolve())
        ),
    }


def _runtime_identity_problems(
    identity: Mapping[str, Any],
    *,
    expected_executable: str | Path = EXPECTED_RUNTIME_PYTHON,
    expected_prefix: str | Path = EXPECTED_RUNTIME_VENV,
    required_torch_version: str = REQUIRED_TORCH_VERSION,
) -> list[str]:
    """Return identity mismatches without importing Torch (testable/pure)."""
    expected_executable_text = str(Path(expected_executable))
    expected_prefix_text = str(Path(expected_prefix))
    problems: list[str] = []
    if identity.get("executable") != expected_executable_text:
        problems.append(
            f"python executable {identity.get('executable')!r} is not "
            f"{expected_executable_text!r}"
        )
    if identity.get("prefix") != expected_prefix_text:
        problems.append(
            f"python prefix {identity.get('prefix')!r} is not "
            f"{expected_prefix_text!r}"
        )
    if identity.get("torch_version") != required_torch_version:
        problems.append(
            f"torch version {identity.get('torch_version')!r} is not "
            f"{required_torch_version!r}"
        )
    python_version = identity.get("python_version")
    if not isinstance(python_version, str) or not python_version.startswith(
        REQUIRED_PYTHON_VERSION + "."
    ):
        problems.append(
            f"python version {python_version!r} is not {REQUIRED_PYTHON_VERSION}.x"
        )
    return problems


def _enforce_runtime_identity() -> dict[str, Any]:
    try:
        identity = _runtime_identity()
    except BaseException as error:
        raise DiagnosticEnvironmentError(
            "real --execute could not import the required Torch runtime: "
            f"{type(error).__name__}: {_bounded_text(error)}"
        ) from error
    problems = _runtime_identity_problems(identity)
    if problems:
        raise DiagnosticEnvironmentError(
            "real --execute requires the project .venv-xpu212 interpreter with "
            f"torch {REQUIRED_TORCH_VERSION}: " + "; ".join(problems)
        )
    return identity


# --------------------------------------------------------------------------- #
# Module loading (plan path deliberately avoids Torch and NumPy)              #
# --------------------------------------------------------------------------- #


def _load_module(name: str, path: Path):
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


def load_plan_module(root: str | Path = ROOT):
    root_path = str(Path(root))
    if root_path not in sys.path:
        sys.path.insert(0, root_path)
    return _load_module("paired_gt_v1_plan_for_diagnostic", PAIRED / "plan.py")


def load_training_module(root: str | Path = ROOT):
    root_path = str(Path(root))
    if root_path not in sys.path:
        sys.path.insert(0, root_path)
    return _load_module("paired_gt_v1_training_for_diagnostic", PAIRED / "training.py")


# --------------------------------------------------------------------------- #
# Evidence and plan construction                                              #
# --------------------------------------------------------------------------- #


def _failure_semantics(failure: Mapping[str, Any]) -> dict[str, Any]:
    error = failure.get("error")
    if not isinstance(error, Mapping):
        raise EvidenceIntegrityError("failure.json lacks an error mapping")
    return {
        "schema": failure.get("schema"),
        "status": failure.get("status"),
        "arm": failure.get("arm"),
        "classification": failure.get("classification"),
        "counts": failure.get("counts"),
        "steps_completed": failure.get("steps_completed"),
        "optimizer_steps": failure.get("optimizer_steps"),
        "next_episode_index": failure.get("next_episode_index"),
        "resume_supported": failure.get("resume_supported"),
        "retry_performed": failure.get("retry_performed"),
        "evaluation_started": failure.get("evaluation_started"),
        "source_sha256": failure.get("source_sha256"),
        "protocol_sha256": failure.get("protocol_sha256"),
        "last_episode": failure.get("last_episode"),
        "error": {
            "type": error.get("type"),
            "message": error.get("message"),
            "precision_policy_metrics": error.get("precision_policy_metrics"),
        },
    }


def _select_record(record: Mapping[str, Any], keys: Sequence[str]) -> dict[str, Any]:
    return {key: record.get(key) for key in keys}


def _selected_failed_record(record: Mapping[str, Any]) -> dict[str, Any]:
    return _select_record(
        record,
        (
            "schema",
            "status",
            "failed_state_preserved",
            "failed_state_sha256",
            "primary_failure_record",
            "resume_supported",
            "evaluation_started",
            "error",
        ),
    )


def _selected_source_integrity(record: Mapping[str, Any]) -> dict[str, Any]:
    return _select_record(
        record,
        (
            "source_sha256_before",
            "source_sha256_after",
            "sources_unchanged",
            "upstream_unchanged",
        ),
    )


def _selected_execution_safety(record: Mapping[str, Any]) -> dict[str, Any]:
    return _select_record(
        record,
        (
            "arm",
            "checks",
            "failure",
            "last_stage",
            "last_step",
            "max_bytes",
            "metrics",
            "peak_scope",
            "schema",
        ),
    )


def verify_evidence_files(plan_doc: Mapping[str, Any]) -> dict[str, Any]:
    """Verify frozen evidence files and their embedded semantics without Torch."""
    paths = plan_doc.get("paths")
    if not isinstance(paths, Mapping):
        raise DiagnosticPlanError("diagnostic plan lacks paths")
    on_failure = plan_doc.get("on_failure")
    failed_state = plan_doc.get("failed_state")
    episode = plan_doc.get("episode")
    source_integrity = plan_doc.get("source_integrity")
    execution_safety = plan_doc.get("execution_safety")
    for name, value in (
        ("on_failure", on_failure),
        ("failed_state", failed_state),
        ("episode", episode),
        ("source_integrity", source_integrity),
        ("execution_safety", execution_safety),
    ):
        if not isinstance(value, Mapping):
            raise DiagnosticPlanError(f"diagnostic plan lacks {name}")

    failure_path = paths.get("failure")
    failure = _read_json(failure_path)
    if sha256_file(failure_path) != on_failure.get("file_sha256"):
        raise EvidenceIntegrityError("failure.json byte hash differs from the plan")
    if canonical_sha256(failure) != on_failure.get("canonical_sha256"):
        raise EvidenceIntegrityError("failure.json canonical hash differs from the plan")
    if _failure_semantics(failure) != on_failure.get("semantics"):
        raise EvidenceIntegrityError("failure.json semantics differ from the plan")
    if failure.get("counts") != EXPECTED_FAILURE_COUNTS:
        raise EvidenceIntegrityError("failure.json counts differ from the frozen counts")
    if failure.get("status") != "failed" or failure.get("arm") != "on":
        raise EvidenceIntegrityError("failure.json status/arm differ")
    if failure.get("resume_supported") is not False:
        raise EvidenceIntegrityError("failure.json unexpectedly supports resume")
    if failure.get("retry_performed") is not False:
        raise EvidenceIntegrityError("failure.json records a retry")
    if failure.get("evaluation_started") is not False:
        raise EvidenceIntegrityError("failure.json started evaluation")
    if failure.get("source_sha256") != SOURCE_MANIFEST_SHA256:
        raise EvidenceIntegrityError("failure.json source hash differs")
    if failure.get("protocol_sha256") != PROTOCOL_SHA256:
        raise EvidenceIntegrityError("failure.json protocol hash differs")
    if failure.get("last_episode") != episode:
        raise EvidenceIntegrityError("failure.json last_episode differs from the plan")
    if failure.get("error", {}).get("type") != "ValueError":
        raise EvidenceIntegrityError("failure.json error type differs")
    if failure.get("error", {}).get("message") != (
        "matched must have a positive absolute L1 mass"
    ):
        raise EvidenceIntegrityError("failure.json error message differs")

    failed_record_path = paths.get("failed_state_record")
    failed_record = _read_json(failed_record_path)
    if sha256_file(failed_record_path) != failed_state.get("record_file_sha256"):
        raise EvidenceIntegrityError("failed-state.json byte hash differs from the plan")
    if _selected_failed_record(failed_record) != failed_state.get("record"):
        raise EvidenceIntegrityError("failed-state.json semantics differ from the plan")
    if failed_record.get("failed_state_sha256") != CHECKPOINT_SHA256:
        raise EvidenceIntegrityError("failed-state.json checkpoint hash differs")

    checkpoint_path = paths.get("checkpoint")
    _verify_file(
        checkpoint_path,
        failed_state.get("file_sha256"),
        failed_state.get("file_bytes"),
    )
    if failed_state.get("file_sha256") != CHECKPOINT_SHA256:
        raise EvidenceIntegrityError("diagnostic plan checkpoint hash differs")
    if int(failed_state.get("file_bytes")) != CHECKPOINT_BYTES:
        raise EvidenceIntegrityError("diagnostic plan checkpoint byte count differs")

    episode_path = paths.get("episode")
    _verify_file(episode_path, episode.get("sha256"), episode.get("bytes"))
    if episode.get("sha256") != EPISODE_SHA256:
        raise EvidenceIntegrityError("diagnostic plan episode hash differs")
    if int(episode.get("bytes")) != EPISODE_BYTES:
        raise EvidenceIntegrityError("diagnostic plan episode byte count differs")
    if episode.get("index") != EPISODE_INDEX or episode.get("class_id") != 4:
        raise EvidenceIntegrityError("diagnostic plan episode identity differs")

    source_record = _read_json(paths.get("source_integrity"))
    if sha256_file(paths.get("source_integrity")) != source_integrity.get("file_sha256"):
        raise EvidenceIntegrityError("source-integrity.json byte hash differs")
    if _selected_source_integrity(source_record) != source_integrity.get("record"):
        raise EvidenceIntegrityError("source-integrity.json semantics differ")
    if source_record.get("source_sha256_before") != SOURCE_MANIFEST_SHA256:
        raise EvidenceIntegrityError("source-integrity.json before hash differs")
    if source_record.get("source_sha256_after") != SOURCE_MANIFEST_SHA256:
        raise EvidenceIntegrityError("source-integrity.json after hash differs")
    if source_record.get("sources_unchanged") is not True:
        raise EvidenceIntegrityError("source-integrity.json records changed sources")
    if source_record.get("upstream_unchanged") is not True:
        raise EvidenceIntegrityError("source-integrity.json records changed upstream")

    safety_record = _read_json(paths.get("execution_safety"))
    if sha256_file(paths.get("execution_safety")) != execution_safety.get("file_sha256"):
        raise EvidenceIntegrityError("execution-safety.json byte hash differs")
    if _selected_execution_safety(safety_record) != execution_safety.get("record"):
        raise EvidenceIntegrityError("execution-safety.json semantics differ")
    if int(safety_record.get("max_bytes")) != MAX_BYTES:
        raise EvidenceIntegrityError("execution-safety.json budget differs from 4 GiB")
    if safety_record.get("checks") != 106:
        raise EvidenceIntegrityError("execution-safety.json check count differs")
    if safety_record.get("metrics") != failure.get("guard", {}).get("metrics"):
        raise EvidenceIntegrityError("guard peaks differ between frozen records")

    return {
        "failure": failure,
        "failed_record": failed_record,
        "source_integrity": source_record,
        "execution_safety": safety_record,
    }


def build_diagnostic_plan(*, root: str | Path = ROOT) -> dict[str, Any]:
    """Build and verify the canonical plan using file bytes only."""
    root_path = Path(root)
    plan_mod = load_plan_module(root_path)
    training_plan_path = root_path / "experiments" / "paired-gt-v1" / "frozen-plan-v3.json"
    run_dir = root_path / "experiments" / "paired-gt-v1" / "runs" / "paired-v1" / "on"
    episode_path = (
        root_path / "experiments" / "staged-v1" / "episodes-gt-v2" / "0025.npz"
    )

    if sha256_file(training_plan_path) != TRAINING_PLAN_FILE_SHA256:
        raise EvidenceIntegrityError("frozen-plan-v3.json byte hash differs")
    training_plan = _read_json(training_plan_path)
    if training_plan.get("plan_sha256") != TRAINING_PLAN_CANONICAL_SHA256:
        raise EvidenceIntegrityError("frozen-plan-v3 canonical hash differs")
    if plan_mod.plan_sha256(training_plan) != TRAINING_PLAN_CANONICAL_SHA256:
        raise EvidenceIntegrityError("frozen-plan-v3 recomputed canonical hash differs")
    verified = plan_mod.verify_plan_document(training_plan, verify_archives=False)
    if verified.get("plan_sha256") != TRAINING_PLAN_CANONICAL_SHA256:
        raise EvidenceIntegrityError("live training plan verification returned a different hash")
    if verified.get("source_sha256") != SOURCE_MANIFEST_SHA256:
        raise EvidenceIntegrityError("live training plan source hash differs")

    manifest, manifest_record = plan_mod.load_manifest(
        Path(training_plan["manifest"]["path"]),
        expected_sha256=training_plan["manifest"]["sha256"],
        expected_canonical_sha256=training_plan["manifest"]["canonical_sha256"],
    )
    bindings = plan_mod.bind_episode_records(manifest, steps=training_plan["steps"])
    if len(bindings) != 1000:
        raise EvidenceIntegrityError("episode stream length differs")
    binding = dict(bindings[EPISODE_INDEX])
    if binding.get("sha256") != EPISODE_SHA256:
        raise EvidenceIntegrityError("episode 0025 archive hash differs")
    if int(binding.get("bytes")) != EPISODE_BYTES:
        raise EvidenceIntegrityError("episode 0025 byte count differs")
    if binding.get("class_id") != 4:
        raise EvidenceIntegrityError("episode 0025 class id differs")
    if binding.get("support_patient") != "33" or binding.get("query_patient") != "39":
        raise EvidenceIntegrityError("episode 0025 patient identity differs")
    plan_mod.verify_archive_files([binding])
    if binding != EXPECTED_INITIAL_EPISODE:
        raise EvidenceIntegrityError("episode 0025 binding differs from the frozen record")

    failure_path = run_dir / "failure.json"
    failed_record_path = run_dir / "failed-state.json"
    checkpoint_path = run_dir / "failed-state.pt"
    source_integrity_path = run_dir / "source-integrity.json"
    execution_safety_path = run_dir / "execution-safety.json"

    if sha256_file(failure_path) != FAILURE_FILE_SHA256:
        raise EvidenceIntegrityError("failure.json byte hash differs")
    failure = _read_json(failure_path)
    if canonical_sha256(failure) != FAILURE_CANONICAL_SHA256:
        raise EvidenceIntegrityError("failure.json canonical hash differs")
    failure_semantics = _failure_semantics(failure)
    if failure.get("status") != "failed" or failure.get("arm") != "on":
        raise EvidenceIntegrityError("failure status/arm differ")
    if failure.get("resume_supported") is not False:
        raise EvidenceIntegrityError("failure unexpectedly supports resume")
    if failure.get("retry_performed") is not False:
        raise EvidenceIntegrityError("failure records a retry")
    if failure.get("evaluation_started") is not False:
        raise EvidenceIntegrityError("failure started evaluation")
    if failure.get("source_sha256") != SOURCE_MANIFEST_SHA256:
        raise EvidenceIntegrityError("failure source hash differs")
    if failure.get("protocol_sha256") != PROTOCOL_SHA256:
        raise EvidenceIntegrityError("failure protocol hash differs")
    if failure.get("error", {}).get("type") != "ValueError":
        raise EvidenceIntegrityError("failure error type differs")
    if failure.get("error", {}).get("message") != (
        "matched must have a positive absolute L1 mass"
    ):
        raise EvidenceIntegrityError("failure error message differs")
    if failure.get("counts") != EXPECTED_FAILURE_COUNTS:
        raise EvidenceIntegrityError("failure counts differ")
    if failure.get("last_episode") != binding:
        raise EvidenceIntegrityError("failure last episode differs from the plan binding")

    if sha256_file(failed_record_path) != FAILED_STATE_RECORD_SHA256:
        raise EvidenceIntegrityError("failed-state.json byte hash differs")
    failed_record = _read_json(failed_record_path)
    if failed_record.get("failed_state_sha256") != CHECKPOINT_SHA256:
        raise EvidenceIntegrityError("failed-state record checkpoint hash differs")
    if failed_record.get("status") != "preserved":
        raise EvidenceIntegrityError("failed-state record status differs")
    if failed_record.get("failed_state_preserved") is not True:
        raise EvidenceIntegrityError("failed-state record does not preserve checkpoint")

    if sha256_file(source_integrity_path) != SOURCE_INTEGRITY_SHA256:
        raise EvidenceIntegrityError("source-integrity.json byte hash differs")
    source_record = _read_json(source_integrity_path)
    if source_record.get("source_sha256_before") != SOURCE_MANIFEST_SHA256:
        raise EvidenceIntegrityError("source-integrity before hash differs")
    if source_record.get("source_sha256_after") != SOURCE_MANIFEST_SHA256:
        raise EvidenceIntegrityError("source-integrity after hash differs")
    if source_record.get("sources_unchanged") is not True:
        raise EvidenceIntegrityError("source-integrity records changed sources")
    if source_record.get("upstream_unchanged") is not True:
        raise EvidenceIntegrityError("source-integrity records changed upstream")

    if sha256_file(execution_safety_path) != EXECUTION_SAFETY_SHA256:
        raise EvidenceIntegrityError("execution-safety.json byte hash differs")
    safety_record = _read_json(execution_safety_path)
    if safety_record.get("max_bytes") != MAX_BYTES:
        raise EvidenceIntegrityError("execution-safety budget differs from 4 GiB")
    if safety_record.get("checks") != 106:
        raise EvidenceIntegrityError("execution-safety check count differs")
    if safety_record.get("metrics") != failure.get("guard", {}).get("metrics"):
        raise EvidenceIntegrityError("execution-safety peaks differ from failure.json")

    if sha256_file(checkpoint_path) != CHECKPOINT_SHA256:
        raise EvidenceIntegrityError("failed-state.pt byte hash differs")
    if checkpoint_path.stat().st_size != CHECKPOINT_BYTES:
        raise EvidenceIntegrityError("failed-state.pt byte count differs")
    if sha256_file(episode_path) != EPISODE_SHA256:
        raise EvidenceIntegrityError("episode 0025 byte hash differs")
    if episode_path.stat().st_size != EPISODE_BYTES:
        raise EvidenceIntegrityError("episode 0025 byte count differs")

    paths = {
        "root": str(root_path),
        "training_plan": str(training_plan_path),
        "failure": str(failure_path),
        "failed_state_record": str(failed_record_path),
        "checkpoint": str(checkpoint_path),
        "episode": str(episode_path),
        "source_integrity": str(source_integrity_path),
        "execution_safety": str(execution_safety_path),
        "training_source": str(PLAN_SOURCE_PATH.parent / "training.py"),
        "plan_source": str(PLAN_SOURCE_PATH),
        "adapted_loss": str(ADAPTED_LOSS_PATH),
        "precision_policy": str(PRECISION_POLICY_PATH),
    }
    document: dict[str, Any] = {
        "schema": SCHEMA,
        "result_type": RESULT_TYPE,
        "label": LABEL,
        "experiment": "paired-gt-v1",
        "paths": paths,
        "training_plan": {
            "path": str(training_plan_path),
            "file_sha256": TRAINING_PLAN_FILE_SHA256,
            "canonical_sha256": TRAINING_PLAN_CANONICAL_SHA256,
            "schema": training_plan.get("schema"),
            "experiment": training_plan.get("experiment"),
            "steps": training_plan.get("steps"),
            "seed": training_plan.get("seed"),
            "source_sha256": training_plan.get("source_sha256"),
            "protocol_sha256": training_plan.get("protocol_sha256"),
            "choices_on": training_plan.get("choices_on"),
            "sources": dict(training_plan.get("sources", {})),
            "teacher": training_plan.get("teacher"),
            "coco": training_plan.get("coco"),
            "manifest": training_plan.get("manifest"),
            "upstream": training_plan.get("upstream"),
        },
        "on_failure": {
            "file_sha256": FAILURE_FILE_SHA256,
            "canonical_sha256": FAILURE_CANONICAL_SHA256,
            "semantics": failure_semantics,
        },
        "failed_state": {
            "record_file_sha256": FAILED_STATE_RECORD_SHA256,
            "record": _selected_failed_record(failed_record),
            "file_sha256": CHECKPOINT_SHA256,
            "file_bytes": CHECKPOINT_BYTES,
            "format": "pmcr-paired-gt-failed-state-v1",
            "status": "failed",
            "arm": "on",
            "pcm_enabled": True,
            "step": 25,
            "requested_steps": 1000,
            "counts": dict(EXPECTED_FAILED_STATE_COUNTS),
            "source_sha256": SOURCE_MANIFEST_SHA256,
            "protocol_sha256": PROTOCOL_SHA256,
            "recipe": dict(EXPECTED_CHECKPOINT_RECIPE),
            "initial_state": dict(INITIAL_STATE),
            "rng_digest": EXPECTED_RNG_DIGEST,
            "rng_xpu_digest": EXPECTED_RNG_XPU_DIGEST,
            "rng_xpu_stream_count": 1,
            "model_state_sha256": EXPECTED_MODEL_STATE_SHA256,
            "author_state_sha256": EXPECTED_AUTHOR_STATE_SHA256,
            "pcm_state_sha256": EXPECTED_PCM_STATE_SHA256,
            "pcm_head_sha256": EXPECTED_PCM_HEAD_SHA256,
            "parameter_sha256": EXPECTED_PARAMETER_SHA256,
            "buffer_sha256": EXPECTED_BUFFER_SHA256,
            "bn_buffer_sha256": EXPECTED_BN_BUFFER_SHA256,
            "state_entries": EXPECTED_STATE_ENTRIES,
            "parameter_entries": EXPECTED_PARAMETER_ENTRIES,
            "buffer_entries": EXPECTED_BUFFER_ENTRIES,
            "optimizer_state_entries": EXPECTED_OPTIMIZER_STATE_ENTRIES,
            "optimizer_param_count": EXPECTED_OPTIMIZER_PARAM_COUNT,
            "scheduler_last_epoch": EXPECTED_SCHEDULER_LAST_EPOCH,
            "scheduler_step_count": EXPECTED_SCHEDULER_STEP_COUNT,
        },
        "episode": binding,
        "source_integrity": {
            "file_sha256": SOURCE_INTEGRITY_SHA256,
            "record": _selected_source_integrity(source_record),
        },
        "execution_safety": {
            "file_sha256": EXECUTION_SAFETY_SHA256,
            "record": _selected_execution_safety(safety_record),
        },
        "diagnostic_source": {
            "path": str(Path(__file__).resolve()),
            "sha256": sha256_file(Path(__file__).resolve()),
        },
        "observation": {
            "forward_mode": "train",
            "grad_mode": "enabled",
            "expected_counts": {
                "forwards": 1,
                "backwards": 0,
                "optimizer_steps": 0,
                "bank_updates": 0,
            },
            "adapted_loss_reevaluation": (
                "one adapted_pcm_loss() call on the already-returned PCM mapping; "
                "no backward"
            ),
            "near_zero_abs_threshold": NEAR_ZERO,
            "saturation_epsilon": SATURATION_EPSILON,
            "capture_tensor_bytes": CAPTURE_TENSOR_BYTES,
            "capture_total_bytes": CAPTURE_TOTAL_BYTES,
            "projections": list(PROJECTION_NAMES),
            "expected_diagnostics": {
                "transport_for_loss_name": "transport_identity",
                "normalizer_name": "squared-score-energy",
                "svd_fn_name": "live_cpu64_native_svd",
            },
            "not_exact_prefailure_replay_reasons": list(
                NOT_EXACT_PREFAILURE_REPLAY_REASONS
            ),
        },
        "safety": {
            "max_bytes": MAX_BYTES,
            "require_xpu": True,
            "require_xpu_rng": True,
            "whole_model_cpu_fallback": False,
            "required_allocator_stats": [
                "memory_allocated",
                "memory_reserved",
                "max_memory_allocated",
                "max_memory_reserved",
            ],
            "checks": [
                "before_checkpoint_load",
                "after_checkpoint_load",
                "before_model_build",
                "after_model_build",
                "before_state_load",
                "after_state_load",
                "after_device_move",
                "before_episode_load",
                "after_episode_load",
                "before_forward",
                "after_forward",
                "before_restore",
                "after_restore",
                "final",
            ],
            "fallback": "none",
            "retry": "none",
            "resume": "none",
            "output": "exclusive",
            "post_failure_checkpoint": True,
            "deadline_alarm": "best_effort_main_thread_sigalrm",
        },
        "initial_state": dict(INITIAL_STATE),
        "limitations": [
            "Not an exact pre-failure replay: checkpoint state postdates the failing forward.",
            "One forward only; no backward, optimizer step, scheduler step or bank update.",
            "The adapted-loss re-evaluation is not a training loss and has no gradients applied.",
            "Reconstructed attention uses detached CPU copies of projection outputs after the forward; it is not a live attention capture.",
            "The deadline uses ExecutionGuard's best-effort SIGALRM around the single forward; native kernels are not hard-preempted.",
            "No held-out data, repair, floor, clipping, normalization, fallback, retry or resume.",
            "This is evidence for one zero-mass observation, not a general verdict on the adapted objective.",
        ],
    }
    document["plan_sha256"] = _plan_sha256(document)
    return document


def _validate_plan_header(plan_doc: Mapping[str, Any]) -> None:
    if not isinstance(plan_doc, Mapping):
        raise DiagnosticPlanError("diagnostic plan must be a JSON object")
    if plan_doc.get("schema") != SCHEMA:
        raise DiagnosticPlanError("unexpected diagnostic-plan schema")
    if plan_doc.get("result_type") != RESULT_TYPE:
        raise DiagnosticPlanError("diagnostic plan result type differs")
    if plan_doc.get("label") != LABEL:
        raise DiagnosticPlanError("diagnostic plan label differs")
    if plan_doc.get("plan_sha256") != _plan_sha256(plan_doc):
        raise DiagnosticPlanError("diagnostic plan canonical hash does not match")
    safety = plan_doc.get("safety")
    if not isinstance(safety, Mapping):
        raise DiagnosticPlanError("diagnostic plan lacks safety")
    if int(safety.get("max_bytes")) != MAX_BYTES:
        raise DiagnosticPlanError("diagnostic plan budget is not 4 GiB")
    if safety.get("require_xpu") is not True:
        raise DiagnosticPlanError("diagnostic plan does not require XPU")
    if safety.get("whole_model_cpu_fallback") is not False:
        raise DiagnosticPlanError("diagnostic plan permits a whole-model CPU fallback")
    if safety.get("fallback") != "none" or safety.get("retry") != "none":
        raise DiagnosticPlanError("diagnostic plan permits fallback or retry")
    if safety.get("resume") != "none":
        raise DiagnosticPlanError("diagnostic plan permits resume")
    observation = plan_doc.get("observation")
    if not isinstance(observation, Mapping):
        raise DiagnosticPlanError("diagnostic plan lacks observation settings")
    if observation.get("expected_counts") != {
        "forwards": 1,
        "backwards": 0,
        "optimizer_steps": 0,
        "bank_updates": 0,
    }:
        raise DiagnosticPlanError("diagnostic plan forwards/optimizer counts differ")
    _capture_caps(observation)


def verify_diagnostic_plan(
    plan_doc: Mapping[str, Any],
    *,
    plan_mod: Any | None = None,
) -> dict[str, Any]:
    """Verify the canonical plan, live sources, frozen plan and all evidence."""
    _validate_plan_header(plan_doc)
    paths = plan_doc.get("paths")
    training_plan_record = plan_doc.get("training_plan")
    if not isinstance(paths, Mapping) or not isinstance(training_plan_record, Mapping):
        raise DiagnosticPlanError("diagnostic plan lacks paths/training_plan")

    plan_mod = load_plan_module() if plan_mod is None else plan_mod
    training_plan_path = Path(paths.get("training_plan"))
    if sha256_file(training_plan_path) != training_plan_record.get("file_sha256"):
        raise EvidenceIntegrityError("frozen training plan byte hash differs")
    training_plan = _read_json(training_plan_path)
    if plan_mod.plan_sha256(training_plan) != training_plan_record.get("canonical_sha256"):
        raise EvidenceIntegrityError("frozen training plan canonical hash differs")
    verified = plan_mod.verify_plan_document(training_plan, verify_archives=False)
    if verified.get("plan_sha256") != TRAINING_PLAN_CANONICAL_SHA256:
        raise EvidenceIntegrityError("live training plan hash differs")
    live_sources = plan_mod.source_hashes()
    if dict(live_sources) != dict(training_plan_record.get("sources", {})):
        raise EvidenceIntegrityError("live source hashes differ from the diagnostic plan")
    if plan_mod.source_manifest_sha256(live_sources) != training_plan_record.get("source_sha256"):
        raise EvidenceIntegrityError("live source manifest hash differs")
    if plan_mod.source_manifest_sha256(live_sources) != SOURCE_MANIFEST_SHA256:
        raise EvidenceIntegrityError("live source manifest differs from the frozen arm source")
    if training_plan.get("teacher") != training_plan_record.get("teacher"):
        raise EvidenceIntegrityError("training-plan teacher identity differs")
    if training_plan.get("coco") != training_plan_record.get("coco"):
        raise EvidenceIntegrityError("training-plan COCO identity differs")
    if training_plan.get("upstream") != training_plan_record.get("upstream"):
        raise EvidenceIntegrityError("training-plan upstream identity differs")
    if training_plan.get("protocol_sha256") != training_plan_record.get("protocol_sha256"):
        raise EvidenceIntegrityError("training-plan protocol hash differs")
    if training_plan.get("choices_on") != training_plan_record.get("choices_on"):
        raise EvidenceIntegrityError("training-plan choices differ")
    if training_plan_record.get("steps") != training_plan.get("steps"):
        raise EvidenceIntegrityError("training-plan steps differ")
    if training_plan_record.get("seed") != training_plan.get("seed"):
        raise EvidenceIntegrityError("training-plan seed differs")
    if training_plan_record.get("experiment") != training_plan.get("experiment"):
        raise EvidenceIntegrityError("training-plan experiment differs")
    if training_plan_record.get("schema") != training_plan.get("schema"):
        raise EvidenceIntegrityError("training-plan schema differs")

    manifest, manifest_record = plan_mod.load_manifest(
        Path(training_plan["manifest"]["path"]),
        expected_sha256=training_plan["manifest"]["sha256"],
        expected_canonical_sha256=training_plan["manifest"]["canonical_sha256"],
    )
    stored_manifest = training_plan_record.get("manifest")
    if not isinstance(stored_manifest, Mapping):
        raise EvidenceIntegrityError("training-plan manifest identity is missing")
    if training_plan.get("manifest") != stored_manifest:
        raise EvidenceIntegrityError("training-plan manifest identity differs")
    if any(stored_manifest.get(key) != value for key, value in manifest_record.items()):
        raise EvidenceIntegrityError("training-plan manifest record differs")
    if training_plan_record.get("file_sha256") != TRAINING_PLAN_FILE_SHA256:
        raise EvidenceIntegrityError("training-plan file hash differs from the frozen plan")
    if training_plan_record.get("canonical_sha256") != TRAINING_PLAN_CANONICAL_SHA256:
        raise EvidenceIntegrityError("training-plan canonical hash differs from the frozen plan")

    bindings = plan_mod.bind_episode_records(manifest, steps=training_plan["steps"])
    binding = dict(bindings[EPISODE_INDEX])
    episode = plan_doc.get("episode")
    if binding != episode:
        raise EvidenceIntegrityError("live episode binding differs from the diagnostic plan")
    plan_mod.verify_archive_files([binding])
    if binding.get("sha256") != EPISODE_SHA256:
        raise EvidenceIntegrityError("live episode hash differs")

    diagnostic_source = plan_doc.get("diagnostic_source")
    if not isinstance(diagnostic_source, Mapping):
        raise DiagnosticPlanError("diagnostic plan lacks diagnostic_source")
    current_source_sha = sha256_file(Path(__file__).resolve())
    if diagnostic_source.get("sha256") != current_source_sha:
        raise EvidenceIntegrityError("diagnostic source changed after the plan was frozen")
    if diagnostic_source.get("path") != str(Path(__file__).resolve()):
        raise EvidenceIntegrityError("diagnostic source path differs from the running file")

    evidence = verify_evidence_files(plan_doc)
    return {
        "plan_sha256": plan_doc.get("plan_sha256"),
        "training_plan": training_plan,
        "plan_mod": plan_mod,
        "sources": dict(live_sources),
        "manifest": manifest,
        "binding": binding,
        "evidence": evidence,
    }


# --------------------------------------------------------------------------- #
# Checkpoint, state, RNG and gradient helpers                                 #
# --------------------------------------------------------------------------- #


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise EvidenceIntegrityError(message)


def _verify_checkpoint(
    checkpoint: Mapping[str, Any],
    plan_doc: Mapping[str, Any],
) -> dict[str, Any]:
    expected = plan_doc.get("failed_state")
    if not isinstance(expected, Mapping):
        raise DiagnosticPlanError("plan lacks failed_state")
    _require(isinstance(checkpoint, Mapping), "checkpoint is not a mapping")
    _require(checkpoint.get("format") == expected.get("format"), "checkpoint format differs")
    _require(checkpoint.get("status") == expected.get("status"), "checkpoint status differs")
    _require(checkpoint.get("arm") == expected.get("arm"), "checkpoint arm differs")
    _require(checkpoint.get("pcm_enabled") is True, "checkpoint PCM flag differs")
    _require(checkpoint.get("step") == 25, "checkpoint step is not 25")
    _require(
        checkpoint.get("requested_steps") == 1000,
        "checkpoint requested_steps differs",
    )
    _require(
        checkpoint.get("counts") == expected.get("counts"),
        "checkpoint counts differ",
    )
    _require(
        checkpoint.get("source_sha256") == expected.get("source_sha256"),
        "checkpoint source hash differs",
    )
    _require(
        checkpoint.get("protocol_sha256") == expected.get("protocol_sha256"),
        "checkpoint protocol hash differs",
    )
    _require(checkpoint.get("resume_supported") is False, "checkpoint permits resume")
    _require(
        checkpoint.get("evaluation_started") is False,
        "checkpoint started evaluation",
    )
    for key in ("model", "upstream_model", "pcm_model", "recipe", "optimizer", "scheduler", "rng"):
        _require(isinstance(checkpoint.get(key), Mapping), f"checkpoint lacks {key}")

    recipe = checkpoint["recipe"]
    recipe_expected = expected.get("recipe")
    if not isinstance(recipe_expected, Mapping):
        raise DiagnosticPlanError("plan lacks checkpoint recipe expectations")
    for key, value in recipe_expected.items():
        _require(recipe.get(key) == value, f"checkpoint recipe field {key} differs")
    _require(
        recipe.get("initial_state") == expected.get("initial_state"),
        "checkpoint recipe initial state differs",
    )

    optimizer = checkpoint["optimizer"]
    state = optimizer.get("state")
    groups = optimizer.get("param_groups")
    _require(isinstance(state, Mapping), "checkpoint optimizer state is malformed")
    _require(isinstance(groups, Sequence), "checkpoint optimizer groups are malformed")
    _require(
        len(state) == int(expected.get("optimizer_state_entries")),
        "checkpoint optimizer state entry count differs",
    )
    param_count = sum(
        len(group.get("params", []))
        for group in groups
        if isinstance(group, Mapping)
    )
    _require(
        param_count == int(expected.get("optimizer_param_count")),
        "checkpoint optimizer parameter count differs",
    )

    scheduler = checkpoint["scheduler"]
    _require(
        scheduler.get("last_epoch") == expected.get("scheduler_last_epoch"),
        "checkpoint scheduler last_epoch differs",
    )
    _require(
        scheduler.get("_step_count") == expected.get("scheduler_step_count"),
        "checkpoint scheduler step count differs",
    )

    rng = checkpoint["rng"]
    for key in ("python", "numpy", "torch"):
        _require(key in rng, f"checkpoint RNG lacks {key}")
    return {
        "format": checkpoint.get("format"),
        "step": checkpoint.get("step"),
        "counts": checkpoint.get("counts"),
        "source_sha256": checkpoint.get("source_sha256"),
        "protocol_sha256": checkpoint.get("protocol_sha256"),
        "recipe_initial_state": recipe.get("initial_state"),
    }


def _state_hashes(model: Any, training_mod: Any) -> dict[str, Any]:
    state = model.state_dict()
    parameters = dict(model.named_parameters())
    buffers = dict(model.named_buffers())
    bn_buffers = {
        name: value
        for name, value in buffers.items()
        if "running_" in name or "num_batches_tracked" in name
    }
    return {
        "model_state_sha256": training_mod.full_state_sha256(model),
        "author_state_sha256": training_mod.author_state_sha256(model),
        "pcm_state_sha256": training_mod.pcm_state_sha256(model),
        "pcm_head_sha256": training_mod.pcm_head_sha256(model),
        "parameter_sha256": training_mod.parameter_sha256(model),
        "buffer_sha256": training_mod.buffer_sha256(model),
        "bn_buffer_sha256": training_mod.state_dict_sha256(bn_buffers),
        "state_entries": len(state),
        "parameter_entries": len(parameters),
        "buffer_entries": len(buffers),
        "bn_buffer_entries": len(bn_buffers),
    }


def _verify_state_expected(
    hashes: Mapping[str, Any],
    expected: Mapping[str, Any],
) -> None:
    keys = (
        "model_state_sha256",
        "author_state_sha256",
        "pcm_state_sha256",
        "pcm_head_sha256",
        "parameter_sha256",
        "buffer_sha256",
        "bn_buffer_sha256",
        "state_entries",
        "parameter_entries",
        "buffer_entries",
    )
    for key in keys:
        _require(
            hashes.get(key) == expected.get(key),
            f"loaded model {key} differs from the failed checkpoint",
        )


def _verify_embedded_states(
    model: Any,
    checkpoint: Mapping[str, Any],
    training_mod: Any,
    expected: Mapping[str, Any],
) -> dict[str, Any]:
    _require(getattr(model, "pcm", None) is not None, "model exposes no PCM module")
    loaded = _state_hashes(model, training_mod)
    _verify_state_expected(loaded, expected)

    checkpoint_model = checkpoint.get("model")
    checkpoint_author = checkpoint.get("upstream_model")
    checkpoint_pcm = checkpoint.get("pcm_model")
    _require(isinstance(checkpoint_model, Mapping), "checkpoint model is not a mapping")
    _require(isinstance(checkpoint_author, Mapping), "checkpoint upstream state is not a mapping")
    _require(isinstance(checkpoint_pcm, Mapping), "checkpoint PCM state is not a mapping")
    _require(
        set(checkpoint_model) == set(model.state_dict()),
        "checkpoint model key set differs from the built model",
    )
    _require(
        training_mod.state_dict_sha256(checkpoint_author)
        == expected.get("author_state_sha256"),
        "checkpoint upstream_model hash differs",
    )
    _require(
        training_mod.state_dict_sha256(checkpoint_pcm)
        == expected.get("pcm_state_sha256"),
        "checkpoint pcm_model hash differs",
    )
    exported = model.export_upstream_state()
    _require(
        set(exported) == set(checkpoint_author),
        "model upstream key set differs from the checkpoint",
    )
    return loaded


def _finite_state(model: Any, torch_mod: Any) -> dict[str, Any]:
    with torch_mod.no_grad():
        for name, parameter in model.named_parameters():
            if not bool(torch_mod.isfinite(parameter).all()):
                return {
                    "parameters_finite": False,
                    "buffers_finite": None,
                    "first_nonfinite": f"parameter:{name}",
                }
        for name, buffer in model.named_buffers():
            if buffer.is_floating_point() and not bool(torch_mod.isfinite(buffer).all()):
                return {
                    "parameters_finite": True,
                    "buffers_finite": False,
                    "first_nonfinite": f"buffer:{name}",
                }
    return {
        "parameters_finite": True,
        "buffers_finite": True,
        "first_nonfinite": None,
    }


def _cpu_state_snapshot(model: Any) -> dict[str, Any]:
    return {
        name: value.detach().to("cpu").clone()
        for name, value in model.state_dict().items()
    }


def _cpu_grad_snapshot(model: Any) -> dict[str, Any]:
    return {
        name: (
            None
            if parameter.grad is None
            else parameter.grad.detach().to("cpu").clone()
        )
        for name, parameter in model.named_parameters()
    }


def _restore_grads(model: Any, snapshot: Mapping[str, Any], torch_mod: Any) -> None:
    parameters = dict(model.named_parameters())
    if set(parameters) != set(snapshot):
        raise RuntimeError("gradient snapshot parameter set differs")
    for name, parameter in parameters.items():
        value = snapshot[name]
        if value is None:
            parameter.grad = None
        else:
            parameter.grad = value.to(
                device=parameter.device,
                dtype=parameter.dtype,
            ).clone()


def _grads_equal(model: Any, snapshot: Mapping[str, Any], torch_mod: Any) -> bool:
    for name, parameter in model.named_parameters():
        expected = snapshot.get(name)
        if expected is None:
            if parameter.grad is not None:
                return False
        else:
            if parameter.grad is None:
                return False
            actual = parameter.grad.detach().to("cpu")
            if not torch_mod.equal(actual, expected):
                return False
    return True


def _summarize_grads(
    snapshot: Mapping[str, Any],
    training_mod: Any,
) -> dict[str, Any]:
    non_none = {name: value for name, value in snapshot.items() if value is not None}
    return {
        "count_non_none": len(non_none),
        "count_total": len(snapshot),
        "names_non_none": sorted(non_none)[:8],
        "sha256_non_none": (
            None if not non_none else training_mod.state_dict_sha256(non_none)
        ),
    }


def _training_modes(model: Any) -> dict[str, bool]:
    return {name: bool(module.training) for name, module in model.named_modules()}


def _restore_training_modes(model: Any, snapshot: Mapping[str, bool]) -> None:
    modules = dict(model.named_modules())
    if set(modules) != set(snapshot):
        raise RuntimeError("training-mode snapshot module set differs")
    for name, module in modules.items():
        module.training = bool(snapshot[name])


def _training_modes_equal(model: Any, snapshot: Mapping[str, bool]) -> bool:
    return _training_modes(model) == dict(snapshot)


def _summarize_modes(snapshot: Mapping[str, bool]) -> dict[str, Any]:
    enabled = [name for name, value in snapshot.items() if value]
    return {
        "enabled_count": len(enabled),
        "disabled_count": len(snapshot) - len(enabled),
        "all_training": all(snapshot.values()),
        "sha256": canonical_sha256(sorted(snapshot.items())),
    }


def _cpu_rng_snapshot(torch_mod: Any, np_mod: Any) -> dict[str, Any]:
    name, keys, pos, has_gauss, cached = np_mod.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": {
            "name": str(name),
            "keys": np_mod.asarray(keys).tolist(),
            "pos": int(pos),
            "has_gauss": int(has_gauss),
            "cached_gaussian": float(cached),
        },
        "torch": torch_mod.get_rng_state(),
        "xpu_available": False,
        "torch_xpu": None,
    }


def _rng_snapshot(
    training_mod: Any,
    torch_mod: Any,
    np_mod: Any,
    device: str,
    *,
    require_xpu_rng: bool,
) -> dict[str, Any]:
    if require_xpu_rng:
        return training_mod.rng_snapshot(device, require_xpu=True)
    return _cpu_rng_snapshot(torch_mod, np_mod)


def _rng_xpu_digest(rng: Mapping[str, Any], torch_mod: Any) -> str:
    states = rng.get("torch_xpu")
    if not isinstance(states, list) or not states:
        raise EvidenceIntegrityError("checkpoint has no captured XPU RNG stream")
    digest = hashlib.sha256()
    for value in states:
        if not torch_mod.is_tensor(value):
            raise EvidenceIntegrityError("checkpoint XPU RNG stream is not a tensor")
        digest.update(value.detach().to("cpu").contiguous().numpy().tobytes())
    return digest.hexdigest()


def _verify_checkpoint_rng(
    checkpoint: Mapping[str, Any],
    expected: Mapping[str, Any],
    training_mod: Any,
    torch_mod: Any,
    *,
    require_xpu_rng: bool,
) -> None:
    rng = checkpoint.get("rng")
    if not isinstance(rng, Mapping):
        raise EvidenceIntegrityError("checkpoint RNG is not a mapping")
    if training_mod.rng_digest(rng) != expected.get("rng_digest"):
        raise EvidenceIntegrityError("checkpoint RNG digest differs")
    if require_xpu_rng:
        states = rng.get("torch_xpu")
        if not isinstance(states, list) or not states:
            raise EvidenceIntegrityError("checkpoint lacks captured XPU RNG streams")
        if len(states) != int(expected.get("rng_xpu_stream_count")):
            raise EvidenceIntegrityError("checkpoint XPU RNG stream count differs")
        if _rng_xpu_digest(rng, torch_mod) != expected.get("rng_xpu_digest"):
            raise EvidenceIntegrityError("checkpoint XPU RNG digest differs")


def _restore_state(
    *,
    model: Any,
    state_snapshot: Mapping[str, Any],
    grads_snapshot: Mapping[str, Any],
    modes_snapshot: Mapping[str, bool],
    checkpoint_rng: Mapping[str, Any],
    training_mod: Any,
    torch_mod: Any,
    np_mod: Any,
    device: str,
    require_xpu_rng: bool,
) -> dict[str, Any]:
    errors: list[str] = []
    operations = {
        "model_state": True,
        "grads": True,
        "rng": True,
        "training_mode": True,
    }
    try:
        model.load_state_dict(state_snapshot, strict=True)
    except BaseException as error:
        operations["model_state"] = False
        errors.append(f"model state restore failed: {type(error).__name__}: {error}")
    try:
        _restore_grads(model, grads_snapshot, torch_mod)
    except BaseException as error:
        operations["grads"] = False
        errors.append(f"gradient restore failed: {type(error).__name__}: {error}")
    try:
        training_mod.rng_restore(checkpoint_rng)
    except BaseException as error:
        operations["rng"] = False
        errors.append(f"RNG restore failed: {type(error).__name__}: {error}")
    try:
        _restore_training_modes(model, modes_snapshot)
    except BaseException as error:
        operations["training_mode"] = False
        errors.append(f"training-mode restore failed: {type(error).__name__}: {error}")

    try:
        hashes = _state_hashes(model, training_mod)
    except BaseException as error:
        hashes = {"error": f"{type(error).__name__}: {error}"}
        hashes_ok = False
        errors.append(
            f"state hash verification failed: {type(error).__name__}: {error}"
        )
    else:
        hashes_ok = True
    try:
        grads_equal = _grads_equal(model, grads_snapshot, torch_mod)
    except BaseException as error:
        grads_equal = False
        errors.append(
            f"gradient verification failed: {type(error).__name__}: {error}"
        )
    grads_ok = operations["grads"] and grads_equal
    try:
        rng_now = _rng_snapshot(
            training_mod,
            torch_mod,
            np_mod,
            device,
            require_xpu_rng=require_xpu_rng,
        )
        rng_equal = training_mod.rng_equal(checkpoint_rng, rng_now)
        rng_digest = training_mod.rng_digest(rng_now)
    except BaseException as error:
        rng_equal = False
        rng_digest = None
        errors.append(f"RNG verification failed: {type(error).__name__}: {error}")
    # A failed restore operation must not be reported as restored merely because
    # the underlying bytes were already unchanged (for example after an early
    # forward failure); the operations are tracked separately from equality.
    rng_ok = operations["rng"] and rng_equal
    try:
        modes_equal = _training_modes_equal(model, modes_snapshot)
        modes = _summarize_modes(_training_modes(model))
    except BaseException as error:
        modes_equal = False
        modes = None
        errors.append(
            f"training-mode verification failed: {type(error).__name__}: {error}"
        )
    modes_ok = operations["training_mode"] and modes_equal

    try:
        model_state_equal = (
            training_mod.state_dict_sha256(model.state_dict())
            == training_mod.state_dict_sha256(state_snapshot)
        )
    except BaseException as error:
        model_state_equal = False
        errors.append(
            f"model state verification failed: {type(error).__name__}: {error}"
        )
    model_state_ok = (
        operations["model_state"] and hashes_ok and model_state_equal
    )
    try:
        grads_record = _summarize_grads(
            _cpu_grad_snapshot(model), training_mod
        )
    except BaseException as error:
        grads_record = None
        errors.append(
            f"gradient summary failed: {type(error).__name__}: {error}"
        )
    record = {
        "hashes": hashes,
        "grads": grads_record,
        "rng_digest": rng_digest,
        "modes": modes,
        "verification": {
            "model_state_restored": model_state_ok,
            "grads_restored": grads_ok,
            "rng_restored": rng_ok,
            "training_mode_restored": modes_ok,
            "errors": errors,
        },
    }
    if errors or not model_state_ok or not grads_ok or not rng_ok or not modes_ok:
        raise DiagnosticStateRestoreError(
            "state/RNG/gradient/training-mode restoration failed",
            record,
        )
    return record


# --------------------------------------------------------------------------- #
# Observation-only hooks and attention reconstruction                         #
# --------------------------------------------------------------------------- #


def _install_capture_hooks(
    model: Any,
    torch_mod: Any,
    *,
    tensor_cap_bytes: int,
    total_cap_bytes: int,
) -> tuple[
    dict[str, dict[str, Any]],
    list[dict[str, Any]],
    dict[str, Any],
]:
    captures: dict[str, dict[str, Any]] = {}
    hook_records: list[dict[str, Any]] = []
    missing: list[str] = []
    pcm = getattr(model, "pcm", None)
    if not isinstance(pcm, torch_mod.nn.Module):
        return captures, hook_records, {
            "installed": 0,
            "root_installed": False,
            "missing": list(PROJECTION_NAMES),
            "total_capture_bytes": 0,
            "root_forward_count": {"count": 0},
        }

    total = {"bytes": 0}
    for name in PROJECTION_NAMES:
        module = getattr(pcm, name, None)
        if not isinstance(module, torch_mod.nn.Module):
            missing.append(name)
            continue
        record: dict[str, Any] = {
            "name": name,
            "call_count": 0,
            "captured": False,
            "duplicate_call": False,
            "reason": None,
            "tensor": None,
            "dtype": None,
            "device": None,
            "shape": None,
            "bytes": None,
        }

        def hook(module, inputs, output, *, record=record):
            record["call_count"] += 1
            if record["captured"]:
                record["duplicate_call"] = True
                return None
            if not torch_mod.is_tensor(output):
                record["reason"] = f"projection output is {type(output).__name__}, not a tensor"
                return None
            nbytes = int(output.numel()) * int(output.element_size())
            if nbytes > tensor_cap_bytes:
                record["reason"] = (
                    f"capture skipped: {nbytes} bytes exceeds per-tensor cap "
                    f"{tensor_cap_bytes}"
                )
                return None
            if total["bytes"] + nbytes > total_cap_bytes:
                record["reason"] = (
                    f"capture skipped: total capture budget {total_cap_bytes} bytes"
                )
                return None
            with torch_mod.no_grad():
                cpu_copy = output.detach().to("cpu").clone()
            record["tensor"] = cpu_copy
            record["captured"] = True
            record["dtype"] = str(output.dtype)
            record["device"] = str(output.device)
            record["shape"] = [int(size) for size in output.shape]
            record["bytes"] = nbytes
            total["bytes"] += nbytes
            return None

        try:
            handle = module.register_forward_hook(hook)
        except BaseException:
            _remove_hooks(hook_records)
            raise
        hook_records.append(
            {
                "module": module,
                "kind": "forward",
                "handle": handle,
            }
        )
        captures[name] = record

    root_counter = {"count": 0}

    def pre_hook(module, args):
        root_counter["count"] += 1
        if root_counter["count"] > 1:
            raise RuntimeError(
                "diagnostic permits exactly one forward; a second forward was attempted"
            )
        return None

    try:
        root_handle = model.register_forward_pre_hook(pre_hook)
    except BaseException:
        _remove_hooks(hook_records)
        raise
    hook_records.append(
        {"module": model, "kind": "pre", "handle": root_handle}
    )
    return captures, hook_records, {
        "installed": len(PROJECTION_NAMES) - len(missing),
        "root_installed": True,
        "missing": missing,
        "total_capture_bytes": total["bytes"],
        "root_forward_count": root_counter,
    }


def _remove_hooks(hook_records: Sequence[Mapping[str, Any]]) -> list[str]:
    errors: list[str] = []
    for record in hook_records:
        try:
            record["handle"].remove()
        except BaseException as error:
            errors.append(f"hook removal failed: {type(error).__name__}: {error}")
    for record in hook_records:
        module = record["module"]
        handle_id = record["handle"].id
        if record["kind"] == "forward":
            remaining = getattr(module, "_forward_hooks", {})
        else:
            remaining = getattr(module, "_forward_pre_hooks", {})
        if handle_id in remaining:
            errors.append(f"diagnostic hook {handle_id} remains installed")
    return errors


def _capture_summary(captures: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    return {
        name: {
            "call_count": record.get("call_count"),
            "captured": bool(record.get("captured")),
            "duplicate_call": bool(record.get("duplicate_call")),
            "reason": record.get("reason"),
            "dtype": record.get("dtype"),
            "device": record.get("device"),
            "shape": record.get("shape"),
            "bytes": record.get("bytes"),
        }
        for name, record in sorted(captures.items())
    }


def _scale_stats(value: Any, torch_mod: Any) -> dict[str, Any]:
    with torch_mod.no_grad():
        work = value.detach().to("cpu")
        finite = bool(torch_mod.isfinite(work).all())
        record: dict[str, Any] = {
            "finite": finite,
            "dtype": str(work.dtype),
            "numel": int(work.numel()),
        }
        if not finite or work.numel() == 0:
            record["reason"] = "non-finite or empty projection output"
            return record
        work64 = work.to(torch_mod.float64)
        absolute = work64.abs()
        record.update(
            {
                "min": float(work64.min().item()),
                "max": float(work64.max().item()),
                "abs_max": float(absolute.max().item()),
                "abs_mean": float(absolute.mean().item()),
                "rms": float(work64.square().mean().sqrt().item()),
            }
        )
        return record


def _reconstruct_attention(
    captures: Mapping[str, Mapping[str, Any]],
    *,
    heads: int | None,
    head_dim: int | None,
    torch_mod: Any,
    saturation_epsilon: float,
) -> dict[str, Any]:
    stages = (
        ("support", "support_q", "support_k", "support_v"),
        ("query", "query_q", "query_k", "query_v"),
        ("joint", "joint_q", "joint_k", "joint_v"),
    )
    result: dict[str, Any] = {
        "available": True,
        "computed_after_forward": True,
        "computation_device": "cpu",
        "interpretation": (
            "reconstructed from detached CPU copies of the captured projection outputs "
            "after the forward; not a live attention capture, and CPU/dtype differences "
            "may apply"
        ),
        "saturation_epsilon": saturation_epsilon,
        "stages": {},
    }
    for stage, q_name, k_name, v_name in stages:
        q_rec = captures.get(q_name, {})
        k_rec = captures.get(k_name, {})
        v_rec = captures.get(v_name, {})
        missing = [
            name
            for name, record in ((q_name, q_rec), (k_name, k_rec), (v_name, v_rec))
            if record.get("tensor") is None
        ]
        if missing:
            result["stages"][stage] = {
                "available": False,
                "reason": f"missing captures: {', '.join(missing)}",
            }
            result["available"] = False
            continue
        q = q_rec["tensor"]
        k = k_rec["tensor"]
        v = v_rec["tensor"]
        reason = None
        if q.dim() != 2 or k.dim() != 2 or v.dim() != 2:
            reason = "projection outputs are not 2-D"
        elif q.shape[1] != k.shape[1] or q.shape[1] != v.shape[1]:
            reason = "projection channel dimensions differ"
        elif k.shape[0] != v.shape[0]:
            reason = "projection context lengths differ"
        elif not isinstance(heads, int) or not isinstance(head_dim, int):
            reason = "attention head metadata is unavailable"
        elif heads < 1 or head_dim < 1 or heads * head_dim != q.shape[1]:
            reason = "attention head shape does not match the projection width"
        if reason is not None:
            result["stages"][stage] = {
                "available": False,
                "reason": reason,
            }
            result["available"] = False
            continue
        try:
            token_count = int(q.shape[0])
            context_count = int(k.shape[0])
            q_heads = q.reshape(token_count, heads, head_dim).transpose(0, 1)
            k_heads = k.reshape(context_count, heads, head_dim).transpose(0, 1)
            scores = torch_mod.matmul(
                q_heads,
                k_heads.transpose(-1, -2),
            ) / math.sqrt(head_dim)
            weights = torch_mod.sigmoid(scores)
            if not bool(torch_mod.isfinite(scores).all()) or not bool(
                torch_mod.isfinite(weights).all()
            ):
                result["stages"][stage] = {
                    "available": False,
                    "reason": "non-finite attention scores or weights",
                }
                result["available"] = False
                continue
            total = int(weights.numel())
            lower = int((weights <= saturation_epsilon).sum().item())
            upper = int((weights >= 1.0 - saturation_epsilon).sum().item())
            result["stages"][stage] = {
                "available": True,
                "tokens": token_count,
                "context": context_count,
                "heads": heads,
                "head_dim": head_dim,
                "scores_shape": [int(size) for size in scores.shape],
                "scores_dtype": str(scores.dtype),
                "scores_device": str(scores.device),
                "score_min": float(scores.min().item()),
                "score_max": float(scores.max().item()),
                "weights_min": float(weights.min().item()),
                "weights_max": float(weights.max().item()),
                "weights_count": total,
                "count_lower_saturated": lower,
                "count_upper_saturated": upper,
                "count_exactly_zero": int((weights == 0).sum().item()),
                "count_exactly_one": int((weights == 1).sum().item()),
                "lower_saturated_fraction": lower / total if total else 0.0,
                "upper_saturated_fraction": upper / total if total else 0.0,
                "q_scale": _scale_stats(q, torch_mod),
                "k_scale": _scale_stats(k, torch_mod),
                "v_scale": _scale_stats(v, torch_mod),
            }
        except ValueError as error:
            result["stages"][stage] = {
                "available": False,
                "reason": f"{type(error).__name__}: {_bounded_text(error)}",
            }
            result["available"] = False
    return result


def _clear_captured_tensors(captures: Mapping[str, dict[str, Any]]) -> None:
    for record in captures.values():
        record["tensor"] = None


# --------------------------------------------------------------------------- #
# Operand statistics, adapted re-evaluation and comparison                    #
# --------------------------------------------------------------------------- #


def _native_abs_l1_probe(
    name: str,
    value: Any,
    torch_mod: Any,
) -> tuple[float | None, bool, str | None]:
    """Measure absolute-L1 mass in the tensor's native device/dtype.

    The adapted loss itself sums ``matrix.abs()`` on the native device/dtype.
    This probe is therefore the loss-domain measurement.  It is separate from
    the CPU-float64 mass in ``_operand_stats``, which is only a mathematical
    reference and can disagree because of FTZ, overflow or rounding.

    Operational exceptions (OOM, guard failures, unexpected runtime errors)
    propagate to the observation failure path instead of being reported as a
    legitimate native-mass unavailability.
    """
    with torch_mod.no_grad():
        mass = float(value.detach().abs().sum().item())
    if not math.isfinite(mass):
        return (
            None,
            False,
            (
                f"{name}: native-device/dtype absolute sum overflowed or "
                "became non-finite"
            ),
        )
    return mass, True, None


def _operand_stats(name: str, value: Any, torch_mod: Any, near_zero: float) -> dict[str, Any]:
    record: dict[str, Any] = {
        "name": name,
        "available": False,
        "reason": None,
        "dtype": None,
        "device": None,
        "shape": None,
        "numel": None,
        "finite": None,
        "finite_count": None,
        "nonfinite_count": None,
        "count_exactly_zero": None,
        "count_abs_le_near_zero": None,
        "fraction_exactly_zero": None,
        "fraction_abs_le_near_zero": None,
        "min": None,
        "max": None,
        "abs_min": None,
        "abs_max": None,
        "abs_mean": None,
        "signed_sum": None,
        "abs_l1_mass": None,
        "native_abs_l1_mass": None,
        "native_abs_l1_mass_finite": None,
        "native_abs_l1_mass_reason": None,
    }
    if not torch_mod.is_tensor(value):
        record["reason"] = f"not a torch.Tensor ({type(value).__name__})"
        return record
    record["dtype"] = str(value.dtype)
    record["device"] = str(value.device)
    record["shape"] = [int(size) for size in value.shape]
    record["numel"] = int(value.numel())
    if record["numel"] == 0:
        record["reason"] = "empty tensor"
        return record
    if not value.is_floating_point():
        record["reason"] = "not a floating point tensor"
        return record
    native_mass, native_finite, native_reason = _native_abs_l1_probe(
        name, value, torch_mod
    )
    record["native_abs_l1_mass_finite"] = native_finite
    record["native_abs_l1_mass"] = native_mass
    if native_reason is not None:
        record["native_abs_l1_mass_reason"] = native_reason
    with torch_mod.no_grad():
        work = value.detach().to("cpu").to(torch_mod.float64)
        finite = torch_mod.isfinite(work)
        finite_count = int(finite.sum().item())
        nonfinite_count = int(work.numel()) - finite_count
        absolute = work.abs()
        record["finite"] = nonfinite_count == 0
        record["finite_count"] = finite_count
        record["nonfinite_count"] = nonfinite_count
        record["count_exactly_zero"] = int((work == 0).sum().item())
        record["count_abs_le_near_zero"] = int((absolute <= near_zero).sum().item())
        record["fraction_exactly_zero"] = (
            record["count_exactly_zero"] / int(work.numel())
        )
        record["fraction_abs_le_near_zero"] = (
            record["count_abs_le_near_zero"] / int(work.numel())
        )
        if nonfinite_count:
            record["reason"] = (
                "non-finite values present; signed min/max and masses unavailable"
            )
            return record
        record["min"] = _finite_float(work.min().item())
        record["max"] = _finite_float(work.max().item())
        record["abs_min"] = _finite_float(absolute.min().item())
        record["abs_max"] = _finite_float(absolute.max().item())
        record["abs_mean"] = _finite_float(absolute.mean().item())
        record["signed_sum"] = _finite_float(work.sum().item())
        cpu64_mass = float(absolute.sum().item())
        record["abs_l1_mass"] = (
            cpu64_mass if math.isfinite(cpu64_mass) else None
        )
        if not math.isfinite(cpu64_mass):
            record["abs_l1_mass_reason"] = (
                "cpu64 absolute sum is non-finite; mathematical mass unavailable"
            )
    record["available"] = True
    return record


def _matched_stats(
    mb: Any,
    transport_loss: Any,
    torch_mod: Any,
    near_zero: float,
) -> dict[str, Any]:
    if not (
        torch_mod.is_tensor(mb)
        and torch_mod.is_tensor(transport_loss)
        and mb.dim() == 2
        and transport_loss.dim() == 2
    ):
        return {
            "available": False,
            "reason": "mb and the loss-side transport plan are not both 2-D tensors",
        }
    if tuple(mb.shape) != tuple(transport_loss.shape):
        return {
            "available": False,
            "reason": (
                f"mb shape {tuple(mb.shape)} differs from loss-side transport "
                f"{tuple(transport_loss.shape)}"
            ),
        }
    if mb.dtype != transport_loss.dtype or mb.device != transport_loss.device:
        return {
            "available": False,
            "reason": "mb and the loss-side transport plan differ in dtype or device",
        }
    matched = mb * transport_loss
    record = _operand_stats("matched = mb * transport_loss", matched, torch_mod, near_zero)
    with torch_mod.no_grad():
        mb_cpu = mb.detach().to("cpu").to(torch_mod.float64)
        transport_cpu = transport_loss.detach().to("cpu").to(torch_mod.float64)
        matched_cpu = matched.detach().to("cpu").to(torch_mod.float64)
        record["matched_zero_while_both_operands_nonzero_count"] = int(
            ((mb_cpu != 0) & (transport_cpu != 0) & (matched_cpu == 0)).sum().item()
        )
        record["mb_exactly_zero_count"] = int((mb_cpu == 0).sum().item())
        record["transport_exactly_zero_count"] = int(
            (transport_cpu == 0).sum().item()
        )
    cpu64_mass = record.get("abs_l1_mass")
    record["cpu64_abs_l1_mass"] = cpu64_mass
    native_mass_state = "unavailable"
    if record.get("native_abs_l1_mass_finite") is True:
        native_mass = record.get("native_abs_l1_mass")
        if native_mass == 0.0:
            native_mass_state = "exact_zero"
        elif isinstance(native_mass, float) and native_mass > 0.0:
            native_mass_state = "positive"
    # The adapted loss measures the native mass; the CPU-float64 mass is a
    # separate mathematical reference and must never be treated as the verdict.
    record["native_mass_state"] = native_mass_state
    record["mass_state"] = native_mass_state
    record["observed_abs_l1_zero"] = (
        True
        if native_mass_state == "exact_zero"
        else (False if native_mass_state == "positive" else None)
    )
    record["observed_abs_l1_positive"] = (
        True
        if native_mass_state == "positive"
        else (False if native_mass_state == "exact_zero" else None)
    )
    if (
        record.get("finite") is True
        and isinstance(cpu64_mass, float)
        and math.isfinite(cpu64_mass)
    ):
        if cpu64_mass == 0.0:
            cpu64_state = "exact_zero"
        elif record["count_abs_le_near_zero"] == record["numel"]:
            cpu64_state = "all_near_zero"
        else:
            cpu64_state = "positive"
        record["cpu64_mass_state"] = cpu64_state
        record["cpu64_observed_abs_l1_zero"] = cpu64_mass == 0.0
        record["cpu64_observed_abs_l1_positive"] = cpu64_mass > 0.0
    else:
        record["cpu64_mass_state"] = "unavailable"
        record["cpu64_observed_abs_l1_zero"] = None
        record["cpu64_observed_abs_l1_positive"] = None
    if (
        native_mass_state == "unavailable"
        or record["cpu64_mass_state"] == "unavailable"
    ):
        record["native_cpu64_mass_agreement"] = None
    else:
        record["native_cpu64_mass_agreement"] = (
            record["observed_abs_l1_zero"]
            == record["cpu64_observed_abs_l1_zero"]
        )
    return record


def _raw_eq9_stats(value: Any, torch_mod: Any) -> dict[str, Any]:
    record: dict[str, Any] = {
        "available": False,
        "reason": None,
        "dtype": None,
        "device": None,
        "shape": None,
        "finite": None,
        "value": None,
    }
    if not torch_mod.is_tensor(value):
        record["reason"] = f"raw Eq.9 is {type(value).__name__}, not a tensor"
        return record
    record["dtype"] = str(value.dtype)
    record["device"] = str(value.device)
    record["shape"] = [int(size) for size in value.shape]
    if value.numel() != 1:
        record["reason"] = "raw Eq.9 is not scalar"
        return record
    with torch_mod.no_grad():
        scalar = float(value.detach().to("cpu").to(torch_mod.float64).reshape(()).item())
    record["finite"] = math.isfinite(scalar)
    record["value"] = scalar if record["finite"] else None
    record["available"] = True
    return record


def _training_path_outcome(
    outputs: Mapping[str, Any],
    raw_eq9: Mapping[str, Any],
) -> dict[str, Any]:
    """Infer the PCM raw-Eq.9 gate in ``training.combined_loss``.

    This is an inference from the frozen training source order, not an executed
    training step.  It assumes the preceding training checks (logits shape,
    segmentation finiteness, PCM mapping shape and raw scalar shape) succeed.
    Training checks raw Eq.9 finiteness before calling the adapted objective;
    the diagnostic adapted re-evaluation is a separate call and must not be
    presented as matching training execution or order when raw Eq.9 is invalid.
    """
    record: dict[str, Any] = {
        "available": True,
        "training_function": "training.combined_loss",
        "training_executed": False,
        "inference": "inferred-from-frozen-training-source-order-not-executed",
        "preceding_training_checks_assumed_satisfied": True,
        "raw_eq9_source": "pcm_output['loss_be']",
        "raw_eq9_checked_before_adapted": True,
        "raw_eq9_available": raw_eq9.get("available"),
        "raw_eq9_finite": raw_eq9.get("finite"),
        "pcm_raw_eq9_gate_passed": None,
        "adapted_objective_reached": None,
        "inferred_adapted_objective_reached": None,
        "outcome": None,
        "observed_adapted_reevaluation_matches_training_order": None,
        "note": None,
    }
    pcm = outputs.get("pcm")
    if not isinstance(pcm, Mapping):
        record.update(
            {
                "available": False,
                "pcm_raw_eq9_gate_passed": None,
                "outcome": "pcm-output-missing",
                "note": (
                    "training.combined_loss requires the PCM output mapping; it "
                    "would fail before the raw-Eq.9 gate and the adapted objective"
                ),
            }
        )
        return record
    if "loss_be" not in pcm:
        record.update(
            {
                "pcm_raw_eq9_gate_passed": None,
                "outcome": "raw-eq9-missing",
                "note": (
                    "training.combined_loss rejects a PCM output without loss_be "
                    "before the adapted objective"
                ),
            }
        )
        return record
    if raw_eq9.get("available") is not True:
        record.update(
            {
                "pcm_raw_eq9_gate_passed": None,
                "outcome": "raw-eq9-unavailable",
                "note": (
                    "the inferred raw-Eq.9 gate cannot be evaluated from the "
                    "observed mapping; no training execution is claimed"
                ),
            }
        )
        return record
    if raw_eq9.get("finite") is not True:
        record.update(
            {
                "pcm_raw_eq9_gate_passed": False,
                "inferred_adapted_objective_reached": False,
                "outcome": (
                    "inferred-pcm-raw-eq9-gate-rejected-before-adapted-objective"
                ),
                "observed_adapted_reevaluation_matches_training_order": False,
                "note": (
                    "conditioned on the preceding training checks succeeding, "
                    "training.combined_loss raises the raw-Eq.9 wrapper-limit "
                    "error at its finite check before calling adapted_pcm_loss; "
                    "the observed adapted re-evaluation is direct evidence on "
                    "the adapted loss but does not match training order for this "
                    "output, and no training step was executed"
                ),
            }
        )
        return record
    record.update(
        {
            "pcm_raw_eq9_gate_passed": True,
            "inferred_adapted_objective_reached": True,
            "outcome": (
                "inferred-pcm-raw-eq9-gate-passed-adapted-objective-conditional"
            ),
            "note": (
                "conditioned on the preceding training checks succeeding, a "
                "finite raw Eq.9 lets training.combined_loss proceed to the "
                "adapted objective; the observed re-evaluation is a separate "
                "call on the same mapping, not an executed training step"
            ),
        }
    )
    return record


def _original_precision_metrics(plan_doc: Mapping[str, Any]) -> Any:
    on_failure = plan_doc.get("on_failure")
    if not isinstance(on_failure, Mapping):
        return None
    semantics = on_failure.get("semantics")
    if not isinstance(semantics, Mapping):
        return None
    error = semantics.get("error")
    if not isinstance(error, Mapping):
        return None
    return error.get("precision_policy_metrics")


def _original_adapted_exception(plan_doc: Mapping[str, Any]) -> dict[str, Any] | None:
    """Return only the original failure type/message, excluding transport metrics."""
    error = _plan_failure_semantics(plan_doc).get("error")
    if not isinstance(error, Mapping):
        return None
    if error.get("type") is None and error.get("message") is None:
        return None
    return {"type": error.get("type"), "message": error.get("message")}


def _normalized_exception(value: Any) -> dict[str, Any] | None:
    if not isinstance(value, Mapping):
        return None
    if "type" not in value and "message" not in value:
        return None
    return {"type": value.get("type"), "message": value.get("message")}


def _plan_failure_semantics(plan_doc: Mapping[str, Any]) -> dict[str, Any]:
    on_failure = plan_doc.get("on_failure")
    if not isinstance(on_failure, Mapping):
        return {}
    semantics = on_failure.get("semantics")
    return dict(semantics) if isinstance(semantics, Mapping) else {}


def _precision_policy_metrics(model: Any) -> tuple[dict[str, Any] | None, str | None]:
    try:
        pcm = getattr(model, "pcm", None)
        solver = getattr(pcm, "transport_solver", None)
        value = getattr(solver, "last_metrics", None)
        if callable(value):
            value = value()
        if value is None:
            return None, None
        if not isinstance(value, Mapping):
            return None, f"last_metrics is {type(value).__name__}, not a mapping"
        return _json_safe(dict(value)), None
    except BaseException as error:
        if isinstance(error, MemoryError) or any(
            cls.__name__
            in {
                "OutOfMemoryError",
                "MemoryStatsError",
                "BudgetExceededError",
                "DeadlineExceededError",
            }
            for cls in type(error).__mro__
        ):
            raise
        return None, f"{type(error).__name__}: {_bounded_text(error)}"


def _compare_adapted_domain(
    original: Any,
    observed: Any,
    *,
    original_exception: Any = None,
    observed_exception: Any = None,
    adapted_attempted: bool = False,
    native_mass_state: str | None = None,
) -> dict[str, Any]:
    """Compare the adapted-loss domain separately from transport metadata.

    A numeric difference in floating precision-policy metrics is descriptive:
    the pre-forward BN state is already advanced and bitwise numerical
    determinism is unproven, so transport metadata is not required to match.
    The loss-domain verdict instead requires the same exact adapted exception
    and a native zero-mass observation.
    """
    native_mass_zero = (
        True
        if native_mass_state == "exact_zero"
        else (False if native_mass_state == "positive" else None)
    )
    original_exc = _normalized_exception(original_exception)
    observed_exc = _normalized_exception(observed_exception)
    if not adapted_attempted or original_exc is None:
        adapted_exception_exact_match = None
    else:
        adapted_exception_exact_match = original_exc == observed_exc
    if (
        adapted_exception_exact_match is None
        or native_mass_zero is None
    ):
        loss_domain_consistent: bool | None = None
    else:
        loss_domain_consistent = bool(
            adapted_exception_exact_match and native_mass_zero
        )

    record: dict[str, Any] = {
        "status": "unavailable",
        "observed_available": isinstance(observed, Mapping),
        "identical": None,
        "differences": [],
        "reason": None,
        "transport_metadata_exact_match": None,
        "transport_metadata_note": (
            "descriptive only: floating transport metrics need not be bitwise "
            "identical; the checkpoint's BN state is post-forward and kernel "
            "determinism is unverified, so metadata differences alone do not "
            "indicate loss-domain inconsistency"
        ),
        "original_metrics": (
            _json_safe(dict(original)) if isinstance(original, Mapping) else None
        ),
        "observed_metrics": (
            _json_safe(dict(observed)) if isinstance(observed, Mapping) else None
        ),
        "original_exception": original_exc,
        "observed_exception": observed_exc,
        "adapted_attempted": bool(adapted_attempted),
        "adapted_exception_exact_match": adapted_exception_exact_match,
        "native_mass_state": native_mass_state,
        "native_mass_zero": native_mass_zero,
        "loss_domain_consistent_with_original": loss_domain_consistent,
        "loss_domain_reason": None,
    }
    if not isinstance(observed, Mapping):
        record["reason"] = "observed precision-policy metrics are unavailable"
    elif not isinstance(original, Mapping):
        record["reason"] = "original precision-policy metrics are unavailable"
    else:
        original_safe = record["original_metrics"]
        observed_safe = record["observed_metrics"]
        differences: list[dict[str, Any]] = []
        for key in sorted(set(original_safe) | set(observed_safe)):
            if original_safe.get(key) != observed_safe.get(key):
                differences.append(
                    {
                        "key": key,
                        "original": original_safe.get(key),
                        "observed": observed_safe.get(key),
                    }
                )
        identical = not differences and set(original_safe) == set(observed_safe)
        record["status"] = "identical-metadata" if identical else "differences"
        record["identical"] = identical
        record["differences"] = differences
        record["transport_metadata_exact_match"] = identical
    if adapted_exception_exact_match is None:
        record["loss_domain_reason"] = (
            "adapted exception is unavailable for comparison"
        )
    elif native_mass_zero is None:
        record["loss_domain_reason"] = "native matched mass state is unavailable"
    elif adapted_exception_exact_match is False:
        record["loss_domain_reason"] = (
            "observed adapted exception differs from the original exception"
        )
    elif native_mass_zero is False:
        record["loss_domain_reason"] = (
            "native matched mass is not exactly zero, unlike the original verdict"
        )
    else:
        record["loss_domain_reason"] = (
            "same exact adapted exception and native matched mass is exactly zero"
        )
    return record


def _adapted_reevaluation(
    adapted_mod: Any,
    pcm_output: Any,
    torch_mod: Any,
) -> dict[str, Any]:
    """Call the adapted loss once and record only measured domain outcomes.

    Only the exact known loss-domain ``ValueError`` messages in
    ``ADAPTED_LOSS_DOMAIN_MESSAGES`` are recorded as the observed adapted
    exception.  OOM, guard/resource failures, unexpected exceptions and
    contract violations are re-raised so the caller records them in
    ``failures`` and leaves the loss-domain verdict undecidable instead of
    falsely inconsistent.
    """
    record: dict[str, Any] = {
        "attempted": True,
        "returned": False,
        "value": None,
        "finite": None,
        "exception": None,
        "failure": None,
    }
    try:
        value = adapted_mod.adapted_pcm_loss(pcm_output)
    except ValueError as error:
        message = str(error)
        if type(error) is not ValueError or message not in ADAPTED_LOSS_DOMAIN_MESSAGES:
            raise
        record["exception"] = {
            "type": "ValueError",
            "message": _bounded_text(error),
        }
        return record
    if not torch_mod.is_tensor(value) or value.numel() != 1:
        detail = (
            f"shape {tuple(int(size) for size in value.shape)}"
            if torch_mod.is_tensor(value)
            else type(value).__name__
        )
        raise RuntimeError(
            "adapted_pcm_loss contract violation: expected a scalar tensor, "
            f"got {detail}"
        )
    record["returned"] = True
    with torch_mod.no_grad():
        scalar = float(
            value.detach().to("cpu").to(torch_mod.float64).reshape(()).item()
        )
    if not math.isfinite(scalar):
        raise RuntimeError(
            "adapted_pcm_loss contract violation: returned a non-finite scalar"
        )
    record["value"] = scalar
    record["finite"] = True
    return record


def _failure_partial_diagnostics(
    *,
    failure: BaseException,
    model: Any,
    training_mod: Any,
    captures: Mapping[str, Mapping[str, Any]],
    torch_mod: Any,
    observation_plan: Mapping[str, Any],
    heads: int | None,
    head_dim: int | None,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Collect bounded diagnostics before captures are cleared.

    This never re-runs the forward.  Resource/guard failures skip attention
    reconstruction to avoid allocating more tensors while the original error
    is being handled; hook capture metadata and precision-policy metrics are
    still recorded without masking the original failure.
    """
    classification = _classify_failure(failure, training_mod)
    record: dict[str, Any] = {
        "collected_before_clear": True,
        "failure_classification": classification,
        "captures": _capture_summary(captures),
        "precision_policy_metrics": None,
        "precision_policy_metrics_error": None,
        "attention_reconstructed": False,
        "attention_skipped_reason": None,
        "error": None,
    }
    attention: dict[str, Any] | None = None
    try:
        metrics, metrics_error = _precision_policy_metrics(model)
        record["precision_policy_metrics"] = metrics
        record["precision_policy_metrics_error"] = metrics_error
        if classification in ("resource", "guard"):
            record["attention_skipped_reason"] = (
                f"{classification} failure: additional tensor allocation and "
                "attention reconstruction were skipped"
            )
            return record, None
        attention = _reconstruct_attention(
            captures,
            heads=heads,
            head_dim=head_dim,
            torch_mod=torch_mod,
            saturation_epsilon=float(
                observation_plan.get("saturation_epsilon", SATURATION_EPSILON)
            ),
        )
        record["attention_reconstructed"] = True
    except BaseException as error:
        record["error"] = f"{type(error).__name__}: {_bounded_text(error)}"
        attention = None
    return record, attention


def _mark_observation_incomplete(
    observation: dict[str, Any],
    *,
    outcome: str,
    missing_label: str,
    reason: str,
) -> None:
    """Replace stale "forward not completed" text after a completed forward."""
    observation["missing"] = [
        item
        for item in observation.get("missing", [])
        if item != "forward-not-completed"
    ]
    if missing_label not in observation["missing"]:
        observation["missing"].append(missing_label)
    observation["outcome"] = outcome
    matched = observation.get("matched")
    if isinstance(matched, dict):
        matched["reason"] = reason
    training_path = observation.get("training_path")
    if isinstance(training_path, dict) and training_path.get("available") is not True:
        training_path["reason"] = reason


def _observe(
    outputs: Mapping[str, Any],
    *,
    model: Any,
    mask_foreground: int,
    plan_observation: Mapping[str, Any],
    adapted_mod: Any,
    torch_mod: Any,
    captures: Mapping[str, Mapping[str, Any]],
    heads: int | None,
    head_dim: int | None,
    adapted_state: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    near_zero = float(plan_observation.get("near_zero_abs_threshold", NEAR_ZERO))
    saturation = float(plan_observation.get("saturation_epsilon", SATURATION_EPSILON))
    observation: dict[str, Any] = {
        "pcm_mapping_available": False,
        "missing": [],
        "operands": {},
        "matched": {
            "available": False,
            "reason": "PCM mapping missing",
            "mass_state": "unavailable",
            "native_mass_state": "unavailable",
            "cpu64_mass_state": "unavailable",
            "observed_abs_l1_zero": None,
            "observed_abs_l1_positive": None,
            "cpu64_observed_abs_l1_zero": None,
            "cpu64_observed_abs_l1_positive": None,
            "native_cpu64_mass_agreement": None,
            "abs_l1_mass": None,
            "cpu64_abs_l1_mass": None,
            "native_abs_l1_mass": None,
        },
        "scalar_masses": {
            "mb_abs_l1": None,
            "transport_loss_abs_l1": None,
            "transport_plan_abs_l1": None,
            "matched_abs_l1": None,
            "reference_abs_l1": None,
            "mb_native_abs_l1": None,
            "transport_loss_native_abs_l1": None,
            "transport_plan_native_abs_l1": None,
            "matched_native_abs_l1": None,
            "matched_cpu64_abs_l1": None,
            "reference_native_abs_l1": None,
        },
        "zero_support": {
            "near_zero_abs_threshold": near_zero,
            "operands": {},
            "matched": {
                "mass_state": "unavailable",
                "native_mass_state": "unavailable",
                "cpu64_mass_state": "unavailable",
            },
        },
        "rank": None,
        "heads": heads,
        "head_dim": head_dim,
        "support_foreground_pixels": None,
        "latent_foreground_pixels": None,
        "latent_foreground_available": False,
        "diagnostics": {},
        "diagnostics_contract_ok": None,
        "precision_policy_metrics": None,
        "precision_policy_metrics_error": None,
        "adapted_domain_comparison": None,
        "training_path": {
            "available": False,
            "reason": "PCM output not observed",
        },
        "adapted_loss_reevaluation": {
            "attempted": False,
            "returned": False,
            "value": None,
            "finite": None,
            "exception": None,
        },
        "outcome": None,
    }
    pcm = outputs.get("pcm")
    if not isinstance(pcm, Mapping):
        observation["missing"].append("pcm")
        observation["outcome"] = "pcm-mapping-missing"
        observation["training_path"] = _training_path_outcome(outputs, {})
        observation["adapted_domain_comparison"] = _compare_adapted_domain(
            None, None, adapted_attempted=False
        )
        return observation, _reconstruct_attention(
            captures,
            heads=heads,
            head_dim=head_dim,
            torch_mod=torch_mod,
            saturation_epsilon=saturation,
        )
    observation["pcm_mapping_available"] = True
    diagnostics = pcm.get("diagnostics")
    if not isinstance(diagnostics, Mapping):
        diagnostics = {}
        observation["missing"].append("diagnostics")
    observed_heads = (
        diagnostics.get("heads")
        if isinstance(diagnostics.get("heads"), int)
        else heads
    )
    observed_head_dim = (
        diagnostics.get("head_dim")
        if isinstance(diagnostics.get("head_dim"), int)
        else head_dim
    )
    observation["heads"] = observed_heads
    observation["head_dim"] = observed_head_dim
    observation["diagnostics"] = _json_safe({
        "rank": diagnostics.get("rank"),
        "heads": diagnostics.get("heads"),
        "head_dim": diagnostics.get("head_dim"),
        "mu": diagnostics.get("mu"),
        "normalizer_name": diagnostics.get("normalizer_name"),
        "svd_fn_name": diagnostics.get("svd_fn_name"),
        "transport_for_loss_name": diagnostics.get("transport_for_loss_name"),
        "support_pixels": diagnostics.get("support_pixels"),
        "query_pixels": diagnostics.get("query_pixels"),
        "support_foreground_pixels": diagnostics.get("support_foreground_pixels"),
        "transport_row_l1": diagnostics.get("transport_row_l1"),
        "transport_col_l1": diagnostics.get("transport_col_l1"),
    })
    expected_diagnostics = plan_observation.get("expected_diagnostics", {})
    expected_normalizer = expected_diagnostics.get("normalizer_name")
    expected_svd = expected_diagnostics.get("svd_fn_name")
    normalizer_ok = diagnostics.get("normalizer_name") in {
        expected_normalizer,
        str(expected_normalizer).replace("-", "_"),
    }
    svd_ok = (
        expected_svd == "live_cpu64_native_svd"
        and diagnostics.get("svd_fn_name") == expected_svd
    )
    transport_for_loss_ok = (
        diagnostics.get("transport_for_loss_name")
        == expected_diagnostics.get("transport_for_loss_name")
    )
    observation["diagnostics_contract"] = {
        "transport_for_loss_ok": transport_for_loss_ok,
        "normalizer_ok": normalizer_ok,
        "svd_ok": svd_ok,
        "svd_expected": expected_svd,
        "svd_observed": diagnostics.get("svd_fn_name"),
        "svd_cpu64_native_required": True,
        "svd_independent_model_binding": False,
        "note": (
            "the CPU64-native SVD wrapper must be named exactly in the live "
            "diagnostics; a device-only native_svd name is not accepted and no "
            "independent model binding is claimed"
        ),
    }
    observation["diagnostics_contract_ok"] = (
        transport_for_loss_ok and normalizer_ok and svd_ok
    )

    mb = pcm.get("mb")
    transport_loss = diagnostics.get("transport_loss")
    transport_plan = pcm.get("transport")
    reference = pcm.get("reference")
    for name, value in (
        ("mb", mb),
        ("transport_loss", transport_loss),
        ("transport_plan", transport_plan),
        ("reference", reference),
    ):
        if not torch_mod.is_tensor(value):
            observation["missing"].append(name)
    observation["operands"] = {
        "mb": _operand_stats("mb", mb, torch_mod, near_zero),
        "transport_loss": _operand_stats(
            "diagnostics['transport_loss']", transport_loss, torch_mod, near_zero
        ),
        "transport_plan": _operand_stats(
            "pcm['transport'] solver plan", transport_plan, torch_mod, near_zero
        ),
        "reference": _operand_stats("reference", reference, torch_mod, near_zero),
    }
    observation["matched"] = _matched_stats(
        mb, transport_loss, torch_mod, near_zero
    )
    observation["scalar_masses"] = {
        "mb_abs_l1": observation["operands"]["mb"].get("abs_l1_mass"),
        "transport_loss_abs_l1": observation["operands"]["transport_loss"].get(
            "abs_l1_mass"
        ),
        "transport_plan_abs_l1": observation["operands"]["transport_plan"].get(
            "abs_l1_mass"
        ),
        "matched_abs_l1": observation["matched"].get("abs_l1_mass"),
        "matched_cpu64_abs_l1": observation["matched"].get("cpu64_abs_l1_mass"),
        "reference_abs_l1": observation["operands"]["reference"].get("abs_l1_mass"),
        "mb_native_abs_l1": observation["operands"]["mb"].get(
            "native_abs_l1_mass"
        ),
        "transport_loss_native_abs_l1": observation["operands"][
            "transport_loss"
        ].get("native_abs_l1_mass"),
        "transport_plan_native_abs_l1": observation["operands"][
            "transport_plan"
        ].get("native_abs_l1_mass"),
        "matched_native_abs_l1": observation["matched"].get(
            "native_abs_l1_mass"
        ),
        "reference_native_abs_l1": observation["operands"]["reference"].get(
            "native_abs_l1_mass"
        ),
    }
    observation["zero_support"] = {
        "near_zero_abs_threshold": near_zero,
        "operands": {
            name: {
                "count_exactly_zero": record.get("count_exactly_zero"),
                "count_abs_le_near_zero": record.get("count_abs_le_near_zero"),
                "numel": record.get("numel"),
                "fraction_exactly_zero": record.get("fraction_exactly_zero"),
                "fraction_abs_le_near_zero": record.get(
                    "fraction_abs_le_near_zero"
                ),
            }
            for name, record in observation["operands"].items()
        },
        "matched": {
            "mass_state": observation["matched"].get("mass_state"),
            "native_mass_state": observation["matched"].get("native_mass_state"),
            "cpu64_mass_state": observation["matched"].get("cpu64_mass_state"),
            "abs_l1_mass": observation["matched"].get("abs_l1_mass"),
            "cpu64_abs_l1_mass": observation["matched"].get("cpu64_abs_l1_mass"),
            "native_abs_l1_mass": observation["matched"].get("native_abs_l1_mass"),
            "native_cpu64_mass_agreement": observation["matched"].get(
                "native_cpu64_mass_agreement"
            ),
            "observed_abs_l1_zero": observation["matched"].get("observed_abs_l1_zero"),
            "observed_abs_l1_positive": observation["matched"].get(
                "observed_abs_l1_positive"
            ),
            "cpu64_observed_abs_l1_zero": observation["matched"].get(
                "cpu64_observed_abs_l1_zero"
            ),
            "count_exactly_zero": observation["matched"].get("count_exactly_zero"),
            "count_abs_le_near_zero": observation["matched"].get(
                "count_abs_le_near_zero"
            ),
        },
    }
    raw_value = outputs.get("loss_be")
    if raw_value is None:
        raw_value = pcm.get("loss_be")
    observation["raw_eq9"] = _raw_eq9_stats(raw_value, torch_mod)
    training_raw_eq9 = _raw_eq9_stats(pcm.get("loss_be"), torch_mod)
    observation["training_path"] = _training_path_outcome(
        outputs, training_raw_eq9
    )
    observation["rank"] = (
        diagnostics.get("rank")
        if isinstance(diagnostics.get("rank"), int)
        else None
    )
    observation["support_foreground_pixels"] = (
        diagnostics.get("support_foreground_pixels")
        if isinstance(diagnostics.get("support_foreground_pixels"), int)
        else None
    )
    features = outputs.get("features")
    if isinstance(features, Mapping):
        latent_mask = features.get("latent_mask")
        if torch_mod.is_tensor(latent_mask):
            with torch_mod.no_grad():
                observation["latent_foreground_pixels"] = int(
                    latent_mask.sum().item()
                )
            observation["latent_foreground_available"] = True
        else:
            observation["latent_foreground_reason"] = (
                "outputs['features']['latent_mask'] is unavailable"
            )
    else:
        observation["latent_foreground_reason"] = "outputs['features'] is unavailable"
    observation["input_mask_foreground_pixels"] = int(mask_foreground)
    observation["precision_policy_metrics"], observation[
        "precision_policy_metrics_error"
    ] = _precision_policy_metrics(model)
    if adapted_state is not None:
        adapted_state["attempted"] = True
    try:
        adapted_reevaluation = _adapted_reevaluation(adapted_mod, pcm, torch_mod)
    except BaseException as error:
        if adapted_state is not None:
            adapted_state["error"] = {
                "type": type(error).__name__,
                "message": _bounded_text(error),
            }
        raise
    if adapted_state is not None:
        adapted_state["completed"] = True
        adapted_state["record"] = adapted_reevaluation
    observation["adapted_loss_reevaluation"] = adapted_reevaluation
    original_metrics = (
        plan_observation.get("original_precision_policy_metrics")
        if isinstance(plan_observation, Mapping)
        else None
    )
    observation["adapted_domain_comparison"] = _compare_adapted_domain(
        original_metrics,
        observation["precision_policy_metrics"],
        original_exception=plan_observation.get("original_adapted_exception"),
        observed_exception=observation["adapted_loss_reevaluation"].get(
            "exception"
        ),
        adapted_attempted=bool(
            observation["adapted_loss_reevaluation"].get("attempted")
        ),
        native_mass_state=observation["matched"].get("native_mass_state"),
    )

    matched = observation["matched"]
    adapted = observation["adapted_loss_reevaluation"]
    native_mass_state = matched.get("native_mass_state", matched.get("mass_state"))
    if native_mass_state == "exact_zero":
        observation["outcome"] = "matched-exact-zero-mass-observed"
    elif native_mass_state == "positive" and adapted.get("returned"):
        observation["outcome"] = "adapted-loss-returned"
    elif native_mass_state == "positive" and adapted.get("exception"):
        observation["outcome"] = "positive-mass-adapted-exception"
    elif native_mass_state == "positive":
        observation["outcome"] = "inconclusive"
    elif native_mass_state == "unavailable":
        observation["outcome"] = "nonfinite-or-unavailable-mass"
    elif not matched.get("available"):
        observation["outcome"] = "matched-unavailable"
    else:
        observation["outcome"] = "inconclusive"
    training_path = observation.get("training_path")
    if isinstance(training_path, Mapping) and training_path.get(
        "observed_adapted_reevaluation_matches_training_order"
    ) is False:
        observation["outcome_scope"] = (
            "diagnostic-adapted-reevaluation-only; the inferred training "
            "raw-Eq.9 gate rejects non-finite raw Eq.9 before the adapted "
            "objective, and no training step was executed"
        )

    attention = _reconstruct_attention(
        captures,
        heads=observed_heads,
        head_dim=observed_head_dim,
        torch_mod=torch_mod,
        saturation_epsilon=saturation,
    )
    return observation, attention


def _classify_failure(error: BaseException, training_mod: Any) -> str:
    if isinstance(error, DiagnosticEnvironmentError):
        return "environment"
    if isinstance(error, DiagnosticStateRestoreError):
        return "state_restore"
    if isinstance(error, (EvidenceIntegrityError, DiagnosticPlanError)):
        return "provenance"
    if isinstance(error, getattr(training_mod, "SourceIntegrityError", ())):
        return "provenance"
    if isinstance(error, getattr(training_mod, "NonFiniteError", ())):
        return "nonfinite"
    guard_types = tuple(
        value
        for value in (
            getattr(training_mod, "MemoryStatsError", None),
            getattr(training_mod, "BudgetExceededError", None),
            getattr(training_mod, "DeadlineExceededError", None),
        )
        if isinstance(value, type)
    )
    if guard_types and isinstance(error, guard_types):
        return "guard"
    if isinstance(error, MemoryError) or any(
        cls.__name__ == "OutOfMemoryError" for cls in type(error).__mro__
    ):
        return "resource"
    if isinstance(error, OSError):
        return "os"
    if isinstance(error, RuntimeError) and "out of memory" in str(error).lower():
        return "resource"
    return "implementation"


def _failure_entry(
    stage: str,
    error: BaseException,
    training_mod: Any,
) -> dict[str, Any]:
    return {
        "stage": stage,
        "classification": _classify_failure(error, training_mod),
        "type": type(error).__name__,
        "message": _bounded_text(error),
    }


def _reset_peak_stats(torch_mod: Any, device: str) -> dict[str, Any]:
    """Reset XPU allocator peaks once before the model build.

    No cache is emptied.  A missing XPU/reset capability returns a non-fresh
    scope record; an operational reset failure propagates so the caller aborts
    instead of hiding an OOM/guard failure.
    """
    record: dict[str, Any] = {
        "requested": True,
        "attempted": False,
        "reset": False,
        "reason": None,
    }
    if str(device) != "xpu":
        record["reason"] = f"device is {device!r}, not 'xpu'"
        return record
    xpu = getattr(torch_mod, "xpu", None)
    reset = getattr(xpu, "reset_peak_memory_stats", None)
    if not callable(reset):
        record["reason"] = "torch.xpu.reset_peak_memory_stats is unavailable"
        return record
    record["attempted"] = True
    reset()
    record["reset"] = True
    return record


def _guard_record(
    guard: Any,
    training_mod: Any,
    stages: Sequence[str],
    *,
    peak_reset: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    metrics = getattr(guard, "last_metrics", None)
    stats_error = None
    try:
        required = training_mod.require_allocator_metrics(metrics)
    except BaseException as error:
        required = None
        stats_error = f"{type(error).__name__}: {_bounded_text(error)}"
    max_bytes = getattr(guard, "max_bytes", None)
    peaks_ok = None
    if required is not None:
        peaks_ok = (
            required["max_memory_allocated"] <= int(max_bytes)
            and required["max_memory_reserved"] <= int(max_bytes)
        )
    if isinstance(peak_reset, Mapping):
        reset_record = dict(peak_reset)
    else:
        reset_record = {
            "requested": False,
            "attempted": False,
            "reset": None,
            "reason": "peak reset status was not reported",
        }
    if reset_record.get("reset") is True:
        peak_scope = (
            "XPU allocator peaks were reset once immediately before the model "
            "build; reported peaks are per-process since that reset and are "
            "not a hard shared-device cap"
        )
    else:
        peak_scope = (
            "XPU allocator peaks were not reset for this run; reported peaks "
            "cover the process lifetime and are not fresh for this run; not a "
            "hard shared-device cap"
        )
    return {
        "available": metrics is not None,
        "max_bytes": max_bytes,
        "checks": int(getattr(guard, "checks", 0)),
        "stages": list(stages),
        "last_stage": getattr(guard, "last_stage", None),
        "last_step": getattr(guard, "last_step", None),
        "last_metrics": _json_safe(metrics) if metrics is not None else None,
        "required_allocator_stats": list(
            getattr(training_mod, "REQUIRED_STATS", ())
        ),
        "stats_available": required is not None,
        "stats_error": stats_error,
        "peaks_ok": peaks_ok,
        "peak_stats_reset": reset_record,
        "peak_scope": peak_scope,
    }


# --------------------------------------------------------------------------- #
# Core diagnostic execution                                                   #
# --------------------------------------------------------------------------- #


def run_diagnostic(
    plan_doc: Mapping[str, Any],
    *,
    training_mod: Any,
    adapted_mod: Any,
    torch_mod: Any,
    np_mod: Any,
    model_builder: Callable[[], Any],
    checkpoint_loader: Callable[[Path], Mapping[str, Any]],
    episode_loader: Callable[[Path, str, Any, Any], tuple[Any, Any, Any, Mapping[str, Any]]],
    guard: Any,
    device: str = "cpu",
    require_xpu_rng: bool = False,
    reset_peak_stats: bool = False,
    source_snapshot: Callable[[], Mapping[str, str]] | None = None,
) -> dict[str, Any]:
    """Run one diagnostic forward and return a bounded, JSON-safe record."""
    expected = plan_doc.get("failed_state")
    episode = plan_doc.get("episode")
    observation_plan = plan_doc.get("observation")
    safety = plan_doc.get("safety")
    if not isinstance(expected, Mapping):
        raise DiagnosticPlanError("plan lacks failed_state")
    if not isinstance(episode, Mapping):
        raise DiagnosticPlanError("plan lacks episode")
    if not isinstance(observation_plan, Mapping):
        raise DiagnosticPlanError("plan lacks observation")
    if not isinstance(safety, Mapping):
        raise DiagnosticPlanError("plan lacks safety")
    if int(getattr(guard, "max_bytes", 0)) != MAX_BYTES:
        raise DiagnosticPlanError("guard budget is not the required 4 GiB")
    capture_tensor_bytes, capture_total_bytes = _capture_caps(observation_plan)
    device_text = str(device)
    guard_stages: list[str] = []
    guard_errors: list[str] = []
    failures: list[dict[str, Any]] = []
    counts = {
        "forwards": 0,
        "forwards_completed": 0,
        "forward_preparations": 0,
        "optimizer_steps": 0,
        "bank_updates": 0,
        "backwards": 0,
        "adapted_loss_evaluations": 0,
    }
    started_at = datetime.now(UTC).isoformat()

    def check(stage: str, step: int = 0) -> None:
        guard_stages.append(stage)
        guard(stage, step)

    model = None
    checkpoint = None
    captures: dict[str, dict[str, Any]] = {}
    hook_records: list[dict[str, Any]] = []
    hook_info: dict[str, Any] = {
        "installed": 0,
        "root_installed": False,
        "missing": list(PROJECTION_NAMES),
        "total_capture_bytes": 0,
        "root_forward_count": {"count": 0},
    }
    state_snapshot = None
    grads_snapshot = None
    modes_snapshot = None
    checkpoint_rng = None
    source_before = None
    source_after = None
    before = None
    after_forward = None
    after_restore = None
    initial_state_comparison = None
    mask_foreground_value = None
    checkpoint_after = None
    episode_after = None
    deadline_scope_info = {"armed": False}
    output = None
    support = None
    query = None
    mask = None
    observation: dict[str, Any] = {
        "pcm_mapping_available": False,
        "missing": ["forward-not-completed"],
        "operands": {},
        "matched": {
            "available": False,
            "reason": "forward not completed",
            "mass_state": "unavailable",
            "native_mass_state": "unavailable",
            "cpu64_mass_state": "unavailable",
            "observed_abs_l1_zero": None,
            "observed_abs_l1_positive": None,
            "cpu64_observed_abs_l1_zero": None,
            "cpu64_observed_abs_l1_positive": None,
            "native_cpu64_mass_agreement": None,
            "abs_l1_mass": None,
            "cpu64_abs_l1_mass": None,
            "native_abs_l1_mass": None,
        },
        "scalar_masses": {
            "mb_abs_l1": None,
            "transport_loss_abs_l1": None,
            "matched_abs_l1": None,
            "matched_cpu64_abs_l1": None,
            "reference_abs_l1": None,
        },
        "zero_support": {
            "near_zero_abs_threshold": NEAR_ZERO,
            "operands": {},
            "matched": {
                "mass_state": "unavailable",
                "native_mass_state": "unavailable",
                "cpu64_mass_state": "unavailable",
            },
        },
        "raw_eq9": None,
        "rank": None,
        "heads": None,
        "head_dim": None,
        "support_foreground_pixels": None,
        "latent_foreground_pixels": None,
        "latent_foreground_available": False,
        "diagnostics": {},
        "diagnostics_contract_ok": None,
        "precision_policy_metrics": None,
        "precision_policy_metrics_error": None,
        "adapted_domain_comparison": None,
        "training_path": {
            "available": False,
            "reason": "forward not completed",
        },
        "outcome": "forward-not-completed",
        "adapted_loss_reevaluation": {
            "attempted": False,
            "returned": False,
            "value": None,
            "finite": None,
            "exception": None,
            "failure": None,
        },
    }
    adapted_state: dict[str, Any] = {"attempted": False}
    peak_reset: dict[str, Any] = {
        "requested": bool(reset_peak_stats),
        "attempted": False,
        "reset": None,
        "reason": (
            "not requested by the caller"
            if not reset_peak_stats
            else "run failed before the pre-model-build reset"
        ),
    }
    attention: dict[str, Any] = {
        "available": False,
        "reason": "forward not completed",
    }
    forward_preparation_attempted = False
    forward_call_started = False
    forward_call_error = None
    forward_failure_class = None
    after_forward_capture_error = None
    post_forward_guard_error = None
    setup_error = None
    observation_error = None
    contract_failure = None
    hook_error = None
    source_error = None
    restore_error = None
    guard_stats_error = None
    guard_metrics = None
    checkpoint_meta = None
    finite_record = None

    try:
        check("before_checkpoint_load")
        checkpoint_path = Path(plan_doc["paths"]["checkpoint"])
        _verify_file(
            checkpoint_path,
            expected.get("file_sha256"),
            expected.get("file_bytes"),
        )
        checkpoint = checkpoint_loader(checkpoint_path)
        checkpoint_meta = _verify_checkpoint(checkpoint, plan_doc)
        check("after_checkpoint_load")

        if reset_peak_stats:
            peak_reset = {
                "requested": True,
                "attempted": True,
                "reset": False,
                "reason": (
                    "peak reset was attempted before model build and did not "
                    "complete"
                ),
            }
            peak_reset = _reset_peak_stats(torch_mod, device_text)
        check("before_model_build")
        model = model_builder()
        if not isinstance(model, torch_mod.nn.Module):
            raise TypeError("model builder did not return a torch module")
        if getattr(model, "pcm", None) is None:
            raise TypeError("model builder did not return a PCM module")
        check("after_model_build")

        check("before_state_load")
        state_keys = set(model.state_dict())
        if state_keys != set(checkpoint["model"]):
            raise EvidenceIntegrityError(
                "built model state keys differ from the failed checkpoint"
            )
        model.load_state_dict(checkpoint["model"], strict=True)
        check("after_state_load")

        finite_record = _finite_state(model, torch_mod)
        model.to(device_text)
        model.train()
        check("after_device_move")
        before = _verify_embedded_states(model, checkpoint, training_mod, expected)
        if source_snapshot is not None:
            source_before = dict(source_snapshot())
            _verify_sources(source_before, plan_doc)

        check("before_episode_load")
        episode_path = Path(plan_doc["paths"]["episode"])
        _verify_file(
            episode_path,
            episode.get("sha256"),
            episode.get("bytes"),
        )
        support, query, mask, episode_meta = episode_loader(
            episode_path, device_text, torch_mod, np_mod
        )
        _verify_episode_metadata(episode_meta, episode)
        check("after_episode_load")
        mask_foreground = int(mask.sum().item())
        mask_foreground_value = mask_foreground

        checkpoint_rng = checkpoint["rng"]
        _verify_checkpoint_rng(
            checkpoint,
            expected,
            training_mod,
            torch_mod,
            require_xpu_rng=require_xpu_rng,
        )
        training_mod.rng_restore(checkpoint_rng)
        restored_rng = _rng_snapshot(
            training_mod,
            torch_mod,
            np_mod,
            device_text,
            require_xpu_rng=require_xpu_rng,
        )
        if not training_mod.rng_equal(checkpoint_rng, restored_rng):
            raise EvidenceIntegrityError(
                "captured RNG streams did not restore exactly before the forward"
            )
        state_snapshot = _cpu_state_snapshot(model)
        grads_snapshot = _cpu_grad_snapshot(model)
        modes_snapshot = _training_modes(model)
        before = {
            "hashes": before,
            "bn_buffer_sha256": before.get("bn_buffer_sha256"),
            "grads": _summarize_grads(grads_snapshot, training_mod),
            "modes": _summarize_modes(modes_snapshot),
            "rng_digest": training_mod.rng_digest(restored_rng),
        }
        initial_state_comparison = _initial_vs_failed(plan_doc, before)

        captures, hook_records, hook_info = _install_capture_hooks(
            model,
            torch_mod,
            tensor_cap_bytes=capture_tensor_bytes,
            total_cap_bytes=capture_total_bytes,
        )
        check("before_forward")
        forward_preparation_attempted = True
        counts["forward_preparations"] = 1
        deadline_alarm_available = callable(
            getattr(guard, "deadline_alarm", None)
        )
        try:
            with _deadline_scope(guard):
                deadline_scope_info["armed"] = deadline_alarm_available
                with torch_mod.enable_grad():
                    # The actual call is counted only after both contexts have
                    # been entered, immediately before the model is invoked.
                    counts["forwards"] = 1
                    forward_call_started = True
                    candidate_output = model(
                        support,
                        query,
                        mask,
                        class_id=int(episode["class_id"]),
                    )
            if not isinstance(candidate_output, Mapping):
                raise TypeError("model forward did not return a mapping")
            output = candidate_output
            counts["forwards_completed"] = 1
        except BaseException as error:
            output = None
            forward_call_error = error
            forward_failure_class = _classify_failure(error, training_mod)
            try:
                partial, partial_attention = _failure_partial_diagnostics(
                    failure=error,
                    model=model,
                    training_mod=training_mod,
                    captures=captures,
                    torch_mod=torch_mod,
                    observation_plan=observation_plan,
                    heads=observation_plan.get("heads"),
                    head_dim=observation_plan.get("head_dim"),
                )
                observation["partial_diagnostics"] = partial
                if observation.get("precision_policy_metrics") is None:
                    observation["precision_policy_metrics"] = partial.get(
                        "precision_policy_metrics"
                    )
                if observation.get("precision_policy_metrics_error") is None:
                    observation["precision_policy_metrics_error"] = partial.get(
                        "precision_policy_metrics_error"
                    )
                if partial_attention is not None:
                    attention = partial_attention
                else:
                    attention = {
                        "available": False,
                        "reason": (
                            partial.get("attention_skipped_reason")
                            or partial.get("error")
                            or "attention reconstruction unavailable after forward failure"
                        ),
                    }
            except BaseException as diagnostic_error:
                observation["partial_diagnostics_error"] = (
                    f"{type(diagnostic_error).__name__}: "
                    f"{_bounded_text(diagnostic_error)}"
                )
        finally:
            try:
                check("after_forward")
            except BaseException as error:
                post_forward_guard_error = error
            post_guard_class = (
                None
                if post_forward_guard_error is None
                else _classify_failure(post_forward_guard_error, training_mod)
            )
            if forward_failure_class in ("resource", "guard") or post_guard_class in (
                "resource",
                "guard",
            ):
                after_forward = {
                    "available": False,
                    "skipped": True,
                    "reason": (
                        "optional after-forward state capture skipped after a "
                        f"{forward_failure_class or post_guard_class} failure"
                    ),
                    "hashes": None,
                    "bn_buffer_sha256": None,
                    "grads": None,
                    "modes": None,
                    "rng_digest": None,
                }
            else:
                try:
                    after_forward = _capture_state(
                        model,
                        training_mod,
                        torch_mod,
                        np_mod,
                        device_text,
                        require_xpu_rng=require_xpu_rng,
                    )
                except BaseException as error:
                    after_forward_capture_error = error
                    after_forward = {
                        "available": False,
                        "skipped": False,
                        "error": f"{type(error).__name__}: {_bounded_text(error)}",
                        "hashes": None,
                        "bn_buffer_sha256": None,
                        "grads": None,
                        "modes": None,
                        "rng_digest": None,
                    }

        post_guard_class = (
            None
            if post_forward_guard_error is None
            else _classify_failure(post_forward_guard_error, training_mod)
        )
        if isinstance(output, Mapping) and post_guard_class not in (
            "resource",
            "guard",
        ):
            try:
                observation, attention = _observe(
                    output,
                    model=model,
                    mask_foreground=mask_foreground,
                    plan_observation={
                        **dict(observation_plan),
                        "original_precision_policy_metrics": _original_precision_metrics(
                            plan_doc
                        ),
                        "original_adapted_exception": _original_adapted_exception(
                            plan_doc
                        ),
                    },
                    adapted_mod=adapted_mod,
                    torch_mod=torch_mod,
                    captures=captures,
                    heads=observation_plan.get("heads"),
                    head_dim=observation_plan.get("head_dim"),
                    adapted_state=adapted_state,
                )
                if observation.get("adapted_loss_reevaluation", {}).get(
                    "attempted"
                ):
                    counts["adapted_loss_evaluations"] = 1
                if observation.get("diagnostics_contract_ok") is False:
                    contract_failure = {
                        "stage": "diagnostics_contract",
                        "classification": "contract",
                        "type": "DiagnosticsContractError",
                        "message": (
                            "live PCM diagnostics do not satisfy the frozen "
                            "transport/normalizer/SVD contract"
                        ),
                    }
            except BaseException as error:
                observation_error = error
                # The forward completed, so this is an observation failure, not
                # a false claim that no forward ran.
                _mark_observation_incomplete(
                    observation,
                    outcome="observation-failed",
                    missing_label="observation-failed",
                    reason=(
                        "observation failed before matched statistics were produced"
                    ),
                )
                observation["observation_error"] = {
                    "stage": "observation",
                    "classification": _classify_failure(error, training_mod),
                    "type": type(error).__name__,
                    "message": _bounded_text(error),
                }
                if adapted_state.get("attempted") is True:
                    counts["adapted_loss_evaluations"] = 1
                    if isinstance(adapted_state.get("record"), Mapping):
                        observation["adapted_loss_reevaluation"] = dict(
                            adapted_state["record"]
                        )
                    elif isinstance(adapted_state.get("error"), Mapping):
                        observation["adapted_loss_reevaluation"] = {
                            "attempted": True,
                            "returned": False,
                            "value": None,
                            "finite": None,
                            "exception": None,
                            "failure": dict(adapted_state["error"]),
                        }
                try:
                    partial, partial_attention = _failure_partial_diagnostics(
                        failure=error,
                        model=model,
                        training_mod=training_mod,
                        captures=captures,
                        torch_mod=torch_mod,
                        observation_plan=observation_plan,
                        heads=observation_plan.get("heads"),
                        head_dim=observation_plan.get("head_dim"),
                    )
                    observation["partial_diagnostics"] = partial
                    if observation.get("precision_policy_metrics") is None:
                        observation["precision_policy_metrics"] = partial.get(
                            "precision_policy_metrics"
                        )
                    if observation.get("precision_policy_metrics_error") is None:
                        observation["precision_policy_metrics_error"] = partial.get(
                            "precision_policy_metrics_error"
                        )
                    if partial_attention is not None:
                        attention = partial_attention
                    else:
                        attention = {
                            "available": False,
                            "reason": (
                                partial.get("attention_skipped_reason")
                                or partial.get("error")
                                or "attention reconstruction unavailable after observation failure"
                            ),
                        }
                except BaseException as diagnostic_error:
                    observation["partial_diagnostics_error"] = (
                        f"{type(diagnostic_error).__name__}: "
                        f"{_bounded_text(diagnostic_error)}"
                    )
                    attention = {
                        "available": False,
                        "reason": (
                            "observation failed and partial diagnostics could not "
                            "be collected"
                        ),
                    }
        elif isinstance(output, Mapping):
            # A resource/guard failure after the forward prohibits optional
            # allocating diagnostics, including the full observation path.
            _mark_observation_incomplete(
                observation,
                outcome="observation-skipped-after-guard-failure",
                missing_label="observation-skipped-after-guard-failure",
                reason="observation skipped after a guard/resource failure",
            )
            try:
                partial, _ = _failure_partial_diagnostics(
                    failure=post_forward_guard_error,
                    model=model,
                    training_mod=training_mod,
                    captures=captures,
                    torch_mod=torch_mod,
                    observation_plan=observation_plan,
                    heads=observation_plan.get("heads"),
                    head_dim=observation_plan.get("head_dim"),
                )
                observation["partial_diagnostics"] = partial
                observation["precision_policy_metrics"] = partial.get(
                    "precision_policy_metrics"
                )
                observation["precision_policy_metrics_error"] = partial.get(
                    "precision_policy_metrics_error"
                )
                attention = {
                    "available": False,
                    "reason": (
                        partial.get("attention_skipped_reason")
                        or partial.get("error")
                        or "optional attention reconstruction skipped after "
                        "guard/resource failure"
                    ),
                }
            except BaseException as diagnostic_error:
                observation["partial_diagnostics_error"] = (
                    f"{type(diagnostic_error).__name__}: "
                    f"{_bounded_text(diagnostic_error)}"
                )
                attention = {
                    "available": False,
                    "reason": (
                        "guard/resource failure after forward; optional "
                        "diagnostics could not be collected"
                    ),
                }
        _clear_captured_tensors(captures)
        hook_info["total_capture_bytes"] = sum(
            int(record.get("bytes") or 0) for record in captures.values()
        )
    except BaseException as error:
        setup_error = error
    finally:
        _clear_captured_tensors(captures)
        output = None
        support = None
        query = None
        mask = None
        if hook_records:
            try:
                hook_error = _remove_hooks(hook_records)
            except BaseException as error:
                hook_error = [
                    f"hook removal raised: {type(error).__name__}: {_bounded_text(error)}"
                ]
            hook_records = []
        if source_snapshot is not None and source_before is not None and source_after is None:
            try:
                source_after = dict(source_snapshot())
            except BaseException as error:
                source_error = error
        if source_before is not None and source_after is not None:
            try:
                _verify_sources(source_after, plan_doc)
            except BaseException as error:
                source_error = error
        if model is not None and state_snapshot is not None and checkpoint_rng is not None:
            try:
                check("before_restore")
            except BaseException as guard_error:
                guard_errors.append(_bounded_text(guard_error))
            try:
                after_restore = _restore_state(
                    model=model,
                    state_snapshot=state_snapshot,
                    grads_snapshot=grads_snapshot,
                    modes_snapshot=modes_snapshot,
                    checkpoint_rng=checkpoint_rng,
                    training_mod=training_mod,
                    torch_mod=torch_mod,
                    np_mod=np_mod,
                    device=device_text,
                    require_xpu_rng=require_xpu_rng,
                )
            except BaseException as error:
                restore_error = error
                if isinstance(error, DiagnosticStateRestoreError):
                    after_restore = error.record
            try:
                check("after_restore")
            except BaseException as guard_error:
                guard_errors.append(_bounded_text(guard_error))
        if plan_doc.get("paths", {}).get("checkpoint"):
            try:
                checkpoint_after = _verify_file(
                    plan_doc["paths"]["checkpoint"],
                    expected.get("file_sha256"),
                    expected.get("file_bytes"),
                )
            except BaseException as error:
                source_error = source_error or error
        if plan_doc.get("paths", {}).get("episode"):
            try:
                episode_after = _verify_file(
                    plan_doc["paths"]["episode"],
                    episode.get("sha256"),
                    episode.get("bytes"),
                )
            except BaseException as error:
                source_error = source_error or error
        try:
            check("final")
        except BaseException as error:
            guard_errors.append(_bounded_text(error))
        guard_metrics = _guard_record(
            guard, training_mod, guard_stages, peak_reset=peak_reset
        )
        if guard_metrics.get("stats_available") is not True:
            guard_stats_error = guard_metrics.get("stats_error")

    # A forward that completed but never reached a usable observation must not
    # leave the stale "forward not completed" label in place.
    if (
        counts["forwards_completed"] == 1
        and observation.get("outcome") == "forward-not-completed"
    ):
        _mark_observation_incomplete(
            observation,
            outcome="observation-not-completed",
            missing_label="observation-not-completed",
            reason="forward completed but observation did not complete",
        )
        if attention.get("reason") == "forward not completed":
            attention["reason"] = (
                "forward completed but observation did not complete"
            )

    if setup_error is not None:
        failures.append(_failure_entry("setup", setup_error, training_mod))
    if forward_call_error is not None:
        failures.append(_failure_entry("forward", forward_call_error, training_mod))
    if post_forward_guard_error is not None:
        failures.append(
            _failure_entry("after_forward_guard", post_forward_guard_error, training_mod)
        )
    if after_forward_capture_error is not None:
        failures.append(
            _failure_entry(
                "after_forward_state", after_forward_capture_error, training_mod
            )
        )
    if observation_error is not None:
        failures.append(
            _failure_entry("observation", observation_error, training_mod)
        )
    if contract_failure is not None:
        failures.append(contract_failure)
    if hook_error:
        failures.append(
            {
                "stage": "hooks",
                "classification": "hooks",
                "type": "HookRemovalError",
                "message": _bounded_text("; ".join(hook_error)),
            }
        )
    if source_error is not None:
        failures.append(
            _failure_entry("source_integrity", source_error, training_mod)
        )
    if restore_error is not None:
        failures.append(
            _failure_entry("state_restore", restore_error, training_mod)
        )
    for message in guard_errors:
        failures.append(
            {
                "stage": "guard",
                "classification": "guard",
                "type": "GuardError",
                "message": message,
            }
        )
    if guard_stats_error:
        failures.append(
            {
                "stage": "guard_statistics",
                "classification": "guard",
                "type": "MemoryStatsError",
                "message": guard_stats_error,
            }
        )

    if restore_error is not None:
        primary_classification = "state_restore"
    elif source_error is not None:
        primary_classification = "source_integrity"
    elif setup_error is not None:
        primary_classification = _classify_failure(setup_error, training_mod)
    elif guard_errors or guard_stats_error or post_forward_guard_error is not None:
        primary_classification = "guard"
    elif forward_call_error is not None:
        forward_class = _classify_failure(forward_call_error, training_mod)
        primary_classification = (
            forward_class if forward_class in ("guard", "resource") else "forward"
        )
    elif observation_error is not None:
        primary_classification = "observation"
    elif hook_error:
        primary_classification = "hooks"
    elif contract_failure is not None:
        primary_classification = "contract"
    else:
        primary_classification = "diagnostic"
    status = "failed" if failures else "completed"

    adapted_comparison = observation.get("adapted_domain_comparison")
    if not isinstance(adapted_comparison, Mapping):
        adapted_comparison = {}
    loss_domain_consistent = adapted_comparison.get(
        "loss_domain_consistent_with_original"
    )
    transport_metadata_exact_match = adapted_comparison.get(
        "transport_metadata_exact_match"
    )
    diagnostics_contract_ok = observation.get("diagnostics_contract_ok")
    if diagnostics_contract_ok is False:
        # A diagnostics contract failure is not evidence about the loss domain.
        loss_domain_consistent = None

    matched_record = observation.get("matched")
    if not isinstance(matched_record, Mapping):
        matched_record = {}
    observed_matched_zero = matched_record.get("observed_abs_l1_zero")
    observed_cpu64_matched_zero = matched_record.get(
        "cpu64_observed_abs_l1_zero"
    )
    original_failure = _plan_failure_semantics(plan_doc)
    original_message = (
        original_failure.get("error", {}).get("message", "")
        if isinstance(original_failure.get("error"), Mapping)
        else ""
    )
    original_mass_zero = "positive absolute L1 mass" in str(original_message)
    mass_consistent = (
        None
        if observed_matched_zero is None
        else bool(observed_matched_zero) == bool(original_mass_zero)
    )

    inconsistent = None
    if loss_domain_consistent is False or mass_consistent is False:
        reproduction_status = "non-exact-inconsistent-loss-domain-verdict"
        inconsistent = True
    elif (
        loss_domain_consistent is True
        and mass_consistent is True
        and diagnostics_contract_ok is True
    ):
        reproduction_status = "non-exact-consistent-loss-domain-verdict"
        inconsistent = False
    else:
        reproduction_status = "non-exact-unverified-loss-domain-verdict"
        inconsistent = None

    training_plan_record = plan_doc.get("training_plan", {})
    original_episode = original_failure.get("last_episode") or {}
    record: dict[str, Any] = {
        "schema": OUTPUT_SCHEMA,
        "status": status,
        "classification": primary_classification,
        "result_type": RESULT_TYPE,
        "label": LABEL,
        "attempts": 1,
        "started_at_utc": started_at,
        "finished_at_utc": datetime.now(UTC).isoformat(),
        "deadline_utc": (
            getattr(guard, "wall_deadline_utc", None).isoformat()
            if getattr(guard, "wall_deadline_utc", None) is not None
            else None
        ),
        "device": device_text,
        "require_xpu_rng": bool(require_xpu_rng),
        "plan": {
            "diagnostic_plan_sha256": plan_doc.get("plan_sha256"),
            "training_plan_file_sha256": training_plan_record.get("file_sha256"),
            "training_plan_canonical_sha256": training_plan_record.get(
                "canonical_sha256"
            ),
            "training_plan_source_sha256": training_plan_record.get(
                "source_sha256"
            ),
            "protocol_sha256": training_plan_record.get("protocol_sha256"),
            "choices_sha256": (
                None
                if not isinstance(training_plan_record.get("choices_on"), Mapping)
                else canonical_sha256(dict(training_plan_record.get("choices_on")))
            ),
            "seed": training_plan_record.get("seed"),
            "steps": training_plan_record.get("steps"),
            "diagnostic_source_sha256": plan_doc.get("diagnostic_source", {}).get(
                "sha256"
            ),
        },
        "counts": counts,
        "optimizer_constructed": False,
        "scheduler_constructed": False,
        "backward_called": False,
        "bank_update_called": False,
        "checkpoint": {
            "path": str(plan_doc.get("paths", {}).get("checkpoint")),
            "file_sha256": expected.get("file_sha256"),
            "file_bytes": expected.get("file_bytes"),
            "source_sha256": expected.get("source_sha256"),
            "embedded_source_sha256": (
                None if checkpoint_meta is None else checkpoint_meta.get("source_sha256")
            ),
            "step": None if checkpoint_meta is None else checkpoint_meta.get("step"),
            "counts": None if checkpoint_meta is None else checkpoint_meta.get("counts"),
            "matches_expected": checkpoint_meta is not None,
            "initial_state": _plan_initial_state(plan_doc),
            "failed_state_hashes": None if before is None else {
                key: before.get("hashes", {}).get(key)
                for key in (
                    "model_state_sha256",
                    "author_state_sha256",
                    "pcm_state_sha256",
                    "pcm_head_sha256",
                    "parameter_sha256",
                    "buffer_sha256",
                )
            },
            "initial_vs_failed": initial_state_comparison,
        },
        "source": {
            "training_plan_source_sha256": training_plan_record.get("source_sha256"),
            "before_manifest_sha256": (
                None if source_before is None else canonical_sha256(source_before)
            ),
            "after_manifest_sha256": (
                None if source_after is None else canonical_sha256(source_after)
            ),
            "sources_unchanged": (
                source_before is not None
                and source_after is not None
                and dict(source_before) == dict(source_after)
            ),
            "matches_plan": (
                source_before is not None
                and dict(source_before)
                == dict(training_plan_record.get("sources", {}))
            ),
            "diagnostic_source_sha256": plan_doc.get("diagnostic_source", {}).get(
                "sha256"
            ),
        },
        "episode": {
            "index": episode.get("index"),
            "sha256": episode.get("sha256"),
            "bytes": episode.get("bytes"),
            "class_id": episode.get("class_id"),
            "input_mask_foreground_pixels": mask_foreground_value,
            "latent_foreground_pixels": observation.get(
                "latent_foreground_pixels"
            ),
        },
        "finite_state_before_forward": finite_record,
        "input_integrity_after": {
            "checkpoint": checkpoint_after,
            "episode": episode_after,
            "checkpoint_unchanged": checkpoint_after is not None,
            "episode_unchanged": episode_after is not None,
        },
        "state": {
            "before": before,
            "after_forward": after_forward,
            "after_restore": after_restore,
            "restored": (
                after_restore is not None
                and (after_restore.get("verification", {}) or {}).get(
                    "model_state_restored"
                )
                is True
                and (after_restore.get("verification", {}) or {}).get(
                    "rng_restored"
                )
                is True
                and (after_restore.get("verification", {}) or {}).get(
                    "grads_restored"
                )
                is True
                and (after_restore.get("verification", {}) or {}).get(
                    "training_mode_restored"
                )
                is True
                and not (
                    (after_restore.get("verification", {}) or {}).get("errors")
                    or []
                )
            ),
            "restore_errors": (
                []
                if after_restore is None
                else after_restore.get("verification", {}).get("errors", [])
            ),
        },
        "rng": {
            "checkpoint_digest": expected.get("rng_digest"),
            "checkpoint_xpu_digest": expected.get("rng_xpu_digest"),
            "before_forward_digest": (
                None if before is None else before.get("rng_digest")
            ),
            "after_forward_digest": (
                None if after_forward is None else after_forward.get("rng_digest")
            ),
            "after_restore_digest": (
                None if after_restore is None else after_restore.get("rng_digest")
            ),
            "restored": (
                after_restore is not None
                and (after_restore.get("verification", {}) or {}).get("rng_restored")
                is True
            ),
            "consumed_by_forward": (
                before is not None
                and after_forward is not None
                and after_forward.get("rng_digest") is not None
                and before.get("rng_digest") != after_forward.get("rng_digest")
            ),
        },
        "training_mode": {
            "before": None if before is None else before.get("modes"),
            "after_forward": (
                None if after_forward is None else after_forward.get("modes")
            ),
            "after_restore": (
                None if after_restore is None else after_restore.get("modes")
            ),
            "restored": (
                after_restore is not None
                and (after_restore.get("verification", {}) or {}).get(
                    "training_mode_restored"
                )
                is True
            ),
        },
        "grads": {
            "before": None if before is None else before.get("grads"),
            "after_forward": (
                None if after_forward is None else after_forward.get("grads")
            ),
            "after_restore": (
                None if after_restore is None else after_restore.get("grads")
            ),
            "unchanged_by_forward": (
                before is not None
                and after_forward is not None
                and after_forward.get("grads") is not None
                and before.get("grads") == after_forward.get("grads")
            ),
            "restored": (
                after_restore is not None
                and (after_restore.get("verification", {}) or {}).get(
                    "grads_restored"
                )
                is True
            ),
        },
        "forward": {
            "attempted": counts["forwards"] == 1,
            "preparation_attempted": forward_preparation_attempted,
            "call_started": forward_call_started,
            "completed": counts["forwards_completed"] == 1,
            "deadline_alarm_available": callable(
                getattr(guard, "deadline_alarm", None)
            ),
            "deadline_alarm_armed": deadline_scope_info["armed"],
            "error": (
                None
                if forward_call_error is None
                else {
                    "type": type(forward_call_error).__name__,
                    "message": _bounded_text(forward_call_error),
                }
            ),
            "root_forward_count": hook_info.get("root_forward_count", {}).get(
                "count"
            ),
            "hooks_removed": not bool(hook_error),
        },
        "hooks": {
            "installed": hook_info.get("installed"),
            "root_installed": hook_info.get("root_installed"),
            "missing": hook_info.get("missing"),
            "return_contract": (
                "structural guarantee: every installed diagnostic hook (the "
                "projection forward hooks and the root forward pre-hook) "
                "returns None by construction; hook return values are not "
                "independently measured"
            ),
            "captures": _capture_summary(captures),
            "total_capture_bytes": hook_info.get("total_capture_bytes"),
            "removed": not bool(hook_error),
            "removal_errors": list(hook_error or []),
        },
        "observation": observation,
        "attention": attention,
        "guard": guard_metrics,
        "original_failure": {
            "status": original_failure.get("status"),
            "classification": original_failure.get("classification"),
            "counts": original_failure.get("counts"),
            "error": original_failure.get("error"),
            "last_episode": {
                "index": original_episode.get("index"),
                "sha256": original_episode.get("sha256"),
                "class_id": original_episode.get("class_id"),
            },
            "source_sha256": original_failure.get("source_sha256"),
            "protocol_sha256": original_failure.get("protocol_sha256"),
        },
        "reproduction": {
            "status": reproduction_status,
            "not_exact_prefailure_replay": True,
            "reasons": plan_doc.get("observation", {}).get(
                "not_exact_prefailure_replay_reasons", []
            ),
            "inconsistent_with_original_report": inconsistent,
            "loss_domain_consistent_with_original": loss_domain_consistent,
            "transport_metadata_exact_match": transport_metadata_exact_match,
            "transport_metadata_note": (
                "descriptive only; floating precision-policy metrics are not "
                "required to be bitwise identical, and a metadata difference "
                "is not evidence of loss-domain inconsistency"
            ),
            "diagnostics_contract_ok": diagnostics_contract_ok,
            "original_matched_mass_was_zero": original_mass_zero,
            "observed_matched_mass_zero": observed_matched_zero,
            "observed_cpu64_matched_mass_zero": observed_cpu64_matched_zero,
            "native_matched_mass_state": matched_record.get(
                "native_mass_state"
            ),
            "cpu64_matched_mass_state": matched_record.get(
                "cpu64_mass_state"
            ),
            "native_cpu64_mass_agreement": matched_record.get(
                "native_cpu64_mass_agreement"
            ),
            "mass_observation_consistent_with_original": mass_consistent,
            "adapted_domain_comparison": adapted_comparison,
        },
        "safety": {
            "result_type": RESULT_TYPE,
            "resume": "none",
            "retry": "none",
            "fallback": "none",
            "whole_model_cpu_fallback": False,
            "max_bytes": safety.get("max_bytes"),
            "output": "exclusive",
        },
        "failures": failures,
        "limitations": plan_doc.get("limitations", []),
    }
    if guard_metrics is not None and guard_metrics.get("peaks_ok") is not True:
        record["status"] = "failed"
        if not failures:
            record["failures"].append(
                {
                    "stage": "guard_peaks",
                    "classification": "guard",
                    "type": "BudgetExceededError",
                    "message": "guard peak metrics are unavailable or exceed 4 GiB",
                }
            )
        if record["classification"] == "diagnostic":
            record["classification"] = "guard"
    return record


def _capture_state(
    model: Any,
    training_mod: Any,
    torch_mod: Any,
    np_mod: Any,
    device: str,
    *,
    require_xpu_rng: bool,
) -> dict[str, Any]:
    rng = _rng_snapshot(
        training_mod,
        torch_mod,
        np_mod,
        device,
        require_xpu_rng=require_xpu_rng,
    )
    return {
        "hashes": _state_hashes(model, training_mod),
        "bn_buffer_sha256": training_mod.buffer_sha256(model),
        "grads": _summarize_grads(_cpu_grad_snapshot(model), training_mod),
        "modes": _summarize_modes(_training_modes(model)),
        "rng_digest": training_mod.rng_digest(rng),
    }


def _verify_sources(
    live: Mapping[str, str],
    plan_doc: Mapping[str, Any],
) -> None:
    training_plan = plan_doc.get("training_plan")
    if not isinstance(training_plan, Mapping):
        raise DiagnosticPlanError("plan lacks training_plan")
    expected = training_plan.get("sources")
    if not isinstance(expected, Mapping):
        raise DiagnosticPlanError("plan lacks training_plan sources")
    if dict(live) != dict(expected):
        raise EvidenceIntegrityError("live source hashes differ from the diagnostic plan")
    if canonical_sha256(dict(live)) != training_plan.get("source_sha256"):
        raise EvidenceIntegrityError("live source manifest hash differs")


def _initial_vs_failed(
    plan_doc: Mapping[str, Any],
    before: Mapping[str, Any],
) -> dict[str, Any]:
    initial = _plan_initial_state(plan_doc)
    if initial is None:
        return {"available": False, "reason": "plan lacks initial_state"}
    hashes = before.get("hashes", {})
    keys = (
        "model_state_sha256",
        "author_state_sha256",
        "pcm_state_sha256",
        "pcm_head_sha256",
        "parameter_sha256",
        "buffer_sha256",
    )
    comparison = {
        key: {
            "initial": initial.get(key),
            "failed": hashes.get(key),
            "changed": initial.get(key) != hashes.get(key),
        }
        for key in keys
    }
    return {
        "available": True,
        "hashes": comparison,
        "changed_from_initial": any(
            item["changed"] for item in comparison.values()
        ),
    }


def _episode_scalar(np_mod: Any, value: Any) -> Any:
    array = np_mod.asarray(value)
    if array.size != 1:
        raise ValueError("episode metadata scalar is not size 1")
    return array.reshape(()).item()


def _episode_text(np_mod: Any, value: Any) -> str:
    scalar = _episode_scalar(np_mod, value)
    if isinstance(scalar, bytes):
        scalar = scalar.decode("utf-8")
    text = str(scalar)
    if not text:
        raise ValueError("episode metadata text is empty")
    return text


def load_episode_inputs(
    path: str | Path,
    device: str,
    torch_mod: Any,
    np_mod: Any,
) -> tuple[Any, Any, Any, dict[str, Any]]:
    """Load only support/query/mask and identity metadata; never the target."""
    with np_mod.load(path, allow_pickle=False) as archive:
        missing = [key for key in ("support", "query", "mask") if key not in archive.files]
        if missing:
            raise ValueError(f"episode lacks required inputs: {missing}")
        support = np_mod.asarray(archive["support"])
        query = np_mod.asarray(archive["query"])
        mask = np_mod.asarray(archive["mask"])
        metadata: dict[str, Any] = {}
        if "class_id" in archive.files:
            metadata["class_id"] = int(_episode_scalar(np_mod, archive["class_id"]))
        if "support_patient" in archive.files:
            metadata["support_patient"] = _episode_text(
                np_mod, archive["support_patient"]
            )
        if "query_patient" in archive.files:
            metadata["query_patient"] = _episode_text(
                np_mod, archive["query_patient"]
            )
        for key in (
            "support_augment_seed",
            "query_augment_seed",
            "episode_index",
        ):
            if key in archive.files:
                metadata[key] = int(_episode_scalar(np_mod, archive[key]))
    if support.ndim != 4 or tuple(support.shape[:2]) != (1, 3):
        raise ValueError("support must be [1,3,H,W]")
    if query.shape != support.shape:
        raise ValueError("query must match support")
    height, width = support.shape[-2:]
    if tuple(mask.shape) != (1, height, width):
        raise ValueError("mask must be [1,H,W] matching support")
    if not bool(np_mod.isfinite(support).all()) or not bool(np_mod.isfinite(query).all()):
        raise ValueError("support/query contain non-finite values")
    if not bool(np_mod.isin(mask, (0, 1)).all()):
        raise ValueError("mask must be binary")
    support_tensor = torch_mod.as_tensor(support, dtype=torch_mod.float32, device=device)
    query_tensor = torch_mod.as_tensor(query, dtype=torch_mod.float32, device=device)
    mask_tensor = torch_mod.as_tensor(mask, dtype=torch_mod.bool, device=device)
    return support_tensor, query_tensor, mask_tensor, metadata


def _verify_episode_metadata(
    metadata: Mapping[str, Any],
    episode: Mapping[str, Any],
) -> None:
    _require(
        metadata.get("class_id") == episode.get("class_id"),
        "episode class_id differs from the plan",
    )
    _require(
        metadata.get("support_patient") == episode.get("support_patient"),
        "episode support_patient differs from the plan",
    )
    _require(
        metadata.get("query_patient") == episode.get("query_patient"),
        "episode query_patient differs from the plan",
    )
    for key in ("support_augment_seed", "query_augment_seed"):
        if key in episode:
            _require(
                metadata.get(key) == episode.get(key),
                f"episode {key} differs from the plan",
            )
    if "episode_index" in metadata:
        _require(
            metadata.get("episode_index") == episode.get("index"),
            "episode archive index differs from the plan",
        )


# --------------------------------------------------------------------------- #
# Production wiring and CLI                                                   #
# --------------------------------------------------------------------------- #


def _build_real_model(plan: Mapping[str, Any], training_mod: Any) -> Any:
    protocol_values = dict(plan["protocol"]["protocol"])
    protocol_values.pop("execution_protocol", None)
    protocol = training_mod.ExecutionProtocol(**protocol_values)
    choices = dict(plan["choices_on"])
    model = training_mod.build_model(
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
        initialization_seed=int(plan["seed"]),
    )
    training_mod.install_precision_policy(model, protocol_values, choices)
    return model


def _build_outer_failure(
    plan_doc: Mapping[str, Any],
    error: BaseException,
    *,
    stage: str,
    training_mod: Any | None = None,
    guard: Any | None = None,
) -> dict[str, Any]:
    if training_mod is not None:
        classification = _classify_failure(error, training_mod)
    elif isinstance(error, DiagnosticEnvironmentError):
        classification = "environment"
    elif isinstance(error, (EvidenceIntegrityError, DiagnosticPlanError)):
        classification = "provenance"
    else:
        classification = "implementation"
    original_failure = _plan_failure_semantics(plan_doc)
    episode = original_failure.get("last_episode") or {}
    record = {
        "schema": OUTPUT_SCHEMA,
        "status": "failed",
        "classification": classification,
        "result_type": RESULT_TYPE,
        "label": LABEL,
        "attempts": 1,
        "stage": stage,
        "counts": {
            "forwards": 0,
            "forwards_completed": 0,
            "forward_preparations": 0,
            "optimizer_steps": 0,
            "bank_updates": 0,
            "backwards": 0,
            "adapted_loss_evaluations": 0,
        },
        "plan": {
            "diagnostic_plan_sha256": plan_doc.get("plan_sha256"),
            "training_plan_file_sha256": plan_doc.get("training_plan", {}).get(
                "file_sha256"
            ),
            "training_plan_canonical_sha256": plan_doc.get(
                "training_plan", {}
            ).get("canonical_sha256"),
            "training_plan_source_sha256": plan_doc.get("training_plan", {}).get(
                "source_sha256"
            ),
            "protocol_sha256": plan_doc.get("training_plan", {}).get(
                "protocol_sha256"
            ),
            "diagnostic_source_sha256": plan_doc.get("diagnostic_source", {}).get(
                "sha256"
            ),
        },
        "original_failure": {
            "status": original_failure.get("status"),
            "classification": original_failure.get("classification"),
            "counts": original_failure.get("counts"),
            "error": original_failure.get("error"),
            "last_episode": {
                "index": episode.get("index"),
                "sha256": episode.get("sha256"),
                "class_id": episode.get("class_id"),
            },
        },
        "failures": [
            {
                "stage": stage,
                "classification": classification,
                "type": type(error).__name__,
                "message": _bounded_text(error),
            }
        ],
        "optimizer_constructed": False,
        "scheduler_constructed": False,
        "backward_called": False,
        "bank_update_called": False,
        "safety": {
            "result_type": RESULT_TYPE,
            "resume": "none",
            "retry": "none",
            "fallback": "none",
            "whole_model_cpu_fallback": False,
            "max_bytes": MAX_BYTES,
            "output": "exclusive",
        },
        "limitations": plan_doc.get("limitations", []),
    }
    if guard is not None:
        metrics = getattr(guard, "last_metrics", None)
        record["guard"] = {
            "available": metrics is not None,
            "max_bytes": getattr(guard, "max_bytes", None),
            "checks": int(getattr(guard, "checks", 0)),
            "last_stage": getattr(guard, "last_stage", None),
            "last_step": getattr(guard, "last_step", None),
            "last_metrics": _json_safe(metrics) if metrics is not None else None,
            "stats_available": metrics is not None,
            "peak_stats_reset": {
                "requested": False,
                "attempted": False,
                "reset": None,
                "reason": "outer failure path does not reset or verify peak scope",
            },
            "peak_scope": (
                "guard peaks, if available, are process-scoped; this outer "
                "failure path does not reset them; not a hard shared-device cap"
            ),
        }
    return record


def _validate_expected_plan_sha256(
    plan_doc: Mapping[str, Any],
    expected_plan_sha256: str,
) -> None:
    if (
        not isinstance(expected_plan_sha256, str)
        or len(expected_plan_sha256) != 64
    ):
        raise DiagnosticPlanError(
            "--expected-plan-sha256 must be a 64-character lowercase hex SHA-256"
        )
    try:
        int(expected_plan_sha256, 16)
    except ValueError as error:
        raise DiagnosticPlanError(
            "--expected-plan-sha256 must be hexadecimal"
        ) from error
    if plan_doc.get("plan_sha256") != expected_plan_sha256:
        raise DiagnosticPlanError(
            "frozen diagnostic plan hash differs from the authorized expected hash"
        )


def _execute(
    plan_path: str | Path,
    output_path: str | Path,
    deadline_utc: str,
    expected_plan_sha256: str,
) -> int:
    runtime_identity: dict[str, Any] | None = None
    try:
        deadline = _parse_deadline(deadline_utc)
        plan_doc = _read_json(plan_path)
        _validate_expected_plan_sha256(plan_doc, expected_plan_sha256)
        _validate_plan_header(plan_doc)
        _assert_output_not_protected(output_path, plan_doc, plan_path)
        # The real execute must not silently run under a different venv/Torch.
        # This check happens before the exclusive output is reserved.
        runtime_identity = _enforce_runtime_identity()
    except BaseException as error:
        classification = (
            "environment"
            if isinstance(error, DiagnosticEnvironmentError)
            else "provenance"
        )
        print(
            json.dumps(
                {
                    "status": "failed",
                    "classification": classification,
                    "type": type(error).__name__,
                    "message": _bounded_text(error),
                },
                indent=2,
                sort_keys=True,
                allow_nan=False,
            ),
            file=sys.stderr,
        )
        return 2
    reservation = {
        "schema": OUTPUT_SCHEMA,
        "status": "reserved",
        "result_type": RESULT_TYPE,
        "label": LABEL,
        "plan_path": str(Path(plan_path)),
        "plan_sha256": plan_doc.get("plan_sha256"),
        "authorized_plan_sha256": expected_plan_sha256,
        "reserved_at_utc": datetime.now(UTC).isoformat(),
        "note": (
            "exclusive output reserved before checkpoint load/forward; the final "
            "record replaces this file atomically and is never reused"
        ),
    }
    try:
        _reserve_output(output_path, reservation)
    except BaseException as error:
        print(
            json.dumps(
                {
                    "status": "failed",
                    "classification": "output",
                    "type": type(error).__name__,
                    "message": _bounded_text(error),
                },
                indent=2,
                sort_keys=True,
                allow_nan=False,
            ),
            file=sys.stderr,
        )
        return 2
    training_mod = None
    guard = None
    record = None
    try:
        summary = verify_diagnostic_plan(plan_doc)
        frozen_plan = summary["training_plan"]
        plan_mod = summary["plan_mod"]
        try:
            import numpy as np  # noqa: F401
            import torch
        except BaseException as error:
            raise DiagnosticEnvironmentError(
                f"execution dependency import failed: {type(error).__name__}: "
                f"{_bounded_text(error)}"
            ) from error
        if not hasattr(torch, "xpu") or not torch.xpu.is_available():
            raise DiagnosticEnvironmentError(
                "XPU is explicitly required for --execute; no CPU fallback is "
                "permitted"
            )
        training_mod = load_training_module()
        training_mod.adapted_pcm  # force the frozen sibling module to load
        live_sources = plan_mod.source_hashes()
        expected_sources = plan_doc["training_plan"]["sources"]
        if dict(live_sources) != dict(expected_sources):
            raise EvidenceIntegrityError(
                "source hashes changed after plan verification"
            )
        guard = training_mod.ExecutionGuard(deadline, max_bytes=MAX_BYTES)
        if int(guard.max_bytes) != MAX_BYTES:
            raise RuntimeError("execution guard budget differs from 4 GiB")
        if guard.seconds_remaining() <= 0.0:
            raise training_mod.DeadlineExceededError(
                f"wall deadline {deadline} is exhausted before the forward"
            )
        record = run_diagnostic(
            plan_doc,
            training_mod=training_mod,
            adapted_mod=training_mod.adapted_pcm,
            torch_mod=torch,
            np_mod=np,
            model_builder=lambda: _build_real_model(frozen_plan, training_mod),
            checkpoint_loader=lambda path: torch.load(
                path,
                map_location="cpu",
                weights_only=True,
            ),
            episode_loader=load_episode_inputs,
            guard=guard,
            device="xpu",
            require_xpu_rng=True,
            reset_peak_stats=True,
            source_snapshot=plan_mod.source_hashes,
        )
    except BaseException as error:
        record = _build_outer_failure(
            plan_doc,
            error,
            stage="execute_setup",
            training_mod=training_mod,
            guard=guard,
        )
    if isinstance(record, Mapping) and runtime_identity is not None:
        record["runtime_identity"] = runtime_identity
    return _finalize_and_report(output_path, record)


def _finalize_and_report(
    output_path: str | Path,
    record: Mapping[str, Any],
    *,
    writer: Callable[[str | Path, Mapping[str, Any]], None] | None = None,
    printer: Callable[..., Any] | None = None,
) -> int:
    writer = _write_json_atomic if writer is None else writer
    printer = print if printer is None else printer
    try:
        writer(output_path, record)
    except BaseException as error:
        with contextlib.suppress(BaseException):
            printer(
                f"diagnostic record could not be finalized; reservation retained: {error}",
                file=sys.stderr,
            )
        return 1
    with contextlib.suppress(BaseException):
        printer(
            json.dumps(
                _execution_summary(record),
                indent=2,
                sort_keys=True,
                allow_nan=False,
            )
        )
    return 0 if record.get("status") == "completed" else 1


def _execution_summary(record: Mapping[str, Any]) -> dict[str, Any]:
    observation = record.get("observation")
    if not isinstance(observation, Mapping):
        observation = {}
    matched = observation.get("matched")
    if not isinstance(matched, Mapping):
        matched = {}
    scalar_masses = observation.get("scalar_masses")
    if not isinstance(scalar_masses, Mapping):
        scalar_masses = {}
    training_path = observation.get("training_path")
    if not isinstance(training_path, Mapping):
        training_path = {}
    return {
        "status": record.get("status"),
        "classification": record.get("classification"),
        "counts": record.get("counts"),
        "matched_native_abs_l1_mass": scalar_masses.get(
            "matched_native_abs_l1"
        ),
        "observed_matched_mass_zero": matched.get("observed_abs_l1_zero"),
        "matched_native_mass_state": matched.get("native_mass_state"),
        "matched_cpu64_abs_l1_mass": scalar_masses.get(
            "matched_cpu64_abs_l1"
        ),
        "observed_cpu64_matched_mass_zero": matched.get(
            "cpu64_observed_abs_l1_zero"
        ),
        "matched_cpu64_mass_state": matched.get("cpu64_mass_state"),
        "native_cpu64_mass_agreement": matched.get(
            "native_cpu64_mass_agreement"
        ),
        "adapted_loss_exception": observation.get(
            "adapted_loss_reevaluation", {}
        ).get("exception")
        if isinstance(observation.get("adapted_loss_reevaluation"), Mapping)
        else None,
        "training_path_outcome": training_path.get("outcome"),
        "loss_domain_consistent_with_original": (
            record.get("reproduction", {}).get(
                "loss_domain_consistent_with_original"
            )
            if isinstance(record.get("reproduction"), Mapping)
            else None
        ),
        "transport_metadata_exact_match": (
            record.get("reproduction", {}).get("transport_metadata_exact_match")
            if isinstance(record.get("reproduction"), Mapping)
            else None
        ),
        "reproduction": record.get("reproduction", {}).get("status")
        if isinstance(record.get("reproduction"), Mapping)
        else None,
        "runtime": {
            "python_version": record.get("runtime_identity", {}).get(
                "python_version"
            ),
            "torch_version": record.get("runtime_identity", {}).get(
                "torch_version"
            ),
            "executable": record.get("runtime_identity", {}).get(
                "executable"
            ),
        }
        if isinstance(record.get("runtime_identity"), Mapping)
        else None,
    }


def _freeze(output_path: str | Path) -> int:
    plan = build_diagnostic_plan()
    _write_json_exclusive(output_path, plan)
    print(
        json.dumps(
            {
                "status": "frozen",
                "output": str(Path(output_path)),
                "plan_sha256": plan["plan_sha256"],
                "training_plan_canonical_sha256": plan["training_plan"][
                    "canonical_sha256"
                ],
                "training_plan_file_sha256": plan["training_plan"]["file_sha256"],
                "checkpoint_sha256": plan["failed_state"]["file_sha256"],
                "episode_sha256": plan["episode"]["sha256"],
                "diagnostic_source_sha256": plan["diagnostic_source"]["sha256"],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--freeze-plan",
        action="store_true",
        help="Verify authoritative inputs and write the canonical diagnostic plan (no Torch/NumPy).",
    )
    mode.add_argument(
        "--execute",
        action="store_true",
        help="Execute the single diagnostic forward from a frozen plan.",
    )
    parser.add_argument("--plan", help="Frozen diagnostic plan for --execute.")
    parser.add_argument(
        "--out",
        required=True,
        help=(
            "Exclusive output path; refused if it aliases --plan or any "
            "protected frozen input."
        ),
    )
    parser.add_argument(
        "--deadline-utc",
        help="Required with --execute: timezone-aware UTC wall deadline sentinel.",
    )
    parser.add_argument(
        "--expected-plan-sha256",
        help="Required with --execute: authorized canonical diagnostic-plan SHA-256.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.freeze_plan:
        if args.plan or args.deadline_utc or args.expected_plan_sha256:
            parser.error(
                "--freeze-plan does not accept --plan, --deadline-utc or "
                "--expected-plan-sha256"
            )
        return _freeze(args.out)
    if not args.plan or not args.deadline_utc or not args.expected_plan_sha256:
        parser.error(
            "--execute requires --plan, --deadline-utc and "
            "--expected-plan-sha256"
        )
    return _execute(
        args.plan,
        args.out,
        args.deadline_utc,
        args.expected_plan_sha256,
    )


if __name__ == "__main__":
    raise SystemExit(main())
