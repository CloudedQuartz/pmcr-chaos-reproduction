"""Fail-closed offline operator gate for a completed paired-gt-v1 pair.

This is a supplemental, plan-only-by-default validator.  It is **not** part of
the frozen training plan v3 or telemetry plan v1; it records its own SHA-256 so
that no claim is made that it existed when those plans were frozen.

The gate only permits offline telemetry after an operator attests that both
separately launched arm processes have exited.  It cannot prove process exit
from disk state and never infers it.  It validates the completed-pair seam that
telemetry itself does not consult:

* both arm summaries are exactly completed with 1000 requested/completed and
  1000 optimizer steps;
* no arm or preflight ``failure.json`` exists (a summary+failure contradiction
  blocks telemetry);
* each arm's source-integrity postcheck is unchanged and its ``after`` digest
  equals frozen plan v3;
* every expected checkpoint and sidecar exists; sidecar SHA-256 fields match
  the complete checkpoint bytes; readback verification and state-unchanged flags
  are true; step/arm/source/recipe/next-episode bindings match the frozen plans;
* preflight is completed with zero optimizer/bank updates and the frozen probe
  author/PCM-head hashes;
* allocator statistics are present, nonnegative integers, within the 4 GiB
  budget in both recorded locations;
* the off/on manifest, episode-order digest, seed, initial author state,
  optimizer hyperparameters and scheduler match.

It does not load tensors, model weights, episode arrays, or checkpoint payloads;
it does not use XPU; it does not read held-out data; it does not execute
telemetry; and it does not score, rank, promote, or draw conclusions.

Partial-prefix policy (documentation only; never executed here)
---------------------------------------------------------------
If an arm fails, retained artifacts may later be inspected by a *separate*
read-only partial-prefix audit.  That audit must call the run partial/failed,
must not fabricate missing checkpoints, must not execute the frozen telemetry
sequence, must not treat a short prefix as a matched trajectory, must not
decide the scientific temporal criterion, and must not retry, resume, repair,
or relabel the run as a completed pair.  This gate remains strict: any failure
artifact, missing/partial checkpoint set, or non-completed summary blocks
telemetry and scoring.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import stat
import sys
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

SCHEMA = "pmcr-paired-gt-arm-gate-v1"
COMPARISON_SCHEMA = "pmcr-paired-gt-arm-gate-comparison-v1"
TRAINING_PLAN_SCHEMA = "pmcr-paired-gt-plan-v1"
TELEMETRY_PLAN_SCHEMA = "pmcr-paired-gt-telemetry-plan-v1"
SUMMARY_SCHEMA = "pmcr-paired-gt-arm-summary-v1"
FAILURE_SCHEMA = "pmcr-paired-gt-failure-v1"
PREFLIGHT_SCHEMA = "pmcr-paired-gt-preflight-v1"
RECIPE_SCHEMA = "pmcr-paired-gt-recipe-v1"
SIDECAR_SCHEMA = "pmcr-paired-gt-checkpoint-sidecar-v1"
SAFETY_SCHEMA = "pmcr-paired-gt-safety-v1"
INPUT_INTEGRITY_SCHEMA = "pmcr-paired-gt-input-integrity-v1"

STEPS = 1000
SEED = 1234
MAX_BYTES = 4 * 1024**3
CHECKPOINT_STEPS = (0, 20, 50, 100, 200, 400, 700, 1000)
EPISODE_INDICES = (0, 1, 2, 4, 7, 8)
REQUIRED_STATS = (
    "memory_allocated",
    "memory_reserved",
    "max_memory_allocated",
    "max_memory_reserved",
)

# Production pins observed from the frozen files.  Tests may exercise
# ``run_gate`` with equivalent synthetic expectations; the CLI exposes no
# override for these values.
FROZEN_EXPECTATIONS = {
    "training_plan_file_sha256": "7a3a12fc8593e56948853dcffb25a8edddb5dda89f4c6d50152aa5cd0533555c",
    "training_plan_document_sha256": "696d179f9042b0f2249a6a45d8e5d0c5e261fd1cc85f4e81c14fbc3d7e270c57",
    "telemetry_plan_file_sha256": "4ca3606051d5baa5dd2b973c1028c10b17cc42413d9da15afdfeccd768706785",
    "telemetry_plan_document_sha256": "07f830a2f98799f8d835f2045ce7c28e531535607b487b5936d69cfc014a1e99",
}

TELEMETRY_REQUIRED_SOURCES = (
    "experiments/paired-gt-v1/telemetry.py",
    "experiments/paired-gt-v1/telemetry_execute.py",
    "experiments/pcm-ambiguity-probes-v1/frozen-plan-v2.json",
)

PARTIAL_PREFIX_POLICY = {
    "scope": "documentation_only; the gate never executes a partial audit",
    "label_required": "partial_failed_not_a_completed_pair",
    "telemetry_eligible": False,
    "scoring_eligible": False,
    "temporal_criterion_decided": False,
    "fabricate_missing_checkpoints": False,
    "retry_resume_repair": False,
    "requirements": [
        "Use only retained artifacts from the failed run.",
        "Record the failure record and the exact retained prefix.",
        "Label every observation partial and exploratory.",
        "Do not execute the frozen telemetry sequence or rank metrics.",
        "Do not decide the full scientific temporal criterion from a short prefix.",
    ],
}


class GateInvocationError(RuntimeError):
    """The requested output/path configuration cannot be used safely."""


class GateChecks:
    """Ordered check records with distinct, deduplicated failure diagnostics."""

    def __init__(self) -> None:
        self.records: list[dict[str, Any]] = []
        self._failures: dict[str, str | None] = {}

    def add(self, code: str, ok: bool, detail: Any = None) -> None:
        record: dict[str, Any] = {"code": str(code), "ok": bool(ok)}
        if detail is not None:
            record["detail"] = str(detail)
        self.records.append(record)
        if not ok:
            self._failures.setdefault(str(code), None if detail is None else str(detail))

    def ok(self, code: str, detail: Any = None) -> None:
        self.add(code, True, detail)

    def fail(self, code: str, detail: Any = None) -> None:
        self.add(code, False, detail)

    @property
    def failed(self) -> bool:
        return bool(self._failures)

    @property
    def failures(self) -> list[dict[str, Any]]:
        return [
            {"code": code, "detail": detail}
            for code, detail in self._failures.items()
        ]


class InputInventory:
    """Recorded SHA-256 and identity for every validation input actually read."""

    def __init__(self) -> None:
        self._records: dict[tuple[str, str], dict[str, Any]] = {}

    def record(
        self,
        role: str,
        path: str | Path,
        sha256: str | None,
        size: int | None,
        identity: Mapping[str, int] | None,
        *,
        status: str = "present",
    ) -> None:
        record: dict[str, Any] = {
            "role": str(role),
            "path": str(path),
            "status": status,
        }
        if sha256 is not None:
            record["sha256"] = sha256
        if size is not None:
            record["size"] = int(size)
        if identity is not None:
            record["identity"] = dict(identity)
        self._records[(str(role), str(path))] = record

    def missing(self, role: str, path: str | Path, reason: str = "missing") -> None:
        self.record(role, path, None, None, None, status=reason)

    def as_list(self) -> list[dict[str, Any]]:
        return [self._records[key] for key in sorted(self._records)]


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _is_sha256(value: Any) -> bool:
    if not isinstance(value, str) or len(value) != 64:
        return False
    return all(character in "0123456789abcdef" for character in value.lower())


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _canonical_sha256(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode(
            "utf-8"
        )
    ).hexdigest()


def _identity(metadata: os.stat_result) -> dict[str, int]:
    return {
        "device": int(metadata.st_dev),
        "inode": int(metadata.st_ino),
        "size": int(metadata.st_size),
        "mtime_ns": int(metadata.st_mtime_ns),
    }


def _lstat_regular(path: str | Path, code: str, checks: GateChecks) -> bool:
    try:
        metadata = os.lstat(path)
    except FileNotFoundError:
        checks.fail(f"{code}-missing", f"missing regular file: {path}")
        return False
    except OSError as error:
        checks.fail(f"{code}-lstat", f"{type(error).__name__}: {error}")
        return False
    if stat.S_ISLNK(metadata.st_mode):
        checks.fail(f"{code}-symlink", f"refusing symlink: {path}")
        return False
    if not stat.S_ISREG(metadata.st_mode):
        checks.fail(f"{code}-not-regular", f"not a regular file: {path}")
        return False
    return True


def _require_dir(path: str | Path, code: str, checks: GateChecks) -> bool:
    try:
        metadata = os.lstat(path)
    except FileNotFoundError:
        checks.fail(f"{code}-missing", f"missing directory: {path}")
        return False
    except OSError as error:
        checks.fail(f"{code}-lstat", f"{type(error).__name__}: {error}")
        return False
    if stat.S_ISLNK(metadata.st_mode):
        checks.fail(f"{code}-symlink", f"refusing symlink directory: {path}")
        return False
    if not stat.S_ISDIR(metadata.st_mode):
        checks.fail(f"{code}-not-dir", f"not a directory: {path}")
        return False
    return True


def _open_fd(path: str | Path) -> tuple[int, os.stat_result]:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(path, flags)
    try:
        metadata = os.fstat(descriptor)
        if not stat.S_ISREG(metadata.st_mode):
            raise OSError(f"not a regular file: {path}")
        return descriptor, metadata
    except BaseException:
        os.close(descriptor)
        raise


def _read_fd(path: str | Path) -> tuple[bytes, os.stat_result]:
    descriptor, before = _open_fd(path)
    chunks: list[bytes] = []
    try:
        while True:
            chunk = os.read(descriptor, 1 << 20)
            if not chunk:
                break
            chunks.append(chunk)
        after = os.fstat(descriptor)
    finally:
        os.close(descriptor)
    if _identity(before) != _identity(after):
        raise OSError(f"file changed while reading: {path}")
    return b"".join(chunks), after


def _hash_fd(path: str | Path) -> tuple[str, int, os.stat_result]:
    descriptor, before = _open_fd(path)
    digest = hashlib.sha256()
    size = 0
    try:
        while True:
            chunk = os.read(descriptor, 1 << 20)
            if not chunk:
                break
            digest.update(chunk)
            size += len(chunk)
        after = os.fstat(descriptor)
    finally:
        os.close(descriptor)
    if _identity(before) != _identity(after):
        raise OSError(f"file changed while hashing: {path}")
    return digest.hexdigest(), size, after


def _reject_redirect(
    path: str | Path,
    base: str | Path,
    relative: str | Path,
    code: str,
    checks: GateChecks,
) -> None:
    try:
        expected = Path(base).resolve() / Path(relative)
        actual = Path(os.path.realpath(path))
    except OSError as error:
        checks.fail(code, f"{type(error).__name__}: {error}")
        return
    if actual != expected:
        checks.fail(code, f"resolved path {actual} differs from expected {expected}")


def _read_json(
    path: str | Path,
    *,
    role: str,
    code: str,
    checks: GateChecks,
    inputs: InputInventory,
) -> tuple[dict[str, Any] | None, str | None]:
    if not _lstat_regular(path, code, checks):
        inputs.missing(role, path)
        return None, None
    try:
        first, first_meta = _read_fd(path)
        second, second_meta = _read_fd(path)
    except OSError as error:
        checks.fail(f"{code}-read", f"{type(error).__name__}: {error}")
        inputs.missing(role, path, "unreadable")
        return None, None
    first_digest = hashlib.sha256(first).hexdigest()
    if first != second or _identity(first_meta) != _identity(second_meta):
        checks.fail(f"{code}-race", "JSON file changed between two reads")
        inputs.record(role, path, first_digest, len(first), _identity(first_meta), status="race")
        return None, first_digest
    inputs.record(role, path, first_digest, len(first), _identity(first_meta))

    def reject_constant(value: str) -> None:
        raise ValueError(f"non-finite JSON constant {value!r}")

    try:
        document = json.loads(first, parse_constant=reject_constant)
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as error:
        checks.fail(f"{code}-json", f"{type(error).__name__}: {error}")
        return None, first_digest
    if not isinstance(document, dict):
        checks.fail(f"{code}-json-type", f"expected a JSON object, got {type(document).__name__}")
        return None, first_digest
    return document, first_digest


def _hash_file(
    path: str | Path,
    *,
    role: str,
    code: str,
    checks: GateChecks,
    inputs: InputInventory,
    record: bool = True,
) -> tuple[str, int, os.stat_result] | None:
    if not _lstat_regular(path, code, checks):
        if record:
            inputs.missing(role, path)
        return None
    try:
        digest, size, metadata = _hash_fd(path)
    except OSError as error:
        checks.fail(f"{code}-read", f"{type(error).__name__}: {error}")
        if record:
            inputs.missing(role, path, "unreadable")
        return None
    if record:
        inputs.record(role, path, digest, size, _identity(metadata))
    return digest, size, metadata


def _check_absent(
    path: str | Path,
    *,
    role: str,
    code: str,
    checks: GateChecks,
    inputs: InputInventory,
) -> bool:
    try:
        metadata = os.lstat(path)
    except FileNotFoundError:
        checks.ok(code, "absent")
        return True
    except OSError as error:
        checks.fail(code, f"{type(error).__name__}: {error}")
        return False
    if stat.S_ISLNK(metadata.st_mode):
        inputs.missing(role, path, "present-as-symlink")
        checks.fail(code, f"present as symlink (including dangling): {path}")
        return False
    if stat.S_ISREG(metadata.st_mode):
        hashed = _hash_file(
            path,
            role=role,
            code=f"{code}-hash",
            checks=checks,
            inputs=inputs,
        )
        detail = "present" if hashed is None else f"present sha256={hashed[0]}"
        checks.fail(code, detail)
        return False
    inputs.missing(role, path, "present-nonregular")
    checks.fail(code, f"present as non-regular file: {path}")
    return False


def _check_metrics(
    metrics: Any,
    *,
    prefix: str,
    checks: GateChecks,
) -> bool:
    if not isinstance(metrics, Mapping):
        checks.fail(prefix, "allocator metrics mapping is missing")
        return False
    ok = True
    for key in REQUIRED_STATS:
        value = metrics.get(key)
        if not _is_int(value) or value < 0:
            checks.fail(f"{prefix}-{key}", f"{key} is not a nonnegative integer: {value!r}")
            ok = False
        elif value > MAX_BYTES:
            checks.fail(f"{prefix}-{key}", f"{key}={value} exceeds {MAX_BYTES}")
            ok = False
    if ok:
        checks.ok(prefix, "all four allocator statistics present and within 4 GiB")
    return ok


def _validate_source_map(
    sources: Any,
    *,
    prefix: str,
    source_root: Path,
    checks: GateChecks,
    inputs: InputInventory,
) -> bool:
    if not isinstance(sources, Mapping) or not sources:
        checks.fail(f"{prefix}-sources", "source map is missing or empty")
        return False
    ok = True
    mismatches: list[str] = []
    for key, expected in sources.items():
        if not isinstance(key, str) or not _is_sha256(expected):
            checks.fail(f"{prefix}-source-entry", f"malformed source entry {key!r}")
            ok = False
            continue
        relative = Path(key)
        if relative.is_absolute() or ".." in relative.parts:
            checks.fail(f"{prefix}-source-{key}", "unsafe relative source key")
            ok = False
            continue
        safe = key.replace("/", "_").replace("\\", "_").replace("..", "_")
        hashed = _hash_file(
            source_root / relative,
            role=f"{prefix}-source:{key}",
            code=f"{prefix}-source-{safe}",
            checks=checks,
            inputs=inputs,
        )
        if hashed is None:
            ok = False
            continue
        if hashed[0] != expected:
            checks.fail(
                f"{prefix}-source-{safe}",
                f"live SHA-256 {hashed[0]} != frozen {expected}",
            )
            mismatches.append(key)
            ok = False
    if not mismatches and ok:
        checks.ok(f"{prefix}-sources-live", "all live source bytes match the frozen map")
    return ok


def _validate_plan(
    plan_path: Path,
    *,
    expected: Mapping[str, str],
    source_root: Path,
    checks: GateChecks,
    inputs: InputInventory,
) -> dict[str, Any] | None:
    document, file_sha = _read_json(
        plan_path,
        role="plan:training",
        code="training-plan",
        checks=checks,
        inputs=inputs,
    )
    if document is None:
        return None

    checks.add(
        "training-plan-file-sha256",
        file_sha == expected["training_plan_file_sha256"],
        f"{file_sha} vs frozen {expected['training_plan_file_sha256']}",
    )
    document_sha = document.get("plan_sha256")
    recomputed = _canonical_sha256(
        {key: value for key, value in document.items() if key != "plan_sha256"}
    )
    checks.add(
        "training-plan-document-sha256",
        document_sha == expected["training_plan_document_sha256"] and recomputed == document_sha,
        f"{document_sha} vs frozen {expected['training_plan_document_sha256']}; recomputed {recomputed}",
    )
    checks.add(
        "training-plan-identity",
        document.get("schema") == TRAINING_PLAN_SCHEMA
        and document.get("experiment") == "paired-gt-v1"
        and document.get("status") == "plan-only",
        "schema/experiment/status must be the frozen training plan identity",
    )
    checks.add(
        "training-plan-budget",
        document.get("steps") == STEPS
        and document.get("seed") == SEED
        and list(document.get("checkpoint_steps", ())) == list(CHECKPOINT_STEPS),
        "steps/seed/checkpoint_steps differ",
    )

    sources = document.get("sources")
    protocol = document.get("protocol") if isinstance(document.get("protocol"), Mapping) else {}
    initialization = (
        document.get("initialization")
        if isinstance(document.get("initialization"), Mapping)
        else {}
    )
    calibration = (
        document.get("calibration")
        if isinstance(document.get("calibration"), Mapping)
        else {}
    )
    manifest = document.get("manifest") if isinstance(document.get("manifest"), Mapping) else {}
    teacher = document.get("teacher") if isinstance(document.get("teacher"), Mapping) else {}
    coco = document.get("coco") if isinstance(document.get("coco"), Mapping) else {}
    choices = document.get("choices_on") if isinstance(document.get("choices_on"), Mapping) else {}
    safety = document.get("safety") if isinstance(document.get("safety"), Mapping) else {}

    checks.add(
        "training-plan-source-digest",
        isinstance(sources, Mapping) and document.get("source_sha256") == _canonical_sha256(sources),
        "source_sha256 differs from canonical sources",
    )
    checks.add(
        "training-plan-protocol-digest",
        isinstance(document.get("protocol"), Mapping)
        and document.get("protocol_sha256") == _canonical_sha256(document.get("protocol")),
        "protocol_sha256 differs from canonical protocol",
    )

    optimizer = protocol.get("optimizer") if isinstance(protocol.get("optimizer"), Mapping) else {}
    scheduler = protocol.get("scheduler") if isinstance(protocol.get("scheduler"), Mapping) else {}
    loss = protocol.get("loss") if isinstance(protocol.get("loss"), Mapping) else {}
    checks.add(
        "training-plan-protocol-optimizer",
        optimizer.get("name") == "SGD"
        and optimizer.get("learning_rate") == 0.001
        and optimizer.get("momentum") == 0.9
        and optimizer.get("weight_decay") == 0.0005,
        f"unexpected optimizer {optimizer!r}",
    )
    checks.add(
        "training-plan-protocol-scheduler",
        scheduler.get("name") == "StepLR"
        and scheduler.get("step_size") == 1000
        and scheduler.get("gamma") == 0.95,
        f"unexpected scheduler {scheduler!r}",
    )
    probe_author = initialization.get("probe_author_state_sha256")
    probe_head = initialization.get("probe_pcm_head_sha256")
    checks.add(
        "training-plan-probe",
        _is_sha256(probe_author)
        and _is_sha256(probe_head)
        and initialization.get("seed") == SEED
        and initialization.get("enforce_at_execution") is True,
        "probe author/PCM-head binding is missing or malformed",
    )
    checks.add(
        "training-plan-calibration",
        calibration.get("candidate_author_state_sha256") == probe_author
        and calibration.get("candidate_pcm_head_sha256") == probe_head
        and isinstance(loss.get("lambda"), (int, float))
        and not isinstance(loss.get("lambda"), bool)
        and calibration.get("coefficient") == loss.get("lambda"),
        "calibration probe hashes/coefficient differ from the protocol",
    )
    checks.add(
        "training-plan-manifest",
        all(
            _is_sha256(manifest.get(key))
            for key in ("sha256", "canonical_sha256", "archive_hashes_sha256", "order_sha256")
        )
        and manifest.get("count") == STEPS,
        "manifest binding is incomplete or has the wrong count",
    )
    checks.add(
        "training-plan-teacher",
        _is_sha256(teacher.get("sha256"))
        and isinstance(teacher.get("state_key"), str)
        and bool(teacher.get("state_key")),
        "teacher binding is incomplete",
    )
    checks.add(
        "training-plan-coco",
        _is_sha256(coco.get("sha256")),
        "COCO binding is incomplete",
    )
    checks.add(
        "training-plan-safety",
        safety.get("max_bytes") == MAX_BYTES,
        f"safety.max_bytes must be {MAX_BYTES}",
    )
    checks.add(
        "training-plan-choices",
        isinstance(choices, Mapping) and bool(choices),
        "choices_on is missing",
    )

    if isinstance(sources, Mapping):
        _validate_source_map(
            sources,
            prefix="training",
            source_root=source_root,
            checks=checks,
            inputs=inputs,
        )

    return {
        "document": document,
        "file_sha256": file_sha,
        "document_sha256": document_sha,
        "sources": sources if isinstance(sources, Mapping) else {},
        "protocol": protocol,
        "initialization": initialization,
        "calibration": calibration,
        "manifest": manifest,
        "teacher": teacher,
        "coco": coco,
        "choices": choices,
        "probe_author": probe_author,
        "probe_head": probe_head,
        "steps": document.get("steps"),
        "checkpoint_steps": list(document.get("checkpoint_steps", ())),
    }


def _validate_telemetry(
    telemetry_path: Path,
    *,
    plan: Mapping[str, Any] | None,
    plan_file_sha: str | None,
    off_dir: Path,
    on_dir: Path,
    expected: Mapping[str, str],
    source_root: Path,
    checks: GateChecks,
    inputs: InputInventory,
) -> dict[str, Any] | None:
    document, file_sha = _read_json(
        telemetry_path,
        role="plan:telemetry",
        code="telemetry-plan",
        checks=checks,
        inputs=inputs,
    )
    if document is None:
        return None

    checks.add(
        "telemetry-plan-file-sha256",
        file_sha == expected["telemetry_plan_file_sha256"],
        f"{file_sha} vs frozen {expected['telemetry_plan_file_sha256']}",
    )
    document_sha = document.get("plan_sha256")
    recomputed = _canonical_sha256(
        {key: value for key, value in document.items() if key != "plan_sha256"}
    )
    checks.add(
        "telemetry-plan-document-sha256",
        document_sha == expected["telemetry_plan_document_sha256"] and recomputed == document_sha,
        f"{document_sha} vs frozen {expected['telemetry_plan_document_sha256']}; recomputed {recomputed}",
    )
    checks.add(
        "telemetry-plan-identity",
        document.get("schema") == TELEMETRY_PLAN_SCHEMA
        and document.get("experiment") == "paired-gt-v1-offline-telemetry"
        and document.get("status") == "plan-only",
        "schema/experiment/status must be the frozen telemetry plan identity",
    )

    sources = document.get("sources")
    protocol = document.get("protocol") if isinstance(document.get("protocol"), Mapping) else {}
    telemetry_manifest = (
        document.get("manifest") if isinstance(document.get("manifest"), Mapping) else {}
    )
    paired = document.get("paired_plan") if isinstance(document.get("paired_plan"), Mapping) else {}
    initialization = (
        document.get("initialization")
        if isinstance(document.get("initialization"), Mapping)
        else {}
    )
    execution = document.get("execution") if isinstance(document.get("execution"), Mapping) else {}
    layout = (
        document.get("checkpoint_layout")
        if isinstance(document.get("checkpoint_layout"), Mapping)
        else {}
    )

    checks.add(
        "telemetry-plan-source-digest",
        isinstance(sources, Mapping) and document.get("source_sha256") == _canonical_sha256(sources),
        "source_sha256 differs from canonical sources",
    )
    checks.add(
        "telemetry-plan-protocol-digest",
        isinstance(document.get("protocol"), Mapping)
        and document.get("protocol_sha256") == _canonical_sha256(document.get("protocol")),
        "protocol_sha256 differs from canonical protocol",
    )
    checks.add(
        "telemetry-plan-timeline",
        list(document.get("timeline", ())) == list(CHECKPOINT_STEPS)
        and list(document.get("episode_indices", ())) == list(EPISODE_INDICES),
        "timeline or episode indices differ",
    )
    episodes = document.get("episodes")
    checks.add(
        "telemetry-plan-episodes",
        isinstance(episodes, list)
        and len(episodes) == len(EPISODE_INDICES)
        and [item.get("index") for item in episodes if isinstance(item, Mapping)]
        == list(EPISODE_INDICES)
        and document.get("episode_metadata_sha256") == _canonical_sha256(episodes),
        "episode metadata differs",
    )
    checks.add(
        "telemetry-plan-policy",
        protocol.get("training_only") is True
        and protocol.get("heldout_data") is False
        and protocol.get("selection") is False
        and protocol.get("ranking") is False
        and protocol.get("promotion") is False,
        "telemetry protocol must remain training-only, no held-out, no ranking/selection/promotion",
    )
    execution_expected = {
        "requires_execute_flag": True,
        "requires_xpu": True,
        "requires_deadline_utc": True,
        "checkpoint_files_read_only": True,
        "no_training": True,
        "no_optimizer": True,
        "no_bank_update": True,
        "no_heldout": True,
        "no_selection": True,
        "no_ranking": True,
        "no_promotion": True,
        "no_retry": True,
        "no_resume": True,
        "no_repair": True,
        "offline_after_training": True,
        "max_bytes": MAX_BYTES,
    }
    bad_execution = [
        key for key, value in execution_expected.items() if execution.get(key) != value
    ]
    checks.add(
        "telemetry-plan-execution-policy",
        not bad_execution,
        f"unexpected execution policy fields: {bad_execution}",
    )

    if plan is not None:
        plan_sources = plan["sources"]
        shared_mismatches = [
            key
            for key in set(plan_sources) & set(sources or {})
            if plan_sources.get(key) != (sources or {}).get(key)
        ]
        checks.add(
            "telemetry-plan-shared-sources",
            not shared_mismatches,
            f"shared source hashes differ: {shared_mismatches}",
        )
        checks.add(
            "telemetry-plan-paired-file",
            paired.get("file_sha256") == plan_file_sha,
            f"{paired.get('file_sha256')} vs training plan file {plan_file_sha}",
        )
        checks.add(
            "telemetry-plan-paired-plan",
            paired.get("plan_sha256") == plan["document_sha256"],
            f"{paired.get('plan_sha256')} vs {plan['document_sha256']}",
        )
        checks.add(
            "telemetry-plan-paired-source",
            paired.get("source_sha256") == plan["document"].get("source_sha256")
            and paired.get("protocol_sha256") == plan["document"].get("protocol_sha256"),
            "telemetry paired plan source/protocol hashes differ",
        )
        checks.add(
            "telemetry-plan-paired-protocol",
            paired.get("training_protocol") == plan["protocol"]
            and list(paired.get("checkpoint_steps", ())) == list(plan["checkpoint_steps"])
            and paired.get("seed") == SEED,
            "telemetry paired training protocol/checkpoints/seed differ",
        )
        paired_init = (
            paired.get("initialization")
            if isinstance(paired.get("initialization"), Mapping)
            else {}
        )
        checks.add(
            "telemetry-plan-paired-probe",
            paired_init.get("probe_author_state_sha256") == plan["probe_author"]
            and paired_init.get("probe_pcm_head_sha256") == plan["probe_head"]
            and initialization.get("probe_author_state_sha256") == plan["probe_author"]
            and initialization.get("probe_pcm_head_sha256") == plan["probe_head"],
            "telemetry initialization probe hashes differ from the training plan",
        )
        checks.add(
            "telemetry-plan-paired-manifest",
            telemetry_manifest.get("sha256") == plan["manifest"].get("sha256")
            and telemetry_manifest.get("canonical_sha256")
            == plan["manifest"].get("canonical_sha256")
            and telemetry_manifest.get("archive_hashes_sha256")
            == plan["manifest"].get("archive_hashes_sha256")
            and telemetry_manifest.get("order_sha256") == plan["manifest"].get("order_sha256")
            and telemetry_manifest.get("count") == STEPS,
            "telemetry manifest binding differs from the training plan",
        )
    else:
        checks.fail("telemetry-plan-paired-binding", "training plan document unavailable")

    checks.add(
        "telemetry-plan-episode-digest",
        _is_sha256(telemetry_manifest.get("episode_bindings_sha256")),
        "telemetry manifest episode_bindings_sha256 is missing",
    )
    next_bindings = telemetry_manifest.get("checkpoint_next_episode_bindings")
    next_ok = isinstance(next_bindings, Mapping) and set(next_bindings) == {
        str(step) for step in CHECKPOINT_STEPS
    }
    if next_ok:
        for step in CHECKPOINT_STEPS:
            item = next_bindings[str(step)]
            if not isinstance(item, Mapping) or item.get("index") != step:
                next_ok = False
                break
            if step < STEPS:
                if not isinstance(item.get("path"), str) or not _is_sha256(item.get("sha256")):
                    next_ok = False
                    break
            elif item.get("path") is not None or item.get("sha256") is not None:
                next_ok = False
                break
    checks.add(
        "telemetry-plan-next-episodes",
        next_ok,
        "checkpoint next-episode bindings are incomplete",
    )

    checks.add(
        "telemetry-off-run-path",
        isinstance(layout.get("off_run"), str)
        and Path(layout["off_run"]).resolve() == off_dir.resolve(),
        f"{layout.get('off_run')!r} vs {off_dir.resolve()!s}",
    )
    checks.add(
        "telemetry-on-run-path",
        isinstance(layout.get("on_run"), str)
        and Path(layout["on_run"]).resolve() == on_dir.resolve(),
        f"{layout.get('on_run')!r} vs {on_dir.resolve()!s}",
    )

    if isinstance(sources, Mapping):
        _validate_source_map(
            sources,
            prefix="telemetry",
            source_root=source_root,
            checks=checks,
            inputs=inputs,
        )
        missing_required = [key for key in TELEMETRY_REQUIRED_SOURCES if key not in sources]
        checks.add(
            "telemetry-plan-required-sources",
            not missing_required,
            f"missing telemetry source bindings: {missing_required}",
        )

    return {
        "document": document,
        "file_sha256": file_sha,
        "document_sha256": document_sha,
        "sources": sources if isinstance(sources, Mapping) else {},
        "protocol": protocol,
        "manifest": telemetry_manifest,
        "paired_plan": paired,
        "initialization": initialization,
        "execution": execution,
        "layout": layout,
        "episode_bindings_sha256": telemetry_manifest.get("episode_bindings_sha256"),
        "next_bindings": next_bindings if isinstance(next_bindings, Mapping) else {},
    }


def _validate_source_integrity(
    document: Mapping[str, Any] | None,
    *,
    arm: str,
    plan: Mapping[str, Any],
    checks: GateChecks,
) -> None:
    prefix = f"{arm}-source-integrity"
    if document is None:
        return
    checks.add(
        f"{prefix}-before",
        document.get("source_sha256_before") == plan["document"].get("source_sha256"),
        "source_sha256_before differs from frozen plan v3",
    )
    checks.add(
        f"{prefix}-after",
        document.get("source_sha256_after") == plan["document"].get("source_sha256"),
        "source_sha256_after differs from frozen plan v3",
    )
    checks.add(
        f"{prefix}-sources-unchanged",
        document.get("sources_unchanged") is True,
        "sources_unchanged is not true",
    )
    checks.add(
        f"{prefix}-upstream-unchanged",
        document.get("upstream_unchanged") is True,
        "upstream_unchanged is not true",
    )


def _validate_safety(
    document: Mapping[str, Any] | None,
    *,
    arm: str,
    summary: Mapping[str, Any] | None,
    checks: GateChecks,
) -> None:
    prefix = f"{arm}-safety"
    if document is None:
        return
    checks.add(f"{prefix}-schema", document.get("schema") == SAFETY_SCHEMA, "unexpected safety schema")
    checks.add(f"{prefix}-arm", document.get("arm") == arm, "safety arm differs")
    checks.add(
        f"{prefix}-max-bytes",
        document.get("max_bytes") == MAX_BYTES,
        f"safety max_bytes must be {MAX_BYTES}",
    )
    checks.add(
        f"{prefix}-failure-field",
        "failure" not in document,
        "execution-safety unexpectedly contains a failure field",
    )
    _check_metrics(document.get("metrics"), prefix=f"{prefix}-metrics", checks=checks)
    if isinstance(summary, Mapping):
        checks.add(
            f"{prefix}-metrics-consistent",
            document.get("metrics") == summary.get("guard_metrics"),
            "execution-safety metrics differ from summary.guard_metrics",
        )


def _validate_summary(
    document: Mapping[str, Any] | None,
    *,
    arm: str,
    directory: Path,
    plan: Mapping[str, Any],
    checks: GateChecks,
) -> None:
    prefix = f"{arm}-summary"
    if document is None:
        return
    checks.add(f"{prefix}-schema", document.get("schema") == SUMMARY_SCHEMA, "unexpected summary schema")
    checks.add(f"{prefix}-status", document.get("status") == "completed", "summary status is not completed")
    checks.add(f"{prefix}-arm", document.get("arm") == arm, "summary arm differs")
    checks.add(
        f"{prefix}-pcm",
        document.get("pcm_enabled") is (arm == "on"),
        "summary PCM flag differs",
    )
    expected_counts = {
        "steps_requested": STEPS,
        "steps_completed": STEPS,
        "optimizer_steps": STEPS,
        "episodes_loaded": STEPS,
        "forwards": STEPS,
        "losses": STEPS,
        "backwards": STEPS,
        "bank_updates": 0,
        "checkpoints_saved": len(CHECKPOINT_STEPS),
    }
    bad_counts = [
        f"{key}={document.get(key)!r}"
        for key, value in expected_counts.items()
        if document.get(key) != value
    ]
    checks.add(f"{prefix}-counts", not bad_counts, "; ".join(bad_counts))
    expected_checkpoints = [
        str((directory / "checkpoints" / f"step-{step:04d}.pt").resolve())
        for step in CHECKPOINT_STEPS
    ]
    checks.add(
        f"{prefix}-checkpoints",
        document.get("checkpoints") == expected_checkpoints,
        "summary checkpoint list differs from the expected timeline",
    )
    checks.add(f"{prefix}-seed", document.get("seed") == SEED, "summary seed differs")
    checks.add(
        f"{prefix}-source",
        document.get("source_sha256") == plan["document"].get("source_sha256"),
        "summary source_sha256 differs from frozen plan v3",
    )
    checks.add(
        f"{prefix}-protocol",
        document.get("protocol_sha256") == plan["document"].get("protocol_sha256"),
        "summary protocol_sha256 differs from frozen plan v3",
    )
    guard = document.get("guard") if isinstance(document.get("guard"), Mapping) else {}
    checks.add(
        f"{prefix}-guard",
        guard.get("available") is True and guard.get("max_bytes") == MAX_BYTES,
        "summary guard record is missing or has the wrong budget",
    )
    _check_metrics(
        document.get("guard_metrics"),
        prefix=f"{prefix}-guard-metrics",
        checks=checks,
    )
    _check_metrics(
        guard.get("metrics"),
        prefix=f"{prefix}-guard-metrics-recorded",
        checks=checks,
    )
    checks.add(
        f"{prefix}-guard-consistent",
        guard.get("metrics") == document.get("guard_metrics"),
        "summary guard.metrics differs from summary.guard_metrics",
    )
    checks.add(
        f"{prefix}-no-heldout",
        document.get("heldout_data") is False and document.get("evaluation_started") is False,
        "summary says held-out data or evaluation was started",
    )


def _validate_recipe(
    document: Mapping[str, Any] | None,
    *,
    arm: str,
    plan: Mapping[str, Any],
    telemetry: Mapping[str, Any] | None,
    checks: GateChecks,
) -> None:
    prefix = f"{arm}-recipe"
    if document is None:
        return
    checks.add(f"{prefix}-schema", document.get("schema") == RECIPE_SCHEMA, "unexpected recipe schema")
    checks.add(f"{prefix}-arm", document.get("arm") == arm, "recipe arm differs")
    checks.add(
        f"{prefix}-pcm",
        document.get("pcm_enabled") is (arm == "on"),
        "recipe PCM flag differs",
    )
    checks.add(
        f"{prefix}-plan",
        document.get("plan_sha256") == plan["document_sha256"],
        "recipe plan_sha256 differs from frozen plan v3",
    )
    checks.add(
        f"{prefix}-source-protocol",
        document.get("source_sha256") == plan["document"].get("source_sha256")
        and document.get("protocol_sha256") == plan["document"].get("protocol_sha256"),
        "recipe source/protocol hashes differ from frozen plan v3",
    )
    checks.add(
        f"{prefix}-manifest",
        document.get("manifest") == plan["manifest"],
        "recipe manifest differs from frozen plan v3",
    )
    checks.add(
        f"{prefix}-teacher-coco",
        isinstance(document.get("teacher"), Mapping)
        and document["teacher"].get("sha256") == plan["teacher"].get("sha256")
        and document["teacher"].get("state_sha256") == document.get("teacher_state_sha256")
        and isinstance(document.get("coco"), Mapping)
        and document["coco"].get("sha256") == plan["coco"].get("sha256"),
        "recipe teacher/COCO binding differs",
    )
    checks.add(
        f"{prefix}-protocol-document",
        document.get("protocol") == plan["protocol"]
        and document.get("choices") == plan["choices"]
        and document.get("initialization") == plan["initialization"]
        and document.get("calibration") == plan["calibration"],
        "recipe training protocol/choices/initialization/calibration differ",
    )
    initial = (
        document.get("initial_state")
        if isinstance(document.get("initial_state"), Mapping)
        else {}
    )
    checks.add(
        f"{prefix}-initial-author",
        initial.get("author_state_sha256") == plan["probe_author"],
        "initial author state does not match the frozen probe hash",
    )
    if arm == "off":
        checks.add(
            f"{prefix}-initial-pcm",
            initial.get("pcm_state_sha256") is None and initial.get("pcm_head_sha256") is None,
            "PCM-off initial state unexpectedly exposes PCM state/head",
        )
    else:
        checks.add(
            f"{prefix}-initial-pcm",
            initial.get("pcm_state_sha256") is not None
            and initial.get("pcm_head_sha256") == plan["probe_head"],
            "PCM-on initial state does not match the frozen probe head",
        )
    optimizer = (
        document.get("optimizer") if isinstance(document.get("optimizer"), Mapping) else {}
    )
    checks.add(
        f"{prefix}-optimizer",
        optimizer.get("name") == "SGD"
        and optimizer.get("learning_rate") == 0.001
        and optimizer.get("momentum") == 0.9
        and optimizer.get("weight_decay") == 0.0005
        and isinstance(optimizer.get("author_parameter_names"), list)
        and len(optimizer["author_parameter_names"]) > 0
        and optimizer.get("author_parameter_count") == len(optimizer["author_parameter_names"])
        and isinstance(optimizer.get("pcm_parameter_names"), list)
        and optimizer.get("pcm_parameter_count") == len(optimizer["pcm_parameter_names"])
        and (optimizer.get("pcm_parameter_count") == 0 if arm == "off" else optimizer.get("pcm_parameter_count", 0) > 0),
        "recipe optimizer record is incomplete or differs",
    )
    checks.add(
        f"{prefix}-scheduler",
        document.get("scheduler") == plan["protocol"].get("scheduler"),
        "recipe scheduler differs from frozen plan v3",
    )
    bindings = document.get("episode_bindings")
    bindings_sha = document.get("episode_bindings_sha256")
    checks.add(
        f"{prefix}-episode-order",
        isinstance(bindings, list)
        and len(bindings) == STEPS
        and _is_sha256(bindings_sha)
        and _canonical_sha256(bindings) == bindings_sha
        and (
            telemetry is None
            or bindings_sha == telemetry.get("episode_bindings_sha256")
        ),
        "recipe episode order digest differs or is not bound to the telemetry plan",
    )
    checks.add(
        f"{prefix}-no-heldout",
        document.get("heldout_data") is False and document.get("evaluation_started") is False,
        "recipe says held-out data or evaluation was started",
    )
    checks.add(
        f"{prefix}-precision",
        (document.get("precision_policy") is None) if arm == "off" else (document.get("precision_policy") is not None),
        "recipe precision-policy presence differs from the arm",
    )


def _validate_checkpoint(
    *,
    arm: str,
    step: int,
    index: int,
    directory: Path,
    plan: Mapping[str, Any],
    telemetry: Mapping[str, Any] | None,
    recipe: Mapping[str, Any] | None,
    recipe_sha: str | None,
    checks: GateChecks,
    inputs: InputInventory,
) -> dict[str, Any]:
    code = f"{arm}-step-{step:04d}"
    checkpoint = directory / "checkpoints" / f"step-{step:04d}.pt"
    sidecar_path = directory / "checkpoints" / f"step-{step:04d}.json"
    _reject_redirect(
        checkpoint,
        directory,
        Path("checkpoints") / checkpoint.name,
        f"{code}-checkpoint-redirect",
        checks,
    )
    _reject_redirect(
        sidecar_path,
        directory,
        Path("checkpoints") / sidecar_path.name,
        f"{code}-sidecar-redirect",
        checks,
    )

    checkpoint_hash = _hash_file(
        checkpoint,
        role=f"{arm}/checkpoints/{checkpoint.name}",
        code=f"{code}-checkpoint",
        checks=checks,
        inputs=inputs,
    )
    sidecar, sidecar_sha = _read_json(
        sidecar_path,
        role=f"{arm}/checkpoints/{sidecar_path.name}",
        code=f"{code}-sidecar",
        checks=checks,
        inputs=inputs,
    )
    checkpoint_hash_after = _hash_file(
        checkpoint,
        role=f"{arm}/checkpoints/{checkpoint.name}",
        code=f"{code}-checkpoint-recheck",
        checks=checks,
        inputs=inputs,
        record=False,
    )
    if checkpoint_hash is not None and checkpoint_hash_after is not None:
        checks.add(
            f"{code}-checkpoint-race",
            checkpoint_hash[0] == checkpoint_hash_after[0]
            and checkpoint_hash[1] == checkpoint_hash_after[1]
            and _identity(checkpoint_hash[2]) == _identity(checkpoint_hash_after[2]),
            "checkpoint changed while its sidecar was being read",
        )

    record: dict[str, Any] = {
        "step": step,
        "status": "missing",
        "checkpoint_path": str(checkpoint),
        "sidecar_path": str(sidecar_path),
    }
    if checkpoint_hash is not None:
        record.update(
            {
                "checkpoint_sha256": checkpoint_hash[0],
                "checkpoint_bytes": checkpoint_hash[1],
            }
        )
    if sidecar_sha is not None:
        record["sidecar_sha256"] = sidecar_sha
    if sidecar is None:
        return record

    checks.add(f"{code}-sidecar-schema", sidecar.get("schema") == SIDECAR_SCHEMA, "unexpected sidecar schema")
    checks.add(f"{code}-sidecar-arm", sidecar.get("arm") == arm, "sidecar arm differs")
    checks.add(
        f"{code}-sidecar-pcm",
        sidecar.get("pcm_enabled") is (arm == "on"),
        "sidecar PCM flag differs",
    )
    checks.add(f"{code}-sidecar-step", sidecar.get("step") == step, "sidecar step differs")
    checks.add(f"{code}-sidecar-seed", sidecar.get("seed") == SEED, "sidecar seed differs")
    checks.add(
        f"{code}-sidecar-source",
        sidecar.get("source_sha256") == plan["document"].get("source_sha256"),
        "sidecar source_sha256 differs from frozen plan v3",
    )
    checks.add(
        f"{code}-sidecar-protocol",
        sidecar.get("protocol_sha256") == plan["document"].get("protocol_sha256"),
        "sidecar protocol_sha256 differs from frozen plan v3",
    )
    checks.add(
        f"{code}-sidecar-recipe",
        recipe_sha is not None and sidecar.get("recipe_sha256") == recipe_sha,
        "sidecar recipe_sha256 does not match canonical recipe.json",
    )
    checks.add(
        f"{code}-sidecar-manifest",
        sidecar.get("manifest_sha256") == plan["manifest"].get("sha256")
        and sidecar.get("manifest_canonical_sha256") == plan["manifest"].get("canonical_sha256"),
        "sidecar manifest binding differs",
    )
    checks.add(
        f"{code}-sidecar-teacher",
        sidecar.get("teacher_sha256") == plan["teacher"].get("sha256"),
        "sidecar teacher binding differs",
    )
    ok_hash = False
    if checkpoint_hash is not None:
        ok_hash = (
            sidecar.get("checkpoint_sha256") == checkpoint_hash[0]
            and sidecar.get("readback_sha256") == checkpoint_hash[0]
        )
    checks.add(
        f"{code}-checkpoint-sha",
        ok_hash,
        "sidecar checkpoint/readback SHA-256 differs from the complete checkpoint bytes",
    )
    checks.add(
        f"{code}-sidecar-verified",
        sidecar.get("saved_payload_verified") is True,
        "sidecar saved_payload_verified is not true",
    )
    checks.add(
        f"{code}-sidecar-state-unchanged",
        sidecar.get("state_unchanged_while_serializing") is True,
        "sidecar state_unchanged_while_serializing is not true",
    )
    checks.add(
        f"{code}-sidecar-path",
        isinstance(sidecar.get("checkpoint_path"), str)
        and Path(sidecar["checkpoint_path"]).resolve() == checkpoint.resolve(),
        "sidecar checkpoint_path differs from the validated path",
    )
    counts = sidecar.get("counts") if isinstance(sidecar.get("counts"), Mapping) else {}
    expected_counts = {
        "steps_completed": step,
        "optimizer_steps": step,
        "episodes_loaded": step,
        "forwards": step,
        "losses": step,
        "backwards": step,
        "bank_updates": 0,
        "checkpoints_saved": index,
    }
    bad_counts = [
        f"{key}={counts.get(key)!r}"
        for key, value in expected_counts.items()
        if counts.get(key) != value
    ]
    checks.add(f"{code}-sidecar-counts", not bad_counts, "; ".join(bad_counts))
    checks.add(
        f"{code}-sidecar-guard-checks",
        _is_int(counts.get("guard_checks")) and counts.get("guard_checks") >= 0,
        "sidecar guard_checks is missing or malformed",
    )
    next_expected = None
    if telemetry is not None:
        next_expected = telemetry.get("next_bindings", {}).get(str(step))
    next_ok = sidecar.get("next_episode_index") == step
    if next_expected is not None:
        next_ok = (
            next_ok
            and sidecar.get("next_episode_path") == next_expected.get("path")
            and sidecar.get("next_episode_sha256") == next_expected.get("sha256")
        )
    checks.add(f"{code}-sidecar-next-episode", next_ok, "next-episode binding differs")
    checks.add(
        f"{code}-sidecar-flags",
        sidecar.get("resume_supported") is False
        and sidecar.get("evaluation_started") is False,
        "sidecar resume/evaluation flags differ",
    )
    rng_streams = (
        sidecar.get("rng_streams") if isinstance(sidecar.get("rng_streams"), Mapping) else {}
    )
    checks.add(
        f"{code}-sidecar-rng",
        _is_sha256(sidecar.get("rng_digest"))
        and all(rng_streams.get(key) is True for key in ("python", "numpy", "torch_cpu", "torch_xpu")),
        "sidecar RNG digest/streams are incomplete",
    )
    if arm == "off":
        checks.add(
            f"{code}-sidecar-pcm-state",
            sidecar.get("pcm_state_sha256") is None and sidecar.get("pcm_head_sha256") is None,
            "PCM-off sidecar unexpectedly has PCM state/head",
        )
    else:
        checks.add(
            f"{code}-sidecar-pcm-state",
            sidecar.get("pcm_state_sha256") is not None
            and sidecar.get("pcm_head_sha256") is not None,
            "PCM-on sidecar lacks PCM state/head",
        )
        if step == 0:
            checks.add(
                f"{code}-step0-pcm-head",
                sidecar.get("pcm_head_sha256") == plan["probe_head"],
                "step-0 PCM head differs from the frozen probe head",
            )
    checks.add(
        f"{code}-sidecar-author",
        _is_sha256(sidecar.get("author_state_sha256")),
        "sidecar author_state_sha256 is missing",
    )
    if step == 0:
        checks.add(
            f"{code}-step0-author",
            sidecar.get("author_state_sha256") == plan["probe_author"],
            "step-0 author state differs from the frozen probe author",
        )
    record.update(
        {
            "status": "present",
            "saved_payload_verified": sidecar.get("saved_payload_verified"),
            "state_unchanged_while_serializing": sidecar.get(
                "state_unchanged_while_serializing"
            ),
            "author_state_sha256": sidecar.get("author_state_sha256"),
            "pcm_head_sha256": sidecar.get("pcm_head_sha256"),
        }
    )
    return record


def _validate_arm(
    arm: str,
    directory: Path,
    *,
    plan: Mapping[str, Any],
    telemetry: Mapping[str, Any] | None,
    checks: GateChecks,
    inputs: InputInventory,
) -> dict[str, Any] | None:
    if not _require_dir(directory, f"{arm}-dir", checks):
        return None
    _require_dir(directory / "checkpoints", f"{arm}-checkpoints-dir", checks)

    summary, _ = _read_json(
        directory / "summary.json",
        role=f"{arm}/summary.json",
        code=f"{arm}-summary",
        checks=checks,
        inputs=inputs,
    )
    integrity, _ = _read_json(
        directory / "source-integrity.json",
        role=f"{arm}/source-integrity.json",
        code=f"{arm}-source-integrity",
        checks=checks,
        inputs=inputs,
    )
    safety, _ = _read_json(
        directory / "execution-safety.json",
        role=f"{arm}/execution-safety.json",
        code=f"{arm}-safety",
        checks=checks,
        inputs=inputs,
    )
    recipe, _ = _read_json(
        directory / "recipe.json",
        role=f"{arm}/recipe.json",
        code=f"{arm}-recipe",
        checks=checks,
        inputs=inputs,
    )
    input_integrity, _ = _read_json(
        directory / "input-integrity.json",
        role=f"{arm}/input-integrity.json",
        code=f"{arm}-input-integrity",
        checks=checks,
        inputs=inputs,
    )
    _hash_file(
        directory / "steps.jsonl",
        role=f"{arm}/steps.jsonl",
        code=f"{arm}-steps-log",
        checks=checks,
        inputs=inputs,
    )
    _check_absent(
        directory / "failure.json",
        role=f"{arm}/failure.json",
        code=f"{arm}-failure-file",
        checks=checks,
        inputs=inputs,
    )

    _validate_summary(summary, arm=arm, directory=directory, plan=plan, checks=checks)
    _validate_source_integrity(integrity, arm=arm, plan=plan, checks=checks)
    _validate_safety(safety, arm=arm, summary=summary, checks=checks)
    _validate_recipe(recipe, arm=arm, plan=plan, telemetry=telemetry, checks=checks)
    if input_integrity is not None:
        checks.add(
            f"{arm}-input-integrity-schema",
            input_integrity.get("schema") == INPUT_INTEGRITY_SCHEMA,
            "unexpected input-integrity schema",
        )
        checks.add(
            f"{arm}-input-integrity-binding",
            input_integrity.get("arm") == arm
            and input_integrity.get("plan_sha256") == plan["document_sha256"]
            and input_integrity.get("source_sha256") == plan["document"].get("source_sha256")
            and input_integrity.get("protocol_sha256") == plan["document"].get("protocol_sha256"),
            "input-integrity plan/source/protocol binding differs",
        )

    recipe_sha = _canonical_sha256(recipe) if isinstance(recipe, Mapping) else None
    checkpoint_records = [
        _validate_checkpoint(
            arm=arm,
            step=step,
            index=index,
            directory=directory,
            plan=plan,
            telemetry=telemetry,
            recipe=recipe,
            recipe_sha=recipe_sha,
            checks=checks,
            inputs=inputs,
        )
        for index, step in enumerate(CHECKPOINT_STEPS)
    ]
    return {
        "directory": str(directory),
        "summary": summary,
        "source_integrity": integrity,
        "safety": safety,
        "recipe": recipe,
        "input_integrity": input_integrity,
        "recipe_sha256": recipe_sha,
        "checkpoints": checkpoint_records,
    }


def _validate_preflight(
    directory: Path,
    *,
    plan: Mapping[str, Any],
    checks: GateChecks,
    inputs: InputInventory,
) -> dict[str, Any] | None:
    if not _require_dir(directory, "preflight-dir", checks):
        return None
    record, _ = _read_json(
        directory / "preflight.json",
        role="preflight/preflight.json",
        code="preflight",
        checks=checks,
        inputs=inputs,
    )
    integrity, _ = _read_json(
        directory / "source-integrity.json",
        role="preflight/source-integrity.json",
        code="preflight-source-integrity",
        checks=checks,
        inputs=inputs,
    )
    safety, _ = _read_json(
        directory / "execution-safety.json",
        role="preflight/execution-safety.json",
        code="preflight-safety",
        checks=checks,
        inputs=inputs,
    )
    _check_absent(
        directory / "failure.json",
        role="preflight/failure.json",
        code="preflight-failure-file",
        checks=checks,
        inputs=inputs,
    )
    if record is not None:
        checks.add(
            "preflight-schema",
            record.get("schema") == PREFLIGHT_SCHEMA,
            "unexpected preflight schema",
        )
        checks.add(
            "preflight-status",
            record.get("status") == "completed",
            "preflight status is not completed",
        )
        checks.add(
            "preflight-plan-hash",
            record.get("plan_sha256") == plan["document_sha256"],
            "preflight plan_sha256 differs from frozen plan v3",
        )
        checks.add(
            "preflight-source-hash",
            record.get("source_sha256") == plan["document"].get("source_sha256"),
            "preflight source_sha256 differs from frozen plan v3",
        )
        checks.add(
            "preflight-protocol-hash",
            record.get("protocol_sha256") == plan["document"].get("protocol_sha256"),
            "preflight protocol_sha256 differs from frozen plan v3",
        )
        counts = record.get("counts") if isinstance(record.get("counts"), Mapping) else {}
        updates = record.get("updates") if isinstance(record.get("updates"), Mapping) else {}
        assertions = (
            record.get("assertions") if isinstance(record.get("assertions"), Mapping) else {}
        )
        checks.add(
            "preflight-optimizer",
            counts.get("optimizer_updates") == 0
            and updates.get("optimizer_step_calls") == 0
            and assertions.get("optimizer_step_called") is False,
            "preflight consumed an optimizer update",
        )
        checks.add(
            "preflight-bank",
            counts.get("bank_updates") == 0
            and updates.get("bank_update_calls") == 0
            and assertions.get("bank_updated") is False,
            "preflight consumed a bank update",
        )
        checks.add(
            "preflight-budget",
            assertions.get("training_budget_consumed") == 0,
            "preflight consumed training budget",
        )
        initial = (
            record.get("initial_state")
            if isinstance(record.get("initial_state"), Mapping)
            else {}
        )
        checks.add(
            "preflight-author",
            initial.get("author_state_sha256") == plan["probe_author"]
            and initial.get("probe_author_match") is True,
            "preflight initial author state does not match the frozen probe",
        )
        checks.add(
            "preflight-pcm-head",
            initial.get("pcm_head_sha256") == plan["probe_head"]
            and initial.get("probe_pcm_head_match") is True
            and initial.get("pcm_state_sha256") is not None,
            "preflight initial PCM head does not match the frozen probe",
        )
        checks.add(
            "preflight-trust",
            initial.get("preflight_trusted_alone") is False,
            "preflight must not be trusted alone",
        )
    if integrity is not None:
        checks.add(
            "preflight-source-before",
            integrity.get("source_sha256_before") == plan["document"].get("source_sha256"),
            "preflight source_sha256_before differs",
        )
        checks.add(
            "preflight-source-after",
            integrity.get("source_sha256_after") == plan["document"].get("source_sha256"),
            "preflight source_sha256_after differs",
        )
        checks.add(
            "preflight-source-unchanged",
            integrity.get("sources_unchanged") is True
            and integrity.get("upstream_unchanged") is True,
            "preflight source/upstream integrity is not unchanged",
        )
    if safety is not None:
        checks.add(
            "preflight-safety-failure-field",
            "failure" not in safety,
            "preflight execution-safety unexpectedly contains a failure field",
        )
        _check_metrics(
            safety.get("metrics"),
            prefix="preflight-safety-metrics",
            checks=checks,
        )
    return {
        "directory": str(directory),
        "document": record,
        "source_integrity": integrity,
        "safety": safety,
    }


def _compare_arms(
    off: Mapping[str, Any] | None,
    on: Mapping[str, Any] | None,
    preflight: Mapping[str, Any] | None,
    plan: Mapping[str, Any],
    checks: GateChecks,
) -> dict[str, Any]:
    """Mirror the critical checks of run.compare_arm_artifacts.

    The authority source is ``experiments/paired-gt-v1/run.py``
    ``compare_arm_artifacts``.  This gate implements the relevant checks
    directly so the gate remains a standalone stdlib-only artifact and does not
    import experiment modules at execution time.
    """
    comparison: dict[str, bool] = {}

    def require(name: str, condition: bool, detail: str | None = None) -> None:
        comparison[name] = bool(condition)
        checks.add(f"comparison-{name}", bool(condition), detail)

    if off is None or on is None or preflight is None:
        require("inputs-present", False, "off/on/preflight records are incomplete")
        return {
            "schema": COMPARISON_SCHEMA,
            "status": "not-evaluated",
            "checks": comparison,
            "mismatches": [name for name, ok in comparison.items() if not ok],
        }

    off_recipe = off.get("recipe") if isinstance(off.get("recipe"), Mapping) else {}
    on_recipe = on.get("recipe") if isinstance(on.get("recipe"), Mapping) else {}
    off_summary = off.get("summary") if isinstance(off.get("summary"), Mapping) else {}
    on_summary = on.get("summary") if isinstance(on.get("summary"), Mapping) else {}
    preflight_doc = (
        preflight.get("document") if isinstance(preflight.get("document"), Mapping) else {}
    )
    off_initial = (
        off_recipe.get("initial_state")
        if isinstance(off_recipe.get("initial_state"), Mapping)
        else {}
    )
    on_initial = (
        on_recipe.get("initial_state")
        if isinstance(on_recipe.get("initial_state"), Mapping)
        else {}
    )

    require("off-summary-completed", off_summary.get("status") == "completed")
    require("on-summary-completed", on_summary.get("status") == "completed")
    require("off-updates", off_summary.get("optimizer_steps") == STEPS)
    require("on-updates", on_summary.get("optimizer_steps") == STEPS)
    require("off-zero-bank", off_summary.get("bank_updates") == 0)
    require("on-zero-bank", on_summary.get("bank_updates") == 0)
    require("off-no-failure-file", not (Path(off["directory"]) / "failure.json").exists())
    require("on-no-failure-file", not (Path(on["directory"]) / "failure.json").exists())
    require(
        "off-source-integrity",
        isinstance(off.get("source_integrity"), Mapping)
        and off["source_integrity"].get("sources_unchanged") is True
        and off["source_integrity"].get("upstream_unchanged") is True,
    )
    require(
        "on-source-integrity",
        isinstance(on.get("source_integrity"), Mapping)
        and on["source_integrity"].get("sources_unchanged") is True
        and on["source_integrity"].get("upstream_unchanged") is True,
    )
    require("off-pcm-disabled", off_recipe.get("pcm_enabled") is False)
    require("on-pcm-enabled", on_recipe.get("pcm_enabled") is True)
    require("off-seed", off_recipe.get("seed") == SEED)
    require("on-seed", on_recipe.get("seed") == SEED)
    require(
        "matched-episode-order",
        off_recipe.get("episode_bindings_sha256")
        == on_recipe.get("episode_bindings_sha256"),
    )
    require(
        "matched-episode-count",
        len(off_recipe.get("episode_bindings", [])) == STEPS
        and len(on_recipe.get("episode_bindings", [])) == STEPS,
    )
    require("matched-manifest", off_recipe.get("manifest") == on_recipe.get("manifest"))

    def same_base_optimizer(left: Any, right: Any) -> bool:
        left = left if isinstance(left, Mapping) else {}
        right = right if isinstance(right, Mapping) else {}
        keys = (
            "name",
            "learning_rate",
            "momentum",
            "weight_decay",
            "author_parameter_names",
            "author_parameter_count",
        )
        return all(left.get(key) == right.get(key) for key in keys)

    require(
        "matched-optimizer",
        same_base_optimizer(off_recipe.get("optimizer"), on_recipe.get("optimizer")),
    )
    require(
        "matched-scheduler",
        off_recipe.get("scheduler") == on_recipe.get("scheduler"),
    )
    require(
        "matched-source",
        off_recipe.get("source_sha256") == on_recipe.get("source_sha256"),
    )
    require(
        "matched-protocol",
        off_recipe.get("protocol_sha256") == on_recipe.get("protocol_sha256"),
    )
    require(
        "matched-author-initial-state",
        off_initial.get("author_state_sha256") == on_initial.get("author_state_sha256"),
    )
    require("off-no-pcm-state", off_initial.get("pcm_state_sha256") is None)
    require("on-has-pcm-state", on_initial.get("pcm_state_sha256") is not None)
    require(
        "probe-author-initial-state",
        off_initial.get("author_state_sha256") == plan["probe_author"]
        and on_initial.get("author_state_sha256") == plan["probe_author"],
    )
    require("off-no-pcm-head", off_initial.get("pcm_head_sha256") is None)
    require(
        "probe-pcm-head-initial-state",
        on_initial.get("pcm_head_sha256") == plan["probe_head"],
    )
    require(
        "matched-teacher",
        off_recipe.get("teacher_state_sha256") == on_recipe.get("teacher_state_sha256"),
    )
    require(
        "preflight-pcm-head-matches-on",
        preflight_doc.get("initial_state", {}).get("pcm_state_sha256")
        == on_initial.get("pcm_state_sha256"),
    )
    require(
        "preflight-author-matches-on",
        preflight_doc.get("initial_state", {}).get("author_state_sha256")
        == on_initial.get("author_state_sha256"),
    )
    require("preflight-status", preflight_doc.get("status") == "completed")
    require("preflight-no-failure-file", not (Path(preflight["directory"]) / "failure.json").exists())
    require(
        "preflight-zero-optimizer",
        preflight_doc.get("counts", {}).get("optimizer_updates") == 0,
    )
    require(
        "preflight-zero-bank",
        preflight_doc.get("counts", {}).get("bank_updates") == 0,
    )
    require(
        "preflight-training-budget-unconsumed",
        preflight_doc.get("assertions", {}).get("training_budget_consumed") == 0,
    )
    require(
        "preflight-precision-policy",
        preflight_doc.get("precision_policy") is not None,
    )
    require("on-precision-policy", on_recipe.get("precision_policy") is not None)

    for arm_name, record in (("off", off), ("on", on)):
        directory = Path(record["directory"])
        for step in CHECKPOINT_STEPS:
            checkpoint = directory / "checkpoints" / f"step-{step:04d}.pt"
            sidecar_path = directory / "checkpoints" / f"step-{step:04d}.json"
            require(
                f"{arm_name}-step-{step}-checkpoint-file",
                checkpoint.is_file() and not checkpoint.is_symlink(),
            )
            sidecar_ok = sidecar_path.is_file() and not sidecar_path.is_symlink()
            require(f"{arm_name}-step-{step}-sidecar", sidecar_ok)
            if sidecar_ok:
                try:
                    sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
                except (OSError, ValueError, TypeError):
                    sidecar = None
                sidecar = sidecar if isinstance(sidecar, Mapping) else {}
                require(
                    f"{arm_name}-step-{step}-arm",
                    sidecar.get("arm") == arm_name,
                )
                require(
                    f"{arm_name}-step-{step}-step",
                    sidecar.get("step") == step,
                )
                if arm_name == "off":
                    require(
                        f"{arm_name}-step-{step}-no-pcm",
                        sidecar.get("pcm_state_sha256") is None,
                    )
                else:
                    require(
                        f"{arm_name}-step-{step}-has-pcm",
                        sidecar.get("pcm_state_sha256") is not None,
                    )

    return {
        "schema": COMPARISON_SCHEMA,
        "status": "matched" if all(comparison.values()) else "mismatched",
        "checks": comparison,
        "mismatches": [name for name, ok in comparison.items() if not ok],
    }


def _final_recheck(
    *,
    off_dir: Path,
    on_dir: Path,
    preflight_dir: Path,
    inputs: InputInventory,
    checks: GateChecks,
) -> None:
    for record in inputs.as_list():
        if record.get("status") != "present":
            continue
        path = Path(record["path"])
        try:
            metadata = os.lstat(path)
        except FileNotFoundError:
            checks.fail(f"input-changed:{record['role']}", "input disappeared before final recheck")
            continue
        except OSError as error:
            checks.fail(f"input-changed:{record['role']}", f"{type(error).__name__}: {error}")
            continue
        if (
            stat.S_ISLNK(metadata.st_mode)
            or not stat.S_ISREG(metadata.st_mode)
            or _identity(metadata) != record.get("identity")
        ):
            checks.fail(f"input-changed:{record['role']}", "identity changed before final recheck")
            continue
        if not str(record["role"]).endswith(".pt"):
            try:
                digest, _, metadata_after = _hash_fd(path)
            except OSError as error:
                checks.fail(f"input-changed:{record['role']}", f"{type(error).__name__}: {error}")
                continue
            if digest != record.get("sha256") or _identity(metadata_after) != record.get("identity"):
                checks.fail(f"input-changed:{record['role']}", "content changed before final recheck")
    for name, directory in (("off", off_dir), ("on", on_dir), ("preflight", preflight_dir)):
        _require_dir(directory, f"{name}-dir-recheck", checks)
        if name != "preflight":
            _require_dir(directory / "checkpoints", f"{name}-checkpoints-dir-recheck", checks)
        if os.path.lexists(directory / "failure.json"):
            checks.fail(f"{name}-failure-file-appeared", "failure.json appeared after the initial check")


def _validate_output_path(
    out: Path,
    *,
    off_dir: Path,
    on_dir: Path,
    preflight_dir: Path,
) -> None:
    parent = out.parent
    if not parent.is_dir():
        raise GateInvocationError(f"output parent directory does not exist: {parent}")
    if os.path.lexists(out):
        raise GateInvocationError(f"refusing to overwrite existing output path: {out}")
    resolved = out.resolve()
    for name, directory in (("off", off_dir), ("on", on_dir), ("preflight", preflight_dir)):
        target = directory.resolve()
        if resolved == target or target in resolved.parents:
            raise GateInvocationError(
                f"output path {out} is inside the {name} input tree {directory}; "
                "refusing to write into run artifacts"
            )


def _write_output(path: Path, payload: Mapping[str, Any]) -> None:
    text = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(path, flags, 0o644)
    except FileExistsError as error:
        raise GateInvocationError(f"refusing to overwrite existing output path: {path}") from error
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
    except BaseException as error:
        raise GateInvocationError(
            f"output write failed after exclusive creation; partial file left untouched: {error}"
        ) from error


def _build_result(
    *,
    out: Path,
    generated_at: datetime,
    acknowledged: bool,
    attestation: Mapping[str, Any],
    expected: Mapping[str, str],
    plan: Mapping[str, Any] | None,
    telemetry: Mapping[str, Any] | None,
    preflight: Mapping[str, Any] | None,
    off: Mapping[str, Any] | None,
    on: Mapping[str, Any] | None,
    comparison: Mapping[str, Any],
    checks: GateChecks,
    inputs: InputInventory,
    gate_script_sha256: str | None,
) -> dict[str, Any]:
    passed = not checks.failed
    plan_record = {
        "path": str(plan["document"].get("path", "")) if plan else None,
        "file_sha256": plan.get("file_sha256") if plan else None,
        "expected_file_sha256": expected["training_plan_file_sha256"],
        "plan_sha256": plan.get("document_sha256") if plan else None,
        "expected_plan_sha256": expected["training_plan_document_sha256"],
        "source_sha256": plan["document"].get("source_sha256") if plan else None,
        "protocol_sha256": plan["document"].get("protocol_sha256") if plan else None,
    }
    telemetry_record = {
        "path": str(telemetry["document"].get("path", "")) if telemetry else None,
        "file_sha256": telemetry.get("file_sha256") if telemetry else None,
        "expected_file_sha256": expected["telemetry_plan_file_sha256"],
        "plan_sha256": telemetry.get("document_sha256") if telemetry else None,
        "expected_plan_sha256": expected["telemetry_plan_document_sha256"],
        "source_sha256": telemetry["document"].get("source_sha256") if telemetry else None,
        "protocol_sha256": telemetry["document"].get("protocol_sha256") if telemetry else None,
    }
    summaries = {}
    checkpoints = {}
    for name, record in (("off", off), ("on", on)):
        if record is None:
            summaries[name] = None
            checkpoints[name] = []
            continue
        summary = record.get("summary") if isinstance(record.get("summary"), Mapping) else {}
        summaries[name] = {
            "status": summary.get("status"),
            "steps_requested": summary.get("steps_requested"),
            "steps_completed": summary.get("steps_completed"),
            "optimizer_steps": summary.get("optimizer_steps"),
            "bank_updates": summary.get("bank_updates"),
            "source_sha256": summary.get("source_sha256"),
            "protocol_sha256": summary.get("protocol_sha256"),
        }
        checkpoints[name] = list(record.get("checkpoints", []))
    inventory = inputs.as_list()
    return {
        "schema": SCHEMA,
        "status": "passed" if passed else "failed",
        "generated_at_utc": generated_at.isoformat(),
        "supplemental": True,
        "not_part_of_frozen_plans": True,
        "frozen_plan_coverage_claim": False,
        "gate_script": {
            "path": str(Path(__file__).resolve()),
            "sha256": gate_script_sha256,
            "note": "supplemental gate; not present in the frozen training or telemetry plans",
        },
        "process_exit_attestation": dict(attestation),
        "plans": {"training": plan_record, "telemetry": telemetry_record},
        "inputs": inventory,
        "missing_inputs": [
            record for record in inventory if record.get("status") != "present"
        ],
        "checks": checks.records,
        "failures": checks.failures,
        "telemetry_permitted": passed,
        "scoring_permitted": False,
        "pair_label": "gate_passed_unscored" if passed else "blocked",
        "gate_scope": (
            "structural completed-pair gate: summaries, failure absence, source integrity, "
            "checkpoint bytes/sidecars, preflight, allocator metrics, matched pair bindings; "
            "no tensor/payload load, no process proof, no telemetry execution, no scoring"
        ),
        "heldout_data": False,
        "metrics_ranking": False,
        "conclusions": False,
        "artifacts_modified": False,
        "retry": "none",
        "repair": "none",
        "telemetry_executed": False,
        "model_or_payload_loaded": False,
        "xpu_used": False,
        "steps": STEPS,
        "checkpoint_steps": list(CHECKPOINT_STEPS),
        "summary": summaries,
        "checkpoints": checkpoints,
        "preflight": None
        if preflight is None
        else {
            "directory": preflight.get("directory"),
            "status": (preflight.get("document") or {}).get("status"),
            "plan_sha256": (preflight.get("document") or {}).get("plan_sha256"),
        },
        "comparison": dict(comparison),
        "partial_prefix_policy": dict(PARTIAL_PREFIX_POLICY),
        "output_path": str(out),
    }


def run_gate(
    config: Mapping[str, Any],
    *,
    expectations: Mapping[str, str] | None = None,
    source_root: str | Path = ROOT,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Validate one completed pair and write an exclusive JSON result.

    Tests may supply synthetic ``expectations`` and ``source_root``.  The CLI
    calls this with the frozen constants and repository root only.
    """
    out = Path(config["out"])
    off_dir = Path(config["off"])
    on_dir = Path(config["on"])
    preflight_dir = Path(config["preflight"])
    _validate_output_path(
        out,
        off_dir=off_dir,
        on_dir=on_dir,
        preflight_dir=preflight_dir,
    )

    checks = GateChecks()
    inputs = InputInventory()
    gate_script_path = Path(__file__).resolve()
    gate_script_hash = _hash_file(
        gate_script_path,
        role="gate-script",
        code="gate-script",
        checks=checks,
        inputs=inputs,
    )
    gate_script_sha256 = gate_script_hash[0] if gate_script_hash else None

    expected = dict(FROZEN_EXPECTATIONS)
    if expectations:
        expected.update(expectations)
    for key in FROZEN_EXPECTATIONS:
        checks.add(
            f"gate-expectation-{key}",
            _is_sha256(expected.get(key)),
            f"expected pin {key} is not a SHA-256",
        )

    acknowledged = bool(config.get("ack_processes_exited"))
    statement = config.get("attestation")
    if not isinstance(statement, str) or not statement.strip():
        statement = (
            "caller attests that both separately launched arm processes have exited; "
            "the gate does not verify process status"
        )
    attestation = {
        "acknowledged": acknowledged,
        "statement": statement,
        "caller_supplied": bool(config.get("attestation")),
        "verified_by_script": False,
        "note": (
            "Explicit operator attestation only. The script cannot prove process exit "
            "from disk state and does not inspect processes."
        ),
    }

    if not acknowledged:
        checks.fail(
            "process-exit-attestation-missing",
            "both arm processes must be attested exited before any run artifact is inspected",
        )
        result = _build_result(
            out=out,
            generated_at=now or _utcnow(),
            acknowledged=acknowledged,
            attestation=attestation,
            expected=expected,
            plan=None,
            telemetry=None,
            preflight=None,
            off=None,
            on=None,
            comparison={
                "schema": COMPARISON_SCHEMA,
                "status": "not-evaluated",
                "checks": {},
                "mismatches": ["process-exit-attestation-missing"],
            },
            checks=checks,
            inputs=inputs,
            gate_script_sha256=gate_script_sha256,
        )
        _write_output(out, result)
        return result

    source_root_path = Path(source_root)
    _require_dir(source_root_path, "source-root", checks)

    if off_dir.resolve() == on_dir.resolve():
        checks.fail("pair-off-on-distinct", "off and on directories are the same path")
    if preflight_dir.resolve() in {off_dir.resolve(), on_dir.resolve()}:
        checks.fail("pair-preflight-distinct", "preflight directory equals an arm directory")

    plan: dict[str, Any] | None = None
    telemetry: dict[str, Any] | None = None
    preflight: dict[str, Any] | None = None
    off: dict[str, Any] | None = None
    on: dict[str, Any] | None = None
    try:
        plan = _validate_plan(
            Path(config["plan"]),
            expected=expected,
            source_root=source_root_path,
            checks=checks,
            inputs=inputs,
        )
        telemetry = _validate_telemetry(
            Path(config["telemetry_plan"]),
            plan=plan,
            plan_file_sha=plan.get("file_sha256") if plan else None,
            off_dir=off_dir,
            on_dir=on_dir,
            expected=expected,
            source_root=source_root_path,
            checks=checks,
            inputs=inputs,
        )
    except Exception as error:  # noqa: BLE001 - diagnostics must remain a failed gate
        checks.fail("internal-error-plans", f"{type(error).__name__}: {error}")

    if plan is not None:
        try:
            preflight = _validate_preflight(
                preflight_dir,
                plan=plan,
                checks=checks,
                inputs=inputs,
            )
        except Exception as error:  # noqa: BLE001
            checks.fail("internal-error-preflight", f"{type(error).__name__}: {error}")
        if off_dir.resolve() != on_dir.resolve():
            try:
                off = _validate_arm(
                    "off",
                    off_dir,
                    plan=plan,
                    telemetry=telemetry,
                    checks=checks,
                    inputs=inputs,
                )
                on = _validate_arm(
                    "on",
                    on_dir,
                    plan=plan,
                    telemetry=telemetry,
                    checks=checks,
                    inputs=inputs,
                )
            except Exception as error:  # noqa: BLE001
                checks.fail("internal-error-arms", f"{type(error).__name__}: {error}")
        else:
            checks.fail("arms-not-validated", "off and on paths are identical")
    else:
        checks.fail(
            "arms-not-validated",
            "training plan document unavailable; arm bindings cannot be validated",
        )

    try:
        comparison = _compare_arms(off, on, preflight, plan, checks) if plan else {
            "schema": COMPARISON_SCHEMA,
            "status": "not-evaluated",
            "checks": {},
            "mismatches": ["training-plan-unavailable"],
        }
    except Exception as error:  # noqa: BLE001
        checks.fail("internal-error-comparison", f"{type(error).__name__}: {error}")
        comparison = {
            "schema": COMPARISON_SCHEMA,
            "status": "not-evaluated",
            "checks": {},
            "mismatches": ["internal-error"],
        }

    try:
        _final_recheck(
            off_dir=off_dir,
            on_dir=on_dir,
            preflight_dir=preflight_dir,
            inputs=inputs,
            checks=checks,
        )
    except Exception as error:  # noqa: BLE001
        checks.fail("internal-error-recheck", f"{type(error).__name__}: {error}")

    result = _build_result(
        out=out,
        generated_at=now or _utcnow(),
        acknowledged=acknowledged,
        attestation=attestation,
        expected=expected,
        plan=plan,
        telemetry=telemetry,
        preflight=preflight,
        off=off,
        on=on,
        comparison=comparison,
        checks=checks,
        inputs=inputs,
        gate_script_sha256=gate_script_sha256,
    )
    _write_output(out, result)
    return result


def _plan_only_payload(args: argparse.Namespace) -> dict[str, Any]:
    try:
        script_sha = _hash_fd(Path(__file__).resolve())[0]
    except OSError:
        script_sha = None
    return {
        "schema": SCHEMA,
        "status": "plan-only",
        "execute_required": True,
        "ack_processes_exited_required": True,
        "supplemental": True,
        "not_part_of_frozen_plans": True,
        "gate_script": {"path": str(Path(__file__).resolve()), "sha256": script_sha},
        "paths": {
            "plan": str(Path(args.plan)),
            "telemetry_plan": str(Path(args.telemetry_plan)),
            "off": None if args.off is None else str(Path(args.off)),
            "on": None if args.on is None else str(Path(args.on)),
            "preflight": None if args.preflight is None else str(Path(args.preflight)),
            "out": None if args.out is None else str(Path(args.out)),
        },
        "checks_planned": [
            "explicit --execute and --ack-processes-exited before run-path inspection",
            "frozen v3 and telemetry v1 pins, canonical digests, and live source maps",
            "completed arm summaries and absence of failure.json",
            "source-integrity before/after against frozen v3",
            "all checkpoint bytes, sidecar hashes, readback/state-unchanged flags",
            "step/arm/recipe/next-episode/source bindings",
            "preflight completed, zero optimizer/bank, probe author/head hashes",
            "four allocator statistics within 4 GiB",
            "mirrored off/on manifest/order/seed/author/optimizer/scheduler comparison",
            "exclusive output outside input run trees",
        ],
        "telemetry_permitted": False,
        "scoring_permitted": False,
        "note": (
            "No run artifact was read. The parent/operator must check background "
            "completion notifications; this script does not inspect processes. "
            "Run only after the separately launched arms have exited."
        ),
        "partial_prefix_policy": dict(PARTIAL_PREFIX_POLICY),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Fail-closed offline operator gate for a completed paired-gt-v1 pair. "
            "Default is plan-only; execution requires --execute and "
            "--ack-processes-exited."
        )
    )
    parser.add_argument("--execute", action="store_true", help="perform the offline gate")
    parser.add_argument(
        "--ack-processes-exited",
        action="store_true",
        help="caller attests both separately launched arm processes exited",
    )
    parser.add_argument(
        "--attestation",
        default=None,
        help="optional caller attestation text recorded verbatim",
    )
    parser.add_argument(
        "--plan",
        default=str(HERE / "frozen-plan-v3.json"),
        help="frozen training plan v3 path",
    )
    parser.add_argument(
        "--telemetry-plan",
        default=str(HERE / "telemetry-plan-v1.json"),
        help="frozen telemetry plan v1 path",
    )
    parser.add_argument("--off", default=None, help="completed PCM-off run directory")
    parser.add_argument("--on", default=None, help="completed PCM-on run directory")
    parser.add_argument("--preflight", default=None, help="completed preflight directory")
    parser.add_argument("--out", default=None, help="exclusive new gate JSON path")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.execute:
        print(json.dumps(_plan_only_payload(args), indent=2, sort_keys=True, allow_nan=False))
        return 0

    missing = [
        name
        for name in ("off", "on", "preflight", "out")
        if getattr(args, name) is None
    ]
    if missing:
        print(
            json.dumps(
                {
                    "schema": "pmcr-paired-gt-arm-gate-invocation-v1",
                    "status": "failed",
                    "phase": "prevalidation",
                    "error": f"missing required --{', --'.join(missing)}",
                    "output_created": False,
                    "retry_performed": False,
                },
                indent=2,
                sort_keys=True,
            ),
            file=sys.stderr,
        )
        return 1

    config = {
        "plan": args.plan,
        "telemetry_plan": args.telemetry_plan,
        "off": args.off,
        "on": args.on,
        "preflight": args.preflight,
        "out": args.out,
        "ack_processes_exited": bool(args.ack_processes_exited),
        "attestation": args.attestation,
    }
    try:
        result = run_gate(config)
    except GateInvocationError as error:
        print(
            json.dumps(
                {
                    "schema": "pmcr-paired-gt-arm-gate-invocation-v1",
                    "status": "failed",
                    "phase": "prevalidation",
                    "error": str(error),
                    "output_created": False,
                    "retry_performed": False,
                },
                indent=2,
                sort_keys=True,
            ),
            file=sys.stderr,
        )
        return 1
    print(
        json.dumps(
            {
                "schema": SCHEMA,
                "status": result["status"],
                "out": str(Path(args.out)),
                "telemetry_permitted": result["telemetry_permitted"],
                "scoring_permitted": result["scoring_permitted"],
                "failure_codes": [item["code"] for item in result["failures"]],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0 if result["status"] == "passed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
