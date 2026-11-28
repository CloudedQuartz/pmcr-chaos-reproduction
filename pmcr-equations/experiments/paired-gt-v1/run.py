"""Plan-only entry point and separate-process launcher for paired-gt-v1.

Default invocation performs no Torch, model, weight or episode-array import.  It
prints the frozen plan.  Every real execution requires both an explicit
``--execute`` flag and an existing, hash-verified frozen plan.  Arms and the
zero-update preflight run in separate foreground child processes; there is no
retry, resume, shell, background daemon, or automatic evaluation.  The parent
bounds each child by the time remaining at that child's spawn from the supplied
UTC deadline and records timeouts durably; that bound is best-effort because
native kernels are not hard-interrupted.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import plan as experiment_plan

SCHEMA_PARENT = "pmcr-paired-gt-parent-summary-v1"
SCHEMA_COMPARISON = "pmcr-paired-gt-comparison-v1"


def _read_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as stream:
        return json.load(stream)


def _write_json_exclusive(path: str | Path, payload: Mapping[str, Any]) -> None:
    target = Path(path)
    if target.exists() or target.is_symlink():
        raise FileExistsError(f"refusing to overwrite {target}")
    with target.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def _write_json_once(path: str | Path, payload: Mapping[str, Any]) -> None:
    try:
        _write_json_exclusive(path, payload)
    except FileExistsError:
        return


def _deadline_moment(value: Any) -> datetime:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("deadline-utc must be a non-empty ISO-8601 string")
    text = value.strip()
    if text.endswith(("Z", "z")):
        text = text[:-1] + "+00:00"
    try:
        moment = datetime.fromisoformat(text)
    except ValueError as error:
        raise ValueError(f"deadline-utc is not ISO-8601: {value!r}") from error
    if moment.tzinfo is None or moment.utcoffset() is None:
        raise ValueError("deadline-utc must be timezone-aware (UTC)")
    return moment.astimezone(timezone.utc)


def validate_deadline_utc(value: Any) -> datetime:
    """Validate a supplied deadline without imposing an artificial upper bound."""
    moment = _deadline_moment(value)
    if _seconds_remaining(moment) <= 0.0:
        raise ValueError(
            f"deadline-utc {moment.isoformat()} is not in the future"
        )
    return moment


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _seconds_remaining(
    moment: datetime, *, clock: Callable[[], datetime] = _utcnow
) -> float:
    return (moment - clock()).total_seconds()


def _prevalidation_failure(
    *,
    command: str,
    out: str,
    error: BaseException,
) -> None:
    print(
        json.dumps(
            {
                "schema": "pmcr-paired-gt-prevalidation-v1",
                "status": "failed",
                "phase": "prevalidation",
                "command": command,
                "output_created": False,
                "out": str(Path(out).resolve()),
                "error": {"type": type(error).__name__, "message": str(error)},
                "error_is_fatal": True,
                "retry_performed": False,
                "evaluation_started": False,
            },
            indent=2,
            sort_keys=True,
            allow_nan=False,
        ),
        file=sys.stderr,
    )


def _timeout_record(
    *,
    name: str,
    command: Sequence[str],
    log_path: Path,
    timeout_seconds: float,
    deadline_utc: str | None,
    child_spawned: bool | None,
    child_killed: bool,
    record_written_before_kill: bool | None,
) -> dict[str, Any]:
    return {
        "schema": "pmcr-paired-gt-child-timeout-v1",
        "name": name,
        "command": list(command),
        "log": str(log_path.resolve()),
        "deadline_utc": deadline_utc,
        "timeout_seconds": float(timeout_seconds),
        "status": "timeout",
        "lifecycle": {
            "child_spawned": child_spawned,
            "child_killed": child_killed,
            "record_written_before_kill": record_written_before_kill,
        },
        "retry_performed": False,
        "resume_supported": False,
        "native_kernel_interruption": (
            "not guaranteed: the SIGALRM and parent timeout interrupt Python and "
            "child-process execution, not long-running native kernels"
        ),
        "note": (
            "timeout observed by the parent; see lifecycle for whether a child "
            "was spawned or killed and whether this record preceded the kill"
        ),
    }


def _load_plan(path: str | Path) -> dict[str, Any]:
    plan = _read_json(path)
    if not isinstance(plan, dict):
        raise TypeError("frozen plan must be a JSON object")
    return plan


def _verify_frozen(
    plan_doc: Mapping[str, Any],
    *,
    manifest_sha256: str,
    manifest_canonical_sha256: str,
    seed: int,
) -> dict[str, Any]:
    result = experiment_plan.verify_plan_document(plan_doc)
    if manifest_sha256 != plan_doc["manifest"]["sha256"]:
        raise ValueError("--manifest-sha256 differs from the frozen plan")
    if manifest_canonical_sha256 != plan_doc["manifest"]["canonical_sha256"]:
        raise ValueError("--manifest-canonical-sha256 differs from the frozen plan")
    if seed != plan_doc["seed"]:
        raise ValueError("--seed differs from the frozen plan")
    return result


def _child_command(
    script: Path,
    command: str,
    *,
    plan_path: Path,
    out: Path,
    manifest_sha256: str,
    manifest_canonical_sha256: str,
    seed: int,
    deadline_utc: str,
    steps: int | None = None,
    arm: str | None = None,
) -> list[str]:
    args = [
        sys.executable,
        str(script),
        command,
        "--plan",
        str(plan_path),
        "--out",
        str(out),
        "--manifest-sha256",
        manifest_sha256,
        "--manifest-canonical-sha256",
        manifest_canonical_sha256,
        "--seed",
        str(seed),
        "--deadline-utc",
        deadline_utc,
        "--execute",
    ]
    if steps is not None:
        args.extend(["--steps", str(steps)])
    if arm is not None:
        args.extend(["--arm", arm])
    return args


def run_children(
    children: Sequence[Mapping[str, Any]],
    *,
    log_dir: str | Path,
    runner: Callable[..., Any] = subprocess.run,
    timeout_seconds: float | None = None,
    deadline_utc: str | None = None,
    clock: Callable[[], datetime] = _utcnow,
) -> list[dict[str, Any]]:
    """Run each child at most once; stop at the first failure.

    A child is accepted only when it exits zero and its declared result JSON has
    ``status == 'completed'``.  There is no retry or restart path.  When
    ``deadline_utc`` is supplied, the time remaining until that same absolute
    deadline is recomputed immediately before each child, so time spent by
    earlier children is charged to later ones.  A supplied ``timeout_seconds``
    can only shorten that remaining time.  The default runner uses ``Popen`` so
    a durable timeout record is written before the child is killed.  Native
    kernels are not hard-interrupted, and a killed child may not persist its own
    record.
    """
    logs = Path(log_dir)
    logs.mkdir(parents=True, exist_ok=True)
    deadline_moment = None if deadline_utc is None else _deadline_moment(deadline_utc)
    results: list[dict[str, Any]] = []
    for child in children:
        name = str(child["name"])
        log_path = logs / f"{name}.log"
        timeout_path = logs / f"{name}.timeout.json"
        remaining: float | None = None
        if deadline_moment is not None:
            remaining = _seconds_remaining(deadline_moment, clock=clock)
        if timeout_seconds is not None:
            timeout_override = float(timeout_seconds)
            # An explicit override can only shorten the absolute deadline.
            remaining = (
                timeout_override
                if remaining is None
                else min(timeout_override, remaining)
            )
        if remaining is not None and remaining <= 0.0:
            record = _timeout_record(
                name=name,
                command=child["command"],
                log_path=log_path,
                timeout_seconds=0.0,
                deadline_utc=deadline_utc,
                child_spawned=False,
                child_killed=False,
                record_written_before_kill=None,
            )
            _write_json_once(timeout_path, record)
            results.append(
                {
                    "name": name,
                    "command": list(child["command"]),
                    "returncode": None,
                    "log": str(log_path.resolve()),
                    "result_path": str(Path(child["result_path"]).resolve()),
                    "status": "timeout",
                    "timeout_record": str(timeout_path.resolve()),
                    "timeout_record_persisted": True,
                    "timeout_record_error": None,
                }
            )
            break
        if log_path.exists() or log_path.is_symlink():
            raise FileExistsError(f"refusing to reuse child log {log_path}")
        timeout_record: dict[str, Any] | None = None
        timed_out_returncode: int | None = None
        completed = None
        try:
            with log_path.open("xb") as log:
                if runner is subprocess.run:
                    process = subprocess.Popen(
                        list(child["command"]),
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        shell=False,
                    )
                    try:
                        process.communicate(timeout=remaining)
                    except subprocess.TimeoutExpired:
                        timeout_record = _timeout_record(
                            name=name,
                            command=child["command"],
                            log_path=log_path,
                            timeout_seconds=float(remaining),
                            deadline_utc=deadline_utc,
                            child_spawned=True,
                            child_killed=True,
                            record_written_before_kill=True,
                        )
                        # Persist before killing so the timeout is never silent.
                        persistence_error = None
                        try:
                            _write_json_once(timeout_path, timeout_record)
                        except OSError as error:
                            persistence_error = f"{type(error).__name__}: {error}"
                        finally:
                            process.kill()
                            process.communicate()
                        timed_out_returncode = process.returncode
                        if persistence_error is not None:
                            timeout_record["persistence_error"] = persistence_error
                            timeout_record["lifecycle"][
                                "record_written_before_kill"
                            ] = False
                    except BaseException:
                        # Never leave a live child behind on parent interruption.
                        process.kill()
                        process.communicate()
                        raise
                    else:
                        completed = subprocess.CompletedProcess(
                            list(child["command"]), process.returncode
                        )
                else:
                    kwargs: dict[str, Any] = {
                        "stdout": log,
                        "stderr": subprocess.STDOUT,
                        "shell": False,
                    }
                    if remaining is not None:
                        kwargs["timeout"] = remaining
                    completed = runner(list(child["command"]), **kwargs)
        except subprocess.TimeoutExpired:
            timeout_record = _timeout_record(
                name=name,
                command=child["command"],
                log_path=log_path,
                timeout_seconds=float(remaining if remaining is not None else 0.0),
                deadline_utc=deadline_utc,
                child_spawned=None,
                child_killed=False,
                record_written_before_kill=None,
            )
            try:
                _write_json_once(timeout_path, timeout_record)
            except OSError as error:
                timeout_record["persistence_error"] = (
                    f"{type(error).__name__}: {error}"
                )
        except OSError as error:
            results.append(
                {
                    "name": name,
                    "command": list(child["command"]),
                    "returncode": None,
                    "log": str(log_path.resolve()),
                    "result_path": str(Path(child["result_path"]).resolve()),
                    "status": "spawn-failed",
                    "error": f"{type(error).__name__}: {error}",
                }
            )
            break
        if timeout_record is not None:
            results.append(
                {
                    "name": name,
                    "command": list(child["command"]),
                    "returncode": timed_out_returncode,
                    "log": str(log_path.resolve()),
                    "result_path": str(Path(child["result_path"]).resolve()),
                    "status": "timeout",
                    "timeout_record": str(timeout_path.resolve()),
                    "timeout_record_persisted": (
                        "persistence_error" not in timeout_record
                    ),
                    "timeout_record_error": timeout_record.get("persistence_error"),
                }
            )
            break
        assert completed is not None
        entry = {
            "name": name,
            "command": list(child["command"]),
            "returncode": int(completed.returncode),
            "log": str(log_path.resolve()),
            "result_path": str(Path(child["result_path"]).resolve()),
        }
        if completed.returncode != 0:
            entry["status"] = "failed"
            results.append(entry)
            break
        result_path = Path(child["result_path"])
        if not result_path.is_file():
            entry["status"] = "missing-result"
            results.append(entry)
            break
        try:
            payload = _read_json(result_path)
        except (OSError, json.JSONDecodeError) as error:
            entry["status"] = "invalid-result"
            entry["error"] = f"{type(error).__name__}: {error}"
            results.append(entry)
            break
        entry["status"] = payload.get("status") if isinstance(payload, dict) else "invalid-result"
        if isinstance(payload, dict):
            entry["result_sha256"] = experiment_plan._sha256_file(result_path)
        results.append(entry)
        if entry["status"] != "completed":
            break
    return results


def _load_if_exists(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    payload = _read_json(path)
    return payload if isinstance(payload, dict) else None


def compare_arm_artifacts(
    off: str | Path,
    on: str | Path,
    preflight: str | Path,
    *,
    steps: int,
    checkpoint_steps: Sequence[int],
    expected_author_state_sha256: str | None = None,
    expected_pcm_head_sha256: str | None = None,
) -> dict[str, Any]:
    """Compare matched bindings, optimizer/scheduler and checkpoint completeness."""
    off_path, on_path, preflight_path = Path(off), Path(on), Path(preflight)
    checks: dict[str, bool] = {}
    mismatches: list[str] = []

    def require(name: str, condition: bool) -> None:
        checks[name] = bool(condition)
        if not condition:
            mismatches.append(name)

    off_recipe = _load_if_exists(off_path / "recipe.json")
    on_recipe = _load_if_exists(on_path / "recipe.json")
    off_summary = _load_if_exists(off_path / "summary.json")
    on_summary = _load_if_exists(on_path / "summary.json")
    preflight_record = _load_if_exists(preflight_path / "preflight.json")
    require("off-recipe-present", off_recipe is not None)
    require("on-recipe-present", on_recipe is not None)
    require("off-summary-present", off_summary is not None)
    require("on-summary-present", on_summary is not None)
    require("preflight-present", preflight_record is not None)
    if None in (off_recipe, on_recipe, off_summary, on_summary, preflight_record):
        return {
            "schema": SCHEMA_COMPARISON,
            "status": "mismatched",
            "checks": checks,
            "mismatches": mismatches,
        }

    assert off_recipe is not None and on_recipe is not None
    assert off_summary is not None and on_summary is not None
    assert preflight_record is not None

    require("off-status-completed", off_summary.get("status") == "completed")
    require("on-status-completed", on_summary.get("status") == "completed")
    require("off-updates", off_summary.get("optimizer_steps") == steps)
    require("on-updates", on_summary.get("optimizer_steps") == steps)
    require("off-zero-bank", off_summary.get("bank_updates") == 0)
    require("on-zero-bank", on_summary.get("bank_updates") == 0)
    require("off-no-failure-file", not (off_path / "failure.json").exists())
    require("on-no-failure-file", not (on_path / "failure.json").exists())
    off_integrity = _load_if_exists(off_path / "source-integrity.json")
    on_integrity = _load_if_exists(on_path / "source-integrity.json")
    require(
        "off-source-integrity",
        isinstance(off_integrity, dict)
        and off_integrity.get("sources_unchanged") is True
        and off_integrity.get("upstream_unchanged") is True,
    )
    require(
        "on-source-integrity",
        isinstance(on_integrity, dict)
        and on_integrity.get("sources_unchanged") is True
        and on_integrity.get("upstream_unchanged") is True,
    )
    require("off-pcm-disabled", off_recipe.get("pcm_enabled") is False)
    require("on-pcm-enabled", on_recipe.get("pcm_enabled") is True)
    require("off-crr-off", off_recipe.get("crr_enabled", False) is False)
    require("on-crr-off", on_recipe.get("crr_enabled", False) is False)
    require("off-dice-off", off_recipe.get("dice_enabled", False) is False)
    require("on-dice-off", on_recipe.get("dice_enabled", False) is False)
    require("off-no-augmentation", off_recipe.get("augmentation") is False)
    require("on-no-augmentation", on_recipe.get("augmentation") is False)
    require("off-seed", off_recipe.get("seed") == 1234)
    require("on-seed", on_recipe.get("seed") == 1234)

    require(
        "matched-episode-order",
        off_recipe.get("episode_bindings_sha256") == on_recipe.get("episode_bindings_sha256"),
    )
    require(
        "matched-episode-count",
        len(off_recipe.get("episode_bindings", [])) == steps
        and len(on_recipe.get("episode_bindings", [])) == steps,
    )
    require("matched-manifest", off_recipe.get("manifest") == on_recipe.get("manifest"))

    def same_base_optimizer(left, right):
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
        same_base_optimizer(off_recipe.get("optimizer", {}), on_recipe.get("optimizer", {})),
    )
    require("matched-scheduler", off_recipe.get("scheduler") == on_recipe.get("scheduler"))
    require("matched-source", off_recipe.get("source_sha256") == on_recipe.get("source_sha256"))
    require("matched-protocol", off_recipe.get("protocol_sha256") == on_recipe.get("protocol_sha256"))
    off_initial = off_recipe.get("initial_state", {})
    on_initial = on_recipe.get("initial_state", {})
    require(
        "matched-author-initial-state",
        off_initial.get("author_state_sha256") == on_initial.get("author_state_sha256"),
    )
    require("off-no-pcm-state", off_initial.get("pcm_state_sha256") is None)
    require("on-has-pcm-state", on_initial.get("pcm_state_sha256") is not None)
    if expected_author_state_sha256 is not None:
        require(
            "probe-author-initial-state",
            off_initial.get("author_state_sha256") == expected_author_state_sha256
            and on_initial.get("author_state_sha256") == expected_author_state_sha256,
        )
    if expected_pcm_head_sha256 is not None:
        require("off-no-pcm-head", off_initial.get("pcm_head_sha256") is None)
        require(
            "probe-pcm-head-initial-state",
            on_initial.get("pcm_head_sha256") == expected_pcm_head_sha256,
        )
    require(
        "matched-teacher",
        off_recipe.get("teacher_state_sha256") == on_recipe.get("teacher_state_sha256"),
    )
    require(
        "preflight-pcm-head-matches-on",
        preflight_record.get("initial_state", {}).get("pcm_state_sha256")
        == on_initial.get("pcm_state_sha256"),
    )
    require(
        "preflight-author-matches-on",
        preflight_record.get("initial_state", {}).get("author_state_sha256")
        == on_initial.get("author_state_sha256"),
    )
    require("preflight-status", preflight_record.get("status") == "completed")
    require("preflight-no-failure-file", not (preflight_path / "failure.json").exists())
    require("preflight-zero-optimizer", preflight_record.get("counts", {}).get("optimizer_updates") == 0)
    require("preflight-zero-bank", preflight_record.get("counts", {}).get("bank_updates") == 0)
    require(
        "preflight-training-budget-unconsumed",
        preflight_record.get("assertions", {}).get("training_budget_consumed") == 0,
    )
    require(
        "preflight-precision-policy",
        preflight_record.get("precision_policy") is not None,
    )
    require("on-precision-policy", on_recipe.get("precision_policy") is not None)

    for arm_name, directory in (("off", off_path), ("on", on_path)):
        for value in checkpoint_steps:
            checkpoint_path = directory / "checkpoints" / f"step-{int(value):04d}.pt"
            sidecar_path = directory / "checkpoints" / f"step-{int(value):04d}.json"
            require(f"{arm_name}-step-{value}-checkpoint-file", checkpoint_path.is_file())
            sidecar = _load_if_exists(sidecar_path)
            require(f"{arm_name}-step-{value}-sidecar", sidecar is not None)
            if sidecar is not None:
                require(
                    f"{arm_name}-step-{value}-arm",
                    sidecar.get("arm") == arm_name,
                )
                require(
                    f"{arm_name}-step-{value}-step",
                    sidecar.get("step") == int(value),
                )
                if arm_name == "off":
                    require(
                        f"{arm_name}-step-{value}-no-pcm",
                        sidecar.get("pcm_state_sha256") is None,
                    )
                else:
                    require(
                        f"{arm_name}-step-{value}-has-pcm",
                        sidecar.get("pcm_state_sha256") is not None,
                    )
    return {
        "schema": SCHEMA_COMPARISON,
        "status": "matched" if not mismatches else "mismatched",
        "checks": checks,
        "mismatches": mismatches,
        "steps": steps,
        "checkpoint_steps": list(checkpoint_steps),
        "heldout_data": False,
        "evaluation_started": False,
    }


def _execution_plan(
    *,
    plan_doc: Mapping[str, Any],
    command: str,
    out: str,
    arm: str | None = None,
) -> dict[str, Any]:
    return {
        "status": "plan-only",
        "command": command,
        "execute_required": True,
        "out": str(Path(out).resolve()),
        "arm": arm,
        "plan_sha256": plan_doc["plan_sha256"],
        "source_sha256": plan_doc["source_sha256"],
        "manifest_sha256": plan_doc["manifest"]["sha256"],
        "manifest_canonical_sha256": plan_doc["manifest"]["canonical_sha256"],
        "seed": plan_doc["seed"],
        "steps": plan_doc["steps"],
        "checkpoint_steps": plan_doc["checkpoint_steps"],
        "preflight_episode_index": plan_doc["preflight"]["episode_index"],
        "evaluation_started": False,
    }


def _run_all(args: argparse.Namespace) -> int:
    try:
        plan_doc = _load_plan(args.plan)
        verified = _verify_frozen(
            plan_doc,
            manifest_sha256=args.manifest_sha256,
            manifest_canonical_sha256=args.manifest_canonical_sha256,
            seed=args.seed,
        )
        if args.execute:
            if (
                isinstance(args.steps, bool)
                or not isinstance(args.steps, int)
                or args.steps != plan_doc["steps"]
            ):
                raise ValueError("requested update budget differs from the frozen plan")
            validate_deadline_utc(args.deadline_utc)
    except Exception as error:  # noqa: BLE001 - pre-output failure is recorded on stderr
        _prevalidation_failure(command="all", out=args.out, error=error)
        return 1
    if not args.execute:
        print(
            json.dumps(
                {
                    **_execution_plan(
                        plan_doc=plan_doc, command="all", out=args.out
                    ),
                    "verified": verified,
                    "children": ["preflight", "off", "on"],
                    "retry": "none",
                    "resume": "none",
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0
    root = Path(args.out)
    if root.exists() or root.is_symlink():
        raise FileExistsError(f"refusing to reuse parent output directory {root}")
    root.mkdir(parents=True, exist_ok=False)
    try:
        return _run_all_owned(args, plan_doc, root)
    except BaseException as error:
        with contextlib.suppress(Exception):
            _write_json_once(
                root / "parent-failure.json",
                {
                    "schema": "pmcr-paired-gt-parent-failure-v1",
                    "status": "failed",
                    "phase": "post-output",
                    "output_created": True,
                    "out": str(root.resolve()),
                    "error": {
                        "type": type(error).__name__,
                        "message": str(error),
                    },
                    "error_is_fatal": True,
                    "retry_performed": False,
                    "resume_supported": False,
                    "evaluation_started": False,
                    "heldout_data": False,
                },
            )
        if isinstance(error, Exception):
            return 1
        raise


def _run_all_owned(
    args: argparse.Namespace,
    plan_doc: Mapping[str, Any],
    root: Path,
) -> int:
    plan_path = root / "plan.json"
    experiment_plan.write_plan_exclusive(plan_path, plan_doc)
    logs = root / "logs"
    logs.mkdir(parents=True, exist_ok=False)
    script = Path(__file__).resolve()
    children = [
        {
            "name": "preflight",
            "command": _child_command(
                script,
                "preflight",
                plan_path=plan_path,
                out=root / "preflight",
                manifest_sha256=args.manifest_sha256,
                manifest_canonical_sha256=args.manifest_canonical_sha256,
                seed=args.seed,
                deadline_utc=args.deadline_utc,
            ),
            "result_path": root / "preflight" / "preflight.json",
        },
        {
            "name": "off",
            "command": _child_command(
                script,
                "arm",
                plan_path=plan_path,
                out=root / "off",
                manifest_sha256=args.manifest_sha256,
                manifest_canonical_sha256=args.manifest_canonical_sha256,
                seed=args.seed,
                deadline_utc=args.deadline_utc,
                steps=args.steps,
                arm="off",
            ),
            "result_path": root / "off" / "summary.json",
        },
        {
            "name": "on",
            "command": _child_command(
                script,
                "arm",
                plan_path=plan_path,
                out=root / "on",
                manifest_sha256=args.manifest_sha256,
                manifest_canonical_sha256=args.manifest_canonical_sha256,
                seed=args.seed,
                deadline_utc=args.deadline_utc,
                steps=args.steps,
                arm="on",
            ),
            "result_path": root / "on" / "summary.json",
        },
    ]
    parent_plan = {
        "schema": "pmcr-paired-gt-parent-plan-v1",
        "plan_sha256": plan_doc["plan_sha256"],
        "source_sha256": plan_doc["source_sha256"],
        "protocol_sha256": plan_doc["protocol_sha256"],
        "manifest": plan_doc["manifest"],
        "teacher": plan_doc["teacher"],
        "coco": plan_doc["coco"],
        "initialization": plan_doc["initialization"],
        "preflight_episode": plan_doc["preflight"]["episode"],
        "checkpoint_steps": list(plan_doc["checkpoint_steps"]),
        "steps": args.steps,
        "seed": args.seed,
        "deadline_utc": args.deadline_utc,
        "children": children,
        "retry": "none",
        "resume": "none",
        "evaluation_started": False,
        "heldout_data": False,
    }
    _write_json_exclusive(root / "parent-plan.json", parent_plan)
    results = run_children(children, log_dir=logs, deadline_utc=args.deadline_utc)
    completed_all = len(results) == len(children) and all(
        result["status"] == "completed" for result in results
    )
    comparison = None
    if completed_all:
        try:
            comparison = compare_arm_artifacts(
                root / "off",
                root / "on",
                root / "preflight",
                steps=args.steps,
                checkpoint_steps=plan_doc["checkpoint_steps"],
                expected_author_state_sha256=plan_doc["initialization"].get(
                    "probe_author_state_sha256"
                ),
                expected_pcm_head_sha256=plan_doc["initialization"].get(
                    "probe_pcm_head_sha256"
                ),
            )
        except Exception as error:  # noqa: BLE001 - parent must preserve a mismatch record
            comparison = {
                "schema": SCHEMA_COMPARISON,
                "status": "mismatched",
                "checks": {},
                "mismatches": ["comparison-error"],
                "error": f"{type(error).__name__}: {error}",
                "heldout_data": False,
                "evaluation_started": False,
            }
        _write_json_exclusive(root / "comparison.json", comparison)
    summary = {
        "schema": SCHEMA_PARENT,
        "status": "completed" if completed_all and comparison and comparison["status"] == "matched" else "failed",
        "plan_sha256": plan_doc["plan_sha256"],
        "source_sha256": plan_doc["source_sha256"],
        "protocol_sha256": plan_doc["protocol_sha256"],
        "manifest": plan_doc["manifest"],
        "teacher": plan_doc["teacher"],
        "coco": plan_doc["coco"],
        "initialization": plan_doc["initialization"],
        "checkpoint_steps": list(plan_doc["checkpoint_steps"]),
        "steps": args.steps,
        "seed": args.seed,
        "deadline_utc": args.deadline_utc,
        "deadline_enforcement": (
            "point-in-time guard checks; a best-effort main-thread SIGALRM around "
            "each arm's training loop (not model construction, and the separately "
            "owned preflight adds no such alarm here); and a parent per-child "
            "timeout derived from the deadline; native kernels are not "
            "hard-interrupted and a killed child may not persist its own record"
        ),
        "prevalidation": {
            "status": "passed",
            "output_created": True,
            "plan_invalid_before_output": False,
        },
        "children": results,
        "comparison": comparison,
        "stopped_after": None if completed_all else (results[-1]["name"] if results else "none"),
        "retry_performed": False,
        "resume_supported": False,
        "evaluation_started": False,
        "heldout_data": False,
    }
    _write_json_exclusive(root / "parent-summary.json", summary)
    return 0 if summary["status"] == "completed" else 1


def _run_single(args: argparse.Namespace, command: str) -> int:
    try:
        plan_doc = _load_plan(args.plan)
        verified = _verify_frozen(
            plan_doc,
            manifest_sha256=args.manifest_sha256,
            manifest_canonical_sha256=args.manifest_canonical_sha256,
            seed=args.seed,
        )
        if command == "arm":
            if args.arm not in ("off", "on"):
                raise ValueError("--arm must be 'off' or 'on'")
            if args.steps != plan_doc["steps"]:
                raise ValueError("requested update budget differs from the frozen plan")
        if args.execute:
            validate_deadline_utc(args.deadline_utc)
    except Exception as error:  # noqa: BLE001 - pre-output failure is recorded on stderr
        _prevalidation_failure(command=command, out=args.out, error=error)
        return 1
    if not args.execute:
        print(
            json.dumps(
                {
                    **_execution_plan(
                        plan_doc=plan_doc,
                        command=command,
                        out=args.out,
                        arm=getattr(args, "arm", None),
                    ),
                    "verified": verified,
                    "retry": "none",
                    "resume": "none",
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0
    if command == "preflight":
        from preflight import execute_preflight

        record = execute_preflight(
            plan_doc,
            args.out,
            deadline_utc=args.deadline_utc,
            manifest_sha256=args.manifest_sha256,
            manifest_canonical_sha256=args.manifest_canonical_sha256,
            seed=args.seed,
        )
        print(json.dumps({"status": record["status"], "out": str(Path(args.out).resolve())}, indent=2))
        return 0 if record["status"] == "completed" else 1
    from training import execute_arm

    summary = execute_arm(
        plan_doc,
        args.arm,
        args.out,
        deadline_utc=args.deadline_utc,
        manifest_sha256=args.manifest_sha256,
        manifest_canonical_sha256=args.manifest_canonical_sha256,
        steps=args.steps,
        seed=args.seed,
    )
    print(json.dumps({"status": summary["status"], "out": str(Path(args.out).resolve())}, indent=2))
    return 0 if summary["status"] == "completed" else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command")
    plan_cmd = commands.add_parser("plan", help="Build and print the frozen plan; no execution")
    plan_cmd.add_argument("--out")
    plan_cmd.add_argument("--skip-archive-hash", action="store_true")
    verify_cmd = commands.add_parser("verify", help="Verify a frozen plan against live bytes")
    verify_cmd.add_argument("--plan", required=True)

    def common(subparser: argparse.ArgumentParser) -> None:
        subparser.add_argument("--plan", required=True)
        subparser.add_argument("--out", required=True)
        subparser.add_argument("--manifest-sha256", required=True)
        subparser.add_argument("--manifest-canonical-sha256", required=True)
        subparser.add_argument("--seed", required=True, type=int)
        subparser.add_argument("--deadline-utc", required=True)
        subparser.add_argument("--execute", action="store_true")

    preflight_cmd = commands.add_parser("preflight", help="Zero-update episode-54 preflight")
    common(preflight_cmd)
    arm_cmd = commands.add_parser("arm", help="Train exactly one arm")
    common(arm_cmd)
    arm_cmd.add_argument("--arm", required=True, choices=("off", "on"))
    arm_cmd.add_argument("--steps", required=True, type=int)
    all_cmd = commands.add_parser("all", help="Run preflight, off and on in separate processes")
    common(all_cmd)
    all_cmd.add_argument("--steps", required=True, type=int)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command in (None, "plan"):
        return experiment_plan.main(
            ["plan"]
            + (["--out", args.out] if getattr(args, "out", None) else [])
            + (["--skip-archive-hash"] if getattr(args, "skip_archive_hash", False) else [])
        )
    if args.command == "verify":
        plan_doc = _load_plan(args.plan)
        result = experiment_plan.verify_plan_document(plan_doc)
        print(json.dumps({"status": "verified", **result}, indent=2, sort_keys=True))
        return 0
    if args.command == "preflight":
        return _run_single(args, "preflight")
    if args.command == "arm":
        return _run_single(args, "arm")
    if args.command == "all":
        return _run_all(args)
    parser.error("unknown command")


if __name__ == "__main__":
    raise SystemExit(main())
