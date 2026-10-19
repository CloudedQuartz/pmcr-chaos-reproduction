"""Single-use strict full-model replay plus matched 94-update pilots.

Launch root must contain only this source, CPU test files, and the immutable
``contract.json``/``ledger.json`` pair supplied by the independent audit.  The
contract pins the ledger, the baseline replay certificate, and these sources;
the ledger declares every prior root (hash-audited) and count-only proof paths.
Nothing here queries or trains an accelerator: preflight is CPU-only and stops
before device resolution if the conservative byte forecast cannot fit.
"""
from __future__ import annotations

import copy
import ctypes
import gc
import hashlib
import json
import math
import os
import runpy
import shutil
import signal
import sys
import tempfile
import time
import types
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
PARENT = ROOT.parent
REPO = ROOT.parents[2]
sys.path.insert(0, str(REPO))
from pmcr.reproduction.execution import COMPOSITE_CE, STRICT_EXECUTION_POLICY, execution_policy_metadata
from pmcr.reproduction.losses import _categorical_cross_entropy
V1_PATH = PARENT / "experimental-clip1-pilot-v1" / "run.py"
V2_PATH = PARENT / "diagnostic-deterministic-replay-xpu-v2" / "run.py"
V3_PATH = PARENT / "experimental-clip1-pilot-v3" / "run.py"
V3_DIAG = PARENT / "experimental-clip1-pilot-v3" / "diagnostics.py"
CERT_REPORT = PARENT / "diagnostic-deterministic-replay-xpu-v2" / "deterministic_replay_report.json"
CERT_PINS = PARENT / "deterministic-execution-proposal-v1" / "source-after.json"
CERT_PINS_SHA = "cd25deed032668557666ef45fac46a9809298a078b9625b428aef1c11be8bcd6"
PREREG = PARENT / "continuation-contract-v6.json"
PILOT_STEPS = 94          # review: 96, not the historical 100
REPLAY_STEPS = 100
SNAPSHOT_RESERVE = 400 * 1024**2
REPORT_RESERVE = 16 * 1024**2
LOG_HEADROOM = 8 * 1024**2
FUTURE_CHECKPOINTS = 5
PRIOR_UPDATES = 20
MAX_UPDATES = 196
MAX_BYTES = 4 * 1024**3
TOTAL_SECONDS = 1800
PHASE_SECONDS = 1250
CERT_KIND = "fresh-versioned-strict-composite-ce-baseline-replay-v2"
CERT_STATUS = "passed_tested_deterministic_baseline_replay"
CERT_CHECKS = {"immediate_reload_exact": True,
               "initial_model_optimizer_scheduler_rng_modes_inputs_exact": True,
               "next_episode_identity_exact": True,
               "pre_serialization_trajectory_matches_original_tolerances": True,
               "strict_final_model_optimizer_scheduler_rng_replay": True}
CERT_INTEGRITY = {"execution_flags_restored": True, "no_held_reads": True,
                  "optimizer_cap": True, "source_and_prior_failures_unchanged": True,
                  "training_data_unchanged": True}
CERT_ELAPSED = 54.096585905999746
CERT_MAX_BYTES = 1288490188
EXPECTED_LIMITS = {
    "maximum_physical_optimizer_updates": 216, "maximum_new_phase_updates": MAX_UPDATES,
    "maximum_aggregate_artifact_bytes": MAX_BYTES, "maximum_total_seconds": TOTAL_SECONDS,
    "new_phase_seconds": PHASE_SECONDS, "report_reserve_bytes": REPORT_RESERVE,
    "snapshot_reserve_bytes": SNAPSHOT_RESERVE, "log_headroom_bytes": LOG_HEADROOM,
    "future_checkpoints": FUTURE_CHECKPOINTS, "prior_updates": PRIOR_UPDATES,
}

# Frozen reviewed helpers; only the clone below rebinds ablation_loss.
V2 = runpy.run_path(str(V2_PATH), run_name="v6_reuse_strict_baseline")
D = V2["D"]
BaseBudget, BudgetStop, GateFailure = D["Budget"], D["BudgetStop"], D["GateFailure"]
cpu_copy, extra_state = V2["cpu_copy"], V2["extra_state"]
strict_replay_fields = V2["strict_replay_fields"]
SSL_SHA, MANIFEST_SHA = D["SSL_SHA"], D["MANIFEST_SHA"]
_GATE_FAILURES = [GateFailure]
_V3 = None
_V3_SHAS: dict[str, str] = {}


def _sha(path):
    return D["_sha256_file"](Path(path))


def _load_v3():
    global _V3
    if _V3 is not None:
        return _V3
    if set(_V3_SHAS) != {"run", "diagnostics"}:
        raise RuntimeError("v3 run/diagnostics pins were not loaded")
    if _sha(V3_PATH) != _V3_SHAS["run"] or _sha(V3_DIAG) != _V3_SHAS["diagnostics"]:
        raise RuntimeError("v3 run/diagnostics source changed before load")
    saved_path = list(sys.path)
    saved_diag = sys.modules.pop("diagnostics", None)
    try:
        module = runpy.run_path(str(V3_PATH), run_name="reused_v3_readonly")
        loaded = sys.modules.get("diagnostics")
        loaded_path = getattr(loaded, "__file__", None)
        if not isinstance(loaded_path, str) or Path(loaded_path).resolve() != V3_DIAG:
            raise RuntimeError("v3 bare 'diagnostics' import resolved outside the pinned file")
        if _sha(V3_DIAG) != _V3_SHAS["diagnostics"]:
            raise RuntimeError("v3 diagnostics changed during load")
    finally:
        sys.path[:] = saved_path
        sys.modules.pop("diagnostics", None)
        if saved_diag is not None:
            sys.modules["diagnostics"] = saved_diag
    _V3 = module
    _GATE_FAILURES.append(module["GateFailure"])
    return module


def clone_with_ablation(function, controller, prior_ablation):
    """Clone globals, override only ablation_loss, and keep the prior f-CE."""
    def strict_ablation_loss(outputs, target, **kwargs):
        controller._require_execution()
        kwargs["ce_implementation"] = COMPOSITE_CE
        return prior_ablation(outputs, target, **kwargs)

    namespace = dict(function.__globals__)
    namespace["ablation_loss"] = strict_ablation_loss
    clone = types.FunctionType(function.__code__, namespace, function.__name__,
                               function.__defaults__, function.__closure__)
    clone.__kwdefaults__ = None if function.__kwdefaults__ is None else dict(function.__kwdefaults__)
    clone.__dict__.update(function.__dict__)
    return clone


def strict_diagnostic_metrics(logits, target):
    """Execute the original metric expressions, replacing only their CE kernel."""
    prior = D["diag"].foreground_metrics
    namespace = dict(prior.__globals__)
    functional = types.SimpleNamespace(**vars(namespace["F"]))
    functional.cross_entropy = lambda values, labels: _categorical_cross_entropy(
        values, labels, COMPOSITE_CE)
    namespace["F"] = functional
    clone = types.FunctionType(prior.__code__, namespace, prior.__name__,
                               prior.__defaults__, prior.__closure__)
    return clone(logits, target)


def strict_readonly(controller, spec, budget, *, decomposition=False, gradients=True):
    prior = _load_v3()["readonly_episode"]
    clone = clone_with_ablation(prior, controller, prior.__globals__["ablation_loss"])
    diagnostic = types.SimpleNamespace(**vars(prior.__globals__["diag"]))
    diagnostic.foreground_metrics = strict_diagnostic_metrics
    clone.__globals__["diag"] = diagnostic
    return clone(controller, spec, budget, decomposition=decomposition, gradients=gradients)


def _bytes(value):
    if isinstance(value, torch.Tensor):
        flat = value.detach().cpu().contiguous()
        try:
            return flat.numpy().tobytes()
        except (TypeError, RuntimeError):
            return flat.view(torch.uint8).numpy().tobytes()
    if isinstance(value, np.ndarray):
        return value.tobytes()
    return None


def _canonical(value):
    raw = _bytes(value)
    if raw is not None:
        return {"dtype": str(value.dtype), "shape": list(value.shape),
                "sha256": hashlib.sha256(raw).hexdigest()}
    if isinstance(value, dict):
        return {str(key): _canonical(value[key]) for key in sorted(value, key=str)}
    if isinstance(value, (list, tuple)):
        return [_canonical(item) for item in value]
    if isinstance(value, np.generic):
        return _canonical(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("payload contains a non-finite float")
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    raise TypeError(f"unsupported payload value {type(value).__name__}")


def payload_digest(payload):
    copied = cpu_copy(payload)
    data = json.dumps(_canonical(copied), sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def initial_identifiers(controller):
    payload = cpu_copy(controller._checkpoint_payload())
    extra = extra_state(controller)
    return {
        "full_initial_state_digest": payload_digest(payload),
        "config": copy.deepcopy(payload["config"]),
        "source": copy.deepcopy(payload["source"]),
        "protocol": copy.deepcopy(payload["protocol"]),
        "model_recipe": copy.deepcopy(payload["model_recipe"]),
        "rng_sha256": payload_digest(payload["rng"]),
        "sampler_rng_sha256": payload_digest(payload["sampler_rng"]),
        "modes_sha256": payload_digest(extra["modes"]),
        "trainability_sha256": payload_digest(extra["trainability"]),
        "execution_policy": copy.deepcopy(payload.get("execution_policy")),
        "deterministic_algorithms": extra["deterministic_algorithms"],
        "warn_only": extra["warn_only"],
        "episode_hash": payload["episode_hash"],
        "next_episode_identity": D["next_episode_identity"](controller),
    }


def _walk_files(path):
    path = Path(path)
    if path.is_symlink():
        raise ValueError(f"ledger path is a symlink: {path}")
    if not path.exists():
        raise FileNotFoundError(f"ledger path is missing: {path}")
    if path.is_file():
        yield path
        return
    if not path.is_dir():
        raise ValueError(f"unsupported ledger path: {path}")
    for directory, dirnames, filenames in os.walk(path, followlinks=False):
        for name in dirnames:
            if Path(directory, name).is_symlink():
                raise ValueError(f"ledger tree contains a symlink: {directory}/{name}")
        for name in filenames:
            file = Path(directory, name)
            if file.is_symlink():
                raise ValueError(f"ledger tree contains a symlink: {file}")
            yield file


def _role_paths(ledger):
    roles = {"prior": [], "current": [ledger["current"]["path"]],
             "temp": [entry["path"] for entry in ledger.get("temp", [])],
             "cache": [entry["path"] for entry in ledger.get("cache", [])]}
    for entry in ledger.get("roots", []):
        if entry.get("role") != "prior":
            raise ValueError("ledger roots must all have role 'prior'")
        roles["prior"].append(entry["path"])
    return roles


def aggregate_breakdown(ledger):
    roles = _role_paths(ledger)
    seen = {}
    totals = {}
    for role, paths in roles.items():
        totals[role] = 0
        for path in paths:
            for file in _walk_files(path):
                resolved = file.resolve()
                if resolved in seen:
                    continue  # counted once even if a file is reachable from several roots
                seen[resolved] = role
                totals[role] += file.stat().st_size
    totals["new"] = totals["current"] + totals["temp"] + totals["cache"]
    totals["total"] = totals["prior"] + totals["new"]
    return totals


def _new_bytes(ledger):
    return aggregate_breakdown(ledger)["new"]


def normalise_ledger(raw, root, base=None):
    """Accept the audit ledger's relative artifact_paths/prior_artifact_paths schema.

    ``base`` is the directory the ledger's relative paths are anchored to.  Both
    prior (hash-audited) paths and new mutable paths are counted; dynamic re-walks
    happen at every budget boundary.
    """
    ledger = dict(raw)
    base = Path(base) if base is not None else Path(root).parent
    current = raw.get("current", str(root))
    if isinstance(current, dict):
        current = current["path"]
    current_path = Path(current)
    if not current_path.is_absolute():
        current_path = base / current_path
    ledger["current"] = {"path": str(current_path.resolve())}
    ledger["_base"] = str(Path(base).resolve())
    ledger["prior_report_pins"] = dict(raw.get("prior_report_pins") or {})
    prior_input = raw.get("prior_artifact_paths")
    prior_keys = {}
    if prior_input is not None:
        for item in prior_input:
            item = {"path": item} if isinstance(item, str) else dict(item)
            path = Path(item["path"])
            if not path.is_absolute():
                path = base / path
            prior_keys[str(path.resolve())] = item
    roots, temp, cache = [], [], []
    for item in raw.get("artifact_paths", []):
        item = {"path": item} if isinstance(item, str) else dict(item)
        path = Path(item["path"])
        if not path.is_absolute():
            path = base / path
        path = path.resolve()
        if path == current_path.resolve():
            continue
        role = item.get("role")
        is_prior = role == "prior" or str(path) in prior_keys or (prior_input is None and role is None)
        if role == "temp":
            temp.append({"path": str(path)})
        elif role == "cache":
            cache.append({"path": str(path)})
        elif is_prior:
            if str(path) not in {entry["path"] for entry in roots}:
                roots.append({"path": str(path), "role": "prior", "audit": "hash"})
        else:
            temp.append({"path": str(path)})
    for key in prior_keys:
        if key not in {entry["path"] for entry in roots}:
            roots.append({"path": key, "role": "prior", "audit": "hash"})
    ledger["roots"], ledger["temp"], ledger["cache"] = roots, temp, cache
    ledger.setdefault("prior_bytes", raw.get("prior_artifact_bytes"))
    ledger.setdefault("prior_updates", raw.get("prior_optimizer_calls"))
    ledger.setdefault("prior_runtime_seconds", raw.get("prior_seconds"))
    return ledger


def validate_ledger(ledger, root):
    if not isinstance(ledger.get("kind"), str) or not ledger["kind"]:
        raise ValueError("ledger kind differs")
    current = ledger.get("current")
    if not isinstance(current, dict) or Path(current.get("path", "")).resolve() != root.resolve():
        raise ValueError("ledger current path is not this launch root")
    roots = ledger.get("roots")
    if not isinstance(roots, list) or not roots:
        raise ValueError("ledger has no prior roots")
    for key in ("temp", "cache"):
        for entry in ledger.get(key, []):
            path = Path(entry["path"])
            if not path.is_absolute() or path.resolve() != path:
                raise ValueError(f"ledger {key} path is not canonical: {path}")
    attempted = ledger.get("prior_attempted_optimizer_calls", ledger.get("prior_updates"))
    completed = ledger.get("prior_completed_optimizer_calls", ledger.get("prior_updates"))
    if (attempted, completed) != (PRIOR_UPDATES, PRIOR_UPDATES):
        raise ValueError("ledger prior optimizer counts differ")
    ledger["prior_updates"] = attempted
    runtime = ledger.get("prior_elapsed_seconds", ledger.get("prior_runtime_seconds"))
    if not isinstance(runtime, (int, float)) or not math.isfinite(runtime) or runtime <= 0:
        raise ValueError("ledger prior runtime differs")
    if runtime + PHASE_SECONDS > TOTAL_SECONDS:
        raise ValueError("prior runtime plus new phase exceeds total time")
    ledger["prior_runtime_seconds"] = float(runtime)
    pins = dict(ledger.get("prior_report_pins") or {})
    reports = ledger.get("prior_reports")
    if reports is not None:
        if not isinstance(reports, list) or len(reports) < 7:
            raise ValueError("ledger prior_reports differs")
        total_attempted = total_completed = 0
        total_elapsed = 0.0
        for entry in reports:
            path = Path(entry["path"])
            if not path.is_absolute():
                path = Path(ledger.get("_base", Path(ledger["current"]["path"]).parent)) / path
            path = path.resolve()
            digest = entry.get("sha256")
            if path.is_symlink() or entry.get("status") is None or _sha(path) != digest:
                raise ValueError(f"ledger prior report pin differs: {path}")
            total_attempted += int(entry.get("attempted_optimizer_calls", 0))
            total_completed += int(entry.get("completed_optimizer_calls", 0))
            total_elapsed += float(entry.get("elapsed_seconds", 0.0))
            pins[str(path)] = digest
        if (total_attempted, total_completed) != (PRIOR_UPDATES, PRIOR_UPDATES):
            raise ValueError("ledger prior report optimizer counts differ")
        if not math.isclose(total_elapsed, runtime, abs_tol=1e-6):
            raise ValueError("ledger prior report elapsed times do not sum to prior seconds")
    checkpoints = ledger.get("existing_checkpoint_bytes") or ledger.get("existing_checkpoint_pins")
    sha_map = dict(ledger.get("existing_checkpoint_sha256") or {})
    if checkpoints is not None:
        if isinstance(checkpoints, dict):
            entries = []
            for path, value in checkpoints.items():
                if isinstance(value, dict):
                    entry = dict(value)
                elif isinstance(value, int):
                    entry = {"bytes": value}
                else:
                    entry = {"sha256": value}
                if "sha256" not in entry and path in sha_map:
                    entry["sha256"] = sha_map[path]
                entries.append({"path": path, **entry})
        else:
            entries = [dict(entry) for entry in checkpoints]
        if len(entries) != 6:
            raise ValueError("ledger must pin exactly six existing checkpoints")
        for entry in entries:
            path = Path(entry["path"])
            base = Path(ledger.get("_base", Path(ledger["current"]["path"]).parent))
            if not path.is_absolute():
                path = base / path
            path = path.resolve()
            digest = entry.get("sha256")
            size = entry.get("bytes", entry.get("size_bytes"))
            if path.is_symlink() or _sha(path) != digest or path.stat().st_size != size:
                raise ValueError(f"ledger existing checkpoint pin differs: {path}")
            pins[str(path)] = digest
    for path, digest in pins.items():
        pinned = Path(path)
        if not pinned.is_absolute() or pinned.is_symlink() or _sha(pinned) != digest:
            raise ValueError(f"ledger prior pin differs: {path}")
    ledger["prior_report_pins"] = pins
    measured = aggregate_breakdown(ledger)
    static_prior = ledger.get("prior_bytes")
    if static_prior is not None and measured["prior"] != static_prior:
        raise ValueError("ledger prior_bytes differs from measured prior files")
    ledger["prior_bytes"] = measured["prior"]
    current_aggregate = ledger.get("current_aggregate_bytes_at_preparation")
    if current_aggregate is not None and (current_aggregate < 0 or current_aggregate > MAX_BYTES):
        raise ValueError("ledger current aggregate bytes differ")
    future = ledger.get("future_reservation_bytes")
    if future is not None and future != FUTURE_CHECKPOINTS * SNAPSHOT_RESERVE + REPORT_RESERVE + LOG_HEADROOM:
        raise ValueError("ledger future reservation differs from checkpoint, report and log reserves")
    return measured


def validate_contract(contract, root):
    if contract.get("kind") != "clip1-pilot-v6-strict-launch-contract-v1":
        raise ValueError("contract kind differs")
    if Path(contract.get("experiment_root", "")).resolve() != root.resolve():
        raise ValueError("contract experiment_root differs")
    if contract.get("limits") != EXPECTED_LIMITS:
        raise ValueError("contract limits differ")
    ledger_spec = contract.get("ledger", {})
    ledger_path = Path(ledger_spec.get("path", ""))
    if not ledger_path.is_absolute():
        ledger_path = root / ledger_path
    ledger_path = ledger_path.resolve()
    if ledger_path.is_symlink() or not ledger_path.is_file() or _sha(ledger_path) != ledger_spec.get("sha256"):
        raise ValueError("contract ledger pin differs")

    cert = contract.get("certificate", {})
    for key in ("report", "source_pins", "checkpoint", "report_sha256", "source_pins_sha256"):
        if key not in cert:
            raise ValueError(f"contract certificate is missing {key}")
    if cert["source_pins_sha256"] != CERT_PINS_SHA:
        raise ValueError("certificate source pins pin differs")
    sources = contract.get("sources")
    if not isinstance(sources, dict) or "run.py" not in sources:
        raise ValueError("contract sources differ")
    for name, digest in sources.items():
        path = (root / name).resolve()
        if path.parent != root or path.is_symlink() or _sha(path) != digest:
            raise ValueError(f"contract source pin differs: {name}")
    return ledger_path


def verify_preregistered():
    data = json.loads(PREREG.read_text())
    checks = {
        "kind": data.get("kind") == "preregistered-budget-preserving-strict-matched-pilot-v6",
        "prior_calls": (data.get("prior_attempted_optimizer_calls"),
                        data.get("prior_completed_optimizer_calls")) == (PRIOR_UPDATES, PRIOR_UPDATES),
        "new_calls": (data.get("new_full_model_replay_optimizer_calls"),
                      data.get("new_fresh_baseline_pilot_optimizer_calls"),
                      data.get("new_fresh_full_model_pilot_optimizer_calls"),
                      data.get("new_maximum_optimizer_calls"),
                      data.get("aggregate_maximum_optimizer_calls")) == (8, 94, 94, MAX_UPDATES, 216),
        "seconds": (data.get("aggregate_maximum_accelerator_seconds") == TOTAL_SECONDS
                    and math.isclose(data.get("prior_recorded_accelerator_seconds_including_v1", 0),
                                     402.59089762199983, abs_tol=1e-9)
                    and data.get("new_maximum_cooperative_seconds") == PHASE_SECONDS
                    and math.isclose(data.get("unallocated_setup_finalization_seconds", 0),
                                     147.40910237800017, abs_tol=1e-9)),
        "bytes": (data.get("aggregate_maximum_artifact_bytes") == MAX_BYTES
                  and data.get("checkpoint_reservation_bytes") == SNAPSHOT_RESERVE
                  and data.get("report_reservation_bytes") == REPORT_RESERVE
                  and data.get("control_and_log_reservation_bytes") == LOG_HEADROOM),
        "checkpoints": data.get("new_checkpoint_count") == FUTURE_CHECKPOINTS
        and len(data.get("new_checkpoint_roles") or []) == FUTURE_CHECKPOINTS,
        "manifest": data.get("bound_integration_manifest_sha256") == CERT_PINS_SHA,
        "closed": data.get("held_out_access") is False
        and data.get("automatic_retry_resume_or_flag_variants") is False,
    }
    if not all(checks.values()):
        raise ValueError(f"preregistered v6 contract differs: {checks}")
    return data


def storage_forecast(ledger, control_bytes):
    future = FUTURE_CHECKPOINTS * SNAPSHOT_RESERVE + REPORT_RESERVE + LOG_HEADROOM
    total = ledger["prior_bytes"] + control_bytes + future
    if total > MAX_BYTES:
        raise ValueError(f"preflight forecast {total} exceeds {MAX_BYTES}")
    return {"prior_bytes": ledger["prior_bytes"], "control_bytes": control_bytes,
            "future_bytes": future, "forecast_total_bytes": total,
            "remaining_bytes": MAX_BYTES - total}


def exclusive_publish(temp, path):
    """Linux-only atomic no-clobber rename; no fallible cleanup after success."""
    if sys.platform != "linux":
        raise RuntimeError("exclusive report publication requires Linux renameat2")
    library = ctypes.CDLL(None, use_errno=True)
    rename = library.renameat2  # Unsupported APIs fail closed; no overwrite fallback.
    rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    rename.restype = ctypes.c_int
    # Verified against this host's /usr/include/fcntl.h and linux/fs.h.
    if rename(-100, os.fsencode(temp), -100, os.fsencode(path), 1) != 0:
        number = ctypes.get_errno()
        raise OSError(number, os.strerror(number), str(path))


def write_json(path, payload, budget=None):
    data = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False).encode()
    if len(data) > REPORT_RESERVE:
        raise BudgetStop("report exceeds the 16 MiB publication reserve")
    if budget is not None:
        budget.check_storage(0)
    path = Path(path)
    handle, temp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    stream = None
    try:
        with os.fdopen(handle, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        exclusive_publish(temp, path)  # Last fallible publication operation; consumes temp.
    except BaseException as primary:
        if stream is None:
            try:
                os.close(handle)
            except BaseException as error:
                primary.add_note(f"temporary descriptor cleanup: {type(error).__name__}: {error}")
        try:
            os.unlink(temp)
        except FileNotFoundError:
            pass
        except BaseException as error:
            primary.add_note(f"temporary report cleanup: {type(error).__name__}: {error}")
        raise


class Budget(BaseBudget):
    def __init__(self, root, ledger, **kwargs):
        self.ledger = ledger
        kwargs.setdefault("seconds", PHASE_SECONDS)
        kwargs.setdefault("max_updates", MAX_UPDATES)
        kwargs.setdefault("max_bytes", MAX_BYTES)
        super().__init__(root, **kwargs)

    def attach(self, controller):
        if getattr(controller.optimizer, "_pmcr_pilot_budget", None) is not None:
            raise RuntimeError("controller budget was already attached")
        super().attach(controller)
        controller.optimizer._pmcr_pilot_budget = self

    @property
    def elapsed_seconds(self):
        return self.clock() - self.start

    def check_storage(self, reserve=0):
        measured = aggregate_breakdown(self.ledger)  # dynamic re-walk at every boundary
        if measured["total"] + reserve + REPORT_RESERVE + LOG_HEADROOM > self.max_bytes:
            raise BudgetStop("aggregate artifact allowance exhausted")
        if shutil.disk_usage(self.root).free < 10 * 1024**3:
            raise BudgetStop("free disk below the 10 GiB safety floor")

    def summary(self):
        data = super().summary()
        measured = aggregate_breakdown(self.ledger)
        data.update({
            "prior_attempted_optimizer_calls": self.ledger["prior_updates"],
            "prior_completed_optimizer_calls": self.ledger["prior_updates"],
            "aggregate_attempted_optimizer_calls": self.ledger["prior_updates"] + self.attempted,
            "aggregate_completed_optimizer_calls": self.ledger["prior_updates"] + self.completed,
            "prior_artifact_bytes": measured["prior"],
            "new_artifact_bytes": measured["new"],
            "aggregate_artifact_bytes": measured["total"],
            "aggregate_artifact_byte_limit": self.max_bytes,
        })
        return data


def check_pre_save(controller, path, expected_step, phase, budget):
    if budget.phase != phase:
        raise GateFailure(f"phase {budget.phase!r} is not {phase!r}")
    if controller.step != expected_step:
        raise GateFailure(f"step {controller.step} is not {expected_step}")
    if path.exists():
        raise ValueError(f"checkpoint target already exists: {path}")
    if any(parameter.grad is not None for parameter in controller.model.parameters()):
        raise GateFailure("checkpoint save has pending gradients")
    controller._require_execution()


def snapshot_checked(controller, directory, budget, *, expected_step, phase, schema):
    # train_step commits SGD/memory/scheduler but intentionally retains gradients.
    # Gradients are transient, never part of the checkpoint or next-step state.
    controller._require_execution()
    controller.optimizer.zero_grad(set_to_none=True)
    path = directory / f"checkpoint-{expected_step:08d}.pt"
    check_pre_save(controller, path, expected_step, phase, budget)
    if model_schema(controller.model.state_dict()) != schema:
        raise GateFailure("checkpoint model schema differs from the certificate full architecture")
    saved = D["snapshot"](controller, directory, budget)
    if saved.stat().st_size > SNAPSHOT_RESERVE:
        raise GateFailure("checkpoint exceeds the 400 MiB snapshot reservation")
    budget.check_storage(0)
    return saved


def tensor_bytes(value):
    if isinstance(value, torch.Tensor):
        return value.numel() * value.element_size()
    if isinstance(value, dict):
        return sum(tensor_bytes(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return sum(tensor_bytes(item) for item in value)
    return 0


def model_schema(value):
    if isinstance(value, torch.Tensor):
        return {"dtype": str(value.dtype), "shape": list(value.shape)}
    if isinstance(value, dict):
        return {str(key): model_schema(value[key]) for key in sorted(value, key=str)}
    if isinstance(value, (list, tuple)):
        return [model_schema(item) for item in value]
    raise TypeError(f"unsupported model state value {type(value).__name__}")


def checkpoint_size_bound(payload):
    model = payload["model"]
    model_bytes = tensor_bytes(model)
    optimizer_bytes = tensor_bytes(payload["optimizer"])
    for tensor in model.values():
        if isinstance(tensor, torch.Tensor) and tensor.is_floating_point() and tensor.dtype != torch.float32:
            raise ValueError("certificate checkpoint floating state is not float32")
    if optimizer_bytes > model_bytes:
        raise ValueError("optimizer momentum exceeds the full model tensor upper bound")
    bound = 2 * model_bytes + 16 * 1024**2
    if bound >= SNAPSHOT_RESERVE:
        raise ValueError(f"certificate-derived checkpoint bound {bound} exceeds 400 MiB")
    if not any(name.startswith("pcm.") for name in model) or "crr._extra_state" not in model:
        raise ValueError("certificate checkpoint lacks full PCM/CRR architecture state")
    return {"model_tensor_bytes": model_bytes, "optimizer_tensor_bytes": optimizer_bytes,
            "metadata_allowance_bytes": 16 * 1024**2, "bound_bytes": bound,
            "snapshot_reserve_bytes": SNAPSHOT_RESERVE, "model_schema": model_schema(model)}


def verify_source_manifest(manifest, repo=REPO, expected_count=None):
    if manifest.get("kind") != "versioned-strict-execution-integration-source-v1":
        raise ValueError("source pin manifest kind differs")
    files = manifest.get("files")
    if not isinstance(files, dict) or not files:
        raise ValueError("source pin manifest is empty")
    if expected_count is not None and len(files) != expected_count:
        raise ValueError("source pin count differs")
    for name, digest in files.items():
        path = Path(name)
        resolved = (repo / path).resolve()
        if path.is_absolute() or ".." in path.parts or resolved.is_symlink() or _sha(resolved) != digest:
            raise ValueError(f"source pin differs: {name}")
    return files


def verify_certificate_sources(report, repo=REPO):
    pins = report.get("source_sha256")
    if not isinstance(pins, dict) or not pins:
        raise ValueError("certificate has no source pins")
    for name, digest in pins.items():
        path = Path(name)
        path = path if path.is_absolute() else repo / path
        if path.is_symlink() or _sha(path) != digest:
            raise ValueError(f"certificate source pin differs: {name}")
    return pins


def verify_certificate_report(report):
    if report.get("kind") != CERT_KIND or report.get("status") != CERT_STATUS:
        raise ValueError("baseline certificate identity differs")
    if report.get("checks") != CERT_CHECKS or report.get("integrity_checks") != CERT_INTEGRITY:
        raise ValueError("baseline certificate checks differ")
    budget = report.get("budget", {})
    if budget.get("attempted_optimizer_calls") != 8 or budget.get("completed_optimizer_calls") != 8:
        raise ValueError("baseline certificate optimizer count differs")
    if not math.isclose(budget.get("elapsed_seconds", 0), CERT_ELAPSED, abs_tol=1e-6):
        raise ValueError("baseline certificate elapsed time differs")
    if report.get("maximum_artifact_bytes") != CERT_MAX_BYTES:
        raise ValueError("baseline certificate artifact cap differs")
    expected = {**execution_policy_metadata(STRICT_EXECUTION_POLICY),
                "objective_changed": False, "cross_mode_bitwise_forward_identity_claimed": False}
    if report.get("execution_policy") != expected:
        raise ValueError("baseline certificate execution policy differs")
    if (report.get("prior_failed_workflows_remain_closed") is not True
            or report.get("held_query_access") is not False
            or report.get("execution_flags_restored") is not True
            or report.get("cleanup_errors") != []):
        raise ValueError("baseline certificate flags differ")


def expected_factory_context(common, manifest):
    config = D["fit"].PMCRConfig(
        processed=common["processed"], run_dir=str(ROOT / "certificate-compare"),
        ssl_init=common["ssl_init"], fold=0, novel_class=2, setting=1, steps=REPLAY_STEPS,
        seed=1234, device="xpu", arm="both", dice_enabled=True, shots=1,
        recipe=D["fit"].EXPERIMENTAL_RECIPE, execution_policy=STRICT_EXECUTION_POLICY,
        snapshot_every=0, log_every=1)
    train_classes, test_classes = D["fit"].leave_one_organ_classes(2)
    split = D["fit"]._canonical_split(D["fit"].patient_split(manifest["patient_ids"], 0))
    protocol = {"fold": 0, "novel_class": 2, "setting": 1,
                "train_classes": [int(value) for value in train_classes],
                "test_classes": [int(value) for value in test_classes], "split": split}
    ssl = torch.load(common["ssl_init"], map_location="cpu", weights_only=True)
    saved = ssl.get("config", {})
    source = {"kind": "ssl-init", "path": common["ssl_init"], "sha256": SSL_SHA,
              "global_step": int(ssl.get("global_step", 0)),
              "setting": 2 if saved.get("setting") in (2, "setting2") else 1,
              "novel_class": saved.get("novel_class"),
              "coco_sha256": ssl.get("coco_sha256"),
              "dataset_manifest_sha256": ssl.get("dataset_manifest_sha256")}
    return {"config": asdict(config), "model_recipe": D["fit"].model_recipe(config),
            "protocol": protocol, "source": source}


def compare_certificate_checkpoint(payload, expected, runtime_properties=None):
    config = payload["config"]
    allowed = {"run_dir", "resume", "arm", "steps"}
    for key, value in expected["config"].items():
        if key not in allowed and config.get(key) != value:
            raise ValueError(f"certificate config differs: {key}")
    recipe = dict(payload["model_recipe"])
    wanted = dict(expected["model_recipe"])
    for key in ("arm", "pcm_enabled", "crr_enabled"):
        recipe.pop(key, None)
        wanted.pop(key, None)
    if recipe != wanted:
        raise ValueError("certificate model recipe differs")
    if payload.get("protocol") != expected["protocol"]:
        raise ValueError("certificate protocol differs")
    source = dict(payload.get("source") or {})
    wanted_source = dict(expected["source"])
    source.pop("path", None)
    wanted_source.pop("path", None)
    if source != wanted_source:
        raise ValueError("certificate initial source differs")
    if payload.get("source_sha256") != SSL_SHA or payload.get("dataset_manifest_sha256") != MANIFEST_SHA:
        raise ValueError("certificate source/data pins differ")
    if payload.get("pcm_numerics") != D["fit"].EXPERIMENTAL_PCM_NUMERICS:
        raise ValueError("certificate PCM numerics differ")
    if payload.get("gradient_convention") != expected["model_recipe"]["gradient_convention"]:
        raise ValueError("certificate gradient convention differs")
    policy = execution_policy_metadata(STRICT_EXECUTION_POLICY)
    if payload.get("execution_policy") != policy or payload["model_recipe"].get("execution_policy") != policy:
        raise ValueError("certificate execution metadata differs")
    if payload.get("torch_version") != str(torch.__version__):
        raise ValueError("certificate torch version differs")
    properties = payload.get("device_properties")
    if not isinstance(properties, dict) or properties.get("type") != "xpu" or \
            not isinstance(properties.get("name"), str) or properties.get("total_memory_bytes", 0) <= 0:
        raise ValueError("certificate device properties are malformed")
    if runtime_properties is not None and properties != runtime_properties:
        raise ValueError("certificate device properties differ from the current XPU factory")
    return properties


def _resolve_ref(root, value):
    path = Path(value)
    if not path.is_absolute():
        path = root / path
    if path.is_symlink() or not path.exists():
        raise FileNotFoundError(f"contract reference is missing: {path}")
    return path.resolve()


def preflight(root):
    global _V3_SHAS
    root = Path(root).resolve()
    allowed = {"run.py", "contract.json", "ledger.json", "__pycache__"}
    for entry in root.iterdir():
        if entry.name in allowed or (entry.name.startswith("test_") and entry.name.endswith(".py")):
            continue
        raise ValueError(f"launch root is not fresh: {entry.name}")
    contract = json.loads((root / "contract.json").read_text())
    ledger_spec = contract.get("ledger", {})
    ledger_path = Path(ledger_spec.get("path", "ledger.json"))
    if not ledger_path.is_absolute():
        ledger_path = root / ledger_path
    ledger_path = ledger_path.resolve()
    if ledger_path.is_symlink() or not ledger_path.is_file():
        raise FileNotFoundError(f"contract ledger is missing: {ledger_path}")
    raw_ledger = json.loads(ledger_path.read_text())
    ledger = normalise_ledger(raw_ledger, root, ledger_path.parent)
    validate_contract(contract, root)
    measured = validate_ledger(ledger, root)
    preregistered = verify_preregistered()
    charged = {file.resolve() for paths in _role_paths(ledger).values()
               for path in paths for file in _walk_files(path)}
    if PREREG.resolve() not in charged:
        raise ValueError("continuation-contract-v6.json is not a charged ledger artifact")
    control_bytes = measured["new"]
    forecast = storage_forecast(ledger, control_bytes)
    parent_remaining = raw_ledger.get("forecast_remaining_bytes_before_ledger_publication")
    if parent_remaining is not None and forecast["remaining_bytes"] > parent_remaining + 2 * 1024**2:
        raise ValueError("dynamic forecast is larger than the audited preparation forecast")
    if shutil.disk_usage(root).free < forecast["future_bytes"] + 10 * 1024**3:
        raise ValueError("free disk is below the conservative forecast plus safety floor")
    cert = contract["certificate"]
    pins_path = _resolve_ref(root, cert["source_pins"])
    report_path = _resolve_ref(root, cert["report"])
    checkpoint_path = _resolve_ref(root, cert["checkpoint"])
    if _sha(pins_path) != CERT_PINS_SHA:
        raise ValueError("frozen source pin manifest hash differs")
    pins = verify_source_manifest(json.loads(pins_path.read_text()), expected_count=73)
    report = json.loads(report_path.read_text())
    if _sha(report_path) != cert["report_sha256"]:
        raise ValueError("certificate report pin differs")
    verify_certificate_report(report)
    verify_certificate_sources(report)
    _V3_SHAS = {"run": pins[V3_PATH.relative_to(REPO).as_posix()],
                "diagnostics": pins[V3_DIAG.relative_to(REPO).as_posix()]}
    common = dict(D["history"]._validate_experiment_spec(json.loads((PARENT / "experiment_spec.json").read_text())))
    for name in ("processed", "ssl_init"):
        path = Path(common[name])
        common[name] = str((REPO / path if not path.is_absolute() else path).resolve())
    if _sha(common["ssl_init"]) != SSL_SHA or _sha(Path(common["processed"]) / "manifest.json") != MANIFEST_SHA:
        raise ValueError("initial SSL or dataset pin differs")
    manifest = json.loads((Path(common["processed"]) / "manifest.json").read_text())
    split = D["fit"].patient_split(manifest["patient_ids"], 0)
    data_pins = D["training_source_hashes"](common["processed"], split["train_ids"])
    if len(data_pins) != 30:
        raise ValueError("training data inventory is not the actual 30 current-fold NPZ files")
    reference_path = PARENT / "diagnostic-history-gradients-20261015-attempt1" / "pmcr_diagnose_history.json"
    if _sha(reference_path) != D["history"].HISTORY_REFERENCE_SHA:
        raise ValueError("fixed diagnostic reference changed")
    reference = json.loads(reference_path.read_text())
    volumes = D["diag"]._VolumeGuard(D["ChaosVolumes"](common["processed"]),
                                     D["diag"].HELD_QUERY_IDS + (D["diag"].HELD_SUPPORT_ID,))
    _, episodes = D["diag"].build_diagnostic_episodes(volumes, fold=0, novel_class=2, setting=1, seed=1234)
    specs = D["diag"].freeze_episodes(episodes)
    input_sha = D["diag"].sampler_tensors_hash(specs)
    if len(specs) != 6 or input_sha != reference["sampler"]["tensors_sha256"]:
        raise ValueError("six frozen training inputs differ")
    if specs[1]["fingerprint"] != "31c3384b01ae5a6ca15d5ac443a2e1fe42e46d0509aaf3697eb83557db7033dd":
        raise ValueError("failed-case episode identity differs")
    payload = D["fit"].read_checkpoint(checkpoint_path)
    expected = expected_factory_context(common, manifest)
    compare_certificate_checkpoint(payload, expected)
    bound = checkpoint_size_bound(payload)
    prior_paths = [entry["path"] for entry in ledger["roots"] if entry["audit"] == "hash"]
    prior_inventory = inventory_digest(prior_paths)
    return {"root": root, "contract": contract, "ledger": ledger, "measured": measured,
            "forecast": forecast, "pins": pins, "report": report, "report_path": report_path,
            "pins_path": pins_path, "checkpoint": checkpoint_path,
            "checkpoint_sha256": _sha(checkpoint_path), "payload": payload,
            "bound": bound, "schema": bound["model_schema"], "common": common,
            "manifest": manifest, "data_pins": data_pins, "volumes": volumes, "specs": specs,
            "input_sha": input_sha, "prior_inventory": prior_inventory,
            "prior_paths": prior_paths, "prior_pins": ledger["prior_report_pins"],
            "preregistered": preregistered, "ledger_path": ledger_path,
            "raw_ledger": raw_ledger}


def inventory_digest(paths):
    entries = []
    for path in paths:
        for file in sorted(_walk_files(path), key=lambda item: str(item)):
            entries.append([str(file), file.stat().st_size, _sha(file)])
    return hashlib.sha256(json.dumps(entries, separators=(",", ":")).encode()).hexdigest()


def fresh_strict_controller(common, volumes, directory, arm, *, steps, resume=None):
    if directory.exists():
        raise ValueError(f"stage directory is not fresh: {directory}")
    directory.mkdir()
    config = D["fit"].PMCRConfig(
        processed=common["processed"], run_dir=str(directory), ssl_init=common["ssl_init"],
        fold=0, novel_class=2, setting=1, steps=steps, seed=1234, device="xpu", arm=arm,
        dice_enabled=True, shots=1, recipe=D["fit"].EXPERIMENTAL_RECIPE,
        execution_policy=STRICT_EXECUTION_POLICY, snapshot_every=0, log_every=1,
        resume=None if resume is None else str(resume))
    D["augment"].reseed(config.seed)
    device = D["fit"].resolve_device("xpu")
    if device.type != "xpu":
        raise RuntimeError("native XPU required; no fallback")
    sampler = D["fit"]._build_sampler(config, volumes)
    model = D["fit"]._default_model_factory(config, device)
    controller = D["fit"].PMCRController(config, model, volumes, sampler=sampler)
    if resume is None:
        controller._initialize_source()
        label = "001" if arm == "baseline" else "111"
        legacy = D["fit"].read_checkpoint(PARENT / f"cell-{label}" / "checkpoint-00000000.pt")
        changed = {"pcm.v_support.weight", "pcm.v_query.weight", "pcm.v_joint.weight"}
        D["compare_state"]({name: value for name, value in legacy["model"].items() if name not in changed},
                           {name: value for name, value in model.state_dict().items() if name not in changed},
                           label="unchanged initial source weights")
        del legacy
    else:
        controller._restore(resume)
    expected = {"baseline": (False, False), "both": (True, True)}[arm]
    if (model.pcm_enabled, model.crr_enabled) != expected:
        raise GateFailure("incorrect model arm")
    if model.pcm.channels != 256 or model.pcm.prototypes != 16:
        raise GateFailure("reduced architecture is prohibited")
    for name, parameter in model.named_parameters():
        active = not ((name.startswith("pcm.") and not expected[0])
                      or (name.startswith("crr.") and not expected[1]))
        if parameter.requires_grad != active:
            raise GateFailure(f"incorrect trainability: {name}")
    return controller


def _release():
    gc.collect()
    torch.xpu.empty_cache()


def replay(common, volumes, root, arm, budget, schema):
    label = "111" if arm == "both" else "001"
    a_dir, b_dir, c_dir = (root / f"replay-{label}-{part}" for part in ("a", "b", "resumed"))
    budget.phase = f"replay-{label}-uninterrupted"
    a = fresh_strict_controller(common, volumes, a_dir, arm, steps=REPLAY_STEPS)
    initial = cpu_copy(a._checkpoint_payload())
    initial_extra = extra_state(a)
    initial_next = D["next_episode_identity"](a)
    saved = {}
    original_train = a.train_step

    def observe_midpoint():
        result = original_train()
        if a.step == 2:
            saved["mid"] = cpu_copy(a._checkpoint_payload())
            saved["extra"] = extra_state(a)
        return result

    a.train_step = observe_midpoint
    D["updates"](a, 4, a_dir, budget)
    if not any(bool(value["momentum_buffer"].any())
               for value in a.optimizer.state.values() if "momentum_buffer" in value):
        raise GateFailure("replay did not exercise nonzero SGD momentum")
    if arm == "both":
        if not all(bool(a.model.crr.valid[index].any()) for index in (0, 2, 3)) or \
                bool(a.model.crr.valid[1].any()):
            raise GateFailure("replay semantic-bank coverage failed")
        if D["history"]._value_digest(initial["model"]["crr._extra_state"]) == \
                D["history"]._value_digest(a.model.state_dict()["crr._extra_state"]):
            raise GateFailure("replay did not exercise the private CRR RNG")
    a_path = snapshot_checked(a, a_dir, budget, expected_step=4,
                              phase=budget.phase, schema=schema)
    a_next = D["next_episode_identity"](a)
    del a, original_train
    _release()
    budget.phase = f"replay-{label}-split"
    b = fresh_strict_controller(common, volumes, b_dir, arm, steps=REPLAY_STEPS)
    strict_replay_fields(initial, b._checkpoint_payload())
    D["compare_state"](initial_extra, extra_state(b), label="initial modes/trainability/execution")
    if initial_next != D["next_episode_identity"](b):
        raise GateFailure("initial complete augmented episode identity differs")
    del initial, initial_extra
    D["updates"](b, 2, b_dir, budget)
    if "mid" not in saved:
        raise GateFailure("replay midpoint observer did not run")
    mid = cpu_copy(b._checkpoint_payload())
    mid_extra = saved["extra"]
    strict_replay_fields(saved["mid"], mid, continuation=True)
    D["compare_state"](mid_extra, extra_state(b), label="midpoint modes/trainability/execution")
    saved.clear()
    b_path = snapshot_checked(b, b_dir, budget, expected_step=2,
                              phase=budget.phase, schema=schema)
    del b
    _release()
    budget.phase = f"replay-{label}-immediate-restore"
    c = fresh_strict_controller(common, volumes, c_dir, arm, steps=REPLAY_STEPS, resume=b_path)
    strict_replay_fields(mid, c._checkpoint_payload())
    D["compare_state"](mid_extra, extra_state(c), label="restored modes/trainability/execution")
    del mid
    budget.phase = f"replay-{label}-resumed"
    D["updates"](c, 2, c_dir, budget)
    c_path = snapshot_checked(c, c_dir, budget, expected_step=4,
                              phase=budget.phase, schema=schema)
    c_next = D["next_episode_identity"](c)
    del c
    _release()
    budget.phase = f"replay-{label}-final"
    strict_replay_fields(D["fit"].read_checkpoint(a_path), D["fit"].read_checkpoint(c_path), continuation=True)
    if a_next != c_next:
        raise GateFailure("resumed next-episode identity differs")
    return {"uninterrupted": str(a_path), "midpoint": str(b_path), "resumed": str(c_path),
            "next_episode_identity": a_next, "physical_updates": 8,
            "checks": {"initial_payload_exact": True, "midpoint_strict_tolerance": True,
                       "immediate_reload_exact": True, "final_strict_continuation": True,
                       "momentum_nonzero": True}}


def pilot(common, volumes, specs, root, arm, budget, schema):
    label = "111" if arm == "both" else "001"
    directory = root / f"pilot-{label}"
    budget.phase = f"pilot-{label}-initial-identifiers"
    controller = fresh_strict_controller(common, volumes, directory, arm, steps=PILOT_STEPS)
    initial = initial_identifiers(controller)
    budget.phase = f"pilot-{label}-before-metrics"
    before = [strict_readonly(controller, spec, budget, gradients=False) for spec in specs]
    budget.phase = f"pilot-{label}-updates"
    D["updates"](controller, PILOT_STEPS, directory, budget)
    controller.optimizer.zero_grad(set_to_none=True)
    budget.phase = f"pilot-{label}-final"
    final = snapshot_checked(controller, directory, budget, expected_step=PILOT_STEPS,
                             phase=budget.phase, schema=schema)
    after = [strict_readonly(controller, spec, budget, gradients=False) for spec in specs]
    result = {"initial": initial, "final": str(final), "step": controller.step,
              "episode_hash": controller.episode_hash,
              "sampler_rng_sha256": D["fit"]._sampler_rng_sha256(controller.sampler.rng),
              "next_episode_identity": D["next_episode_identity"](controller),
              "before": before, "after": after}
    del controller
    _release()
    return result


def finalize_report(root, report, budget, checks_function, primary):
    errors = []

    def fail(message, status):
        nonlocal primary
        errors.append(message)
        if primary is None:
            primary = RuntimeError(message)
            report["status"] = status

    try:
        report["budget"] = budget.summary()
    except BaseException as error:
        fail(f"budget finalization: {type(error).__name__}: {error}", "aborted-finalization")
    try:
        checks = checks_function()
        report["checks"] = checks
        if not all(checks.values()):
            fail(f"experiment invariant failure: {checks}", "aborted-invariant")
    except BaseException as error:
        fail(f"integrity finalization: {type(error).__name__}: {error}", "aborted-finalization")
    report["finalization_errors"] = errors
    if primary is not None and str(report.get("status", "")).startswith(("passed", "completed")):
        report["status"] = "stopped-failed-primary"
    try:
        write_json(Path(root) / "experimental_report.json", report, budget)
    except BaseException as error:
        fail(f"report publication: {type(error).__name__}: {error}", "aborted-report-publication")
    try:
        print(json.dumps({"status": report.get("status"), "checks": report.get("checks"),
                          "budget": report.get("budget"), "finalization_errors": errors},
                         indent=2, default=str), flush=True)
    except BaseException:
        pass
    return primary


def run_experiment(root=ROOT):
    prep = preflight(root)
    root, ledger = prep["root"], prep["ledger"]
    budget = Budget(root, ledger)
    old_mode = torch.are_deterministic_algorithms_enabled()
    old_warn = torch.is_deterministic_algorithms_warn_only_enabled()
    old_handler = signal.getsignal(signal.SIGINT)
    report = {"kind": "separate-clip1-pilot-v6-strict", "limits": EXPECTED_LIMITS,
              "contract_sha256": _sha(root / "contract.json"),
              "ledger_path": str(prep["ledger_path"]),
              "ledger_sha256": _sha(prep["ledger_path"]),
              "certificate": {"report": str(prep["report_path"]), "report_sha256": _sha(prep["report_path"]),
                              "source_pins_sha256": CERT_PINS_SHA, "checkpoint": str(prep["checkpoint"]),
                              "checkpoint_sha256": prep["checkpoint_sha256"],
                              "checks": CERT_CHECKS, "integrity_checks": CERT_INTEGRITY},
              "prior": {"updates": PRIOR_UPDATES, "runtime_seconds": ledger["prior_runtime_seconds"],
                        "bytes": ledger["prior_bytes"], "inventory_sha256": prep["prior_inventory"],
                        "report_pins": prep["prior_pins"],
                        "preregistered_contract": str(PREREG),
                        "preregistered_contract_sha256": _sha(PREREG)},
              "resource_forecast": prep["forecast"], "snapshot_bound": {k: v for k, v in prep["bound"].items()
                                                                        if k != "model_schema"},
              "source_sha256": prep["pins"], "training_file_sha256": prep["data_pins"],
              "training_file_count": len(prep["data_pins"]), "held_query_access": False,
              "pid": os.getpid(), "gates": {}, "replay": {}, "pilots": {}}
    primary = None
    sync_errors = []

    def sync():
        try:
            torch.xpu.synchronize()
        except BaseException as error:
            sync_errors.append(f"{type(error).__name__}: {error}")

    try:
        torch.use_deterministic_algorithms(True, warn_only=False)
        signal.signal(signal.SIGINT, lambda signum, frame: setattr(budget, "interrupted", True))
        device = D["fit"].resolve_device("xpu")
        if device.type != "xpu":
            raise RuntimeError("native XPU required; no fallback")
        compare_certificate_checkpoint(prep["payload"], expected_factory_context(prep["common"], prep["manifest"]),
                                       D["fit"]._device_properties(device))
        for arm, label in (("baseline", "001"), ("both", "111")):
            budget.phase = f"zero-update-gates-{label}"
            controller = fresh_strict_controller(prep["common"], prep["volumes"],
                                                 root / f"gates-{label}", arm, steps=REPLAY_STEPS)
            report["gates"][label] = records = []
            order = (1, 0, 2, 3, 4, 5) if arm == "both" else range(6)
            for index in order:
                print(json.dumps({"phase": budget.phase, "episode": index}), flush=True)
                record = strict_readonly(controller, prep["specs"][index], budget,
                                         decomposition=arm == "both")
                records.append(record)
                write_json(root / f"gates-{label}" / f"episode-{index}.json", record, budget)
            del controller
            _release()
        report["replay"]["111"] = replay(prep["common"], prep["volumes"], root, "both", budget, prep["schema"])
        for arm, label in (("baseline", "001"), ("both", "111")):
            report["pilots"][label] = pilot(prep["common"], prep["volumes"], prep["specs"],
                                            root, arm, budget, prep["schema"])
        left, right = report["pilots"]["001"], report["pilots"]["111"]
        if left["episode_hash"] != right["episode_hash"] or \
                left["sampler_rng_sha256"] != right["sampler_rng_sha256"] or \
                left["next_episode_identity"] != right["next_episode_identity"]:
            raise GateFailure("matched pilot episode/sampler/next-input parity differs")
        if budget.attempted != MAX_UPDATES or budget.completed != MAX_UPDATES:
            raise GateFailure(f"unexpected new-phase optimizer count {budget.attempted}/{budget.completed}")
        budget.check()
        report["status"] = "completed-fixed-pilot-v6-strict"
    except BaseException as error:
        sync()
        diagnostic = getattr(error, "readonly_report", None)
        if diagnostic is not None:
            report["failed_episode"] = diagnostic
        if isinstance(error, tuple(_GATE_FAILURES)):
            report.update(status="stopped-failed-gate", error=str(error))
            failed = getattr(error, "report", None)
            if failed is not None:
                report["failed_episode"] = failed
        elif isinstance(error, BudgetStop):
            report.update(status="stopped-budget-or-interrupt", error=str(error))
        elif isinstance(error, D["ProposedStepError"]):
            report.update(status="stopped-failed-gate", error=str(error))
            report["failed_step_guard"] = getattr(error, "report")
        else:
            report.update(status="aborted", error_type=type(error).__name__, error=str(error))
        primary = error
    finally:
        sync()
        try:
            torch.use_deterministic_algorithms(old_mode, warn_only=old_warn)
        except BaseException as error:
            sync_errors.append(f"execution flag restoration: {type(error).__name__}: {error}")
            if primary is None:
                primary = error
                report["status"] = "aborted-finalization"
        try:
            signal.signal(signal.SIGINT, old_handler)
        except BaseException as error:
            sync_errors.append(f"signal restoration: {type(error).__name__}: {error}")
            if primary is None:
                primary = error
                report["status"] = "aborted-finalization"
        report["sync_errors"] = sync_errors
        flags_restored = (torch.are_deterministic_algorithms_enabled() == old_mode
                          and torch.is_deterministic_algorithms_warn_only_enabled() == old_warn)
        signal_restored = signal.getsignal(signal.SIGINT) is old_handler
        report["execution_flags_restored"] = flags_restored
        report["signal_restored"] = signal_restored
        if not flags_restored or not signal_restored or sync_errors:
            if primary is None:
                primary = RuntimeError("final execution restoration failed")
                report["status"] = "aborted-finalization"

        def final_checks():
            measured = aggregate_breakdown(ledger)
            return {
                "contract_and_ledger_unchanged": _sha(root / "contract.json") == report["contract_sha256"]
                and _sha(Path(report["ledger_path"])) == report["ledger_sha256"],
                "new_source_pins_unchanged": all(_sha(root / name) == digest
                                                 for name, digest in prep["contract"]["sources"].items()),
                "frozen_source_pins_unchanged": verify_source_manifest(
                    json.loads(prep["pins_path"].read_text()), expected_count=73) == prep["pins"],
                "certificate_sources_unchanged": verify_certificate_sources(prep["report"]) ==
                prep["report"]["source_sha256"],
                "certificate_checkpoint_unchanged": _sha(prep["checkpoint"]) == prep["checkpoint_sha256"],
                "training_volume_bytes_unchanged": len(prep["data_pins"]) == 30
                and all(_sha(path) == digest for path, digest in prep["data_pins"].items()),
                "initial_ssl_unchanged": _sha(prep["common"]["ssl_init"]) == SSL_SHA,
                "dataset_manifest_unchanged": _sha(Path(prep["common"]["processed"]) / "manifest.json") == MANIFEST_SHA,
                "episode_tensors_unchanged": D["diag"].sampler_tensors_hash(prep["specs"]) == prep["input_sha"],
                "prior_inventory_unchanged": inventory_digest(prep["prior_paths"]) == prep["prior_inventory"],
                "prior_report_pins_unchanged": all(_sha(path) == digest
                                                   for path, digest in prep["prior_pins"].items()),
                "no_held_reads": not prep["volumes"].held_get_calls,
                "within_optimizer_cap": ledger["prior_updates"] + budget.attempted <= 216
                and budget.attempted <= MAX_UPDATES,
                "within_artifact_cap": measured["total"] <= MAX_BYTES,
                "within_time_cap": ledger["prior_runtime_seconds"] + budget.elapsed_seconds <= TOTAL_SECONDS,
                "execution_flags_restored": flags_restored and signal_restored,
            }

        primary = finalize_report(root, report, budget, final_checks, primary)
    if primary is not None:
        raise primary
    return report


if __name__ == "__main__":
    run_experiment()
