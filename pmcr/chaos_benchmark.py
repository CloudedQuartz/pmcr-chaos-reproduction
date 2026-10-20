"""Fixed CHAOS coverage: 25 fresh SSL teachers and 40 paired GT comparisons.

Default invocation only prints a plan. Execution is sequential, XPU-only, and
deliberately has no automatic retry. An interrupted attempt can be continued only by
an explicit ``--resume-existing`` invocation, which revalidates the stored plan,
scientific source hashes, input hashes and every reused artifact before skipping a
stage. Stages are ordered fold-major so completed folds are usable early. This is an
independent reduced-budget reconstruction, not author code or paper parity. The
historical RMS/cosine PCM, lambda_BE=0.05, Dice-on baseline, two logged single-source
exceptions, and frozen-bank P=3 ROI inference are explicit local conventions.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import signal
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path

DRIVER = Path(__file__).resolve()
SSL_STEPS = 1000
GT_STEPS = 1000
MAX_CALLS = 25 * SSL_STEPS + 80 * GT_STEPS
MAX_SECONDS = 48 * 3600
MAX_BYTES = 64 * 1024**3
SNAPSHOT_RESERVE = 512 * 1024**2
SCARCE = {(2, 1, 2): ("37", 14), (4, 1, 2): ("20", 29)}
EVIDENCE = Path("runs/pmcr-training-eligibility-raw-audit-20261019.json")
MANIFEST_SHA = "1ba8ce9560ed8fa23fea3658ce7a62835f7b7b0cce3b2805199bca413d9071d4"


def sha256(path):
    digest = hashlib.sha256()
    try:
        with open(path, "rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError as error:
        error.add_note(f"could not hash pinned input/source: {path}")
        raise
    return digest.hexdigest()


@contextmanager
def exclusive_text(path, *, append=False):
    """Own the stream and preserve a primary error if closing also fails."""
    primary = None
    try:
        with open(path, "a" if append else "x", encoding="utf-8") as stream:
            try:
                yield stream
            except BaseException as error:
                primary = error
                raise
    except BaseException as error:
        if primary is not None and error is not primary:
            primary.add_note(f"output finalization failed for {path}: {error}")
            raise primary from primary.__cause__  # Preserve its original explicit cause.
        error.add_note(f"exclusive output failed: {path}")
        raise


def publish(path, value):
    """Exclusive metadata publication; failures propagate, never imply success."""
    with exclusive_text(path) as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def build_plan(processed, weights, seed=1234):
    teachers, cells = [], []
    for fold in range(5):
        teachers.append({"id": f"f{fold}-s1", "fold": fold, "setting": 1,
                         "novel_class": None})
        for novel in range(1, 5):
            teacher = f"f{fold}-n{novel}-s2"
            teachers.append({"id": teacher, "fold": fold, "setting": 2,
                             "novel_class": novel})
            for setting in (1, 2):
                key = (fold, novel, setting)
                cells.append({"id": f"f{fold}-n{novel}-s{setting}", "fold": fold,
                              "novel_class": novel, "setting": setting,
                              "teacher": f"f{fold}-s1" if setting == 1 else teacher,
                              "pair_policy": ("single-source-views-v1" if key in SCARCE
                                              else "strict")})
    return {"kind": "chaos-fixed-paired-coverage-v1", "processed": str(processed),
            "weights": str(weights), "seed": seed, "ssl_steps": SSL_STEPS,
            "gt_steps": GT_STEPS, "lambda_be": 0.05, "teachers": teachers,
            "cells": cells, "arms": ["baseline", "full"],
            "maximum_optimizer_calls": MAX_CALLS, "maximum_seconds": MAX_SECONDS,
            "maximum_artifact_bytes": MAX_BYTES, "snapshot_reserve": SNAPSHOT_RESERVE,
            "recipe": {"pcm": "historical-rms_cosine-squared-Frobenius",
                       "ce": "composite-log-softmax-where-v1", "dice_on_both": True,
                       "evaluation": "fixed endpoint; frozen bank; P=3 contiguous ROI",
                       "selection": "none; no held-out recipe/checkpoint selection",
                       "gt_augmentation": "independent flip/rot90 views; class-balanced episodes",
                       "scarcity_evidence": str(EVIDENCE),
                       "resume_supported": False,
                       "claim": "independent reduced-budget reconstruction, not paper parity"}}


def source_hashes():
    paths = [Path("README.md"), EVIDENCE]
    paths += sorted(Path("pmcr").rglob("*.py")) + sorted(Path("tests").rglob("*.py"))
    if any(path.is_symlink() for path in paths):
        raise ValueError("source symlinks are not admitted")
    return {str(path): sha256(path) for path in paths}


def scientific_hashes(pins):
    """Hash pins that can change training numerics; driver and tests are excluded.

    The driver may be repaired between explicit resume attempts; the data pipeline,
    model, losses, samplers and audit evidence may not change silently.
    """
    return {path: digest for path, digest in pins.items()
            if path == str(EVIDENCE)
            or (path.startswith("pmcr/") and path.endswith(".py")
                and Path(path).resolve() != DRIVER)}


def write_progress(root, report):
    """Atomically refresh a progress snapshot so an abrupt kill loses nothing."""
    target = Path(root) / "progress.json"
    temporary = target.with_name(".progress.json.tmp")
    try:
        with open(temporary, "w", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
    except OSError as error:
        error.add_note(f"could not refresh progress snapshot {target}")
        raise
    os.replace(temporary, target)


def _alive(pid):
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def acquire_lock(root):
    """Refuse a second writer; only a dead recorded owner may be replaced."""
    path = Path(root) / "run.lock"
    for _ in range(2):
        try:
            descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            try:
                owner = int(path.read_text(encoding="utf-8").strip() or "0")
            except (OSError, ValueError):
                owner = 0
            if owner and _alive(owner):
                raise RuntimeError(
                    f"another benchmark process ({owner}) owns {path}") from None
            path.unlink(missing_ok=True)
            continue
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(f"{os.getpid()}\n")
        return path
    raise RuntimeError(f"could not acquire {path}")


class Stopped(RuntimeError):
    pass


class Budget:
    """One cumulative ledger, outside SSLController's guarded per-teacher roots."""
    def __init__(self, root, plan, *, resume=False):
        self.root, self.plan = Path(root), plan
        self.start = time.monotonic()
        self.attempted = self.completed = self.planned = 0
        self.stopped = False
        self.reason = None
        self.prior = {"attempted": 0, "completed": 0}
        journal = self.root / "optimizer-calls.jsonl"
        if resume and journal.is_file():
            try:
                lines = journal.read_text(encoding="utf-8").splitlines()
            except OSError as error:
                error.add_note(f"could not read the prior ledger {journal}")
                raise
            for number, line in enumerate(lines, 1):
                try:
                    event = json.loads(line).get("event")
                except (TypeError, ValueError) as error:
                    raise ValueError(
                        f"prior ledger {journal} line {number} is not JSON") from error
                key = {"attempt": "attempted", "complete": "completed"}.get(event)
                if key is not None:
                    self.prior[key] += 1
        self.files = ExitStack()
        self.journal = self.files.enter_context(
            exclusive_text(journal, append=resume))

    def request_stop(self, *_):
        self.stopped, self.reason = True, "SIGINT"

    def stop_requested(self):
        if time.monotonic() - self.start >= self.plan["maximum_seconds"]:
            self.stopped, self.reason = True, "wall-time cap"
        return self.stopped

    def storage_check(self):
        used = sum(p.stat().st_size for p in self.root.rglob("*") if p.is_file())
        if used + self.plan["snapshot_reserve"] > self.plan["maximum_artifact_bytes"]:
            raise RuntimeError("artifact cap lacks checkpoint/finalization reserve")
        return used

    def record(self, event, stage):
        self.journal.write(json.dumps({"event": event, "stage": stage,
                                      "attempted": self.attempted,
                                      "completed": self.completed,
                                      "time": time.time()}) + "\n")
        self.journal.flush()

    def finish_stage(self, steps):
        """Account semantically completed planned calls, excluding wasted partials."""
        self.planned += int(steps)

    def attach(self, optimizer, stage, controller=None):
        def before(*_):
            # Stop only at whole-iteration boundaries, not mid-forward/backward.
            if self.attempted >= self.plan["maximum_optimizer_calls"]:
                raise RuntimeError("cumulative optimizer-call cap reached")
            self.attempted += 1  # Count admitted attempts, including failed SGD calls.
            self.record("attempt", stage)

        def after(*_):
            self.completed += 1
            self.record("complete", stage)
            if controller is not None and self.stop_requested():
                controller._interrupted = True
        return (optimizer.register_step_pre_hook(before),
                optimizer.register_step_post_hook(after))

    def summary(self):
        return {"attempted": self.attempted, "completed": self.completed,
                "planned_completed": self.planned,
                "prior_attempted": self.prior["attempted"],
                "prior_completed": self.prior["completed"],
                "cumulative_attempted": self.prior["attempted"] + self.attempted,
                "cumulative_completed": self.prior["completed"] + self.completed,
                "elapsed_seconds": time.monotonic() - self.start,
                "stop_reason": self.reason}


@contextmanager
def stop_guard(budget):
    previous = signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGINT, budget.request_stop)
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, previous)


def validate_pair_pools(volumes, cell):
    from . import simple_repro as simple
    from .reproduction.protocol import leave_one_organ_classes, patient_split

    split = patient_split(volumes.patient_ids, cell["fold"])
    base, novel = leave_one_organ_classes(cell["novel_class"])
    pools = simple._ground_truth_pools(volumes, split, base, novel, cell["setting"],
                                       cell["pair_policy"])
    expected = SCARCE.get((cell["fold"], cell["novel_class"], cell["setting"]))
    for class_id, entries in pools.items():
        if (len({pid for pid, _ in entries}) < 2
                and (class_id != 4 or expected is None or entries != [expected])):
            raise ValueError("single-source exception differs from audited named image")
    if expected is not None and pools[4] != [expected]:
        raise ValueError("audited scarce-image identity changed")
    return split, base


def _checkpoint_step(path):
    name = Path(path).name
    prefix, suffix = "checkpoint-", ".pt"
    text = name[len(prefix):-len(suffix)] if (
        name.startswith(prefix) and name.endswith(suffix)) else ""
    if not text.isdigit():
        raise ValueError(f"not a checkpoint name: {name}")
    return int(text)


def stage_order(plan):
    """Fold-major: finish a fold's teachers, then that fold's eight paired cells."""
    for fold in sorted({spec["fold"] for spec in plan["teachers"]}):
        for spec in plan["teachers"]:
            if spec["fold"] == fold:
                yield "teacher", spec
        for cell in plan["cells"]:
            if cell["fold"] == fold:
                yield "pair", cell


def _load_prior(root, plan):
    """Require byte-identical protocol identity before continuing an attempt."""
    root = Path(root)
    try:
        stored = json.loads((root / "plan.json").read_text(encoding="utf-8"))
        inputs = json.loads((root / "inputs.json").read_text(encoding="utf-8"))
    except OSError as error:
        error.add_note(f"cannot resume: stored attempt metadata is unreadable in {root}")
        raise
    except ValueError as error:
        raise ValueError(f"cannot resume: stored attempt metadata in {root} is not JSON") from error
    pins = stored.pop("source_sha256")
    if stored != plan:
        raise ValueError(f"stored plan in {root} differs from this invocation")
    return pins, inputs


def _reuse_teacher(root, spec):
    """Revalidate a finished teacher record and its checkpoint before reuse."""
    import torch

    from .reproduction.ssl_execution import (
        STRICT_SSL_EXECUTION_POLICY,
        validate_ssl_checkpoint_execution_policy,
    )

    path = Path(root) / ("teacher-" + spec["id"] + ".json")
    if not path.is_file():
        return None
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as error:
        raise ValueError(f"saved teacher record {path} is not valid JSON") from error
    if record.get("status") != "finished" or record.get("completed_steps") != SSL_STEPS:
        raise RuntimeError(f"saved teacher record {path} is not a complete stage")
    checkpoint = Path(record["checkpoint"])
    if not checkpoint.is_file() or sha256(checkpoint) != record.get("sha256"):
        raise RuntimeError(f"teacher checkpoint for {spec['id']} is missing or changed")
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    validate_ssl_checkpoint_execution_policy(payload, STRICT_SSL_EXECUTION_POLICY)
    if payload.get("global_step") != SSL_STEPS:
        raise RuntimeError(f"teacher checkpoint {checkpoint} has the wrong step")
    return {**record, "reused": True}


def _reuse_pair(root, cell):
    """Revalidate both finished arms, their endpoints and their evaluation records."""
    path = Path(root) / ("pair-" + cell["id"] + ".json")
    if not path.is_file():
        return None
    try:
        pair = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as error:
        raise ValueError(f"saved pair record {path} is not valid JSON") from error
    if pair.get("cell") != cell:
        raise RuntimeError(f"saved pair record {path} describes a different cell")
    for arm in ("baseline", "full"):
        result = pair.get(arm) or {}
        if result.get("status") != "finished" or result.get("completed_steps") != GT_STEPS:
            raise RuntimeError(f"saved {arm} result for {cell['id']} is not complete")
        if not isinstance(result.get("evaluation", {}).get("patients"), list):
            raise RuntimeError(f"saved {arm} result for {cell['id']} has no evaluation")
        endpoint = Path(root) / (cell["id"] + "-" + arm) / "endpoint.pt"
        if not endpoint.is_file():
            raise RuntimeError(f"endpoint for {cell['id']} {arm} is missing")
        recorded = result.get("endpoint_sha256")
        if recorded is not None and sha256(endpoint) != recorded:
            raise RuntimeError(f"endpoint for {cell['id']} {arm} changed")
    return pair


def _teacher_resume(root, spec):
    """Choose a validated checkpoint, or a fresh recovery directory.

    A directory holding no checkpoint cannot be continued (no optimizer/RNG state),
    so it is preserved untouched and the stage restarts in ``-attempt2``.
    """
    directory = Path(root) / ("ssl-" + spec["id"])
    if not directory.is_dir():
        return None, None, None
    points = sorted(directory.glob("checkpoint-*.pt"), key=_checkpoint_step)
    if points:
        step = _checkpoint_step(points[-1])
        if step > SSL_STEPS:
            raise RuntimeError(f"teacher checkpoint {points[-1]} is beyond the budget")
        return points[-1], directory, None
    recovery = Path(root) / ("ssl-" + spec["id"] + "-attempt2")
    if recovery.exists():
        raise FileExistsError(f"recovery directory already exists: {recovery}")
    return None, recovery, {"abandoned_directory": str(directory),
                            "reason": "terminated before the first checkpoint"}


def _gt_directory(root, cell, arm):
    base = Path(root) / (cell["id"] + "-" + arm)
    if not base.exists():
        return base
    recovery = Path(root) / (cell["id"] + "-" + arm + "-attempt2")
    if recovery.exists():
        raise FileExistsError(f"recovery directory already exists: {recovery}")
    return recovery


def _report_path(root):
    base = Path(root) / "report.json"
    if not base.exists():
        return base
    index = 1
    while (Path(root) / f"report-resume-{index}.json").exists():
        index += 1
    return Path(root) / f"report-resume-{index}.json"


def run_ssl(spec, plan, root, budget, volumes, *, resume_path=None, directory=None):
    import torch

    from .reproduction import augment, train
    from .reproduction.protocol import (
        group_classes,
        leave_one_organ_classes,
        patient_split,
    )
    from .reproduction.ssl_execution import (
        STRICT_SSL_EXECUTION_POLICY,
        ssl_execution_context,
        validate_ssl_checkpoint_execution_policy,
    )
    from .weight_sweep import TrainOnlyVolumes, require_finite_training_state

    stage = "ssl-" + spec["id"]
    run_dir = Path(directory) if directory is not None else Path(root) / stage
    start_step = _checkpoint_step(resume_path) if resume_path is not None else 0
    config = train.TrainConfig(processed=plan["processed"], run_dir=str(run_dir),
                               weights=plan["weights"], fold=spec["fold"],
                               setting=spec["setting"], novel_class=spec["novel_class"],
                               seed=plan["seed"], steps=SSL_STEPS, snapshot_every=500,
                               device="xpu", execution_policy=STRICT_SSL_EXECUTION_POLICY,
                               resume=None if resume_path is None else str(resume_path))
    with ssl_execution_context(STRICT_SSL_EXECUTION_POLICY):
        augment.reseed(plan["seed"])
        device = train.resolve_device("xpu")
        guarded = TrainOnlyVolumes(volumes, spec["fold"])
        split = patient_split(guarded.patient_ids, spec["fold"])
        base, novel = (group_classes(0) if spec["novel_class"] is None else
                       leave_one_organ_classes(spec["novel_class"]))
        model = train.build_model(plan["weights"], device)
        controller = train.SSLController(config, model, guarded, split=split,
                                         train_classes=base, test_classes=novel, device=device)
        handles = budget.attach(controller.optimizer, stage, controller)
        try:
            summary = controller.run()
            require_finite_training_state(model, controller.optimizer)
        finally:
            for handle in handles:
                handle.remove()
        if int(summary["resumed_from_step"] or 0) != start_step:
            raise RuntimeError("teacher resumed from an unexpected step")
        checkpoint = run_dir / f"checkpoint-{controller.step:08d}.pt"
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        validate_ssl_checkpoint_execution_policy(payload, STRICT_SSL_EXECUTION_POLICY)
        # Validate the complete saved schema/provenance; do not restore or resume.
        controller._validate_resume(payload)
        if payload["global_step"] != summary["steps_executed"]:
            raise RuntimeError("teacher checkpoint/summary progress disagree")
        result = {"status": summary["state"], "completed_steps": summary["steps_executed"],
                  "resumed_from_step": start_step, "snapshot_every": 500,
                  "checkpoint": str(checkpoint), "sha256": sha256(checkpoint),
                  "summary": summary, "read_train_ids": sorted(guarded.read_ids)}
    return result


def run_gt(cell, arm, teacher, plan, root, budget, volumes, *, directory=None):
    import torch

    from . import simple_repro as simple
    from .reproduction.execution import (
        COMPOSITE_CE,
        STRICT_EXECUTION_POLICY,
        execution_context,
    )
    from .weight_sweep import (
        TrainOnlyVolumes,
        digest_tree,
        require_finite_training_state,
    )

    stage = cell["id"] + "-" + arm
    directory = Path(directory) if directory is not None else Path(root) / stage
    directory.mkdir()
    guarded = TrainOnlyVolumes(volumes, cell["fold"])
    split, base = validate_pair_pools(guarded, cell)
    context = simple.SSLContext(fold=cell["fold"], setting=cell["setting"],
                                novel_class=cell["novel_class"], split=split,
                                dataset_manifest_sha256=MANIFEST_SHA, step=SSL_STEPS,
                                sha256=teacher["sha256"])
    optimizer_box, handles = [], []
    stream_digest = hashlib.sha256()

    def observe(optimizer):
        optimizer_box.append(optimizer)
        handles.extend(budget.attach(optimizer, stage))

    with execution_context(STRICT_EXECUTION_POLICY):
        simple.seed_all(plan["seed"])
        model, initialization = simple.build_model(
            arm, ssl_init=teacher["checkpoint"], device="xpu", pcm_loss="historical",
            seed=plan["seed"], ssl_context=context)
        initial_sha = digest_tree(model.state_dict())
        with exclusive_text(directory / "history.jsonl") as stream:
            def log(step, entry):
                stream_digest.update(entry["episode"]["fingerprint"].encode())
                stream.write(json.dumps(entry, allow_nan=False) + "\n")
                stream.flush()
                if step % 500 == 0:
                    require_finite_training_state(model, optimizer_box[0])
                    print(json.dumps({"stage": stage, "step": step, "loss": entry["total"]}),
                          flush=True)
            try:
                history = simple.train_gt(
                    model, guarded, split, base, plan["seed"] + 1, GT_STEPS, "xpu",
                    lambda_be=plan["lambda_be"], setting=cell["setting"], log=log,
                    pair_policy=cell["pair_policy"], ce_implementation=COMPOSITE_CE,
                    stop_requested=budget.stop_requested, optimizer_observer=observe)
                require_finite_training_state(model, optimizer_box[0])
            finally:
                for handle in handles:
                    handle.remove()
        finished = len(history) == GT_STEPS and not budget.stop_requested()
        result = {"status": "finished" if finished else "interrupted",
                  "completed_steps": len(history), "initial_state_sha256": initial_sha,
                  "episode_stream_sha256": stream_digest.hexdigest(),
                  "ssl": initialization, "cell": cell, "arm": arm,
                  "seed": plan["seed"], "lambda_be": plan["lambda_be"],
                  "pcm_loss": "historical", "ce_implementation": COMPOSITE_CE,
                  "execution_policy": STRICT_EXECUTION_POLICY,
                  "read_train_ids": sorted(guarded.read_ids), "resume_supported": False}
        budget.storage_check()
        artifact = directory / ("endpoint.pt" if finished else "partial.pt")
        simple._publish_checkpoint(
            {"model": model.state_dict(), "result": result,
             "artifact": "model-only-no-resume", "resume_supported": False},
            artifact)
        result["artifact"] = str(artifact)
        result["endpoint_sha256"] = sha256(artifact)
        if finished:
            bank_before = digest_tree((model.crr.memory, model.crr.valid))
            if bool(model.crr.valid[cell["novel_class"] - 1].any()):
                raise RuntimeError("novel semantic-memory row was populated during GT")

            def finite_logits(_model, _args, outputs):
                if not bool(torch.isfinite(outputs["logits"]).all()):
                    raise RuntimeError("nonfinite fixed-endpoint evaluation logits")
            hook = model.register_forward_hook(finite_logits)
            try:
                result["evaluation"] = simple.evaluate(model, volumes, cell["fold"],
                                                         cell["novel_class"], "xpu")
            finally:
                hook.remove()
            if digest_tree((model.crr.memory, model.crr.valid)) != bank_before:
                raise RuntimeError("evaluation changed the frozen semantic bank")
            scores = result["evaluation"]["patients"]
            expected_ids = {str(pid) for pid in split["query_ids"]}
            if ({row["patient_id"] for row in scores} != expected_ids or len(scores) != 4
                    or any(not math.isfinite(row["dice"]) or not 0 <= row["dice"] <= 1
                           for row in scores)):
                raise RuntimeError("evaluation omitted query volumes or returned invalid Dice")
        publish(directory / "result.json", result)
    return result


def validate_stage(result, steps, expected, attempted, completed):
    if result.get("status") == "interrupted":
        raise Stopped("stage interrupted; no automatic resume or promotion")
    if (result.get("status") != "finished" or result.get("completed_steps") != steps
            or attempted != expected or completed != expected):
        raise RuntimeError("semantic stage completion or physical optimizer counts disagree")


def aggregate(pairs):
    rows = []
    for pair in pairs:
        for arm in ("baseline", "full"):
            result = pair[arm]
            rows.append({"fold": pair["cell"]["fold"],
                         "novel_class": pair["cell"]["novel_class"],
                         "setting": pair["cell"]["setting"], "arm": arm,
                         "dice": result["evaluation"]["mean_foreground_dice"]})
    summaries = {}
    for axis in ("fold", "novel_class", "setting", "overall"):
        values = sorted({row[axis] for row in rows}) if axis != "overall" else ["all"]
        summaries[axis] = [{"value": value, **{
            arm: sum(r["dice"] for r in rows if r["arm"] == arm
                     and (axis == "overall" or r[axis] == value)) /
                 sum(r["arm"] == arm and (axis == "overall" or r[axis] == value) for r in rows)
            for arm in ("baseline", "full")}} for value in values]
    return summaries


def execute(plan, root, *, ssl_worker=None, gt_worker=None, volumes=None, resume=False):
    """Run the fixed grid; ``resume`` revalidates and reuses finished stages only."""
    ssl_worker = run_ssl if ssl_worker is None else ssl_worker
    gt_worker = run_gt if gt_worker is None else gt_worker
    root = Path(root)
    stored_pins = stored_inputs = None
    if resume:
        if not root.is_dir():
            raise FileNotFoundError(f"cannot resume: {root} does not exist")
        stored_pins, stored_inputs = _load_prior(root, plan)
    else:
        root.mkdir(parents=True, exist_ok=False)
    acquire_lock(root)
    pins = source_hashes()
    if stored_pins is not None and scientific_hashes(pins) != scientific_hashes(stored_pins):
        raise RuntimeError("scientific source changed since the first attempt")
    budget = Budget(root, plan, resume=resume)
    report = {"status": "running", "teachers": {}, "pairs": [], "plan": plan,
              "resumed": bool(resume), "prior_calls": dict(budget.prior)}
    primary = None
    try:
        inputs = {}
        if not resume:
            publish(root / "plan.json", {**plan, "source_sha256": pins})
        if volumes is None:
            import torch

            from . import simple_repro as simple
            manifest_path = Path(plan["processed"]) / "manifest.json"
            if sha256(manifest_path) != MANIFEST_SHA:
                raise ValueError("processed cohort differs from audited CHAOS manifest")
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            paths = [Path(plan["weights"]), manifest_path]
            paths += [Path(plan["processed"]) / row[key] for row in manifest["subjects"]
                      for key in ("npz", "pseudo_npz")]
            inputs = {str(path): sha256(path) for path in paths}
            simple.resolve_device("xpu")  # Explicit failure; never a CPU fallback.
            torch.set_num_threads(1)
            volumes = simple.load_volumes(plan["processed"])
            # All eligibility decisions are training-only and precede any model/evaluation.
            from .weight_sweep import TrainOnlyVolumes
            for cell in plan["cells"]:
                validate_pair_pools(TrainOnlyVolumes(volumes, cell["fold"]), cell)
        if resume:
            if inputs != stored_inputs:
                raise RuntimeError("input artifacts changed since the first attempt")
        else:
            publish(root / "inputs.json", inputs)
        with stop_guard(budget):
            for kind, spec in stage_order(plan):
                if budget.stop_requested():
                    raise Stopped(budget.reason)
                if source_hashes() != pins or any(sha256(p) != h for p, h in inputs.items()):
                    raise RuntimeError("source or input changed after freeze")
                budget.storage_check()
                if kind == "teacher":
                    record = _reuse_teacher(root, spec) if resume else None
                    if record is not None:
                        report["teachers"][spec["id"]] = record
                        budget.finish_stage(SSL_STEPS)
                        write_progress(root, report)
                        continue
                    resume_path, directory, abandoned = (None, None, None)
                    if resume:
                        resume_path, directory, abandoned = _teacher_resume(root, spec)
                    before = budget.attempted, budget.completed
                    result = ssl_worker(spec, plan, root, budget, volumes,
                                        resume_path=resume_path, directory=directory)
                    if abandoned is not None:
                        result = {**result, "prior_attempt": abandoned}
                    validate_stage(result, SSL_STEPS,
                                   SSL_STEPS - int(result.get("resumed_from_step") or 0),
                                   budget.attempted - before[0],
                                   budget.completed - before[1])
                    report["teachers"][spec["id"]] = result
                    budget.finish_stage(SSL_STEPS)
                    publish(root / ("teacher-" + spec["id"] + ".json"), result)
                else:
                    pair = _reuse_pair(root, spec) if resume else None
                    if pair is not None:
                        report["pairs"].append(pair)
                        budget.finish_stage(2 * GT_STEPS)
                        write_progress(root, report)
                        continue
                    pair = {"cell": spec}
                    report["pairs"].append(pair)
                    for arm in plan["arms"]:
                        if budget.stop_requested():
                            raise Stopped(budget.reason)
                        if (source_hashes() != pins
                                or any(sha256(p) != h for p, h in inputs.items())):
                            raise RuntimeError("source or input changed after freeze")
                        budget.storage_check()
                        directory = _gt_directory(root, spec, arm) if resume else None
                        before = budget.attempted, budget.completed
                        result = gt_worker(spec, arm, report["teachers"][spec["teacher"]],
                                           plan, root, budget, volumes, directory=directory)
                        validate_stage(result, GT_STEPS, GT_STEPS,
                                       budget.attempted - before[0],
                                       budget.completed - before[1])
                        pair[arm] = result
                        budget.finish_stage(GT_STEPS)
                    for key in ("initial_state_sha256", "episode_stream_sha256"):
                        if pair["baseline"][key] != pair["full"][key]:
                            raise RuntimeError(f"paired {key} mismatch")
                    publish(root / ("pair-" + spec["id"] + ".json"), pair)
                write_progress(root, report)
            budget.storage_check()
            if (budget.stop_requested() or source_hashes() != pins
                    or any(sha256(p) != h for p, h in inputs.items())):
                raise Stopped("final stop/source/input-integrity gate")
            if budget.planned != MAX_CALLS:
                raise RuntimeError("planned stage-call accounting disagrees")
            if len(report["pairs"]) != 40 or len(report["teachers"]) != 25:
                raise RuntimeError("coverage is incomplete")
            report["aggregates"] = aggregate(report["pairs"])
            report["status"] = "completed-fixed-40-config-paired-coverage"
    except BaseException as error:
        primary = error
        report["status"] = "interrupted" if isinstance(error, Stopped) else "failed"
        report["error"] = f"{type(error).__name__}: {error}"
    finally:
        report["budget"] = budget.summary()
        try:
            budget.files.close()
            write_progress(root, report)
            publish(_report_path(root), report)
        except BaseException as error:
            if primary is None:
                raise
            primary.add_note(f"report finalization failed: {error}")
    if primary is not None:
        raise primary
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed", default="data/chaos/processed")
    parser.add_argument("--weights", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--resume-existing", action="store_true",
                        help="continue a validated existing --out root")
    args = parser.parse_args(argv)
    plan = build_plan(args.processed, args.weights)
    if not args.execute:
        if args.resume_existing:
            parser.error("--resume-existing requires --execute")
        print(json.dumps(plan, indent=2, sort_keys=True))
        return plan
    return execute(plan, args.out, resume=args.resume_existing)


if __name__ == "__main__":
    main()
