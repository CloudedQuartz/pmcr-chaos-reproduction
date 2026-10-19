"""Fixed CHAOS coverage: 25 fresh SSL teachers and 40 paired GT comparisons.

Default invocation only prints a plan. Execution is sequential, XPU-only, fresh-output
only, and deliberately has no retry/resume facility. This is an independent reduced-
budget reconstruction, not author code or paper parity. The historical RMS/cosine
PCM, lambda_BE=0.05, Dice-on baseline, two logged single-source exceptions, and
frozen-bank P=3 ROI inference are explicit local conventions.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import signal
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path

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
def exclusive_text(path):
    """Own the stream and preserve a primary error if closing also fails."""
    primary = None
    try:
        with open(path, "x", encoding="utf-8") as stream:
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


class Stopped(RuntimeError):
    pass


class Budget:
    """One cumulative ledger, outside SSLController's guarded per-teacher roots."""
    def __init__(self, root, plan):
        self.root, self.plan = Path(root), plan
        self.start = time.monotonic()
        self.attempted = self.completed = 0
        self.stopped = False
        self.reason = None
        self.files = ExitStack()
        self.journal = self.files.enter_context(
            exclusive_text(self.root / "optimizer-calls.jsonl"))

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
                                      "completed": self.completed}) + "\n")
        self.journal.flush()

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


def run_ssl(spec, plan, root, budget, volumes):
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
    run_dir = root / stage  # Controller alone owns its exact guarded contents.
    config = train.TrainConfig(processed=plan["processed"], run_dir=str(run_dir),
                               weights=plan["weights"], fold=spec["fold"],
                               setting=spec["setting"], novel_class=spec["novel_class"],
                               seed=plan["seed"], steps=SSL_STEPS, snapshot_every=0,
                               device="xpu", execution_policy=STRICT_SSL_EXECUTION_POLICY)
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
        checkpoint = run_dir / f"checkpoint-{controller.step:08d}.pt"
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        validate_ssl_checkpoint_execution_policy(payload, STRICT_SSL_EXECUTION_POLICY)
        # Validate the complete saved schema/provenance; do not restore or resume.
        controller._validate_resume(payload)
        if payload["global_step"] != summary["steps_executed"]:
            raise RuntimeError("teacher checkpoint/summary progress disagree")
        result = {"status": summary["state"], "completed_steps": summary["steps_executed"],
                  "checkpoint": str(checkpoint), "sha256": sha256(checkpoint),
                  "summary": summary, "read_train_ids": sorted(guarded.read_ids)}
    return result


def run_gt(cell, arm, teacher, plan, root, budget, volumes):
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
    directory = root / stage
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
        simple._publish_checkpoint(
            {"model": model.state_dict(), "result": result,
             "artifact": "model-only-no-resume", "resume_supported": False},
            directory / ("endpoint.pt" if finished else "partial.pt"))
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


def validate_stage(result, steps, attempted, completed):
    if result.get("status") == "interrupted":
        raise Stopped("stage interrupted; no automatic resume or promotion")
    if (result.get("status") != "finished" or result.get("completed_steps") != steps
            or attempted != steps or completed != steps):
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


def execute(plan, root, *, ssl_worker=None, gt_worker=None, volumes=None):
    """Injected workers support CPU controls; the real CLI never injects them."""
    ssl_worker = run_ssl if ssl_worker is None else ssl_worker
    gt_worker = run_gt if gt_worker is None else gt_worker
    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    budget = Budget(root, plan)
    report = {"status": "running", "teachers": {}, "pairs": [], "plan": plan}
    primary = None
    try:
        pins = source_hashes()
        inputs = {}
        publish(root / "plan.json", {**plan, "source_sha256": pins})
        if volumes is None:
            import torch

            from . import simple_repro as simple
            if sha256(Path(plan["processed"]) / "manifest.json") != MANIFEST_SHA:
                raise ValueError("processed cohort differs from audited CHAOS manifest")
            manifest_path = Path(plan["processed"]) / "manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            paths = [Path(plan["weights"]), manifest_path]
            paths += [Path(plan["processed"]) / row[key] for row in manifest["subjects"]
                      for key in ("npz", "pseudo_npz")]
            inputs = {str(path): sha256(path) for path in paths}
            publish(root / "inputs.json", inputs)
            simple.resolve_device("xpu")  # Explicit failure; never a CPU fallback.
            torch.set_num_threads(1)
            volumes = simple.load_volumes(plan["processed"])
            # All eligibility decisions are training-only and precede any model/evaluation.
            from .weight_sweep import TrainOnlyVolumes
            for cell in plan["cells"]:
                validate_pair_pools(TrainOnlyVolumes(volumes, cell["fold"]), cell)
        with stop_guard(budget):
            for spec in plan["teachers"]:
                if budget.stop_requested():
                    raise Stopped(budget.reason)
                if source_hashes() != pins or any(sha256(p) != h for p, h in inputs.items()):
                    raise RuntimeError("source or input changed after freeze")
                budget.storage_check()
                before = budget.attempted, budget.completed
                result = ssl_worker(spec, plan, root, budget, volumes)
                report["teachers"][spec["id"]] = result
                validate_stage(result, SSL_STEPS, budget.attempted - before[0],
                               budget.completed - before[1])
                publish(root / ("teacher-" + spec["id"] + ".json"), result)
            for cell in plan["cells"]:
                pair = {"cell": cell}
                report["pairs"].append(pair)
                for arm in plan["arms"]:
                    if budget.stop_requested():
                        raise Stopped(budget.reason)
                    if source_hashes() != pins or any(sha256(p) != h for p, h in inputs.items()):
                        raise RuntimeError("source or input changed after freeze")
                    budget.storage_check()
                    before = budget.attempted, budget.completed
                    result = gt_worker(cell, arm, report["teachers"][cell["teacher"]],
                                       plan, root, budget, volumes)
                    pair[arm] = result
                    validate_stage(result, GT_STEPS, budget.attempted - before[0],
                                   budget.completed - before[1])
                for key in ("initial_state_sha256", "episode_stream_sha256"):
                    if pair["baseline"][key] != pair["full"][key]:
                        raise RuntimeError(f"paired {key} mismatch")
                publish(root / ("pair-" + cell["id"] + ".json"), pair)
            budget.storage_check()
            if (budget.stop_requested() or source_hashes() != pins
                    or any(sha256(p) != h for p, h in inputs.items())):
                raise Stopped("final stop/source/input-integrity gate")
            if budget.attempted != MAX_CALLS or budget.completed != MAX_CALLS:
                raise RuntimeError("whole-grid optimizer counts disagree")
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
            publish(root / "report.json", report)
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
    args = parser.parse_args(argv)
    plan = build_plan(args.processed, args.weights)
    if not args.execute:
        print(json.dumps(plan, indent=2, sort_keys=True))
        return plan
    return execute(plan, args.out)


if __name__ == "__main__":
    main()
