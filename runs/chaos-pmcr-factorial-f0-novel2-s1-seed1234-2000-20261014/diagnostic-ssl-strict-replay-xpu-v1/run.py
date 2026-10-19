"""Fresh real-CHAOS strict-SSL foundational model replay (single-use diagnostic).

The verified strict SSL execution policy now exists in ``pmcr/reproduction`` and
this driver is the bounded replay that must run before any real SSL training.
It performs exactly eight physical SGD calls: four uninterrupted updates on arm
A, two updates on a fresh arm B, an immediate whole-payload save/restore into a
fresh arm C, and two continuation updates on C.  A/B must agree exactly at step
zero, A/B must reproduce the step-2 trajectory inside the preregistered
continuation tolerances before B is serialised, and A4/C4 must reproduce the
same continuation bitwise-exactly for every discrete field.

Budget is preregistered and separate from the completed 216-call GT pilot:
eight optimizer calls, 200 cooperative seconds, a 1.2 GiB new-root artifact
floor and the existing 10 GiB free-disk floor.  There is no retry, no variant
selection, no automatic teacher/configuration queueing and no native launch from
this file: ``main`` requires a real XPU device and fails closed otherwise.
CPU-only tests inject an explicit tiny fixture factory through ``run_replay``.
"""
from __future__ import annotations

import copy
import gc
import json
import os
import runpy
import signal
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
PARENT = ROOT.parent
REPO = ROOT.parents[2]
sys.path.insert(0, str(REPO))

from pmcr.reproduction import augment, diagnose as diag, diagnose_history as history, train
from pmcr.reproduction.data import ChaosVolumes
from pmcr.reproduction.model import COCOResNet101Encoder, SSLALPNet
from pmcr.reproduction.ssl_execution import (
    SSL_COMPOSITE_CE,
    STRICT_SSL_EXECUTION_POLICY,
    ssl_execution_context,
    ssl_execution_policy_metadata,
)

V1_PATH = PARENT / "experimental-clip1-pilot-v1" / "run.py"
V2_PATH = PARENT / "diagnostic-deterministic-replay-xpu-v2" / "run.py"
V6_PATH = PARENT / "experimental-clip1-pilot-v6-strict" / "run.py"
SPEC_PATH = PARENT / "experiment_spec.json"
TEACHER_MANIFEST = REPO / "runs/chaos-alp-f0-g0-10k-20261003-main-recovery/manifest.json"
HISTORICAL_ARCHIVE = PARENT / "deterministic-execution-proposal-v1" / "source-after.json"

# Frozen helpers, executed without their __main__ bodies.
D = runpy.run_path(str(V1_PATH), run_name="ssl_strict_replay_v1_reuse")
D6 = runpy.run_path(str(V6_PATH), run_name="ssl_strict_replay_v6_reuse")

Budget, GateFailure = D["Budget"], D["GateFailure"]
compare_state, snapshot = D["compare_state"], D["snapshot"]
training_source_hashes = D["training_source_hashes"]
cpu_copy, extra_state = D6["cpu_copy"], D6["extra_state"]
write_json = D6["write_json"]
sha = train._sha256_file

LIMIT = 1288490188  # floor(1.2 GiB)
MAX_UPDATES = 8
MAX_SECONDS = 200
PHASE = "ssl-strict-replay-xpu-v1"
REPORT_NAME = "ssl_strict_replay_report.json"
SNAPSHOT_RESERVE = 400 * 1024**2
ROOT_ALLOWED = {"run.py", "test_driver.py", "contract.json", "manifest.json", "__pycache__"}
STAGE_STEPS = {"a": 4, "b": 2, "resumed": 4}


# -- reusable primitives -----------------------------------------------------


def require_native_device(device):
    """Native path only: no CPU fallback and no substituted device."""
    if getattr(device, "type", None) != "xpu":
        raise RuntimeError("native XPU execution is required; no CPU fallback or device substitution")
    return device


def ssl_extra_state(controller):
    """Whole non-payload runtime identity: modes, trainability, policy routing."""
    state = extra_state(controller)
    state.update({
        "ssl_ce_implementation": getattr(controller.model, "ssl_ce_implementation", None),
        "execution_policy": controller.config.execution_policy,
        "strict_execution": bool(controller.config.strict_execution),
        "device": str(controller.device),
        "steps_requested": int(controller.config.steps),
        "parameter_count": sum(1 for _ in controller.model.parameters()),
        "trainable_parameter_count": sum(1 for p in controller.model.parameters() if p.requires_grad),
        "semantic_memory_attached": getattr(controller.model, "semantic_memory", None) is not None,
    })
    return state


def architecture_checks(controller, *, native):
    """Reject any PCM/CRR/semantic-memory or reduced native model configuration."""
    model = controller.model
    if not isinstance(model, SSLALPNet):
        raise GateFailure("strict SSL replay requires the reference SSLALPNet")
    if getattr(model, "ssl_ce_implementation", None) != SSL_COMPOSITE_CE:
        raise GateFailure("strict SSL replay requires the composite CE routing")
    if any(m is not None for m in (getattr(model, "pcm", None), getattr(model, "crr", None))):
        raise GateFailure("PCM/CRR modules are prohibited in the SSL replay")
    if getattr(model, "semantic_memory", None) is not None:
        raise GateFailure("semantic-memory components are prohibited in the SSL objective")
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            raise GateFailure(f"unexpected frozen parameter in full-trainable SSL model: {name}")
    checks: dict = {"strict_sslalpnet_full_trainable_no_auxiliary_modules": True}
    if not native:
        return checks
    encoder = getattr(model, "encoder", None)
    parameters = sum(p.numel() for p in model.parameters())
    if not isinstance(encoder, COCOResNet101Encoder):
        raise GateFailure("native replay requires the COCO ResNet101 encoder")
    if getattr(encoder, "output_stride", None) != 8 or getattr(model, "channels", None) != 256:
        raise GateFailure("native replay requires OS8 and 256 encoder channels")
    if parameters <= 40_000_000:
        raise GateFailure(f"native replay requires >40M parameters, found {parameters}")
    checks.update({"coco_resnet101_os8_c256": True, "parameter_count": parameters})
    return checks


def episode_probe(controller, count=3):
    """Hash the next complete augmented episodes, restoring every RNG and mode.

    ``sample_episode`` returns CPU images, support/query masks and provenance;
    the digest covers all of them.  Global RNGs and the controller's sampler RNG
    are restored so probing never advances the training stream, and a failed
    restoration is a hard error rather than silent drift.
    """
    before = history._value_digest(train.capture_rng_state())
    rng = train.capture_rng_state()
    sampler = copy.deepcopy(controller.rng.get_state())
    modes = {name: module.training for name, module in controller.model.named_modules()}
    try:
        return [history._value_digest(controller.sample_episode()) for _ in range(count)]
    finally:
        controller.rng.set_state(sampler)
        train.restore_rng_state(rng)
        for name, module in controller.model.named_modules():
            module.training = modes[name]
        if history._value_digest(train.capture_rng_state()) != before:
            raise GateFailure("episode probe failed to restore the global RNG state")


def do_updates(controller, count, directory, budget):
    """One attach per controller; physical SGD count is counted before the call."""
    if count < 1:
        raise ValueError("update count must be positive")
    optimizer = controller.optimizer
    if getattr(optimizer, "_strict_ssl_replay_attached", False):
        raise GateFailure("optimizer would be attached to the replay budget twice")
    budget.attach(controller)
    optimizer._strict_ssl_replay_attached = True
    records = []
    for _ in range(count):
        controller._require_execution()
        budget.check()
        # The SSL loop contract: the driver advances the step before train_step.
        controller.step += 1
        record = controller.train_step()
        with open(directory / "metrics.jsonl", "a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
        records.append(record)
    return records


def ssl_replay_fields(left, right, *, continuation=False):
    """Exact discrete/identity replay; numerical tolerance only where preregistered."""
    if not isinstance(left, dict) or not isinstance(right, dict) or set(left) != set(right):
        raise GateFailure("SSL payload schema differs")
    for name in sorted(left):
        if name == "config":
            if set(left[name]) != set(right[name]):
                raise GateFailure("SSL config schema differs")
            for key in sorted(left[name]):
                if key in ("run_dir", "resume"):  # per-stage paths only
                    continue
                compare_state(left[name][key], right[name][key], label=f"config.{key}")
        elif name in ("model", "optimizer"):
            compare_state(left[name], right[name], numerical=continuation, label=name)
        else:
            compare_state(left[name], right[name], label=name)
    return True


def read_ssl_payload(path):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or payload.get("format") != train.CHECKPOINT_FORMAT:
        raise GateFailure(f"unsupported SSL checkpoint format in {path}")
    return payload


def release(device):
    gc.collect()
    if device.type == "xpu":
        torch.xpu.empty_cache()


# -- replay ------------------------------------------------------------------


def run_replay(factory, budget, root, report, *, native, require_positive_alignment):
    """Budget-bounded 4 + 2 + 2 replay; ``factory(directory, resume)`` builds a controller."""
    report["replay_checks"] = {}
    report["native"] = bool(native)
    report["positive_alignment_gate"] = "required" if require_positive_alignment else "disabled-cpu-fixture"
    checks = report["replay_checks"]
    with ssl_execution_context(STRICT_SSL_EXECUTION_POLICY):
        for name in STAGE_STEPS:
            if (root / name).exists():
                raise GateFailure(f"stage directory is not fresh: {root / name}")
        budget.phase = f"{PHASE}:uninterrupted-arm-a"
        report["earliest_phase"] = budget.phase
        a = factory(root / "a", None)
        device = a.device
        report["architecture"] = architecture_checks(a, native=native)
        checks["strict_model_configuration"] = True
        initial = cpu_copy(a._checkpoint_payload())
        initial_extra = ssl_extra_state(a)
        initial_episodes = episode_probe(a)
        a._validate_resume(a._checkpoint_payload())  # strict live payload + whole scheduler
        checks["live_initial_payload_schema_validated"] = True
        saved = {}
        original_train = a.train_step

        def observe_midpoint():
            result = original_train()
            if a.step == 2:
                saved["payload"] = cpu_copy(a._checkpoint_payload())
                saved["extra"] = ssl_extra_state(a)
                saved["episodes"] = episode_probe(a)
            return result

        a.train_step = observe_midpoint
        records_a = do_updates(a, 4, root / "a", budget)
        final_extra = ssl_extra_state(a)
        final_episodes = episode_probe(a)
        positive = bool(any(float(r["alignment"]) > 0 for r in records_a))
        if require_positive_alignment and not positive:
            raise GateFailure("no positive alignment loss was exercised in the uninterrupted arm")
        if not any(bool(v["momentum_buffer"].any()) for v in a.optimizer.state.values()
                   if "momentum_buffer" in v):
            raise GateFailure("the replay did not exercise nonzero SGD momentum")
        checks["positive_alignment_observed"] = positive or not require_positive_alignment
        checks["nonzero_sgd_momentum_observed"] = True
        a_path = snapshot(a, root / "a", budget)
        del a, original_train
        release(device)

        budget.phase = f"{PHASE}:fresh-arm-b"
        report["earliest_phase"] = budget.phase
        b = factory(root / "b", None)
        ssl_replay_fields(initial, b._checkpoint_payload())
        compare_state(initial_extra, ssl_extra_state(b), label="initial extra state")
        if initial_episodes != episode_probe(b):
            raise GateFailure("initial complete augmented episode identity differs")
        checks["initial_payload_extra_and_input_identity_exact"] = True
        b_initial_episodes = initial_episodes
        del initial, initial_extra
        records_b = do_updates(b, 2, root / "b", budget)
        b_mid = cpu_copy(b._checkpoint_payload())
        report["midpoint_exact_digest_equal"] = (
            history._value_digest(saved["payload"]["model"]) == history._value_digest(b_mid["model"]))
        ssl_replay_fields(saved["payload"], b_mid, continuation=True)
        compare_state(saved["extra"], ssl_extra_state(b), label="midpoint extra state")
        if saved["episodes"] != episode_probe(b):
            raise GateFailure("midpoint augmented episode identity differs")
        checks["pre_serialization_trajectory_matches_original_tolerances"] = True
        del b_mid
        b_path = snapshot(b, root / "b", budget)
        del b
        release(device)

        budget.phase = f"{PHASE}:immediate-restore-arm-c"
        report["earliest_phase"] = budget.phase
        c = factory(root / "resumed", b_path)
        ssl_replay_fields(saved["payload"], c._checkpoint_payload())
        compare_state(saved["extra"], ssl_extra_state(c), label="restored extra state")
        restored_episodes = episode_probe(c)
        if saved["episodes"] != restored_episodes:
            raise GateFailure("restored augmented episode identity differs")
        checks["immediate_reload_exact_whole_payload"] = True
        records_c = do_updates(c, 2, root / "resumed", budget)
        c_final_episodes = episode_probe(c)
        if final_episodes != c_final_episodes:
            raise GateFailure("final complete augmented episode identity differs")
        compare_state(final_extra, ssl_extra_state(c), label="final extra state")
        c_path = snapshot(c, root / "resumed", budget)
        del c
        release(device)

        budget.phase = f"{PHASE}:continuation-comparison"
        report["earliest_phase"] = budget.phase
        ssl_replay_fields(read_ssl_payload(a_path), read_ssl_payload(c_path), continuation=True)
        checks["continuation_model_optimizer_scheduler_rng_metadata_input_replay"] = True
        if budget.attempted != MAX_UPDATES or budget.completed != MAX_UPDATES:
            raise GateFailure(f"unexpected physical optimizer count: {budget.summary()}")
        paths = (a_path, b_path, c_path)
        report["checkpoints"] = [str(path) for path in paths]
        report["checkpoint_steps"] = [int(read_ssl_payload(path)["global_step"]) for path in paths]
        report["artifact_bytes"] = sum(p.stat().st_size for p in root.rglob("*") if p.is_file())
        checks["exactly_three_checkpoints_at_4_2_4"] = (
            report["checkpoint_steps"] == [4, 2, 4]
            and len(list(root.rglob("checkpoint-*.pt"))) == 3)
        checks["episode_probe_rng_restoration_audited"] = True
        report["episode_hashes"] = {"a_initial": initial_episodes, "b_initial": b_initial_episodes,
                                    "a_midpoint": saved["episodes"], "a_final": final_episodes,
                                    "c_restored": restored_episodes, "c_final": c_final_episodes}
        report["metrics"] = {"a": records_a, "b": records_b, "c": records_c}
        report["status"] = "passed_fresh_real_chaos_strict_ssl_model_replay"
    return report


# -- finalization ------------------------------------------------------------


def finalize(report, budget, checks, primary, cleanup_errors):
    """Any failed cleanup/integrity check must override a passing replay status."""
    errors = list(cleanup_errors)
    try:
        report["budget"] = budget.summary()
    except BaseException as error:
        errors.append(f"budget finalization: {type(error).__name__}: {error}")
        if primary is None:
            primary = error
    report["integrity_checks"] = checks
    failed = sorted(name for name, value in checks.items() if value is not True)
    if failed:
        error = RuntimeError(f"integrity check failure: {failed}")
        errors.append(str(error))
        if primary is None:
            primary = error
    if errors and primary is None:
        primary = RuntimeError(f"finalization/cleanup failure: {errors}")
    report["finalization_errors"] = errors
    if primary is not None:
        report["status"] = "failed_ssl_strict_replay_diagnostic"
        report["error"] = f"{type(primary).__name__}: {primary}"
    return primary


def load_launch_contract():
    """Validate the parent-frozen launch manifest when it exists (optional pre-freeze)."""
    path = ROOT / "contract.json"
    if not path.is_file():
        return {"state": "absent-pre-freeze", "path": str(path), "expected_writer": "parent launch freeze"}
    contract = json.loads(path.read_text())
    files = contract.get("files")
    if not isinstance(files, dict):
        return {"state": "present-minimal", "path": str(path), "sha256": sha(path)}
    expected = {p.relative_to(REPO).as_posix() for folder in ("pmcr", "tests")
                for p in (REPO / folder).rglob("*.py") if "__pycache__" not in p.parts}
    expected.update(("README.md", Path(__file__).resolve().relative_to(REPO).as_posix(),
                     (ROOT / "test_driver.py").relative_to(REPO).as_posix()))
    if set(files) != expected:
        raise ValueError("launch contract source inventory differs from the current source")
    for name, digest in files.items():
        if sha(REPO / name) != digest:
            raise ValueError(f"launch contract pin mismatch: {name}")
    return {"state": "validated", "path": str(path), "sha256": sha(path), "files": len(files)}


def native_factory(common, weights, volumes):
    """Mirror ``train._train_locked``: reseed, build COCO ResNet101 model, then controller."""
    def factory(directory, resume):
        config = train.TrainConfig(
            processed=common["processed"], run_dir=str(directory), weights=str(weights),
            fold=0, group=0, setting=1, steps=4, seed=1234, device="xpu",
            resume=None if resume is None else str(resume), snapshot_every=0, log_every=1,
            execution_policy=STRICT_SSL_EXECUTION_POLICY)
        augment.reseed(config.seed)
        device = require_native_device(train.resolve_device(config.device))
        model = train.build_model(str(weights), device)
        split = train.patient_split(volumes.patient_ids, config.fold)
        train_classes, test_classes = train.leave_one_organ_classes(2)
        controller = train.SSLController(config, model, volumes, split=split,
                                         train_classes=train_classes, test_classes=test_classes,
                                         device=device)
        if resume is not None:
            controller._restore(resume)
        directory.mkdir(parents=True)
        return controller
    return factory


def main():
    if set(p.name for p in ROOT.iterdir()) - ROOT_ALLOWED:
        raise ValueError("ssl strict replay root is not fresh/single-use")
    source_paths = [p for folder in ("pmcr", "tests") for p in (REPO / folder).rglob("*.py")
                    if "__pycache__" not in p.parts]
    source_paths += [REPO / "README.md", Path(__file__).resolve(), ROOT / "test_driver.py"]
    pins = {path.relative_to(REPO).as_posix(): sha(path) for path in source_paths}
    helpers = {"v1": V1_PATH, "v2": V2_PATH, "v6": V6_PATH}
    helper_pins = {path.relative_to(REPO).as_posix(): sha(path) for path in helpers.values()}
    common = dict(history._validate_experiment_spec(json.loads(SPEC_PATH.read_text())))
    common["processed"] = str((REPO / common["processed"]).resolve())
    common["ssl_init"] = str((REPO / common["ssl_init"]).resolve())
    processed, ssl_init = Path(common["processed"]), Path(common["ssl_init"])
    if sha(ssl_init) != common["ssl_init_sha256"]:
        raise ValueError("source SSL checkpoint pin changed")
    if sha(processed / "manifest.json") != common["dataset_manifest_sha256"]:
        raise ValueError("dataset manifest pin changed")
    teacher = json.loads(TEACHER_MANIFEST.read_text())
    weights = (REPO / teacher["config"]["weights"]).resolve()
    coco_sha = teacher["coco_sha256"]
    if sha(weights) != coco_sha:
        raise ValueError("COCO encoder checkpoint hash differs from the teacher manifest")
    # CPU-only metadata read: only the weight path/hash are resolved here, and the
    # old SSL model state is never loaded into the fresh reference model.
    prior = torch.load(ssl_init, map_location="cpu", weights_only=True)
    if (REPO / prior["config"]["weights"]).resolve() != weights or prior["coco_sha256"] != coco_sha:
        raise ValueError("source SSL checkpoint does not resolve to the verified COCO weights")
    del prior
    manifest = json.loads((processed / "manifest.json").read_text())
    split = train.patient_split(manifest["patient_ids"], 0)
    held = tuple(diag.HELD_QUERY_IDS) + (diag.HELD_SUPPORT_ID,)
    if set(split["query_ids"]) != set(diag.HELD_QUERY_IDS) or split["support_id"] != diag.HELD_SUPPORT_ID:
        raise ValueError("fold-0 patient split no longer matches the held-out patient set")
    data_before = training_source_hashes(processed, split["train_ids"])
    if len(data_before) != 2 * len(split["train_ids"]):
        raise ValueError("training NPZ/pseudo-NPZ inventory differs")
    budget = Budget(ROOT, max_updates=MAX_UPDATES, seconds=MAX_SECONDS, max_bytes=LIMIT - 1024**2)
    old_mode = torch.are_deterministic_algorithms_enabled()
    old_warn = torch.is_deterministic_algorithms_warn_only_enabled()
    old_handler = signal.getsignal(signal.SIGINT)
    report = {
        "kind": "fresh-real-chaos-strict-ssl-model-replay-xpu-v1",
        "phase": PHASE,
        "execution_policy": ssl_execution_policy_metadata(STRICT_SSL_EXECUTION_POLICY),
        "pid": os.getpid(),
        "preregistered_verification_budget": {
            "maximum_physical_optimizer_updates": MAX_UPDATES, "maximum_wall_seconds": MAX_SECONDS,
            "maximum_artifact_bytes": LIMIT, "snapshot_reserve_bytes": SNAPSHOT_RESERVE,
            "free_disk_floor_bytes": 10 * 1024**3,
            "deadline_enforcement": "cooperative operation-boundary checks; no in-flight kernel preemption"},
        "closed_prior_pilot": {"gt_pilot_optimizer_calls": 216, "closed": True,
                               "reset_or_relabelled_by_this_probe": False},
        "new_scoped_phase": {"name": PHASE, "status": "in_progress",
                             "optimizer_calls": {"attempted": 0, "completed": 0}},
        "automatic_queueing": {"teachers": 25, "configurations": 40, "scheduled_from_this_probe": False},
        "native_execution": {"required": True, "device": "xpu", "cpu_fallback": False,
                             "model_downscaling": False},
        "semantic_memory_concept_ssl": {"introduced": False},
        "held_query_access": False,
        "source_sha256": pins, "helper_sha256": {role: sha(path) for role, path in helpers.items()},
        "historical_baseline_v2_source_archive": {
            "path": str(HISTORICAL_ARCHIVE), "sha256": sha(HISTORICAL_ARCHIVE),
            "validates_current_modified_ssl_source": False,
            "note": "pre-SSL-integration archive retained for history only"},
        "coco_weights": {"teacher_manifest": str(TEACHER_MANIFEST), "path": str(weights),
                         "coco_sha256": coco_sha},
        "source_ssl_checkpoint": {"path": str(ssl_init), "read": "cpu-weights-only",
                                  "initialized_from_old_ssl_model": False},
        "processed_manifest_sha256": common["dataset_manifest_sha256"],
        "held_patient_ids": list(held),
        "training_file_sha256": data_before,
        "training_files_hashed": len(data_before),
        "earliest_phase": "setup",
    }
    primary = None
    volumes = None
    checks = {}
    try:
        signal.signal(signal.SIGINT, lambda signum, frame: setattr(budget, "interrupted", True))
        report["launch_contract"] = load_launch_contract()
        volumes = diag._VolumeGuard(ChaosVolumes(processed), held)
        run_replay(native_factory(common, weights, volumes), budget, ROOT, report,
                   native=True, require_positive_alignment=True)
    except BaseException as error:
        primary = error
        report.update(status="failed_ssl_strict_replay_diagnostic",
                      error=f"{type(error).__name__}: {error}")
    finally:
        cleanup_errors = []
        try:
            torch.xpu.synchronize()
        except BaseException as error:
            cleanup_errors.append(f"XPU final synchronization: {type(error).__name__}: {error}")
            if primary is None:
                primary = error
        try:
            torch.use_deterministic_algorithms(old_mode, warn_only=old_warn)
            signal.signal(signal.SIGINT, old_handler)
        except BaseException as error:
            cleanup_errors.append(f"execution flag/signal restoration: {type(error).__name__}: {error}")
            if primary is None:
                primary = error
        flags_restored = (torch.are_deterministic_algorithms_enabled() == old_mode
                          and torch.is_deterministic_algorithms_warn_only_enabled() == old_warn)
        checks.update(report.pop("replay_checks", {}))

        def check(name, function):
            try:
                checks[name] = bool(function())
            except BaseException as error:
                checks[name] = False
                cleanup_errors.append(f"{name}: {type(error).__name__}: {error}")

        check("source_and_helper_sha256_unchanged",
              lambda: all(sha(REPO / name) == digest
                          for name, digest in {**pins, **helper_pins}.items()))
        check("training_data_unchanged",
              lambda: training_source_hashes(processed, split["train_ids"]) == data_before)
        check("processed_manifest_unchanged",
              lambda: sha(processed / "manifest.json") == common["dataset_manifest_sha256"])
        check("coco_weights_unchanged", lambda: sha(weights) == coco_sha)
        check("no_held_reads", lambda: volumes is None or not volumes.held_get_calls)
        check("physical_optimizer_calls_exactly_eight",
              lambda: budget.attempted == MAX_UPDATES and budget.completed == MAX_UPDATES)
        check("execution_flags_restored", lambda: flags_restored)
        check("sigint_handler_restored", lambda: signal.getsignal(signal.SIGINT) == old_handler)
        check("fresh_storage_within_preregistered_limit",
              lambda: sum(p.stat().st_size for p in ROOT.rglob("*") if p.is_file()) <= LIMIT)
        report["new_scoped_phase"]["optimizer_calls"] = {"attempted": budget.attempted,
                                                         "completed": budget.completed}
        report["new_scoped_phase"]["status"] = "closed" if primary is None else "failed"
        primary = finalize(report, budget, checks, primary, cleanup_errors)
        try:
            write_json(ROOT / REPORT_NAME, report, budget)
        except BaseException as error:
            if primary is None:
                primary = error
            else:
                primary.add_note(f"report publication: {type(error).__name__}: {error}")
        print(json.dumps({"status": report.get("status"), "error": report.get("error"),
                          "earliest_phase": report.get("earliest_phase"),
                          "integrity_checks": checks, "budget": report.get("budget")},
                         indent=2, sort_keys=True), flush=True)
    if primary is not None:
        raise primary


if __name__ == "__main__":
    main()
