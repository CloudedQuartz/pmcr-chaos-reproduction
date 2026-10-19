"""CLI for the preserved SSL baseline and full independent PMCR reconstruction.

``python -m pmcr.reproduction {preprocess,train,benchmark,evaluate,fit,evaluate-pmcr}``

* ``preprocess`` -- build the processed CHAOS T2SPIR volumes, pseudo-labels,
  manifest and audit overlays from the raw MR tree
  (:func:`pmcr.reproduction.preprocess.preprocess_dataset`).
* ``train`` -- run the real-patient SSL-ALPNet training loop (resumable,
  numbered checkpoints, no overwrite).
* ``benchmark`` -- the same real-patient loop, bounded to 100 steps by default,
  plus ``benchmark.json`` metadata for throughput measurement.
* ``evaluate`` -- restore a training checkpoint into an architecture-only COCO
  encoder and score one fold/label group
  (:func:`pmcr.reproduction.evaluation.evaluate_fold`).

The training flags mirror :class:`pmcr.reproduction.train.TrainConfig` field
names and defaults (100100 steps, SGD lr 1e-3 / momentum 0.9 / weight decay
5e-4, gamma 0.95 every 1000 steps, seed 1234, fold 0, group 0, setting 1).
``--device`` defaults to ``xpu`` and never falls back to CPU: ``--device cpu``
is an explicit opt-in reserved for tests and parity controls.

``evaluate`` writes ``eval_fold<F>_group<G>.json`` through
:func:`pmcr.reproduction.evaluation.evaluate_fold`; that helper always uses the
same file name, so the CLI refuses to run when the target already exists rather
than clobbering a user artifact.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import fields
from pathlib import Path
from typing import Any

import torch

from . import train as _train
from .evaluation import evaluate_fold
from .protocol import patient_split
from .train import CHECKPOINT_FORMAT, TrainConfig

__all__ = [
    "build_evaluation_model",
    "build_parser",
    "load_evaluation_model",
    "load_pmcr_evaluation_model",
    "main",
    "read_checkpoint",
    "resolve_evaluation_config",
    "resolve_pmcr_evaluation_config",
    "run_benchmark",
    "run_evaluate",
    "run_evaluate_pmcr",
    "run_fit",
    "run_preprocess",
    "run_train",
]

#: ``benchmark`` is the bounded real-patient measurement; 100 steps by default.
BENCHMARK_STEPS = 100

#: TrainConfig field defaults, so the CLI cannot drift from the training loop.
_TRAIN_DEFAULTS: dict[str, Any] = {field.name: field.default for field in fields(TrainConfig)}


def _train_default(name: str) -> Any:
    """Return the declared :class:`TrainConfig` default for ``name``."""
    return _TRAIN_DEFAULTS[name]


def _default_processed():
    from . import preprocess

    return str(preprocess.PROCESSED_DIR)


def _add_processed_and_split_arguments(parser, processed_default, *, from_checkpoint=False):
    parser.add_argument(
        "--processed",
        default=processed_default,
        help="preprocessed CHAOS directory holding manifest.json and the .npz volumes",
    )
    # ``train``/``benchmark`` use the TrainConfig defaults; ``evaluate`` resolves them
    # from the checkpoint unless the caller requests an explicit (checked) match.
    fold_default = None if from_checkpoint else int(_train_default("fold"))
    group_default = None if from_checkpoint else int(_train_default("group"))
    setting_default = None if from_checkpoint else int(_train_default("setting"))
    parser.add_argument("--fold", type=int, default=fold_default, help="0-based cross-validation fold")
    parser.add_argument("--group", type=int, default=group_default, help="legacy label group: 0 or 1")
    parser.add_argument("--novel-class", type=int, choices=(1, 2, 3, 4), default=None,
                        help="paper split: hold out one organ; overrides legacy --group")
    parser.add_argument(
        "--setting",
        type=int,
        default=setting_default,
        choices=(1, 2),
        help="protocol setting: 1 (SSL on all pseudo slices) or 2 (drop GT test-class slices)",
    )
    parser.add_argument(
        "--device",
        default=str(_train_default("device")),
        help="torch device; 'xpu' is the baseline default and never falls back to CPU",
    )


def _add_run_arguments(parser, processed_default, steps_default):
    from .ssl_execution import LEGACY_SSL_EXECUTION_POLICY, SSL_EXECUTION_POLICIES

    _add_processed_and_split_arguments(parser, processed_default)
    parser.add_argument("--execution-policy", choices=SSL_EXECUTION_POLICIES,
                        default=LEGACY_SSL_EXECUTION_POLICY, help="explicit SSL numerical execution contract")
    parser.add_argument("--weights", required=True, help="COCO-ResNet101 checkpoint path")
    parser.add_argument("--run-dir", required=True, help="run directory for checkpoints and metrics")
    parser.add_argument("--steps", type=int, default=steps_default, help="number of SGD steps")
    parser.add_argument("--seed", type=int, default=int(_train_default("seed")), help="RNG seed")
    parser.add_argument("--resume", default=None, help="checkpoint to resume from")
    parser.add_argument(
        "--snapshot-every",
        type=int,
        default=int(_train_default("snapshot_every")),
        help="checkpoint interval in steps (0 disables intermediates)",
    )
    parser.add_argument(
        "--log-every",
        type=int,
        default=int(_train_default("log_every")),
        help="metrics.jsonl interval in steps (0 disables logging)",
    )


def build_parser():
    """Build the CLI parser; public so tests can assert the declared defaults."""
    from . import preprocess

    processed_default = _default_processed()
    parser = argparse.ArgumentParser(
        prog="python -m pmcr.reproduction",
        description="SSL-ALPNet reproduction over the real preprocessed CHAOS T2SPIR patients.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    preprocess_parser = subparsers.add_parser(
        "preprocess", help="preprocess the raw CHAOS MR T2SPIR tree"
    )
    preprocess_parser.add_argument(
        "--raw-root", default=str(preprocess.RAW_ROOT), help="raw .../Train_Sets/MR directory"
    )
    preprocess_parser.add_argument(
        "--processed", default=processed_default, help="processed output directory"
    )
    preprocess_parser.add_argument(
        "--audit-dir", default=str(preprocess.AUDIT_DIR), help="audit overlay output directory"
    )
    preprocess_parser.add_argument(
        "--patients",
        nargs="*",
        default=None,
        help="subset of patient ids (default: every subject under --raw-root)",
    )
    preprocess_parser.set_defaults(handler=run_preprocess)

    for command, steps_default, help_text in (
        ("train", int(_train_default("steps")), "run the real-patient SSL-ALPNet training loop"),
        ("benchmark", BENCHMARK_STEPS, "bounded real-patient run plus benchmark metadata"),
    ):
        run_parser = subparsers.add_parser(command, help=help_text)
        _add_run_arguments(run_parser, processed_default, steps_default)
        run_parser.set_defaults(handler=run_train if command == "train" else run_benchmark)

    evaluate_parser = subparsers.add_parser(
        "evaluate", help="restore a training checkpoint and score one fold/group"
    )
    _add_processed_and_split_arguments(evaluate_parser, processed_default, from_checkpoint=True)
    evaluate_parser.add_argument("--checkpoint", required=True, help="training checkpoint path")
    evaluate_parser.add_argument(
        "--output-dir", default=None, help="directory for eval_fold<F>_group<G>.json (optional)"
    )
    evaluate_parser.set_defaults(handler=run_evaluate)

    from .execution import EXECUTION_POLICIES
    from .fit import EXPERIMENTAL_RECIPE, LEGACY_RECIPE, PMCRConfig

    defaults = {field.name: field.default for field in fields(PMCRConfig)}
    fit_parser = subparsers.add_parser("fit", help="full supervised independent PMCR reconstruction")
    fit_parser.add_argument("--processed", default=processed_default)
    fit_parser.add_argument("--run-dir", required=True)
    source = fit_parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--ssl-init", help="read-only common SSL checkpoint; fresh supervised optimizer")
    source.add_argument("--weights", help="local COCO checkpoint for the noSSL experiment")
    fit_parser.add_argument("--fold", type=int, default=defaults["fold"])
    fit_parser.add_argument("--novel-class", type=int, choices=(1, 2, 3, 4),
                            default=defaults["novel_class"])
    fit_parser.add_argument("--setting", type=int, choices=(1, 2), default=defaults["setting"])
    fit_parser.add_argument("--arm", choices=("baseline", "pcm", "crr", "both"),
                            default=defaults["arm"])
    fit_parser.add_argument("--steps", type=int, default=defaults["steps"])
    fit_parser.add_argument("--seed", type=int, default=defaults["seed"])
    fit_parser.add_argument("--device", default=defaults["device"])
    fit_parser.add_argument("--shots", type=int, default=defaults["shots"],
                            help="support shots; primary partitioned volume evaluation uses one shot")
    fit_parser.add_argument("--resume", default=None)
    fit_parser.add_argument("--snapshot-every", type=int, default=defaults["snapshot_every"])
    fit_parser.add_argument("--log-every", type=int, default=defaults["log_every"])
    fit_parser.add_argument("--no-dice", action="store_true", help="explicit DCL ablation only")
    fit_parser.add_argument("--recipe", choices=(LEGACY_RECIPE, EXPERIMENTAL_RECIPE),
                            default=defaults["recipe"])
    fit_parser.add_argument("--execution-policy", choices=EXECUTION_POLICIES,
                            default=defaults["execution_policy"])
    fit_parser.set_defaults(handler=run_fit)

    pmcr_eval = subparsers.add_parser("evaluate-pmcr", help="one-shot P3 ROI-volume Dice; frozen class bank")
    pmcr_eval.add_argument("--checkpoint", required=True)
    pmcr_eval.add_argument("--processed", default=processed_default)
    pmcr_eval.add_argument("--output-dir", default=None)
    pmcr_eval.add_argument("--device", default=defaults["device"])
    pmcr_eval.add_argument("--fold", type=int, default=None)
    pmcr_eval.add_argument("--novel-class", type=int, choices=(1, 2, 3, 4), default=None)
    pmcr_eval.add_argument("--setting", type=int, choices=(1, 2), default=None)
    pmcr_eval.set_defaults(handler=run_evaluate_pmcr)
    return parser


# ---------------------------------------------------------------------------
# preprocess / train / benchmark
# ---------------------------------------------------------------------------


def run_preprocess(args):
    """Preprocess the raw dataset and print a small manifest digest."""
    from . import preprocess

    manifest = preprocess.preprocess_dataset(
        raw_root=args.raw_root,
        output_dir=args.processed,
        patient_ids=args.patients,
        audit_dir=args.audit_dir,
    )
    print(
        json.dumps(
            {
                "processed": str(args.processed),
                "patient_ids": list(manifest["patient_ids"]),
                "summary": manifest.get("summary"),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


def _training_config(args):
    from .ssl_execution import LEGACY_SSL_EXECUTION_POLICY

    return TrainConfig(
        processed=str(args.processed),
        run_dir=str(args.run_dir),
        weights=str(args.weights),
        fold=int(args.fold),
        group=int(args.group),
        setting=int(args.setting),
        steps=int(args.steps),
        seed=int(args.seed),
        device=str(args.device),
        resume=None if args.resume is None else str(args.resume),
        snapshot_every=int(args.snapshot_every),
        log_every=int(args.log_every),
        novel_class=getattr(args, "novel_class", None),
        execution_policy=getattr(args, "execution_policy", LEGACY_SSL_EXECUTION_POLICY),
    )


def run_train(args):
    """Run the real-patient training loop and print its summary."""
    summary = _train.train(_training_config(args))
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def run_benchmark(args):
    """Run the bounded real-patient loop and publish ``benchmark.json`` metadata."""
    summary = _train.train(_training_config(args))
    path = Path(args.run_dir) / "benchmark.json"
    metadata = {
        "kind": "benchmark",
        "format": CHECKPOINT_FORMAT,
        "note": (
            "measured on the real preprocessed CHAOS patients; the episodes are built "
            "from the stored T2SPIR slices, never from synthetic random tensors"
        ),
        "processed": str(args.processed),
        "weights": str(args.weights),
        "steps_requested": int(summary["steps_requested"]),
        "steps_executed": int(summary["steps_executed"]),
        "elapsed_seconds": summary["elapsed_seconds"],
        "steps_per_second": summary["steps_per_second"],
        "device": summary["device"],
        "device_properties": summary["device_properties"],
        "checkpoints": summary["checkpoints"],
        "summary": summary,
    }
    try:
        with open(path, "x", encoding="utf-8") as handle:
            json.dump(metadata, handle, indent=2, sort_keys=True)
            handle.write("\n")
    except FileExistsError as error:
        raise FileExistsError(
            f"refusing to overwrite existing benchmark metadata {path}; use a new --run-dir"
        ) from error
    print(json.dumps(metadata, indent=2, sort_keys=True))
    return 0


# ---------------------------------------------------------------------------
# evaluate
# ---------------------------------------------------------------------------


def read_checkpoint(path):
    """Load a training checkpoint with ``weights_only=True`` after checking its shape."""
    payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or payload.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"{path} is not a {CHECKPOINT_FORMAT} checkpoint")
    if not isinstance(payload.get("model"), dict) or not payload["model"]:
        raise ValueError(f"{path} has no model state_dict")
    if not isinstance(payload.get("config"), dict):
        raise ValueError(f"{path} has no run configuration")
    return payload


def resolve_evaluation_config(payload, *, fold=None, group=None, setting=None, novel_class=None):
    """Resolve fold/group/setting from a checkpoint and reject request mismatches."""
    from .ssl_execution import (
        LEGACY_SSL_EXECUTION_POLICY,
        validate_ssl_checkpoint_execution_policy,
    )

    saved_config = payload["config"]
    policy = saved_config.get("execution_policy", LEGACY_SSL_EXECUTION_POLICY)
    validate_ssl_checkpoint_execution_policy(payload, policy)
    saved = {
        "fold": int(saved_config.get("fold", -1)),
        "group": int(saved_config.get("group", -1)),
        "setting": 2 if saved_config.get("setting") in (2, "setting2") else 1,
    }
    saved_novel = saved_config.get("novel_class")
    if novel_class is not None and novel_class != saved_novel:
        raise ValueError("checkpoint novel_class does not match requested organ")
    for name, requested in (("fold", fold), ("group", group), ("setting", setting)):
        if requested is None:
            continue
        wanted = int(requested)
        if name == "setting":
            wanted = 2 if requested in (2, "setting2") else 1
        if wanted != saved[name]:
            raise ValueError(
                f"checkpoint {name}={saved[name]!r} does not match requested {name}={wanted!r}"
            )
    return {
        "fold": saved["fold"],
        "group": saved["group"],
        "setting": saved["setting"],
        "global_step": int(payload.get("global_step", 0)),
        "classes": payload.get("classes"),
        "novel_class": saved_novel,
        "checkpoint_config": dict(saved_config),
        **({"execution_policy": policy} if policy != LEGACY_SSL_EXECUTION_POLICY else {}),
    }


def build_evaluation_model(payload, config, *, processed=None, volumes=None,
                           device: torch.device | str = "cpu", model_factory=None):
    """Validate SSL execution before construction and restore under its caller's context."""
    from .ssl_execution import (
        LEGACY_SSL_EXECUTION_POLICY,
        configure_ssl_model,
        require_ssl_execution_policy,
        validate_ssl_checkpoint_execution_policy,
        validate_ssl_model_state,
    )

    policy = payload.get("config", {}).get("execution_policy", LEGACY_SSL_EXECUTION_POLICY)
    validate_ssl_checkpoint_execution_policy(payload, policy)
    require_ssl_execution_policy(policy, device)

    def before_load(model):
        from .model import SSLALPNet

        if not isinstance(model, SSLALPNet):
            raise TypeError("strict SSL evaluation requires SSLALPNet")
        devices = {parameter.device for parameter in model.parameters()}
        if len(devices) != 1:
            raise RuntimeError("strict SSL evaluation requires a single actual model device")
        require_ssl_execution_policy(policy, next(iter(devices)))
        validate_ssl_model_state(payload, model)
        configure_ssl_model(model, policy)

    return _restore_evaluation_model(payload, config, processed=processed, volumes=volumes,
                                    device=device, model_factory=model_factory,
                                    before_load=None if policy == LEGACY_SSL_EXECUTION_POLICY else before_load)


def _restore_evaluation_model(payload, config, *, processed=None, volumes=None,
                              device: torch.device | str = "cpu", model_factory=None, before_load=None):
    """Restore the checkpoint's full model state into a fresh architecture-only encoder.

    ``model_factory`` defaults to :func:`pmcr.reproduction.train.build_model` and is
    always called with ``weights_path=None``: the checkpoint supplies every weight,
    and the load is strict, so a missing or extra tensor is an error.  The patient
    split and dataset manifest hash recorded in the checkpoint must match the data
    being evaluated.
    """
    fold = int(config["fold"])
    if volumes is not None:
        split = patient_split(volumes.patient_ids, fold)
        expected = {
            "train_ids": list(split["train_ids"]),
            "query_ids": list(split["query_ids"]),
            "support_id": split["support_id"],
        }
        if payload.get("split") != expected:
            raise ValueError(f"checkpoint split does not match fold {fold} for these volumes")
    if processed is not None:
        saved_sha = payload.get("dataset_manifest_sha256")
        current_sha = _train._dataset_sha256(Path(processed))
        if saved_sha != current_sha:
            raise ValueError("checkpoint dataset manifest hash does not match --processed")

    factory = _train.build_model if model_factory is None else model_factory
    model = factory(None, device)
    if before_load is not None:
        before_load(model)
    model.load_state_dict(payload["model"])
    model.eval()
    return model


def load_evaluation_model(path, *, processed=None, volumes=None, fold=None, group=None,
                          setting=None, device: torch.device | str = "cpu",
                          model_factory=None):
    """Read a checkpoint, validate its config against the request, and restore the model."""
    payload = read_checkpoint(path)
    config = resolve_evaluation_config(payload, fold=fold, group=group, setting=setting)
    model = build_evaluation_model(
        payload, config, processed=processed, volumes=volumes, device=device,
        model_factory=model_factory,
    )
    return model, config


def run_evaluate(args):
    """Score the recorded SSL profile, preserving legacy outputs and exclusive writes."""
    from .data import ChaosVolumes
    from .ssl_execution import (
        LEGACY_SSL_EXECUTION_POLICY,
        ssl_execution_context,
        ssl_execution_policy_metadata,
    )

    device = _train.resolve_device(args.device)
    payload = read_checkpoint(args.checkpoint)
    config = resolve_evaluation_config(payload, fold=args.fold, group=args.group,
                                       setting=args.setting,
                                       novel_class=getattr(args, "novel_class", None))
    policy = config.get("execution_policy", LEGACY_SSL_EXECUTION_POLICY)
    strict = policy != LEGACY_SSL_EXECUTION_POLICY
    output_dir = None if args.output_dir is None else Path(args.output_dir)
    target = None
    if output_dir is not None:
        suffix = (f"group{config['group']}" if config["novel_class"] is None
                  else f"novel{config['novel_class']}")
        target = output_dir / f"eval_fold{config['fold']}_{suffix}.json"
        if target.exists() or target.is_symlink():
            raise FileExistsError(
                f"refusing to overwrite existing evaluation file {target}; "
                "pass a new --output-dir"
            )
    with ssl_execution_context(policy):
        volumes = ChaosVolumes(args.processed)
        model = build_evaluation_model(payload, config, processed=Path(args.processed),
                                       volumes=volumes, device=device)
        result = evaluate_fold(
            model, volumes, fold=config["fold"],
            group=config["group"] if config["novel_class"] is None else None,
            novel_class=config["novel_class"], device=str(device),
            output_dir=None if strict else output_dir,
        )
    if strict:
        result.update(checkpoint=str(args.checkpoint),
                      checkpoint_sha256=_train._sha256_file(args.checkpoint),
                      global_step=config["global_step"], model_recipe=payload["model_recipe"],
                      execution_policy=ssl_execution_policy_metadata(policy))
        if target is not None:
            target.parent.mkdir(parents=True, exist_ok=True)
            result["output_path"] = str(target)
            with target.open("x", encoding="utf-8") as handle:
                json.dump(result, handle, indent=2, sort_keys=True)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


# ---------------------------------------------------------------------------
# full independent PMCR stage / evaluation
# ---------------------------------------------------------------------------


def run_fit(args):
    """Train the complete GT stage; disabled losses/heads are explicit ablations."""
    from .execution import LEGACY_EXECUTION_POLICY
    from .fit import LEGACY_RECIPE, PMCRConfig, train

    config = PMCRConfig(
        processed=str(args.processed), run_dir=str(args.run_dir), ssl_init=args.ssl_init,
        weights=args.weights, fold=args.fold, novel_class=args.novel_class,
        setting=args.setting, steps=args.steps, seed=args.seed, device=args.device,
        arm=args.arm, dice_enabled=not args.no_dice, shots=args.shots, resume=args.resume,
        snapshot_every=args.snapshot_every, log_every=args.log_every,
        recipe=getattr(args, "recipe", LEGACY_RECIPE),
        execution_policy=getattr(args, "execution_policy", LEGACY_EXECUTION_POLICY),
    )
    print(json.dumps(train(config), indent=2, sort_keys=True))
    return 0


def resolve_pmcr_evaluation_config(payload, *, fold=None, novel_class=None, setting=None):
    """Require the declared complete reconstruction and its one-organ protocol."""
    from .execution import validate_checkpoint_execution_policy
    from .fit import PMCRConfig, model_recipe
    from .protocol import leave_one_organ_classes

    config = PMCRConfig(**payload["config"])
    validate_checkpoint_execution_policy(payload, config.execution_policy)
    requested = {"fold": fold, "novel_class": novel_class, "setting": setting}
    saved = {"fold": config.fold, "novel_class": config.novel_class,
             "setting": config.setting_number}
    for key, value in requested.items():
        if value is not None and value != saved[key]:
            raise ValueError(f"checkpoint {key} does not match requested {value!r}")
    if config.shots != 1:
        raise ValueError("partition-matched one-shot evaluation requires a one-shot training checkpoint")
    train_classes, test_classes = leave_one_organ_classes(config.novel_class)
    protocol = payload.get("protocol", {})
    expected_protocol = {**saved, "train_classes": list(train_classes),
                         "test_classes": list(test_classes)}
    if any(protocol.get(key) != value for key, value in expected_protocol.items()):
        raise ValueError("checkpoint semantic protocol does not match its configuration")
    if payload.get("model_recipe") != model_recipe(config) or payload.get("pcm_numerics") != config.pcm_numerics:
        raise ValueError("checkpoint reconstruction recipe is missing or incompatible")
    return {**saved, "arm": config.arm, "shots": config.shots,
            "seed": config.seed, "global_step": int(payload["global_step"]),
            "pcm_numerics": config.pcm_numerics, "execution_policy": config.execution_policy,
            "checkpoint_config": dict(payload["config"])}


def load_pmcr_evaluation_model(path, *, processed=None, volumes=None,
                               device: torch.device | str = "cpu", fold=None,
                               novel_class=None, setting=None, model_factory=None):
    """Strict full-state restoration, including semantic memory and its private RNG."""
    from .ablation_model import build_ablation_model
    from .execution import STRICT_EXECUTION_POLICY, require_execution_policy
    from .fit import read_checkpoint as read_pmcr_checkpoint

    payload = read_pmcr_checkpoint(path)
    config = resolve_pmcr_evaluation_config(payload, fold=fold, novel_class=novel_class,
                                            setting=setting)
    require_execution_policy(config["execution_policy"], device)
    def default_factory(weights_path, target_device):
        if weights_path is not None:
            raise ValueError("evaluation must use checkpoint-only architecture construction")
        return build_ablation_model(arm=config["arm"], pcm_numerics=config["pcm_numerics"],
                                    device=target_device, seed=config["seed"],
                                    shots=config["shots"])

    factory = default_factory if model_factory is None else model_factory
    # Share the existing strict dataset/split guard; the new format nests its split.
    adapted = {**payload, "split": payload["protocol"]["split"]}
    model = _restore_evaluation_model(adapted, config, processed=processed, volumes=volumes,
                                      device=device, model_factory=factory)
    source = payload.get("source") or {}
    encoder = getattr(model, "encoder", None)
    if encoder is not None:
        encoder.coco_sha256 = source.get("coco_sha256")
    if config["execution_policy"] == STRICT_EXECUTION_POLICY:
        def check_execution(module, inputs):
            actual_devices = {parameter.device for parameter in module.parameters()}
            if len(actual_devices) != 1:
                raise RuntimeError("strict PMCR evaluation requires a single actual model device")
            require_execution_policy(config["execution_policy"], next(iter(actual_devices)))
            if any(parameter.dtype not in (torch.float32, torch.float64) for parameter in module.parameters()):
                raise RuntimeError("strict PMCR evaluation supports only float32/float64 parameters")
        model.register_forward_pre_hook(check_execution)
    return model, config


def run_evaluate_pmcr(args):
    """Score the fixed checkpoint, never selecting it or modifying the class bank."""
    from .data import ChaosVolumes

    device = _train.resolve_device(args.device)
    # Resolve metadata first so an existing result fails before expensive scoring.
    from .fit import read_checkpoint as read_pmcr_checkpoint

    payload = read_pmcr_checkpoint(args.checkpoint)
    config = resolve_pmcr_evaluation_config(payload, fold=args.fold,
                                            novel_class=args.novel_class, setting=args.setting)
    target = None if args.output_dir is None else (
        Path(args.output_dir) / f"eval_fold{config['fold']}_novel{config['novel_class']}.json"
    )
    if target is not None and (target.exists() or target.is_symlink()):
        raise FileExistsError(f"refusing to overwrite evaluation output {target}")
    from .execution import execution_context

    volumes = ChaosVolumes(args.processed)
    with execution_context(config["execution_policy"]):
        model, _config = load_pmcr_evaluation_model(args.checkpoint, processed=args.processed,
                                                   volumes=volumes, device=device)
        result = evaluate_fold(model, volumes, fold=config["fold"], novel_class=config["novel_class"],
                               device=str(device), semantic_classes=True)
    result.update(checkpoint=str(args.checkpoint),
                  checkpoint_sha256=_train._sha256_file(args.checkpoint),
                  global_step=config["global_step"], model_recipe=payload["model_recipe"],
                  execution_policy=config["execution_policy"],
                  reconstruction_claim="independent-not-author-code")
    if target is not None:
        target.parent.mkdir(parents=True, exist_ok=True)
        result["output_path"] = str(target)
        with target.open("x", encoding="utf-8") as handle:
            json.dump(result, handle, indent=2, sort_keys=True)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


# ---------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------


def main(argv=None):
    """Dispatch one CLI command; report expected failures on stderr with exit code 2."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.handler(args))
    except (OSError, ValueError, RuntimeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
