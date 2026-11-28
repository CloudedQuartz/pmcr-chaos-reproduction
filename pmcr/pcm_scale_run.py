"""Three-arm PCM scale comparison on one CHAOS cell.

Question: is the PCM collapse a *scale* artefact of this reconstruction's
unspecified marginal normalization (see ``docs/pcm-fidelity-check-v1.md``), or
does the prototype term genuinely hurt?

Every arm shares the frozen SSL encoder, the same episode-stream seed, the same
2000-update budget and the same CRR/Dice configuration; only ``lambda_be``
differs:

``zero``        lambda = 0.0            (PCM computed, contributes nothing)
``fixed``       lambda = 0.05           (best value from the earlier sweep)
``calibrated``  lambda set so that the gradient of the weighted prototype term is
                ``target_ratio`` times the gradient of the supervised term,
                measured on training batches only, on a throwaway copy of the
                model, before any optimizer step.

Nothing is selected on held-out Dice: ``lambda`` comes from a training-only
gradient measurement with a pre-registered rule, and the held-out evaluation
runs once per arm at a fixed endpoint.

Usage::

    .venv-xpu212/bin/python -m pmcr.pcm_scale_run --execute \\
        --out runs/pcm-scale-f0-novel2-s1-v1
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

import torch

from . import simple_repro as simple
from .reproduction.execution import (
    COMPOSITE_CE,
    STRICT_EXECUTION_POLICY,
    execution_context,
)
from .reproduction.protocol import leave_one_organ_classes, patient_split
from .weight_sweep import TrainOnlyVolumes, require_finite_training_state

ARMS = ("zero", "fixed", "calibrated")
DEFAULT_SSL = "runs/chaos-alp-f0-g0-10k-20261003-main-recovery/checkpoint-00010000.pt"
DEFAULT_PROCESSED = "data/chaos/processed"
FIXED_LAMBDA = 0.05
TARGET_RATIO = 0.5  # the paper's stated intent for lambda_1


def sha256(path):
    digest = hashlib.sha256()
    try:
        with open(path, "rb") as stream:
            for block in iter(lambda: stream.read(1 << 20), b""):
                digest.update(block)
    except OSError as error:
        raise RuntimeError(f"cannot hash {path}: {error}") from error
    return digest.hexdigest()


def _gradient_norm(terms, parameters):
    """L2 norm of ``terms``' gradient, treating an unused parameter as zero."""
    grads = torch.autograd.grad(
        terms, parameters, retain_graph=True, allow_unused=True
    )
    total = 0.0
    for grad in grads:
        if grad is not None:
            total += float(grad.detach().double().pow(2).sum())
    return total ** 0.5


def calibrate_lambda(model, volumes, split, train_classes, *, seed, setting, device,
                     target_ratio=TARGET_RATIO, ce_implementation=COMPOSITE_CE):
    """Set lambda so the prototype term's gradient is ``target_ratio`` x supervised.

    Runs on a deep copy so the training model keeps its exact initial weights,
    batch-norm statistics and CRR bank.  Only training data is touched.
    """
    probe = copy.deepcopy(model)
    probe.train()
    parameters = [p for p in probe.parameters() if p.requires_grad]
    held = tuple(c for c in simple.ORGAN_CLASSES if c not in set(train_classes))
    episodes = simple.ground_truth_stream(
        volumes, split, train_classes, held, setting, seed
    )
    episode = next(episodes)
    images, masks, query, target = simple._episode_tensors(episode, device)
    target = target[None].long()
    bank = int(episode["class"]) - 1
    outputs = simple._logits_of(probe, images, masks, query, bank)
    terms = simple.supervised_loss(
        outputs, target, probe.arm, 1.0, ce_implementation=ce_implementation
    )
    prototype_norm = _gradient_norm(terms["prototype"], parameters)
    supervised_norm = _gradient_norm(terms["segmentation"] + terms["dice"], parameters)
    if not (prototype_norm > 0.0 and supervised_norm > 0.0):
        raise RuntimeError(
            "calibration needs non-zero gradients: "
            f"prototype={prototype_norm:.3e} supervised={supervised_norm:.3e}"
        )
    lambda_be = float(target_ratio) * supervised_norm / prototype_norm
    return {
        "lambda_be": lambda_be,
        "target_ratio": float(target_ratio),
        "prototype_gradient_norm": prototype_norm,
        "supervised_gradient_norm": supervised_norm,
        "achieved_ratio": lambda_be * prototype_norm / supervised_norm,
        "prototype_value": float(terms["prototype"].detach()),
        "supervised_value": float((terms["segmentation"] + terms["dice"]).detach()),
        "probe_class": int(episode["class"]),
    }


def run_arm(arm, reference, *, volumes, folded, processed, ssl_init, out, device,
            steps, seed, setting, novel_class, target_ratio):
    """Train one arm, evaluate once at the fixed endpoint, publish its JSON."""
    split, (train_classes, novel_classes) = reference
    context = simple.SSLContext(
        fold=folded, setting=setting, novel_class=novel_class, split=split,
        dataset_manifest_sha256=simple._dataset_manifest_sha256(processed),
        step=10000, sha256=sha256(ssl_init),
    )
    simple.seed_all(seed)
    model, initialization = simple.build_model(
        "full", ssl_init=ssl_init, device=device, pcm_loss="historical",
        seed=seed, ssl_context=context,
    )

    calibration = None
    if arm == "zero":
        lambda_be = 0.0
    elif arm == "fixed":
        lambda_be = FIXED_LAMBDA
    else:
        calibration = calibrate_lambda(
            model, volumes, split, train_classes, seed=seed + 1, setting=setting,
            device=device, target_ratio=target_ratio,
        )
        lambda_be = calibration["lambda_be"]

    guarded = TrainOnlyVolumes(volumes, folded)
    history = []
    optimizer_box = []

    def log(step, entry):
        history.append({"step": int(step), "total": float(entry["total"]),
                        "segmentation": float(entry["segmentation"]),
                        "prototype": float(entry["prototype"]),
                        "dice": float(entry["dice"])})

    with execution_context(STRICT_EXECUTION_POLICY):
        trained = simple.train_gt(
            model, guarded, split, train_classes, seed + 1, steps, device,
            lambda_be=lambda_be, setting=setting, log=log,
            ce_implementation=COMPOSITE_CE, optimizer_observer=optimizer_box.append,
        )
        require_finite_training_state(model, optimizer_box[0])
        evaluation = simple.evaluate(model, volumes, folded, novel_class, device)

    payload = {
        "arm": arm,
        "lambda_be": float(lambda_be),
        "steps": int(steps),
        "history": trained,
        "calibration": calibration,
        "initialization": initialization,
        "evaluation": evaluation,
        "heldout_mean_dice": float(evaluation["mean_foreground_dice"]),
        "loss_trace": history,
        "device": str(device),
        "held_out_patients": [record["patient_id"] for record in evaluation["patients"]],
    }
    publish(Path(out) / f"arm-{arm}.json", payload)
    return payload


def publish(path, payload):
    """Exclusive, atomic JSON write: an existing answer is never overwritten."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, prefix=path.name + ".", suffix=".tmp",
        delete=False,
    ) as stream:
        temp_path = Path(stream.name)
        try:
            json.dump(payload, stream, indent=1, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            temp_path.unlink(missing_ok=True)
            raise
    try:
        os.link(temp_path, path)  # fails if the target already exists
    finally:
        temp_path.unlink(missing_ok=True)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed", default=DEFAULT_PROCESSED)
    parser.add_argument("--ssl-init", default=DEFAULT_SSL)
    parser.add_argument("--out", required=True)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--novel-class", type=int, choices=(1, 2, 3, 4), default=2)
    parser.add_argument("--setting", type=int, choices=(1, 2), default=1)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", default="xpu")
    parser.add_argument("--target-ratio", type=float, default=TARGET_RATIO)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    parser.add_argument("--execute", action="store_true",
                        help="run the arms; without it only the plan is printed")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    plan = {
        "kind": "pcm-scale-three-arm-comparison",
        "arms": list(args.arms),
        "fold": args.fold, "novel_class": args.novel_class, "setting": args.setting,
        "steps": args.steps, "seed": args.seed, "device": args.device,
        "target_ratio": args.target_ratio,
        "ssl_init": args.ssl_init, "ssl_init_sha256": sha256(args.ssl_init),
        "processed": args.processed, "out": args.out,
        "selection": "lambda from training-only gradient calibration; no held-out selection",
    }
    if not args.execute:
        print(json.dumps(plan, indent=1))
        return 0
    out = Path(args.out)
    if out.exists():
        raise FileExistsError(f"refusing to reuse {out}; pass a fresh directory")
    out.mkdir(parents=True)
    plan["source_sha256"] = {
        name: sha256(Path(__file__).parent / name)
        for name in ("simple_repro.py", "weight_sweep.py")
    }
    publish(out / "plan.json", plan)

    if args.device == "xpu" and not torch.xpu.is_available():
        raise RuntimeError("XPU requested but unavailable; refusing to fall back to CPU")

    volumes = simple.load_volumes(args.processed)
    split = patient_split(volumes.patient_ids, args.fold)
    train_classes, novel_classes = leave_one_organ_classes(args.novel_class)
    reference = (split, (train_classes, novel_classes))

    results = []
    for arm in args.arms:
        print(json.dumps({"arm": arm, "status": "start"}), flush=True)
        payload = run_arm(
            arm, reference, volumes=volumes, folded=args.fold,
            processed=args.processed, ssl_init=args.ssl_init, out=out,
            device=args.device, steps=args.steps, seed=args.seed,
            setting=args.setting, novel_class=args.novel_class,
            target_ratio=args.target_ratio,
        )
        results.append({"arm": arm, "lambda_be": payload["lambda_be"],
                        "heldout_mean_dice": payload["heldout_mean_dice"]})
        print(json.dumps(results[-1]), flush=True)

    publish(out / "summary.json", {"kind": "pcm-scale-three-arm-summary",
                                   "plan": plan, "results": results})
    return 0


if __name__ == "__main__":
    sys.exit(main())
