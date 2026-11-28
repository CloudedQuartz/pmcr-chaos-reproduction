"""Audit why ``simple_repro`` GT training degrades a good SSL initialisation.

Measurements to explain: the audited production path reaches ~0.88 held-out
query Dice on fold 0 / novel 2 / setting 1 after 2000 GT updates, while
``pmcr.simple_repro`` started from the same encoder falls from 0.8614 after one
update to 0.5156 after 2000.  The two paths share encoder, classifier, PCM, CRR,
loss, optimiser and schedule, so the remaining differences are the augmentation
and the episode sampler.  Episode foreground statistics were already checked and
are healthy (median 1516 px), which leaves augmentation.

This runner holds the model, seed, optimiser and the *episode selection* fixed
and varies only the augmentation:

``flip``
    the current ``simple_repro`` behaviour (flips and 90-degree rotations).
``sabs``
    the audited ``JointViewAugmenter`` used by the production GT stage
    (affine + elastic + gamma + flips).

Both variants are fixed in advance; the held-out numbers are the dependent
variable, never a selection criterion.  The result is reported whether or not it
supports the hypothesis.

Plan-only by default: printing the plan touches no model, tensor or device.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from pmcr.reproduction.augment import JointViewAugmenter
from pmcr.reproduction.protocol import patient_split
from pmcr.simple_repro import (
    DEFAULT_RUN,
    SSLContext,
    _dataset_manifest_sha256,
    augment,
    build_model,
    default_ssl_init,
    evaluate,
    load_volumes,
    resolve_device,
    seed_all,
    train_gt,
)

DEFAULT_WEIGHTS = "data/weights/deeplabv3_resnet101_coco-586e9e4e.pth"
DEFAULT_PROCESSED = "data/chaos/processed"
AUGMENTATIONS = ("flip", "sabs")
DEFAULT_EVAL_STEPS = (0, 250, 500, 1000)


def _sabs_augmenter():
    """Adapt ``JointViewAugmenter.view`` to the ``(rng, image, mask)`` protocol."""
    augmenter = JointViewAugmenter()

    def draw(rng, image, mask):
        image_out, mask_out = augmenter.view(rng, image, np.asarray(mask).astype(np.uint8))
        return image_out, mask_out.astype(bool)

    return draw


def _augmenter_for(name):
    """Return the augmentation callable for one variant.

    Both variants are passed explicitly, so both take the dedicated view RNG and
    the episode selection (patients, slices, classes) is identical across arms.
    """
    if name == "flip":
        return augment
    if name == "sabs":
        return _sabs_augmenter()
    raise ValueError(f"unknown augmentation {name!r}")


def _publish(path, payload):
    """Atomic, no-replace JSON publication (temp file + fsync + hard link)."""
    path = Path(path)
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"refusing to overwrite existing artifact {path}")
    descriptor, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp",
                                             dir=path.parent)
    temp_path = Path(temp_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=1, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temp_path, path)
    finally:
        temp_path.unlink(missing_ok=True)
    return path


def build_plan(args):
    return {
        "kind": "simple-gt-augmentation-audit",
        "out": str(args.out),
        "execute": bool(args.execute),
        "augmentations": list(AUGMENTATIONS),
        "steps": int(args.steps),
        "eval_steps": sorted({int(step) for step in DEFAULT_EVAL_STEPS
                              if int(step) <= int(args.steps)}),
        "fold": int(args.fold),
        "novel_class": int(args.novel_class),
        "setting": int(args.setting),
        "seed": int(args.seed),
        "arm": str(args.arm),
        "lambda_be": float(args.lambda_be),
        "device": str(args.device),
        "processed": str(args.processed),
        "ssl_init": str(args.ssl_init),
        "weights": str(args.weights),
        "comparison": ("both variants share model, seed, optimiser and episode "
                       "selection; only the augmentation differs"),
        "selection": ("augmentation variants fixed in advance; held-out Dice is the "
                      "dependent variable, never a selection criterion"),
    }


def run_arm(name, args, volumes, split, ssl_context, device, plan):
    """Train one augmentation variant and evaluate at the fixed steps."""
    augmenter = _augmenter_for(name)
    seed_all(args.seed)
    model, report = build_model(arm=args.arm, ssl_init=args.ssl_init,
                                weights=args.weights, device=device,
                                ssl_context=ssl_context)
    curve = []
    started = time.time()

    def record(step):
        result = evaluate(model, volumes, args.fold, args.novel_class, device)
        per_patient = {row["patient_id"]: round(float(row["dice"]), 6)
                       for row in result["patients"]}
        curve.append({"step": int(step),
                      "dice": float(result["mean_foreground_dice"]),
                      "patients": per_patient})
        print(f"[{name}] step {step:4d} held-out dice {result['mean_foreground_dice']:.5f}",
              flush=True)
        model.train()

    record(0)
    wanted = set(plan["eval_steps"]) - {0}

    def observer(step, entry, model):  # noqa: ARG001 - signature is the contract
        if step in wanted:
            record(step)

    history = train_gt(model, volumes, split, args.train_classes, args.seed,
                       args.steps, device, lambda_be=args.lambda_be, log=lambda *_: None,
                       setting=args.setting, augmenter=augmenter, step_observer=observer)
    recorded = {row["step"] for row in curve}
    if history and history[-1]["step"] not in recorded:
        record(history[-1]["step"])
    segments = [float(row["segmentation"]) for row in history]
    return {
        "augmentation": name,
        "steps": int(len(history)),
        "elapsed_seconds": round(time.time() - started, 3),
        "ssl_report": report,
        "curve": curve,
        "training": {
            "segmentation_first": segments[0] if segments else None,
            "segmentation_last": segments[-1] if segments else None,
            "segmentation_mean_first_100": (float(np.mean(segments[:100]))
                                            if segments else None),
            "segmentation_mean_last_100": (float(np.mean(segments[-100:]))
                                           if segments else None),
        },
    }


def build_parser():
    parser = argparse.ArgumentParser(
        description="Audit simple_repro GT degradation against augmentation strength.")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--novel-class", type=int, default=2, dest="novel_class")
    parser.add_argument("--setting", type=int, default=1)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--arm", default="full", choices=("baseline", "pcm", "crr", "full"))
    parser.add_argument("--lambda-be", type=float, default=0.0, dest="lambda_be")
    parser.add_argument("--device", default="xpu")
    parser.add_argument("--processed", default=DEFAULT_PROCESSED)
    parser.add_argument("--ssl-init", default=None, dest="ssl_init")
    parser.add_argument("--weights", default=DEFAULT_WEIGHTS)
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.ssl_init is None:
        args.ssl_init = default_ssl_init(DEFAULT_RUN)
        if args.ssl_init is None:
            raise SystemExit("no SSL initializer found; pass --ssl-init explicitly")
    args.train_classes = tuple(class_id for class_id in (1, 2, 3, 4)
                               if class_id != args.novel_class)
    plan = build_plan(args)
    if not args.execute:
        print(json.dumps(plan, indent=1, sort_keys=True))
        return 0
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(f"out directory {out} is not empty")
    _publish(out / "plan.json", plan)
    device = resolve_device(args.device)
    volumes = load_volumes(args.processed)
    split = patient_split(volumes.patient_ids, args.fold)
    ssl_context = SSLContext(fold=args.fold, setting=args.setting,
                             novel_class=args.novel_class, split=split,
                             dataset_manifest_sha256=_dataset_manifest_sha256(
                                 args.processed),
                             step=10000)
    results = []
    for name in AUGMENTATIONS:
        arm = run_arm(name, args, volumes, split, ssl_context, device, plan)
        _publish(out / f"augment-{name}.json", arm)
        results.append({"augmentation": name, "curve": arm["curve"],
                        "training": arm["training"],
                        "elapsed_seconds": arm["elapsed_seconds"]})
    _publish(out / "summary.json", {**plan, "results": results})
    for row in results:
        points = ", ".join(f"{p['step']}:{p['dice']:.5f}" for p in row["curve"])
        print(f"{row['augmentation']:5s} {points}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
