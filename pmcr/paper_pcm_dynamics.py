"""Does ``lambda_be > 0`` break the uniform-sigmoid regime in Eqs. 3-5?

Measurement only, on training data: one model per ``lambda``, identical seed and
episode stream, logging the attention statistics each interval.  No held-out Dice is
computed and nothing is selected on evaluation data -- the question is purely whether
the prototype term differentiates the prototypes before the supervised loss degrades.

Reference point (measured before training): the sigmoid weights have mean 0.502 and
standard deviation 0.0069 across prototypes, so every prototype receives the same
weighted average and Eqs. 3-5 collapse to a constant map.

A ``lambda_be = 0`` arm is supervised-only: ``L_be`` is excluded from the total
(never multiplied by zero) and PaperPCM diagnostics are computed under
``torch.no_grad``.  It is not a fixed-feature control; the encoder and CRR still
train.  The Eq. 6 kernel convention must be chosen explicitly before any scientific
training; the default only preserves the historical kernel.

Usage::

    .venv-xpu212/bin/python -m pmcr.paper_pcm_dynamics --execute --out runs/pcm-dynamics-v1
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from . import simple_repro as simple
from .reproduction.augment import JointViewAugmenter
from .reproduction.paper_pcm import (
    PaperPCM,
    PaperPCMConfig,
    cosine_similarity,
    softmax_cosine_mean,
)
from .weight_sweep import TrainOnlyVolumes, require_finite_training_state

DEFAULT_SSL = "runs/chaos-alp-f0-g0-10k-20261003-main-recovery/checkpoint-00010000.pt"
DEFAULT_PROCESSED = "data/chaos/processed"
DEFAULT_LAMBDAS = (0.0, 0.05, 0.5)


def sha256(path):
    digest = hashlib.sha256()
    try:
        with open(path, "rb") as stream:
            for block in iter(lambda: stream.read(1 << 20), b""):
                digest.update(block)
    except OSError as error:
        raise RuntimeError(f"cannot hash {path}: {error}") from error
    return digest.hexdigest()


def publish(path, payload):
    """Exclusive atomic JSON write; never overwrites an existing answer."""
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
        os.link(temp_path, path)
    finally:
        temp_path.unlink(missing_ok=True)


def _sabs_augmenter():
    """The audited GT augmenter, in the ``(rng, image, mask)`` protocol.

    ``simple_repro``'s default is flips and 90-degree rotations only, which lets
    the encoder overfit the 15 training patients within a few hundred updates
    (measured: held-out Dice 0.866 -> 0.541 over 1000 updates).  Every training
    measurement here therefore uses the production augmenter.
    """
    augmenter = JointViewAugmenter()

    def draw(rng, image, mask):
        image_out, mask_out = augmenter.view(rng, image, np.asarray(mask).astype(np.uint8))
        return image_out, mask_out.astype(bool)

    return draw


def run_arm(lambda_be, *, volumes, processed, ssl_init, fold, novel_class, setting,
            seed, steps, device, log_every, marginal_mass=1.0, normalize_operands=False,
            transport_convention="legacy_positive_cost"):
    split = simple.patient_split(volumes.patient_ids, fold)
    train_classes, _novel = simple.leave_one_organ_classes(novel_class)
    held = tuple(c for c in simple.ORGAN_CLASSES if c not in set(train_classes))
    context = simple.SSLContext(
        fold=fold, setting=setting, novel_class=novel_class, split=split,
        dataset_manifest_sha256=simple._dataset_manifest_sha256(processed),
        step=10000, sha256=sha256(ssl_init),
    )
    simple.seed_all(seed)
    model, initialization = simple.build_model(
        "crr", ssl_init=ssl_init, device=device, seed=seed, ssl_context=context
    )
    pcm = PaperPCM(
        PaperPCMConfig(channels=256, prototypes=16, heads=1,
                       similarity=cosine_similarity, marginal=softmax_cosine_mean,
                       marginal_mass=float(marginal_mass),
                       normalize_operands=bool(normalize_operands),
                       transport_convention=transport_convention)
    ).to(device)

    # The CRR arm does not use the model's own PCM module. Freeze it in place
    # without reinitializing anything or consuming extra random draws; the
    # separately instantiated PaperPCM is the only optimized PCM.
    if hasattr(model, "pcm"):
        for parameter in model.pcm.parameters():
            parameter.requires_grad_(False)
    parameters = [p for p in model.parameters() if p.requires_grad]
    parameters += [p for p in pcm.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(parameters, lr=1e-3, momentum=0.9, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1000, gamma=0.95)

    guarded = TrainOnlyVolumes(volumes, fold)
    episodes = simple.ground_truth_stream(guarded, split, train_classes, held, setting,
                                          seed + 1, augmenter=_sabs_augmenter())
    episodes = simple.prefetch(episodes, depth=2)
    trace = []
    model.train()
    pcm.train()
    pcm_in_loss = float(lambda_be) != 0.0
    for step in range(1, int(steps) + 1):
        episode = next(episodes)
        images, masks, query, target = simple._episode_tensors(episode, device)
        target = target[None].long()
        bank = int(episode["class"]) - 1
        outputs = simple._logits_of(model, images, masks, query, bank)
        terms = simple.supervised_loss(outputs, target, "crr", 0.0)
        if pcm_in_loss:
            pcm_out = pcm(outputs["support_features"], outputs["query_features"], masks)
            loss_be = pcm_out["loss_be"]
        else:
            # lambda=0 is a supervised-only arm: L_be is excluded, never multiplied
            # by zero (0*L_be still creates zero grads and could carry NaNs).
            # Diagnostics stay out of autograd and do not change RNG/init order.
            with torch.no_grad():
                pcm_out = pcm(outputs["support_features"], outputs["query_features"],
                              masks)
            loss_be = pcm_out["loss_be"]
        if not bool(torch.isfinite(loss_be).all()):
            raise RuntimeError(
                f"non-finite loss_be at step {step}; "
                "no optimizer step or CRR memory update"
            )
        if pcm_in_loss:
            total = (terms["segmentation"] + terms["dice"]
                     + float(lambda_be) * loss_be)
        else:
            total = terms["segmentation"] + terms["dice"]
        if not bool(torch.isfinite(total).all()):
            raise RuntimeError(f"non-finite loss at step {step}")
        optimizer.zero_grad(set_to_none=True)
        total.backward()
        for name, parameter in list(model.named_parameters()) + [
                (f"paper_pcm.{name}", parameter)
                for name, parameter in pcm.named_parameters()]:
            if (parameter.requires_grad and parameter.grad is not None
                    and not bool(torch.isfinite(parameter.grad).all())):
                raise RuntimeError(f"non-finite gradient for {name} at step {step}; no optimizer step")
        optimizer.step()
        scheduler.step()
        if model.use_crr:
            model.crr.update_memory(bank, outputs["centroids"].detach())
        require_finite_training_state(model, optimizer)
        for name, value in pcm.state_dict().items():
            if (isinstance(value, torch.Tensor) and value.is_floating_point()
                    and not bool(torch.isfinite(value).all())):
                raise RuntimeError(f"nonfinite PaperPCM state: {name}")
        if step % int(log_every) == 0 or step == 1:
            diag = pcm_out["diagnostics"]["shots"][0]
            entry = {
                "step": step,
                "segmentation": float(terms["segmentation"].detach()),
                "dice_loss": float(terms["dice"].detach()),
                "loss_be": float(loss_be.detach()),
                "weighted_pcm": float(lambda_be) * float(loss_be.detach()),
                "mb_std": diag["mb_std"],
                "weight_std_across_prototypes": diag["attention_support"]["weight_std_across_prototypes"],
                "logit_std": diag["attention_support"]["logit_std"],
                "joint_weight_std": diag["attention_joint"]["weight_std_across_prototypes"],
                "mb_mean": diag["mb_mean"],
                "w_star_mass": diag["w_star_mass"],
                "reference_mass": diag["reference_mass"],
                "pcm_in_loss": pcm_in_loss,
                "log_floor_active": diag["log_floor_active"],
            }
            for field, value in entry.items():
                if isinstance(value, float) and not math.isfinite(value):
                    raise RuntimeError(
                        f"non-finite trace field {field} at step {step}"
                    )
            trace.append(entry)
            print(json.dumps({"lambda": lambda_be, **trace[-1]}), flush=True)
    return {"lambda_be": float(lambda_be), "initialization": initialization,
            "trace": trace, "steps": int(steps),
            "lambda_zero_supervised_only": not pcm_in_loss,
            "fixed_feature_control": False}


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed", default=DEFAULT_PROCESSED)
    parser.add_argument("--ssl-init", default=DEFAULT_SSL)
    parser.add_argument("--out", required=True)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--novel-class", type=int, choices=(1, 2, 3, 4), default=2)
    parser.add_argument("--setting", type=int, choices=(1, 2), default=1)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--device", default="xpu")
    parser.add_argument("--lambdas", type=float, nargs="+", default=list(DEFAULT_LAMBDAS))
    parser.add_argument("--marginal-mass", type=float, default=1.0, dest="marginal_mass")
    parser.add_argument("--normalize-operands", action="store_true",
                        dest="normalize_operands")
    parser.add_argument("--transport-convention",
                        choices=("legacy_positive_cost", "standard_convex"),
                        default="legacy_positive_cost", dest="transport_convention")
    parser.add_argument("--execute", action="store_true")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    plan = {
        "kind": "paper-pcm-lambda-dynamics",
        "lambdas": list(args.lambdas), "steps": args.steps, "fold": args.fold,
        "novel_class": args.novel_class, "setting": args.setting, "seed": args.seed,
        "device": args.device, "out": args.out,
        "gradient_path": ("PaperPCM features remain attached; the auxiliary loss "
                          "trains the encoder. lambda=0 excludes L_be from the "
                          "total and computes diagnostics under no_grad."),
        "augmentation": "SABS JointViewAugmenter",
        "prefetch_depth": 2,
        "crr_memory_update": "after a successful optimizer step from detached outputs.centroids",
        "svd_backend": "gpu_svd (torch.linalg.svd on working device; differentiable)",
        "transport_convention": args.transport_convention,
        "ot_solver": {
            "implementation": "log-space Sinkhorn scaling",
            "convention": args.transport_convention,
            "printed_eq6_solved_literally": False,
            "kernel_floor": -80.0,
            "kernel_floor_note": ("exp underflow guard; when active the run is a "
                                  "guarded solver, not the exact convention"),
        },
        "normalization": {
            "eq7_marginal": "softmax_cosine_mean",
            "eq7_marginal_mass": args.marginal_mass,
            "eq9_normalize_operands": bool(args.normalize_operands),
            "eq9_denominator": ("live absolute L1 sum per operand, no epsilon floor"
                                if args.normalize_operands else "raw matrices"),
        },
        "lambda_zero": {
            "interpretation": "supervised-only arm; L_be is excluded from the loss",
            "fixed_feature_control": False,
            "pcm_diagnostics": "computed under torch.no_grad",
        },
        "normalize_operands": bool(args.normalize_operands),
        "ssl_init_sha256": sha256(args.ssl_init),
        "pcm": {"similarity": "cosine", "marginal": "softmax_cosine_mean",
                "reduction": "squared_frobenius_sum", "prototypes": 16, "heads": 1,
                "iterations": 100, "tolerance": 1e-4, "log_floor": -80.0,
                "marginal_mass": args.marginal_mass,
                "normalize_operands": bool(args.normalize_operands),
                "transport_convention": args.transport_convention},
        "selection": "training-only attention statistics; no held-out evaluation",
    }
    if not args.execute:
        print(json.dumps(plan, indent=1))
        return 0
    if args.device == "xpu" and not torch.xpu.is_available():
        raise RuntimeError("XPU requested but unavailable; refusing to fall back to CPU")
    out = Path(args.out)
    if out.exists():
        raise FileExistsError(f"refusing to reuse {out}; pass a fresh directory")
    out.mkdir(parents=True)
    publish(out / "plan.json", plan)

    volumes = simple.load_volumes(args.processed)
    results = []
    for lambda_be in args.lambdas:
        started = time.monotonic()
        print(json.dumps({"lambda": lambda_be, "status": "start"}), flush=True)
        result = run_arm(
            lambda_be, volumes=volumes, processed=args.processed, ssl_init=args.ssl_init,
            fold=args.fold, novel_class=args.novel_class, setting=args.setting,
            seed=args.seed, steps=args.steps, device=args.device, log_every=args.log_every,
            marginal_mass=args.marginal_mass, normalize_operands=args.normalize_operands,
            transport_convention=args.transport_convention,
        )
        result["elapsed_seconds"] = time.monotonic() - started
        publish(out / f"lambda-{lambda_be}.json", result)
        results.append({"lambda_be": lambda_be, "first": result["trace"][0],
                        "last": result["trace"][-1],
                        "elapsed_seconds": result["elapsed_seconds"]})
        print(json.dumps(results[-1]), flush=True)
    publish(out / "summary.json", {"kind": "paper-pcm-lambda-dynamics-summary",
                                   "plan": plan, "results": results})
    return 0


if __name__ == "__main__":
    sys.exit(main())
