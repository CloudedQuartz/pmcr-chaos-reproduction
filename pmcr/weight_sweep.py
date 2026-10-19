"""Training-only lambda_BE experiment using the existing full reconstruction.

Only the loss weight changes: historical rms_cosine PCM, full CRR, ALP, Dice,
fixed SSL initialization, one seed and matched episodes. This is NOT author code
or a paper-parity experiment. In particular cosine normalizations are local
choices; 'literal residual' here does not mean paper-identical matrix products.

Run with .venv-xpu212/bin/python -m pmcr.weight_sweep --out <fresh-directory>.
No held-patient images are read and no best weight/checkpoint is selected.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import random
import signal
import time
import traceback
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from pmcr.reproduction.ablation_model import PMCRALPNet
from pmcr.reproduction.data import ChaosVolumes
from pmcr.reproduction.episodes import SupervisedEpisodes
from pmcr.reproduction.execution import (
    COMPOSITE_CE,
    STRICT_EXECUTION_POLICY,
    execution_context,
    execution_policy_metadata,
)
from pmcr.reproduction.losses import ablation_loss
from pmcr.reproduction.model import COCOResNet101Encoder
from pmcr.reproduction.protocol import patient_split

SPEC = Path("runs/chaos-pmcr-factorial-f0-novel2-s1-seed1234-2000-20261014/experiment_spec.json")
LAMBDAS = (0.0, 0.005, 0.05, 0.5)


def sha_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def digest_tree(value):
    """Hash values, not torch serialization container bytes or object identities."""
    digest = hashlib.sha256()

    def visit(item):
        if isinstance(item, torch.Tensor):
            item = item.detach().cpu().contiguous()
            digest.update(f"tensor:{item.dtype}:{tuple(item.shape)}:".encode())
            digest.update(item.numpy().tobytes())
        elif isinstance(item, np.ndarray):
            digest.update(f"array:{item.dtype}:{item.shape}:".encode())
            digest.update(item.tobytes())
        elif isinstance(item, dict):
            digest.update(b"dict:")
            for key in sorted(item, key=str):
                visit(key)
                visit(item[key])
        elif isinstance(item, (list, tuple)):
            digest.update(f"{type(item).__name__}:{len(item)}:".encode())
            for child in item:
                visit(child)
        else:
            digest.update(f"{type(item).__name__}:{item!r}:".encode())
    visit(value)
    return digest.hexdigest()


def episode_digest(episode):
    return digest_tree({"provenance": asdict(episode.provenance), **{
        name: getattr(episode, name) for name in
        ("support_images", "support_masks", "query_image", "query_mask")}})


class TrainOnlyVolumes:
    """Retain cohort IDs for the original split calculation; forbid held reads."""
    def __init__(self, volumes, fold):
        self.volumes = volumes
        self.patient_ids = volumes.patient_ids
        self.allowed = set(patient_split(self.patient_ids, fold)["train_ids"])
        self.read_ids = set()

    def get(self, patient_id):
        patient_id = str(patient_id)
        if patient_id not in self.allowed:
            raise RuntimeError(f"held-patient read forbidden: {patient_id}")
        self.read_ids.add(patient_id)
        return self.volumes.get(patient_id)


def episode_inputs(episode, device):
    return (episode.support_images.to(device), episode.support_masks.to(device),
            episode.query_image.to(device), episode.query_mask.to(device))


def probe(model, episodes, device, weight):
    """Fixed augmented TRAIN examples, eval-mode BN, frozen semantic bank.

    PCM is explicitly computed from captured features because model.eval()
    normally disables the training-only auxiliary branch. No labels enter it.
    """
    # RealCRR.get_extra_state() includes its private generator in state_dict().
    before = digest_tree(model.state_dict())
    modes = [(module, module.training) for module in model.modules()]
    rows = []
    try:
        model.eval()
        with torch.no_grad():
            for episode in episodes:
                support, masks, query, target = episode_inputs(episode, device)
                outputs = model(support, masks, query, bank_class_id=episode.bank_class_id)
                pcm = model.pcm(outputs["support_features"], outputs["query_features"], masks)
                outputs["loss_be"] = pcm["loss_be"]
                terms = ablation_loss(outputs, target, pcm_enabled=True,
                                      dice_enabled=True, pcm_weight=weight,
                                      ce_implementation=COMPOSITE_CE)
                prediction = outputs["logits"].argmax(dim=1) == 1
                truth = target == 1
                tp = int((prediction & truth).sum())
                fp = int((prediction & ~truth).sum())
                fn = int((~prediction & truth).sum())
                denominator = 2 * tp + fp + fn
                rows.append({
                    "class_id": episode.class_id, "episode": episode_digest(episode),
                    "hard_foreground_dice": 2 * tp / denominator if denominator else 1.0,
                    "tp": tp, "fp": fp, "fn": fn,
                    **{key: float(value) for key, value in terms.items()},
                    "pcm_diagnostics": pcm["diagnostics"],
                    "encoder_spatial_variance": float(outputs["query_features"].var(
                        dim=(-2, -1), unbiased=False).mean()),
                })
    finally:
        for module, training in modes:
            module.training = training
    if digest_tree(model.state_dict()) != before:
        raise RuntimeError("read-only training probe mutated model/bank/private RNG")
    if not all(math.isfinite(value) for row in rows for value in row.values()
               if isinstance(value, float)):
        raise RuntimeError("nonfinite probe metric")
    return {"examples": rows, "mean_hard_foreground_dice":
            sum(row["hard_foreground_dice"] for row in rows) / len(rows)}


def require_finite_training_state(model, optimizer):
    for name, value in model.state_dict().items():
        if isinstance(value, torch.Tensor) and value.is_floating_point() and not bool(torch.isfinite(value).all()):
            raise RuntimeError(f"nonfinite model state: {name}")
    for state in optimizer.state.values():
        for name, value in state.items():
            if isinstance(value, torch.Tensor) and not bool(torch.isfinite(value).all()):
                raise RuntimeError(f"nonfinite optimizer state: {name}")


def publish_json(path, value):
    with Path(path).open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())


def numpy_state(rng):
    state = rng.get_state()
    return {"name": state[0], "keys": state[1].tolist(), "pos": state[2],
            "has_gauss": state[3], "cached_gaussian": state[4]}


def checkpoint(path, model, optimizer, scheduler, sampler, weight, steps, config):
    """Atomic no-overwrite endpoint; not a production controller resume format."""
    temporary = path.with_suffix(".partial")
    created = False
    try:
        with temporary.open("xb") as handle:
            created = True
            torch.save({"kind": "training-only-weight-sweep-endpoint-v1",
                        "config": config, "lambda_be": weight, "completed_steps": steps,
                        "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict(), "sampler_rng": numpy_state(sampler.rng),
                        "torch_rng": torch.get_rng_state(), "xpu_rng": torch.xpu.get_rng_state(),
                        "python_rng": random.getstate(), "numpy_rng": numpy_state(np.random)}, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary, path)
    finally:
        if created:
            temporary.unlink()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--steps", default=94, type=int)
    parser.add_argument("--lambdas", nargs="+", type=float, choices=LAMBDAS, default=LAMBDAS)
    parser.add_argument("--max-seconds", default=3600, type=float)
    args = parser.parse_args(argv)
    if not 1 <= args.steps <= 2000 or not 0 < args.max_seconds <= 7200:
        parser.error("permit 1..2000 steps/arm and <=7200 cooperative wall seconds")
    if len(set(args.lambdas)) != len(args.lambdas):
        parser.error("duplicate weights would collide with exclusive arm directories")
    if len(args.lambdas) * args.steps > 4000:
        parser.error("this continuation is capped at 4000 total optimizer calls")
    return args


def main(argv=None):
    args = parse_args(argv)
    if not torch.xpu.is_available():
        raise RuntimeError("XPU required; no CPU fallback")
    device = torch.device("xpu:0")
    torch.set_num_threads(2)
    try:
        common = json.loads(SPEC.read_text())["common"]
    except (OSError, ValueError, KeyError) as error:
        raise RuntimeError(f"could not load frozen experiment spec: {SPEC}") from error
    initializer = Path(common["ssl_init"])
    manifest = Path(common["processed"]) / "manifest.json"
    if sha_file(initializer) != common["ssl_init_sha256"]:
        raise RuntimeError("SSL initializer hash mismatch")
    if sha_file(manifest) != common["dataset_manifest_sha256"]:
        raise RuntimeError("dataset manifest hash mismatch")
    # The preserved SSL checkpoint uses tensors and primitive RNG-state fields.
    ssl = torch.load(initializer, map_location="cpu", weights_only=True)
    source_paths = [Path(__file__), *[Path(__file__).parent / "reproduction" / name
        for name in ("ablation_model.py", "model.py", "pcm.py", "crr.py", "losses.py",
                     "episodes.py", "augment.py", "data.py", "protocol.py", "execution.py",
                     "ssl_execution.py")]]
    sources = {str(path): sha_file(path) for path in source_paths}
    config = {"claim": "single-seed training-only sensitivity, not generalization or paper parity",
              "source_spec": str(SPEC), "source_spec_sha256": sha_file(SPEC),
              "ssl_init": str(initializer), "ssl_init_sha256": common["ssl_init_sha256"],
              "manifest_sha256": common["dataset_manifest_sha256"],
              "fold": common["fold"], "novel_class": common["novel_class"],
              "setting": common["setting"], "seed": common["seed"], "shots": 1,
              "arm": "both", "lambdas": args.lambdas, "steps_per_arm": args.steps,
              "optimizer": "SGD lr=.001 momentum=.9 weight_decay=.0005; NO clipping",
              "scheduler": "StepLR step_size=1000 gamma=.95",
              "pcm": "historical rms_cosine; unnormalized squared Frobenius residual",
              "architecture": "trainable COCO/SSL ResNet101 OS8 C256; S16 nine dense QKV; full CRR",
              "execution": execution_policy_metadata(STRICT_EXECUTION_POLICY),
              "device": str(device), "device_name": torch.xpu.get_device_name(0),
              "probe": "six fixed TRAIN augmented episodes, two/base class; eval BN/frozen bank",
              "training_probe_steps": [0, *range(500, args.steps, 500), args.steps],
              "selection": "none; all fixed endpoints retained; no held evaluation",
              "max_attempted_optimizer_calls": len(args.lambdas) * args.steps,
              "max_seconds": args.max_seconds, "max_output_bytes": 2 * 1024 ** 3,
              "wall_budget_policy": "cooperative step-boundary stop; iteration/probe/checkpoint flush can overshoot",
              "sources": sources}
    args.out.mkdir(parents=True, exist_ok=False)
    publish_json(args.out / "config.json", config)
    volumes = TrainOnlyVolumes(ChaosVolumes(common["processed"], cache_size=15), common["fold"])
    sampler_args = {"fold": common["fold"], "novel_class": common["novel_class"],
                    "setting": common["setting"], "shots": 1}
    probe_sampler = SupervisedEpisodes(volumes, seed=common["seed"] + 1, **sampler_args)
    counts = {int(class_id): 0 for class_id in probe_sampler.train_classes}
    probes = []
    for _ in range(1000):
        episode = probe_sampler.sample()
        if counts[episode.class_id] < 2:
            counts[episode.class_id] += 1
            probes.append(episode)
        if len(probes) == 6:
            break
    if len(probes) != 6 or len(counts) != 3 or any(count != 2 for count in counts.values()):
        raise RuntimeError("could not build balanced training probes")
    stop = [False]
    previous_handler = signal.signal(signal.SIGINT, lambda *_: stop.__setitem__(0, True))
    start = time.monotonic()
    results = []
    attempted = completed = 0
    initial_reference = stream_reference = initial_probe_reference = None
    report = {"config": config, "results": results}
    try:
        with execution_context(STRICT_EXECUTION_POLICY):
            for weight in args.lambdas:
                if stop[0] or time.monotonic() - start >= args.max_seconds:
                    raise InterruptedError("stop requested or wall budget exhausted; queue not advanced")
                random.seed(common["seed"])
                np.random.seed(common["seed"])
                torch.manual_seed(common["seed"])
                torch.xpu.manual_seed_all(common["seed"])
                model = PMCRALPNet(COCOResNet101Encoder(), arm="both", pcm_numerics="rms_cosine",
                                   seed=common["seed"], shots=1)
                model.load_ssl_state_dict(ssl["model"])
                initial = digest_tree(model.state_dict())
                if initial_reference is not None and initial != initial_reference:
                    raise RuntimeError("initial model/bank/private RNG differs between weights")
                initial_reference = initial
                model.to(device)
                sampler = SupervisedEpisodes(volumes, seed=common["seed"], **sampler_args)
                optimizer = torch.optim.SGD(model.parameters(), lr=.001, momentum=.9, weight_decay=.0005)
                scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1000, gamma=.95)
                arm_dir = args.out / f"lambda-{weight:g}"
                arm_dir.mkdir()
                result = {"lambda_be": weight, "initial_state_sha256": initial, "history": []}
                results.append(result)
                result["before"] = probe(model, probes, device, weight)
                initial_scores = [row["hard_foreground_dice"] for row in result["before"]["examples"]]
                if initial_probe_reference is not None and initial_scores != initial_probe_reference:
                    raise RuntimeError("initial training-probe predictions differ")
                initial_probe_reference = initial_scores
                fingerprints = []
                model.train()
                arm_steps = 0
                outputs = terms = None
                for step in range(1, args.steps + 1):
                    if stop[0] or time.monotonic() - start >= args.max_seconds:
                        break
                    episode = sampler.sample()
                    fingerprint = episode_digest(episode)
                    if stream_reference is not None and fingerprint != stream_reference[step - 1]:
                        raise RuntimeError("training episode differs between weights")
                    fingerprints.append(fingerprint)
                    support, masks, query, target = episode_inputs(episode, device)
                    optimizer.zero_grad(set_to_none=True)
                    outputs = model(support, masks, query, bank_class_id=episode.bank_class_id)
                    terms = ablation_loss(outputs, target, pcm_enabled=True, dice_enabled=True,
                                          pcm_weight=weight, ce_implementation=COMPOSITE_CE)
                    if not all(bool(torch.isfinite(value)) for value in terms.values()):
                        raise RuntimeError("nonfinite loss; no optimizer step")
                    terms["total"].backward()
                    norms = []
                    for parameter in model.parameters():
                        if parameter.grad is not None:
                            if not bool(torch.isfinite(parameter.grad).all()):
                                raise RuntimeError("nonfinite gradient; no optimizer step")
                            norms.append(float(parameter.grad.norm()))
                    grad_norm = math.hypot(*norms)
                    if not math.isfinite(grad_norm):
                        raise RuntimeError("nonfinite gradient norm; no optimizer step")
                    attempted += 1
                    optimizer.step()
                    model.update_memory(episode.bank_class_id, outputs)
                    scheduler.step()
                    completed += 1
                    arm_steps += 1
                    row = {"step": step, "class_id": episode.class_id, "episode": fingerprint,
                           **{key: float(value.detach()) for key, value in terms.items()},
                           "grad_norm": grad_norm}
                    row["weighted_pcm_loss_fraction"] = weight * row["pcm"] / row["total"] if row["total"] else None
                    result["history"].append(row)
                    if step == 1 or step % 10 == 0 or step == args.steps:
                        print(json.dumps({"lambda_be": weight, **row}), flush=True)
                    if step % 500 == 0 and step < args.steps:
                        require_finite_training_state(model, optimizer)
                        measured = probe(model, probes, device, weight)
                        result.setdefault("intermediate_probes", []).append({"step": step, **measured})
                        print(json.dumps({"lambda_be": weight, "probe_step": step,
                                          "training_dice": measured["mean_hard_foreground_dice"]}), flush=True)
                optimizer.zero_grad(set_to_none=True)
                require_finite_training_state(model, optimizer)
                result["completed_steps"] = arm_steps
                result["episode_stream_sha256"] = digest_tree(fingerprints)
                result["after"] = probe(model, probes, device, weight)
                checkpoint(arm_dir / "endpoint.pt", model, optimizer, scheduler, sampler,
                           weight, arm_steps, config)
                publish_json(arm_dir / "result.json", result)
                if arm_steps != args.steps:
                    raise InterruptedError("stopped after committed iteration; no automatic continuation")
                stream_reference = fingerprints
                print(json.dumps({"lambda_be": weight, "before_dice": result["before"]["mean_hard_foreground_dice"],
                                  "after_dice": result["after"]["mean_hard_foreground_dice"]}), flush=True)
                del outputs, terms, optimizer, scheduler, model
                gc.collect()
                torch.xpu.empty_cache()
                if sum(path.stat().st_size for path in args.out.rglob("*") if path.is_file()) > config["max_output_bytes"]:
                    raise RuntimeError("artifact byte cap exceeded; queue not advanced")
            torch.xpu.synchronize()
            if any(sha_file(path) != expected for path, expected in sources.items()):
                raise RuntimeError("method source changed during sweep")
            if sha_file(initializer) != common["ssl_init_sha256"] or sha_file(manifest) != common["dataset_manifest_sha256"]:
                raise RuntimeError("initializer or manifest changed during sweep")
            report["status"] = "completed-training-only-weight-sweep"
    except BaseException as error:
        report.update(status="stopped-not-complete", error=f"{type(error).__name__}: {error}",
                      traceback=traceback.format_exc())
        raise
    finally:
        signal.signal(signal.SIGINT, previous_handler)
        report.update(attempted_optimizer_calls=attempted, completed_optimizer_calls=completed,
                      elapsed_seconds=time.monotonic() - start,
                      read_patient_ids=sorted(volumes.read_ids, key=int))
        publish_json(args.out / "report.json", report)


if __name__ == "__main__":
    main()
