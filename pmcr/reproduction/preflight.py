"""Five-step XPU catastrophe gate for the approved C256 PMCR reconstruction.

Diagnostic harness only.  It never runs at import time and never falls back to
CPU: the parent agent launches it in the background with ``--device xpu``.  It
performs one supervised PMCR stage of three real XPU steps, then a production
resume stage that restores the step-3 checkpoint and takes two more steps
(five audited optimizer steps total).

Before every optimizer step a ``register_step_pre_hook`` audits every PCM/CRR
head gradient (finite and L2 > 0 per tensor), the shared encoder aggregate, the
predicted relative SGD update ``||momentum + grad + wd*p|| * lr / max(||p||,eps)``
(grouped per head and for the encoder), and read-only architectural diagnostics
reconstructed from forward hooks.  A per-head predicted relative update >= 1.0
is a catastrophe: the per-step report is emitted and the run stops *before* the
SGD update, with no rescaling or normalisation.  The result and every failure
are written exclusively to ``gate_report.json``.

Declared reconstruction choices (documented, not silent):

* Success meaning is ``five_step_xpu_gate``; a hard stop is
  ``catastrophe_gate_not_convergence``.  This is a catastrophe detector, not a
  convergence criterion, and adds no tiny-gradient lower bound beyond ``> 0``.
* ``one_hot_column_fraction`` counts distribution columns whose max is within
  ``1e-6`` of ``1``; entropy is the Shannon entropy of each column.
* The Eq. (13) gate is reconstructed for diagnostics only from the detached
  ``graph_query``/``graph_key``/``graph_transform`` outputs and the same validity
  mask production ``RealCRR`` builds.  Nothing is patched.  Eq. (14) uses the
  refined input for both branches, as production does.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch

#: The exact PCM (9) + CRR (8) trainable head tensors; buffers are excluded.
EXPECTED_HEADS = frozenset(
    [f"pcm.{name}.weight" for name in (
        "q_support", "k_support", "v_support", "q_query", "k_query", "v_query",
        "q_joint", "k_joint", "v_joint")]
    + ["crr.query_linear.weight", "crr.graph_query.weight", "crr.graph_key.weight",
       "crr.graph_transform.weight", "crr.channel_transform.weight",
       "crr.channel_weight", "crr.spatial_weight", "crr.base_kernel"]
)
STAGE1_STEPS = 3
TOTAL_STEPS = 5
FLAG_RATIO = 0.1
STOP_RATIO = 1.0
_EPS = 1e-12


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m pmcr.reproduction.preflight",
        description="Five real-XPU-step catastrophe gate for the approved C256 PMCR run.",
    )
    parser.add_argument("--processed", required=True, help="preprocessed CHAOS directory")
    parser.add_argument("--ssl-init", required=True, help="read-only validated SSL checkpoint")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="xpu")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--novel-class", type=int, default=2)
    parser.add_argument("--setting", type=int, default=1)
    parser.add_argument("--seed", type=int, default=1234)
    return parser.parse_args(argv)


def _guard_output_dir(path: Path) -> None:
    """Production run-directory guard: absent or empty, never a symlink."""
    if path.is_symlink():
        raise ValueError(f"output directory {path} must not be a symlink")
    if path.exists():
        if not path.is_dir():
            raise FileExistsError(f"output path {path} exists and is not a directory")
        if any(path.iterdir()):
            raise FileExistsError(f"refusing to write into non-empty output directory {path}")
    else:
        path.mkdir(parents=True, exist_ok=True)


def _write_report(path: Path, payload: dict) -> None:
    """Exclusive (no-clobber) JSON write."""
    try:
        with open(path, "x", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True, default=str)
            handle.write("\n")
    except OSError as error:
        raise RuntimeError(f"cannot write gate report {path}: {error}") from error


def _classify(name: str) -> str:
    if name.startswith("pcm."):
        return "pcm"
    if name.startswith("crr."):
        return "crr"
    return "encoder"


def _l2(tensor) -> float:
    return float(tensor.detach().float().pow(2).sum().sqrt())


def _norm_sq(tensor) -> float:
    return float(tensor.detach().float().pow(2).sum())


def _weights(optimizer):
    group = optimizer.param_groups[0]
    return float(group.get("weight_decay", 0.0)), float(group.get("momentum", 0.0))


def _update_direction(optimizer, parameter, weight_decay: float, momentum: float):
    """Exact SGD direction without mutating optimizer state (buffers untouched)."""
    direction = parameter.grad.detach().float().add(
        parameter.detach().float(), alpha=weight_decay)
    buffer = (optimizer.state.get(parameter, {}) or {}).get("momentum_buffer")
    if buffer is not None:
        direction = direction.add(buffer.detach().float(), alpha=momentum)
    return direction


def _gate_diagnostics(crr, bank: int, count: int, q, k, v) -> dict:
    """Diagnostics-only reconstruction of the Eq. (13) node gate."""
    valid = torch.zeros(crr.num_nodes, dtype=torch.bool, device=crr.memory.device)
    valid[:count] = True
    offset = crr.max_shots * crr.max_centroids
    span = crr.num_classes * crr.memory_per_class
    memory = crr.valid.reshape(crr.num_classes, crr.memory_per_class).clone()
    memory[bank] = False
    valid[offset:offset + span] = memory.reshape(-1)
    valid[offset + span:] = True
    edges = (q @ k.transpose(0, 1)).masked_fill(~valid[:, None] | ~valid[None, :], 0.0)
    message = edges @ v
    gate = torch.softmax(message.masked_fill(~valid[:, None], float("-inf")), dim=0)
    entropy = -(gate * torch.log(gate + _EPS)).sum(dim=0)
    one_hot = gate.max(dim=0).values > 1.0 - 1e-6
    return {
        "num_nodes": int(crr.num_nodes),
        "num_valid_nodes": int(valid.sum()),
        "num_support_valid": int(count),
        "num_memory_valid": int(memory.sum()),
        "max_abs_message": float(message.abs().max()),
        "gate_entropy_mean": float(entropy.mean()),
        "gate_one_hot_column_fraction": float(one_hot.float().mean()),
    }


def _kernel_diagnostics(crr, refined, transformed) -> dict:
    """Diagnostics-only reconstruction of the Eq. (14) spatial kernel logits."""
    channel_branch = transformed.T @ crr.channel_weight
    spatial_branch = refined.T @ crr.spatial_weight
    logits = channel_branch[:, None, :] + spatial_branch[None, :, :]
    attention = torch.softmax(logits, dim=-1)
    entropy = -(attention * torch.log(attention + _EPS)).sum(dim=-1)
    one_hot = attention.max(dim=-1).values > 1.0 - 1e-6
    return {
        "kernel_entropy_mean": float(entropy.mean()),
        "kernel_one_hot_fraction": float(one_hot.float().mean()),
        "channel_branch_norm": float(channel_branch.norm()),
        "spatial_branch_norm": float(spatial_branch.norm()),
    }


def _install_hooks(collector: dict, model) -> None:
    """Read/detach-only forward hooks plus ``retain_grad`` on the feature outputs."""
    current: dict = {}
    collector["current"] = current

    model.register_forward_pre_hook(lambda _m, _i: current.clear())
    model.pcm.register_forward_hook(lambda _m, _i, out: current.update(pcm=out["diagnostics"]))
    model.crr.register_forward_pre_hook(lambda _m, args: current.update(bank=int(args[3])))
    model.crr.register_forward_hook(lambda _m, _i, out: current.update(crr=out["diagnostics"]))
    model.crr.graph_query.register_forward_pre_hook(
        lambda _m, args: current.update(gq_in=args[0].detach()))
    model.crr.graph_query.register_forward_hook(
        lambda _m, _i, out: current.update(gq=out.detach()))
    model.crr.graph_key.register_forward_hook(
        lambda _m, _i, out: current.update(gk=out.detach()))
    model.crr.graph_transform.register_forward_hook(
        lambda _m, _i, out: current.update(gv=out.detach()))
    model.crr.channel_transform.register_forward_pre_hook(
        lambda _m, args: current.update(ct_in=args[0].detach()))
    model.crr.channel_transform.register_forward_hook(
        lambda _m, _i, out: current.update(ct_out=out.detach()))

    def keep_features(_m, _i, out):
        out["support_features"].retain_grad()
        out["query_features"].retain_grad()
        current["features"] = (out["support_features"], out["query_features"])

    model.register_forward_hook(keep_features)


def _audit(optimizer, model, current: dict, step: int, lr: float) -> dict:
    """Per-step finite/non-zero gradient and predicted-update audit."""
    weight_decay, momentum = _weights(optimizer)
    grad_norms, updates, flags, hard, failures, encoder = {}, {}, [], [], [], {}
    encoder_grad_sq = encoder_dir_sq = encoder_param_sq = 0.0
    for name, parameter in model.named_parameters():
        kind = _classify(name)
        grad = parameter.grad
        if kind == "encoder":
            if grad is None or not bool(torch.isfinite(grad).all()):
                failures.append(f"{name}:encoder_grad_invalid")
                continue
            direction = _update_direction(optimizer, parameter, weight_decay, momentum)
            encoder_grad_sq += _norm_sq(grad)
            encoder_dir_sq += _norm_sq(direction)
            encoder_param_sq += _norm_sq(parameter)
            continue
        if grad is None or not bool(torch.isfinite(grad).all()):
            failures.append(f"{name}:grad_invalid")
            continue
        norm = _l2(grad)
        if norm <= 0.0:
            failures.append(f"{name}:zero_grad")
            continue
        direction = _update_direction(optimizer, parameter, weight_decay, momentum)
        ratio = _l2(direction) * lr / max(_l2(parameter), _EPS)
        grad_norms[name], updates[name] = norm, ratio
        if ratio >= STOP_RATIO:
            hard.append(f"{name}={ratio:.3f}")
        elif ratio > FLAG_RATIO:
            flags.append(f"{name}={ratio:.3f}")
    observed = {name for name, _parameter in model.named_parameters()
                if name.startswith(("pcm.", "crr."))}
    if observed != EXPECTED_HEADS:
        failures.append("head_tensor_schema_mismatch")
    if len(current.get("features") or ()) != 2:
        failures.append("missing_feature_gradient_capture")
    encoder["grad_norm"] = math.sqrt(encoder_grad_sq)
    encoder["relative_update"] = math.sqrt(encoder_dir_sq) * lr / max(
        math.sqrt(encoder_param_sq), _EPS)
    if not math.isfinite(encoder["grad_norm"]) or encoder["grad_norm"] <= 0.0:
        failures.append("encoder_aggregate:zero_or_nonfinite")
    if encoder["relative_update"] >= STOP_RATIO:
        hard.append(f"encoder={encoder['relative_update']:.3f}")
    elif encoder["relative_update"] > FLAG_RATIO:
        flags.append(f"encoder={encoder['relative_update']:.3f}")
    feature_grads = {}
    for label, tensor in zip(("support", "query"), current.get("features") or (), strict=False):
        value = tensor.grad
        if value is None or not bool(torch.isfinite(value).all()) or _l2(value) <= 0.0:
            failures.append(f"{label}_features:zero_or_invalid_grad")
        else:
            feature_grads[label] = _l2(value)
    gate = kernel = None
    if "gq" in current and current.get("crr"):
        gate = _gate_diagnostics(
            model.crr, current["bank"], current["crr"]["num_support_centroids"],
            current["gq"], current["gk"], current["gv"])
    if "ct_in" in current:
        kernel = _kernel_diagnostics(model.crr, current["ct_in"], current["ct_out"])
    return {
        "step": int(step),
        "lr": float(lr),
        "momentum": momentum,
        "weight_decay": weight_decay,
        "head_grad_norms": grad_norms,
        "head_relative_updates": updates,
        "encoder_aggregate": encoder,
        "feature_grad_norms": feature_grads,
        "flags_review_worthy": flags,
        "hard_stop": hard,
        "grad_failures": failures,
        "bank_class_id": current.get("bank"),
        "bank_valid_rows": [int(row) for row in model.crr.valid.sum(dim=1)],
        "pcm_diagnostics": current.get("pcm"),
        "crr_diagnostics": current.get("crr"),
        "gate_diagnostics": gate,
        "kernel_diagnostics": kernel,
    }


def _install_prestep(collector: dict, model, controller) -> None:
    def hook(optimizer, _args, _kwargs):
        record = _audit(optimizer, model, collector["current"],
                        int(controller.step) + 1, float(optimizer.param_groups[0]["lr"]))
        collector["per_step"].append(record)
        print(json.dumps(record, sort_keys=True, default=str), flush=True)
        if record["grad_failures"]:
            collector["failure_kind"] = "head_gradient_gate_not_convergence"
            raise RuntimeError("head gradient gate: " + "; ".join(record["grad_failures"]))
        if record["hard_stop"]:
            collector["failure_kind"] = "catastrophe_gate_not_convergence"
            raise RuntimeError("catastrophe gate_not_convergence: " + "; ".join(record["hard_stop"]))

    controller.optimizer.register_step_pre_hook(hook)


def _run_stage(collector: dict, config, device):
    from . import augment as _augment
    from .data import ChaosVolumes
    from .fit import PMCRController, _default_model_factory

    _augment.reseed(config.seed)
    torch.set_num_threads(1)
    model = _default_model_factory(config, device)
    if not all(parameter.requires_grad for parameter in model.parameters()):
        raise RuntimeError("all PCM/CRR head parameters must require grad in the 'both' arm")
    volumes = ChaosVolumes(config.processed)
    controller = PMCRController(config, model, volumes=volumes)
    collector["controller"] = controller
    _install_hooks(collector, model)
    _install_prestep(collector, model, controller)
    return controller.run(), model


def _config(args, run_dir, steps, resume=None):
    from .fit import PMCRConfig

    return PMCRConfig(
        processed=args.processed, run_dir=str(run_dir), ssl_init=args.ssl_init,
        fold=args.fold, novel_class=args.novel_class, setting=args.setting,
        steps=steps, seed=args.seed, device=args.device, arm="both",
        dice_enabled=True, shots=1, resume=resume, snapshot_every=3, log_every=1,
    )


def _validate(cp3: Path, cp5: Path, model, collector: dict, novel_class: int) -> dict:
    from .fit import read_checkpoint

    payload3, payload5 = read_checkpoint(cp3), read_checkpoint(cp5)
    valid = payload5["model"]["crr.valid"]
    novel_index = novel_class - 1
    novel_row = int(valid[novel_index].sum())
    return {
        "completed_steps": int(collector["controller"].step),
        "channels": int(model.channels),
        "encoder": type(model.encoder).__name__,
        "parameter_count": int(sum(p.numel() for p in model.parameters())),
        "all_params_require_grad": all(p.requires_grad for p in model.parameters()),
        "all_params_on_xpu": all(p.device.type == "xpu" for p in model.parameters()),
        "xpu_available": bool(torch.xpu.is_available()),
        "head_tensor_count": len(EXPECTED_HEADS),
        "checkpoint_stage1": str(cp3),
        "checkpoint_resume": str(cp5),
        "stage1_global_step": int(payload3["global_step"]),
        "stage1_config_resume": payload3["config"]["resume"],
        "resume_global_step": int(payload5["global_step"]),
        "resume_config_resume": payload5["config"]["resume"],
        "novel_bank_row_valid": bool(valid[novel_index].any()),
        "novel_bank_row_valid_count": novel_row,
        "bank_valid_rows": [int(row.sum()) for row in valid],
        "bank_semantic_names": ["liver", "right_kidney", "left_kidney", "spleen"],
        "crr_private_generator": "not evaluated; only restored by production load_state_dict",
    }


def main(argv=None) -> int:
    args = _parse_args(argv)
    if not args.device.lower().startswith("xpu"):
        raise SystemExit("--device must start with 'xpu'; CPU fallback is forbidden")

    from .fit import resolve_device
    from .train import _sha256_file

    device = resolve_device(args.device)
    output = Path(args.output_dir)
    source = Path(args.ssl_init)
    sha_before = _sha256_file(source)
    _guard_output_dir(output)
    stage1_dir, resume_dir = output / "stage1", output / "resume"
    stage1_dir.mkdir()
    resume_dir.mkdir()
    report = {
        "kind": "pmcr-five-step-xpu-catastrophe-gate",
        "state": "running",
        "meaning": None,
        "device_requested": args.device,
        "device_resolved": str(device),
        "device_name": None,
        "output_dir": str(output),
        "processed": str(args.processed),
        "ssl_init": str(source),
        "fold": args.fold,
        "novel_class": args.novel_class,
        "setting": args.setting,
        "seed": args.seed,
        "steps_requested": TOTAL_STEPS,
        "completed_steps": 0,
        "source_sha256_before": sha_before,
        "source_sha256_after": None,
        "source_sha256_unchanged": None,
        "torch_version": str(torch.__version__),
        "xpu_available": bool(torch.xpu.is_available()),
        "per_step": [],
        "validation": {},
        "checkpoints": {},
        "elapsed_seconds": None,
        "peak_xpu_allocated_bytes": None,
        "error": None,
    }
    collector = {"per_step": [], "controller": None, "failure_kind": None, "current": {}}
    started = time.monotonic()
    try:
        summary1, _ = _run_stage(collector, _config(args, stage1_dir, STAGE1_STEPS), device)
        cp3 = stage1_dir / f"checkpoint-{STAGE1_STEPS:08d}.pt"
        if not cp3.is_file():
            raise RuntimeError(f"stage-1 checkpoint missing: {cp3}")
        summary2, model = _run_stage(
            collector, _config(args, resume_dir, TOTAL_STEPS, resume=str(cp3)), device)
        report["device_name"] = summary2["device_properties"]["name"]
        report["checkpoints"] = {"stage1": str(cp3), "resume": str(
            resume_dir / f"checkpoint-{TOTAL_STEPS:08d}.pt")}
        report["peak_xpu_allocated_bytes"] = int(torch.xpu.max_memory_allocated(device))
        report["validation"] = _validate(
            cp3, resume_dir / f"checkpoint-{TOTAL_STEPS:08d}.pt", model, collector,
            args.novel_class)
        report["elapsed_seconds"] = time.monotonic() - started
        report["per_step"] = collector["per_step"]
        report["source_sha256_after"] = _sha256_file(source)
        report["source_sha256_unchanged"] = report["source_sha256_after"] == sha_before
        report["completed_steps"] = int(collector["controller"].step)
        if not report["source_sha256_unchanged"]:
            raise RuntimeError("initial source changed during the gate")
        if report["completed_steps"] != TOTAL_STEPS:
            raise RuntimeError(f"expected {TOTAL_STEPS} audited steps, got {report['completed_steps']}")
        if report["validation"]["novel_bank_row_valid"]:
            raise RuntimeError("novel-class bank row became valid; class memory update is wrong")
        if not report["validation"]["all_params_on_xpu"]:
            raise RuntimeError("a model parameter is not on XPU; refusing a CPU fallback")
        if report["validation"]["channels"] != 256:
            raise RuntimeError("the gate did not build the C256 production model")
        if summary1["steps_executed"] != STAGE1_STEPS or summary2["steps_executed"] != TOTAL_STEPS:
            raise RuntimeError("stage step counts do not match the audited total")
        report["state"] = "passed"
        report["meaning"] = "five_step_xpu_gate"
        _write_report(output / "gate_report.json", report)
    except BaseException as error:
        report["state"] = "failed"
        report["meaning"] = collector["failure_kind"] or "preflight_error"
        report["error"] = repr(error)
        report["per_step"] = collector["per_step"]
        report["completed_steps"] = int(collector["controller"].step) if collector["controller"] else 0
        report["source_sha256_after"] = _sha256_file(source)
        report["source_sha256_unchanged"] = report["source_sha256_after"] == sha_before
        report["elapsed_seconds"] = time.monotonic() - started
        _write_report(output / "gate_report.json", report)
        raise
    return 0


if __name__ == "__main__":  # pragma: no cover - launched by the parent as a background job
    raise SystemExit(main())
