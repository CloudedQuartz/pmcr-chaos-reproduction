"""Offline trajectory telemetry plan and protocol for paired-gt-v1.

This module is deliberately importable without Torch, NumPy, a model, weights or
episode arrays.  Planning reads JSON and file bytes only.  Execution is a
separate lazy import and requires ``--execute`` plus an explicit UTC deadline.

The telemetry is defined before training but runs only after both arms have
written checkpoints.  It never trains, never constructs an optimizer and never
writes to a checkpoint or episode archive.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

SCHEMA = "pmcr-paired-gt-telemetry-plan-v1"
EXPERIMENT = "paired-gt-v1-offline-telemetry"
CASE_SCHEMA = "pmcr-paired-gt-telemetry-case-v1"
SUMMARY_SCHEMA = "pmcr-paired-gt-telemetry-summary-v1"
FAILURE_SCHEMA = "pmcr-paired-gt-telemetry-failure-v1"
INPUT_SCHEMA = "pmcr-paired-gt-telemetry-input-integrity-v1"

TIMELINE = (0, 20, 50, 100, 200, 400, 700, 1000)
EPISODE_INDICES = (0, 1, 2, 4, 7, 8)
SEED = 1234
STEPS = 1000
MAX_BYTES = 4 * 1024**3
CHECKPOINT_FORMAT = "pmcr-paired-gt-checkpoint-v1"
SIDECAR_SCHEMA = "pmcr-paired-gt-checkpoint-sidecar-v1"
STREAM_ROLE = "paired-gt-offline-telemetry"
MIN_DEFINED_NORM = 1e-12


class ProvenanceError(ValueError):
    """A frozen input, source file, plan, or episode record is not what was planned."""


def _load_path_module(name: str, path: Path):
    existing = sys.modules.get(name)
    if existing is not None:
        return existing
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {name} from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


# The paired plan has no Torch import and supplies the authoritative source set.
paired_plan_module = _load_path_module(
    "paired_gt_telemetry_paired_plan", HERE / "plan.py"
)

SOURCE_FILES = tuple(
    dict.fromkeys(
        (
            *paired_plan_module.SOURCE_FILES,
            "experiments/paired-gt-v1/telemetry.py",
            "experiments/paired-gt-v1/telemetry_execute.py",
            "experiments/pcm-ambiguity-probes-v1/frozen-plan-v2.json",
        )
    )
)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode(
            "utf-8"
        )
    ).hexdigest()


def plan_sha256(plan: Mapping[str, Any]) -> str:
    detached = dict(plan)
    detached.pop("plan_sha256", None)
    return canonical_sha256(detached)


def read_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as stream:
        return json.load(stream)


def write_json_exclusive(path: str | Path, payload: Mapping[str, Any]) -> None:
    target = Path(path)
    if target.exists() or target.is_symlink():
        raise FileExistsError(f"refusing to overwrite {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def write_json_once(path: str | Path, payload: Mapping[str, Any]) -> None:
    try:
        write_json_exclusive(path, payload)
    except FileExistsError:
        pass


def source_hashes(root: str | Path = ROOT) -> dict[str, str]:
    base = Path(root).resolve()
    result: dict[str, str] = {}
    for relative in SOURCE_FILES:
        path = Path(relative)
        if not path.is_absolute():
            path = base / path
        if not path.is_file():
            raise FileNotFoundError(f"missing execution dependency: {path}")
        result[str(relative)] = sha256_file(path)
    return result


def episode_stream_seed(seed: int, episode_index: int) -> int:
    payload = f"{int(seed)}:{STREAM_ROLE}:{int(episode_index)}".encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "big")


def protocol_document(
    paired_plan: Mapping[str, Any],
    episodes: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """The predeclared telemetry protocol; contains no execution results."""
    protocol = paired_plan.get("protocol")
    if not isinstance(protocol, Mapping):
        raise ProvenanceError("paired plan lacks its training protocol")
    loss = protocol.get("loss")
    if not isinstance(loss, Mapping):
        raise ProvenanceError("paired protocol lacks its loss declaration")
    coefficient = loss.get("lambda")
    if isinstance(coefficient, bool) or not isinstance(coefficient, (int, float)):
        raise ProvenanceError("paired protocol loss coefficient is not numeric")
    if float(coefficient) <= 0.0:
        raise ProvenanceError("paired protocol loss coefficient must be positive")

    return {
        "timeline": list(TIMELINE),
        "episode_indices": list(EPISODE_INDICES),
        "episode_metadata_sha256": canonical_sha256(list(episodes)),
        "episode_order": (
            "fixed [0,1,2,4,7,8] repeated-measures order; these are not independent "
            "trials and are never used for held-out selection"
        ),
        "seed": int(paired_plan["seed"]),
        "device": "xpu",
        "training_only": True,
        "heldout_data": False,
        "selection": False,
        "ranking": False,
        "promotion": False,
        "agreement": {
            "mode": "train",
            "object": "adapted L1-normalized squared Frobenius agreement loss",
            "definition": (
                "sum_ij ((Mb*T)_ij / absL1(Mb*T) - R_ij / absL1(R))**2; "
                "the live denominators participate in autograd"
            ),
            "raw_eq9": (
                "raw Eq.9 wrapper value recorded only as a diagnostic; a non-finite "
                "raw value is unavailable and is not repaired"
            ),
            "forward": "one model.train() forward per episode; no optimizer, backward or bank update",
            "batch_size": 1,
            "stream": (
                "Python, NumPy, torch CPU and (when present) XPU are reseeded before each "
                "episode from SHA256(seed:role:episode_index); the same stream is used "
                "for both arms.  The pre-episode snapshot is restored after the episode."
            ),
            "stream_role": STREAM_ROLE,
            "stream_seed_formula": (
                "int.from_bytes(SHA256(f'{seed}:{STREAM_ROLE}:{episode_index}')[:4], 'big')"
            ),
            "state_restore": (
                "full model state, per-module training flags, parameter .grad values and "
                "Python/NumPy/torch CPU/XPU RNG are restored and verified per episode"
            ),
            "gradients": (
                "shared encoder parameters only; torch.autograd.grad with allow_unused=True; "
                "no backward, no .grad writes, no optimizer"
            ),
            "gradient_scope": "shared encoder (author backbone/localconv), not the classifier or PCM head",
            "no_repair": True,
            "no_retry": True,
            "no_epsilon": True,
            "no_clamp": True,
        },
        "segmentation": {
            "mode": "eval",
            "forward": "model.eval() and torch.no_grad() after the agreement state/RNG restore",
            "ce": "Eq.15 categorical spatial-mean CE / C",
            "dice": (
                "eval-mode foreground hard Dice on query argmax class 1: "
                "2*TP/(predicted_fg + target_fg); both-empty -> 1.0, "
                "empty-vs-nonempty -> 0.0; no epsilon; the query target is read "
                "only after the eval logits exist"
            ),
            "labels_after_logits": True,
            "target_never_model_input": True,
            "only_support_mask_label_input": True,
            "training_mode_agreement_separate": True,
            "evaluation_mode_segmentation_separate": True,
        },
        "metrics": {
            "agreement": ["adapted_loss", "raw_eq9_diagnostic"],
            "transport": [
                "row_marginal",
                "col_marginal",
                "row_l1_residual",
                "col_l1_residual",
                "outer_product_l1_deviation",
                "outer_product_max_abs_deviation",
                "entropy",
                "rank_with_tolerance",
            ],
            "gradient": [
                "adapted_norm",
                "raw_norm",
                "segmentation_norm",
                "cosine_adapted_vs_segmentation",
                "cosine_raw_vs_adapted",
                "cosine_raw_vs_segmentation",
            ],
            "segmentation": ["ce_eq15", "query_foreground_dice"],
            "metric_dtype": "CPU float64; synchronous scalar extraction",
            "min_defined_norm": MIN_DEFINED_NORM,
            "undefined_policy": (
                "a gradient with no path, zero/below-floor norm or unavailable cosine is "
                "recorded as null with an explicit reason; only genuinely non-finite values "
                "are recorded as unavailable/nonfinite"
            ),
            "nonfinite_policy": "record unsupported or unavailable; no clamp, epsilon, skip, retry or repair",
        },
        "comparison": {
            "difference": "PCM-on minus PCM-off",
            "aggregation": (
                "arithmetic mean over exactly the six fixed episodes at a checkpoint time; "
                "computed only when both arms have a successful checkpoint and all six "
                "paired cases completed"
            ),
            "incomplete_policy": (
                "missing/unobserved/incomplete; no imputation and no mean; a missing or "
                "incomplete planned checkpoint breaks any adjacency window"
            ),
            "adjacency": (
                "strictly adjacent entries of the planned timeline; a missing or incomplete "
                "planned entry breaks the window; never 'consecutive observed' checkpoints"
            ),
            "hypothesis": (
                "two strictly adjacent planned timeline entries (both matched and completely "
                "observed) with on-minus-off mean adapted agreement loss < 0, followed at a "
                "later planned timeline entry by on-minus-off mean eval-mode foreground query "
                "Dice > 0"
            ),
            "criterion_kind": "sign-only exploratory descriptive pattern",
            "criterion_limits": (
                "cannot establish a meaningful effect, causation, robustness, generalization "
                "or inference accuracy; no threshold or checkpoint optimization"
            ),
            "no_threshold_optimization": True,
            "no_automatic_selection": True,
            "no_heldout_selection": True,
            "no_promotion": True,
            "no_inference_accuracy_claim": True,
        },
        "lambda_coefficient": float(coefficient),
        "head_state_caveat": (
            "Agreement compares different PCM head states: PCM-off uses the frozen "
            "untrained head built by the factory role/seed, while PCM-on uses the learned "
            "head from the checkpoint.  A lower on agreement loss may reflect head learning, "
            "not an encoder improvement.  This is not an isolated encoder effect."
        ),
    }


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ProvenanceError(message)


def _require_sha(value: Any, name: str) -> str:
    if not isinstance(value, str) or len(value) != 64:
        raise ProvenanceError(f"{name} must be a 64-character SHA-256 string")
    try:
        int(value, 16)
    except ValueError as error:
        raise ProvenanceError(f"{name} is not hexadecimal") from error
    return value


def _probe_state_binding(paired_plan: Mapping[str, Any]) -> tuple[str, str]:
    """Require the frozen probe author/PCM-head hashes and matching calibration."""
    initialization = paired_plan.get("initialization")
    calibration = paired_plan.get("calibration")
    _require(isinstance(initialization, Mapping), "paired plan lacks initialization")
    _require(isinstance(calibration, Mapping), "paired plan lacks calibration")
    author = _require_sha(
        initialization.get("probe_author_state_sha256"),
        "initialization.probe_author_state_sha256",
    )
    head = _require_sha(
        initialization.get("probe_pcm_head_sha256"),
        "initialization.probe_pcm_head_sha256",
    )
    _require(
        calibration.get("candidate_author_state_sha256") == author,
        "paired plan probe author hash disagrees with the calibration",
    )
    _require(
        calibration.get("candidate_pcm_head_sha256") == head,
        "paired plan probe PCM-head hash disagrees with the calibration",
    )
    _require(
        initialization.get("enforce_at_execution") is True,
        "paired plan does not require probe-state enforcement at execution",
    )
    _require(
        initialization.get("preflight_trusted_alone") is False,
        "paired plan accepts the preflight as initialization evidence",
    )
    if initialization.get("probe_candidate_id") is not None:
        _require(
            initialization.get("probe_candidate_id") == calibration.get("candidate_id"),
            "paired plan probe candidate id differs from the calibration",
        )
    return author, head


def _stream_bindings(
    paired_plan: Mapping[str, Any],
    manifest: Mapping[str, Any],
    supplied: Sequence[Mapping[str, Any]] | None,
) -> list[dict[str, Any]]:
    """Return the complete episode stream, never just the six measured episodes."""
    manifest_binding = paired_plan.get("manifest")
    _require(isinstance(manifest_binding, Mapping), "paired plan lacks its manifest binding")
    count = int(manifest_binding.get("count", 0))
    _require(count == 1000, "paired manifest count differs from 1000")
    manifest_path = manifest_binding.get("path")
    _require(
        isinstance(manifest_path, str) and bool(manifest_path),
        "paired manifest path is missing",
    )
    if supplied is not None:
        supplied_stream = [dict(item) for item in supplied]
    else:
        supplied_stream = None
    try:
        authoritative = paired_plan_module.bind_episode_records(
            manifest,
            steps=count,
            manifest_dir=Path(manifest_path).resolve().parent,
        )
    except Exception as error:
        raise ProvenanceError(
            "complete episode stream cannot be bound from the live frozen manifest: "
            f"{type(error).__name__}: {error}"
        ) from error
    stream = [dict(item) for item in authoritative]
    if supplied_stream is not None:
        _require(
            supplied_stream == stream,
            "supplied complete episode stream differs from the live frozen manifest",
        )
    _require(len(stream) == count, "complete episode stream binding count differs")
    for position, item in enumerate(stream):
        _require(isinstance(item, Mapping), f"stream episode {position} is not an object")
        _require(
            item.get("index") == position,
            f"stream episode {position} index differs",
        )
        _require(
            isinstance(item.get("path"), str) and bool(item["path"]),
            f"stream episode {position} path is missing",
        )
        _require(
            isinstance(item.get("resolved_path"), str)
            and bool(item["resolved_path"]),
            f"stream episode {position} resolved path is missing",
        )
        _require_sha(item.get("sha256"), f"stream episode {position} SHA-256")
        _require(
            isinstance(item.get("bytes"), int)
            and not isinstance(item.get("bytes"), bool)
            and item["bytes"] > 0,
            f"stream episode {position} byte count is invalid",
        )
        _require(
            isinstance(item.get("class_id"), int)
            and not isinstance(item.get("class_id"), bool),
            f"stream episode {position} class id is invalid",
        )
        for field in ("support_patient", "query_patient", "stage"):
            _require(
                isinstance(item.get(field), str) and bool(item[field]),
                f"stream episode {position} {field} is missing",
            )
    return stream


def _episode_record(
    *,
    binding: Mapping[str, Any],
    probe_record: Mapping[str, Any],
    manifest_record: Mapping[str, Any],
) -> dict[str, Any]:
    index = int(binding["index"])
    probe_index = probe_record.get("index")
    _require(probe_index == index, f"probe episode index {probe_index!r} != {index}")
    _require(
        manifest_record.get("index") == index,
        f"manifest episode index {manifest_record.get('index')!r} != {index}",
    )
    probe_path = Path(str(probe_record.get("path", ""))).resolve()
    binding_path = Path(str(binding["resolved_path"])).resolve()
    _require(probe_path == binding_path, f"probe episode {index} path differs from the bound archive")
    _require(
        Path(str(manifest_record.get("path", ""))).name == Path(str(binding["path"])).name,
        f"manifest episode {index} relative path differs from the binding",
    )
    _require(
        probe_record.get("sha256") == binding["sha256"] == manifest_record.get("sha256"),
        f"episode {index} archive SHA-256 differs across probe, manifest and binding",
    )
    for field in ("class_id", "support_patient", "query_patient", "stage"):
        _require(
            probe_record.get(field) == binding[field] == manifest_record.get(field),
            f"episode {index} {field} differs across probe, manifest and binding",
        )
    for field in ("support_z", "query_z", "support_augment_seed", "query_augment_seed"):
        if field in probe_record and field in manifest_record:
            _require(
                probe_record[field] == manifest_record[field],
                f"episode {index} {field} differs between probe and manifest",
            )
    for field in ("support_augment_seed", "query_augment_seed"):
        if field in binding and field in manifest_record:
            _require(
                binding[field] == manifest_record[field],
                f"episode {index} {field} differs between binding and manifest",
            )
    _require(
        isinstance(binding.get("bytes"), int) and binding["bytes"] > 0,
        f"episode {index} byte count is invalid",
    )
    return {
        "index": index,
        "path": str(binding_path),
        "resolved_path": str(binding_path),
        "manifest_path": str(binding["path"]),
        "bytes": int(binding["bytes"]),
        "sha256": str(binding["sha256"]),
        "class_id": int(binding["class_id"]),
        "support_patient": str(binding["support_patient"]),
        "query_patient": str(binding["query_patient"]),
        "support_z": probe_record.get("support_z"),
        "query_z": probe_record.get("query_z"),
        "support_augment_seed": probe_record.get("support_augment_seed"),
        "query_augment_seed": probe_record.get("query_augment_seed"),
        "stage": str(binding["stage"]),
        "probe_record_sha256": canonical_sha256(dict(probe_record)),
        "manifest_record_sha256": canonical_sha256(dict(manifest_record)),
    }


def build_plan_document(
    *,
    paired_plan: Mapping[str, Any],
    paired_plan_path: str | Path,
    paired_plan_file_sha256: str,
    probe_plan: Mapping[str, Any],
    probe_plan_path: str | Path,
    probe_plan_file_sha256: str,
    manifest: Mapping[str, Any],
    manifest_sha256: str,
    manifest_canonical_sha256: str,
    episode_bindings: Sequence[Mapping[str, Any]],
    sources: Mapping[str, str],
    off_run: str | Path,
    on_run: str | Path,
    stream_episode_bindings: Sequence[Mapping[str, Any]] | None = None,
    archives_verified_at_plan_time: bool = False,
) -> dict[str, Any]:
    """Build the immutable telemetry plan from already verified inputs.

    This function is pure with respect to the filesystem: the CLI wrapper is
    responsible for reading and verifying the original plan, probe plan,
    manifest and archive bytes before calling it.
    """
    _require(
        paired_plan.get("schema") == "pmcr-paired-gt-plan-v1",
        "original paired plan has an unexpected schema",
    )
    _require(
        paired_plan.get("plan_sha256") == plan_sha256(paired_plan),
        "original paired plan hash does not match its contents",
    )
    _require(
        paired_plan.get("experiment") == "paired-gt-v1",
        "original paired plan names a different experiment",
    )
    _require(paired_plan.get("steps") == STEPS, "original paired plan steps differ")
    _require(paired_plan.get("seed") == SEED, "original paired plan seed differs")
    _require(
        tuple(paired_plan.get("checkpoint_steps", ())) == TIMELINE,
        "original paired plan checkpoint timeline differs from the telemetry timeline",
    )
    _require(
        paired_plan.get("source_sha256") == canonical_sha256(paired_plan.get("sources")),
        "original paired plan source digest differs from its source set",
    )
    _require(
        paired_plan.get("protocol_sha256")
        == canonical_sha256(paired_plan.get("protocol")),
        "original paired plan protocol digest differs from its protocol document",
    )
    _require(
        paired_plan.get("manifest", {}).get("sha256") == manifest_sha256,
        "paired plan manifest SHA-256 differs from the live manifest",
    )
    _require(
        paired_plan.get("manifest", {}).get("canonical_sha256")
        == manifest_canonical_sha256,
        "paired plan manifest canonical SHA-256 differs from the live manifest",
    )
    _require(
        paired_plan.get("manifest", {}).get("count") == 1000,
        "paired plan manifest count differs",
    )
    _require(
        paired_plan.get("protocol", {}).get("arms") == ["off", "on"],
        "paired protocol arms differ",
    )
    _require(
        paired_plan.get("initialization", {}).get("seed") == SEED,
        "paired initialization seed differs",
    )
    _require(
        paired_plan.get("initialization", {}).get("pcm_role") == "pcm",
        "paired initialization PCM role differs",
    )
    _require(
        paired_plan.get("initialization", {}).get("author_role") == "author",
        "paired initialization author role differs",
    )
    _probe_state_binding(paired_plan)

    _require(
        probe_plan.get("schema") == "pmcr-pcm-ambiguity-plan-v1",
        "probe plan has an unexpected schema",
    )
    _require(
        probe_plan.get("plan_sha256") == plan_sha256(probe_plan),
        "probe plan hash does not match its contents",
    )
    _require(
        probe_plan.get("source_sha256") == canonical_sha256(probe_plan.get("sources")),
        "probe plan source digest differs from its source set",
    )
    frozen = probe_plan.get("frozen")
    _require(isinstance(frozen, Mapping), "probe plan lacks frozen episode metadata")
    _require(
        list(frozen.get("episode_indices", ())) == list(EPISODE_INDICES),
        "probe plan episode indices differ from the fixed telemetry episodes",
    )
    _require(
        frozen.get("episode_metadata_sha256")
        == canonical_sha256(frozen.get("episodes")),
        "probe plan episode metadata digest differs",
    )
    _require(frozen.get("seed") == SEED, "probe plan seed differs")
    _require(frozen.get("device") == "xpu", "probe plan device is not XPU")
    _require(frozen.get("scoring") is False, "probe plan unexpectedly declares scoring")
    _require(
        frozen.get("held_arrays_accessed") is False,
        "probe plan unexpectedly accessed held-out arrays",
    )
    _require(
        frozen.get("evaluation_manifest_accessed") is False,
        "probe plan unexpectedly accessed an evaluation manifest",
    )
    _require(
        frozen.get("manifest", {}).get("sha256") == manifest_sha256,
        "probe plan manifest SHA-256 differs from the live manifest",
    )
    _require(
        frozen.get("coco", {}).get("sha256")
        == paired_plan.get("coco", {}).get("sha256"),
        "probe plan COCO hash differs from the paired plan",
    )

    probe_by_index = {}
    for record in frozen.get("episodes", ()):
        _require(isinstance(record, Mapping), "probe episode record is not an object")
        index = record.get("index")
        _require(index not in probe_by_index, f"duplicate probe episode index {index!r}")
        probe_by_index[index] = record
    _require(
        set(probe_by_index) == set(EPISODE_INDICES),
        "probe plan episodes do not match the fixed telemetry episode indices",
    )

    _require(len(episode_bindings) == len(EPISODE_INDICES), "episode binding count differs")
    _require(
        [int(item["index"]) for item in episode_bindings] == list(EPISODE_INDICES),
        "episode binding order differs from the fixed telemetry order",
    )
    manifest_records = manifest.get("episode_records")
    _require(isinstance(manifest_records, list), "manifest lacks episode_records")
    _require(len(manifest_records) == 1000, "manifest episode record count differs")
    episodes = [
        _episode_record(
            binding=binding,
            probe_record=probe_by_index[int(binding["index"])],
            manifest_record=manifest_records[int(binding["index"])],
        )
        for binding in episode_bindings
    ]

    stream = _stream_bindings(paired_plan, manifest, stream_episode_bindings)
    for binding in episode_bindings:
        index = int(binding["index"])
        stream_binding = stream[index]
        for field in (
            "path",
            "resolved_path",
            "sha256",
            "bytes",
            "class_id",
            "support_patient",
            "query_patient",
            "stage",
        ):
            _require(
                binding.get(field) == stream_binding.get(field),
                f"measured episode {index} {field} differs from the complete stream binding",
            )
    stream_episode_bindings_sha256 = canonical_sha256([dict(item) for item in stream])
    archive_hashes_sha256 = paired_plan_module.archive_mapping_digest(stream)
    order_sha256 = paired_plan_module.episode_order_digest(stream)
    paired_manifest = paired_plan.get("manifest")
    _require(
        paired_manifest.get("archive_hashes_sha256") == archive_hashes_sha256,
        "complete manifest archive-hash digest differs from the paired plan",
    )
    _require(
        paired_manifest.get("order_sha256") == order_sha256,
        "complete manifest episode order differs from the paired plan",
    )
    checkpoint_next_episode_bindings = {}
    for step in TIMELINE:
        if step < len(stream):
            next_binding = {
                "index": step,
                "path": stream[step]["path"],
                "sha256": _require_sha(
                    stream[step].get("sha256"), f"episode {step} archive SHA-256"
                ),
            }
        else:
            next_binding = {"index": step, "path": None, "sha256": None}
        checkpoint_next_episode_bindings[str(step)] = next_binding

    _require(bool(sources), "source set must not be empty")
    for name, digest in sources.items():
        _require_sha(digest, f"source {name}")
    source_sha = canonical_sha256(dict(sources))

    paired_path = str(Path(paired_plan_path).resolve())
    probe_path = str(Path(probe_plan_path).resolve())
    off_path = str(Path(off_run).resolve())
    on_path = str(Path(on_run).resolve())
    _require(off_path != on_path, "off and on run directories must differ")
    _require(
        not Path(off_path) in Path(on_path).parents
        and not Path(on_path) in Path(off_path).parents,
        "off and on run directories must not be nested",
    )

    protocol = protocol_document(paired_plan, episodes)
    plan: dict[str, Any] = {
        "schema": SCHEMA,
        "experiment": EXPERIMENT,
        "status": "plan-only",
        "question": (
            "does paired PCM-on minus PCM-off adapted agreement loss precede a positive "
            "on-minus-off eval-mode foreground query Dice difference across strictly "
            "adjacent planned checkpoint entries?  Exploratory descriptive telemetry only."
        ),
        "hypothesis": {
            "criterion": protocol["comparison"]["hypothesis"],
            "kind": protocol["comparison"]["criterion_kind"],
            "limits": protocol["comparison"]["criterion_limits"],
            "sign_only": True,
            "threshold_optimization": False,
            "selection": False,
            "causation_claim": False,
        },
        "timeline": list(TIMELINE),
        "episode_indices": list(EPISODE_INDICES),
        "episodes": episodes,
        "episode_metadata_sha256": canonical_sha256(episodes),
        "archives_verified_at_plan_time": bool(archives_verified_at_plan_time),
        "paired_plan": {
            "path": paired_path,
            "file_sha256": _require_sha(paired_plan_file_sha256, "paired plan file"),
            "plan_sha256": str(paired_plan["plan_sha256"]),
            "source_sha256": str(paired_plan["source_sha256"]),
            "protocol_sha256": str(paired_plan["protocol_sha256"]),
            "seed": int(paired_plan["seed"]),
            "steps": int(paired_plan["steps"]),
            "checkpoint_steps": list(paired_plan["checkpoint_steps"]),
            "initialization": dict(paired_plan["initialization"]),
            "calibration": dict(paired_plan["calibration"]),
            "choices_on": dict(paired_plan["choices_on"]),
            "training_protocol": dict(paired_plan["protocol"]),
            "teacher": dict(paired_plan["teacher"]),
            "coco": dict(paired_plan["coco"]),
            "manifest": dict(paired_plan["manifest"]),
        },
        "probe_plan": {
            "path": probe_path,
            "file_sha256": _require_sha(probe_plan_file_sha256, "probe plan file"),
            "plan_sha256": str(probe_plan["plan_sha256"]),
            "source_sha256": str(probe_plan["source_sha256"]),
            "episode_metadata_sha256": str(frozen["episode_metadata_sha256"]),
            "episode_indices": list(frozen["episode_indices"]),
            "episodes": [probe_by_index[index] for index in EPISODE_INDICES],
        },
        "manifest": {
            "path": str(Path(paired_plan["manifest"]["path"]).resolve()),
            "sha256": manifest_sha256,
            "canonical_sha256": manifest_canonical_sha256,
            "count": len(stream),
            "episode_bindings_sha256": stream_episode_bindings_sha256,
            "archive_hashes_sha256": archive_hashes_sha256,
            "order_sha256": order_sha256,
            "first": dict(stream[0]),
            "last": dict(stream[-1]),
            "checkpoint_next_episode_bindings": checkpoint_next_episode_bindings,
        },
        "teacher": dict(paired_plan["teacher"]),
        "coco": dict(paired_plan["coco"]),
        "initialization": dict(paired_plan["initialization"]),
        "choices_on": dict(paired_plan["choices_on"]),
        "protocol": protocol,
        "protocol_sha256": canonical_sha256(protocol),
        "checkpoint_layout": {
            "off_run": off_path,
            "on_run": on_path,
            "checkpoint_template": "{run}/checkpoints/step-{step:04d}.pt",
            "sidecar_template": "{run}/checkpoints/step-{step:04d}.json",
            "checkpoint_format": CHECKPOINT_FORMAT,
            "sidecar_schema": SIDECAR_SCHEMA,
            "require_both_arms": True,
            "require_saved_payload_verified": True,
            "require_state_unchanged": True,
            "missing_policy": "unobserved; no fabricated row or aggregate",
        },
        "arms": {
            "off": {
                "pcm_enabled": False,
                "author_state": "checkpoint.upstream_model (trained upstream/encoder)",
                "pcm_state": (
                    "fresh factory role 'pcm' with the frozen initialization seed; "
                    "frozen/untrained for every off checkpoint"
                ),
                "load": "strict author-key mapping; PCM keys are the only permitted missing keys",
                "head_state": "frozen-untrained",
            },
            "on": {
                "pcm_enabled": True,
                "state": "checkpoint.model plus checkpoint.pcm_model (learned full model)",
                "load": "strict full-model load; author and PCM sub-states cross-checked",
                "head_state": "learned",
            },
        },
        "execution": {
            "plan_only_default": True,
            "requires_execute_flag": True,
            "requires_xpu": True,
            "requires_deadline_utc": True,
            "fresh_output_directory": True,
            "per_case_exclusive": True,
            "checkpoint_files_read_only": True,
            "no_training": True,
            "no_optimizer": True,
            "no_bank_update": True,
            "no_heldout": True,
            "no_selection": True,
            "no_ranking": True,
            "no_promotion": True,
            "no_retry": True,
            "no_resume": True,
            "no_repair": True,
            "no_empty_cache": True,
            "sequential": True,
            "device": "xpu",
            "max_bytes": MAX_BYTES,
            "model_reuse": (
                "one PCM-on-structured model instance is reused; the loaded checkpoint "
                "state is restored after every episode"
            ),
            "offline_after_training": True,
        },
        "safety": {
            "max_bytes": MAX_BYTES,
            "checks": "max_memory_allocated and max_memory_reserved at each guard point",
            "scope": "per-process XPU allocator peak check, not a hard shared-device cap",
            "failure_policy": "resource, provenance and state errors stop; no retry or repair",
            "unsupported_policy": (
                "a per-episode equation/interface limitation is recorded explicitly as "
                "unsupported without fabricated values; other episodes continue"
            ),
            "fallback": "none",
            "clamp": "none",
            "epsilon": "none",
        },
        "sources": dict(sources),
        "source_sha256": source_sha,
        "head_state_caveat": protocol["head_state_caveat"],
        "limitations": [
            "Six fixed training-only episodes are repeated measures, not independent trials.",
            "One exploratory matched pair cannot establish generalization, causation or inference accuracy.",
            "Off and on agreement forwards use different PCM head states; a lower on loss may reflect head learning.",
            "The sign-only temporal criterion is descriptive and has no threshold or checkpoint optimization.",
            "No held-out data, model promotion, scoring or user-facing inference is part of this telemetry.",
            "Checkpoint step 0 and later states are historical training artifacts; provenance is bound, not recreated.",
        ],
    }
    plan["plan_sha256"] = plan_sha256(plan)
    return plan


def validate_plan_document(plan: Mapping[str, Any]) -> None:
    """Internal consistency checks that need no filesystem access."""
    _require(isinstance(plan, Mapping), "telemetry plan must be an object")
    _require(plan.get("schema") == SCHEMA, "unexpected telemetry plan schema")
    _require(plan.get("experiment") == EXPERIMENT, "telemetry plan names a different experiment")
    _require(plan.get("status") == "plan-only", "telemetry plan is not plan-only")
    _require(
        plan.get("plan_sha256") == plan_sha256(plan),
        "telemetry plan hash does not match its contents",
    )
    _require(list(plan.get("timeline", ())) == list(TIMELINE), "telemetry timeline differs")
    _require(
        list(plan.get("episode_indices", ())) == list(EPISODE_INDICES),
        "telemetry episode indices differ",
    )
    episodes = plan.get("episodes")
    _require(isinstance(episodes, list) and len(episodes) == 6, "telemetry episodes differ")
    _require(
        [item.get("index") for item in episodes] == list(EPISODE_INDICES),
        "telemetry episode order differs",
    )
    _require(
        plan.get("episode_metadata_sha256") == canonical_sha256(episodes),
        "telemetry episode metadata digest differs",
    )
    _require(
        isinstance(plan.get("archives_verified_at_plan_time"), bool),
        "telemetry archive-verification flag differs",
    )
    _require(
        plan.get("source_sha256") == canonical_sha256(plan.get("sources")),
        "telemetry source digest differs",
    )
    _require(
        plan.get("protocol_sha256") == canonical_sha256(plan.get("protocol")),
        "telemetry protocol digest differs",
    )
    paired = plan.get("paired_plan")
    _require(isinstance(paired, Mapping), "telemetry plan lacks the original paired binding")
    for key in ("path", "file_sha256", "plan_sha256", "source_sha256", "protocol_sha256"):
        _require(key in paired, f"paired binding lacks {key}")
    _require_sha(paired["file_sha256"], "paired plan file hash")
    _require(
        paired.get("checkpoint_steps") == list(TIMELINE),
        "paired checkpoint steps differ from the telemetry timeline",
    )
    _require(paired.get("seed") == SEED, "paired binding seed differs")
    _probe_state_binding(paired)
    manifest_binding = plan.get("manifest")
    _require(isinstance(manifest_binding, Mapping), "telemetry plan lacks its manifest binding")
    for key in (
        "sha256",
        "canonical_sha256",
        "episode_bindings_sha256",
        "archive_hashes_sha256",
        "order_sha256",
    ):
        _require_sha(manifest_binding.get(key), f"telemetry manifest {key}")
    _require(manifest_binding.get("count") == 1000, "telemetry manifest count differs")
    _require(
        manifest_binding.get("archive_hashes_sha256")
        == paired.get("manifest", {}).get("archive_hashes_sha256"),
        "telemetry manifest archive digest differs from the paired plan",
    )
    _require(
        manifest_binding.get("order_sha256")
        == paired.get("manifest", {}).get("order_sha256"),
        "telemetry manifest order digest differs from the paired plan",
    )
    next_bindings = manifest_binding.get("checkpoint_next_episode_bindings")
    _require(isinstance(next_bindings, Mapping), "telemetry plan lacks next-episode bindings")
    _require(
        set(next_bindings) == {str(step) for step in TIMELINE},
        "telemetry next-episode binding timeline differs",
    )
    for step in TIMELINE:
        item = next_bindings[str(step)]
        _require(isinstance(item, Mapping), f"next-episode binding {step} is not an object")
        _require(item.get("index") == step, f"next-episode binding {step} index differs")
        if step < manifest_binding["count"]:
            _require(
                isinstance(item.get("path"), str) and bool(item["path"]),
                f"next-episode binding {step} path is missing",
            )
            _require_sha(item.get("sha256"), f"next-episode binding {step} SHA-256")
        else:
            _require(
                item.get("path") is None and item.get("sha256") is None,
                f"terminal next-episode binding {step} is not None",
            )
    probe = plan.get("probe_plan")
    _require(isinstance(probe, Mapping), "telemetry plan lacks the probe binding")
    _require(
        probe.get("episode_indices") == list(EPISODE_INDICES),
        "probe binding episode indices differ",
    )
    _require_sha(probe["file_sha256"], "probe plan file hash")
    layout = plan.get("checkpoint_layout")
    _require(isinstance(layout, Mapping), "telemetry plan lacks checkpoint layout")
    for key in ("off_run", "on_run"):
        value = layout.get(key)
        _require(isinstance(value, str) and Path(value).is_absolute(), f"{key} is not absolute")
    _require(layout["off_run"] != layout["on_run"], "off/on run directories are identical")
    execution = plan.get("execution")
    _require(isinstance(execution, Mapping), "telemetry plan lacks execution policy")
    _require(execution.get("requires_execute_flag") is True, "telemetry execution is not gated")
    _require(execution.get("requires_xpu") is True, "telemetry execution does not require XPU")
    _require(
        execution.get("requires_deadline_utc") is True,
        "telemetry execution does not require a deadline",
    )
    _require(execution.get("max_bytes") == MAX_BYTES, "telemetry memory budget differs")
    _require(plan.get("head_state_caveat"), "telemetry plan lacks the head-state caveat")


def validate_live_inputs(
    plan: Mapping[str, Any],
    *,
    paired_plan: Mapping[str, Any],
    paired_plan_file_sha256: str,
    probe_plan: Mapping[str, Any],
    probe_plan_file_sha256: str,
    manifest: Mapping[str, Any],
    manifest_sha256: str,
    manifest_canonical_sha256: str,
    episode_bindings: Sequence[Mapping[str, Any]],
    live_sources: Mapping[str, str],
    stream_episode_bindings: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Rebuild the frozen plan from live inputs and require exact equality."""
    validate_plan_document(plan)
    rebuilt = build_plan_document(
        paired_plan=paired_plan,
        paired_plan_path=plan["paired_plan"]["path"],
        paired_plan_file_sha256=paired_plan_file_sha256,
        probe_plan=probe_plan,
        probe_plan_path=plan["probe_plan"]["path"],
        probe_plan_file_sha256=probe_plan_file_sha256,
        manifest=manifest,
        manifest_sha256=manifest_sha256,
        manifest_canonical_sha256=manifest_canonical_sha256,
        episode_bindings=episode_bindings,
        sources=live_sources,
        off_run=plan["checkpoint_layout"]["off_run"],
        on_run=plan["checkpoint_layout"]["on_run"],
        stream_episode_bindings=stream_episode_bindings,
        archives_verified_at_plan_time=bool(
            plan.get("archives_verified_at_plan_time", False)
        ),
    )
    if canonical_sha256(rebuilt) != canonical_sha256(plan):
        raise ProvenanceError("live inputs do not rebuild the frozen telemetry plan")
    return {
        "plan_sha256": plan["plan_sha256"],
        "source_sha256": plan["source_sha256"],
        "paired_plan_sha256": plan["paired_plan"]["plan_sha256"],
        "probe_plan_sha256": plan["probe_plan"]["plan_sha256"],
        "manifest_sha256": manifest_sha256,
        "episode_metadata_sha256": plan["episode_metadata_sha256"],
    }


def load_live_inputs(
    paired_plan_path: str | Path,
    probe_plan_path: str | Path,
    *,
    verify_archives: bool = True,
) -> dict[str, Any]:
    """Read and verify the original plan, probe plan, manifest and six archives."""
    paired_path = Path(paired_plan_path).resolve()
    probe_path = Path(probe_plan_path).resolve()
    paired_bytes = paired_path.read_bytes()
    paired_file_sha = hashlib.sha256(paired_bytes).hexdigest()
    try:
        paired_plan = json.loads(paired_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ProvenanceError(f"paired plan is not valid JSON: {paired_path}") from error
    if not isinstance(paired_plan, dict):
        raise ProvenanceError("paired plan must be a JSON object")
    paired_plan_module.verify_plan_document(
        paired_plan, verify_archives=verify_archives
    )

    probe_bytes = probe_path.read_bytes()
    probe_file_sha = hashlib.sha256(probe_bytes).hexdigest()
    try:
        probe_plan = json.loads(probe_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ProvenanceError(f"probe plan is not valid JSON: {probe_path}") from error
    if not isinstance(probe_plan, dict):
        raise ProvenanceError("probe plan must be a JSON object")

    manifest_path = Path(paired_plan["manifest"]["path"])
    manifest_dir = manifest_path.resolve().parent
    manifest, manifest_record = paired_plan_module.load_manifest(
        manifest_path,
        expected_sha256=paired_plan["manifest"]["sha256"],
        expected_canonical_sha256=paired_plan["manifest"]["canonical_sha256"],
    )
    bindings = paired_plan_module.bind_episode_records(
        manifest, steps=STEPS, manifest_dir=manifest_dir
    )
    selected = [bindings[index] for index in EPISODE_INDICES]
    if verify_archives:
        paired_plan_module.verify_archive_files(selected, base_dir=manifest_dir)
    return {
        "paired_plan": paired_plan,
        "paired_plan_path": str(paired_path),
        "paired_plan_file_sha256": paired_file_sha,
        "probe_plan": probe_plan,
        "probe_plan_path": str(probe_path),
        "probe_plan_file_sha256": probe_file_sha,
        "manifest": manifest,
        "manifest_path": str(manifest_path.resolve()),
        "manifest_sha256": manifest_record["sha256"],
        "manifest_canonical_sha256": manifest_record["canonical_sha256"],
        "episode_bindings": selected,
        "all_bindings": bindings,
    }


def build_plan(
    paired_plan_path: str | Path,
    probe_plan_path: str | Path,
    *,
    off_run: str | Path,
    on_run: str | Path,
    verify_archives: bool = True,
) -> dict[str, Any]:
    inputs = load_live_inputs(
        paired_plan_path, probe_plan_path, verify_archives=verify_archives
    )
    sources = source_hashes()
    return build_plan_document(
        paired_plan=inputs["paired_plan"],
        paired_plan_path=inputs["paired_plan_path"],
        paired_plan_file_sha256=inputs["paired_plan_file_sha256"],
        probe_plan=inputs["probe_plan"],
        probe_plan_path=inputs["probe_plan_path"],
        probe_plan_file_sha256=inputs["probe_plan_file_sha256"],
        manifest=inputs["manifest"],
        manifest_sha256=inputs["manifest_sha256"],
        manifest_canonical_sha256=inputs["manifest_canonical_sha256"],
        episode_bindings=inputs["episode_bindings"],
        sources=sources,
        off_run=off_run,
        on_run=on_run,
        stream_episode_bindings=inputs["all_bindings"],
        archives_verified_at_plan_time=bool(verify_archives),
    )


def verify_frozen_plan(plan: Mapping[str, Any], *, verify_archives: bool = True) -> dict[str, Any]:
    validate_plan_document(plan)
    inputs = load_live_inputs(
        plan["paired_plan"]["path"],
        plan["probe_plan"]["path"],
        verify_archives=verify_archives,
    )
    return validate_live_inputs(
        plan,
        paired_plan=inputs["paired_plan"],
        paired_plan_file_sha256=inputs["paired_plan_file_sha256"],
        probe_plan=inputs["probe_plan"],
        probe_plan_file_sha256=inputs["probe_plan_file_sha256"],
        manifest=inputs["manifest"],
        manifest_sha256=inputs["manifest_sha256"],
        manifest_canonical_sha256=inputs["manifest_canonical_sha256"],
        episode_bindings=inputs["episode_bindings"],
        live_sources=source_hashes(),
        stream_episode_bindings=inputs["all_bindings"],
    )


def _read_plan(path: str | Path) -> dict[str, Any]:
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"missing telemetry plan: {target}")
    payload = read_json(target)
    if not isinstance(payload, dict):
        raise ProvenanceError("telemetry plan must be a JSON object")
    return payload


def _execution_preview(plan: Mapping[str, Any], out: str | Path | None) -> dict[str, Any]:
    return {
        "status": "plan-only",
        "requires_execute_flag": True,
        "plan_sha256": plan["plan_sha256"],
        "source_sha256": plan["source_sha256"],
        "timeline": plan["timeline"],
        "episode_indices": plan["episode_indices"],
        "off_run": plan["checkpoint_layout"]["off_run"],
        "on_run": plan["checkpoint_layout"]["on_run"],
        "out": None if out is None else str(Path(out).resolve()),
        "requires_xpu": True,
        "requires_deadline_utc": True,
        "no_execution_performed": True,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command")
    plan = commands.add_parser(
        "plan", help="Build and print the telemetry plan; no Torch/model/data execution"
    )
    plan.add_argument("--plan", required=True, help="Verified paired-gt-v1 frozen plan")
    plan.add_argument("--probe-plan", required=True, help="Probe frozen-plan-v2.json")
    plan.add_argument("--off-run", required=True)
    plan.add_argument("--on-run", required=True)
    plan.add_argument("--out")
    plan.add_argument("--skip-archive-hash", action="store_true")

    verify = commands.add_parser(
        "verify", help="Verify a frozen telemetry plan against live bytes; no Torch"
    )
    verify.add_argument("--telemetry-plan", required=True)
    verify.add_argument("--skip-archive-hash", action="store_true")

    execute = commands.add_parser(
        "execute", help="Run offline telemetry on existing checkpoints (requires --execute)"
    )
    execute.add_argument("--telemetry-plan", required=True)
    execute.add_argument("--out", required=True)
    execute.add_argument("--deadline-utc", required=False)
    execute.add_argument("--execute", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "plan":
        plan = build_plan(
            args.plan,
            args.probe_plan,
            off_run=args.off_run,
            on_run=args.on_run,
            verify_archives=not args.skip_archive_hash,
        )
        if args.out:
            write_json_exclusive(args.out, plan)
        else:
            print(json.dumps(plan, indent=2, sort_keys=True, allow_nan=False))
        return 0
    if args.command == "verify":
        plan = _read_plan(args.telemetry_plan)
        result = verify_frozen_plan(plan, verify_archives=not args.skip_archive_hash)
        print(json.dumps({"status": "verified", **result}, indent=2, sort_keys=True))
        return 0
    if args.command == "execute":
        plan = _read_plan(args.telemetry_plan)
        validate_plan_document(plan)
        if not args.execute:
            print(
                json.dumps(
                    _execution_preview(plan, args.out),
                    indent=2,
                    sort_keys=True,
                    allow_nan=False,
                )
            )
            return 0
        if not args.deadline_utc:
            raise SystemExit("--deadline-utc is required with --execute")
        verify_frozen_plan(plan)
        from telemetry_execute import main_execute  # lazy: no Torch on the plan path

        return main_execute(
            plan,
            output=args.out,
            deadline_utc=args.deadline_utc,
        )
    parser.error("unknown command; expected plan, verify or execute")


def _mean(values: Sequence[float | None]) -> float | None:
    if not values or any(value is None for value in values):
        return None
    return float(sum(float(value) for value in values) / len(values))


def _case_metrics(case: Mapping[str, Any] | None, arm: str) -> dict[str, Any]:
    if not isinstance(case, Mapping):
        return {
            "present": False,
            "status": "missing",
            "agreement": {"available": False, "value": None, "reason": "case not written"},
            "dice": {"available": False, "value": None, "reason": "case not written"},
            "ce": {"available": False, "value": None, "reason": "case not written"},
        }
    agreement = case.get("agreement") if isinstance(case.get("agreement"), Mapping) else {}
    segmentation = case.get("segmentation") if isinstance(case.get("segmentation"), Mapping) else {}
    adapted = agreement.get("adapted")
    dice = segmentation.get("dice")
    ce = segmentation.get("ce")

    def _metric(value: Any, reason: str) -> dict[str, Any]:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return {"available": False, "value": None, "reason": reason}
        number = float(value)
        if not math.isfinite(number):
            return {"available": False, "value": None, "reason": "non-finite"}
        return {"available": True, "value": number}

    return {
        "present": True,
        "case_status": case.get("status"),
        "arm": arm,
        "agreement": _metric(adapted, "adapted agreement loss unavailable"),
        "dice": _metric(dice, "query Dice unavailable"),
        "ce": _metric(ce, "segmentation CE unavailable"),
        "agreement_status": agreement.get("status"),
        "segmentation_status": segmentation.get("status"),
    }


def summarize_timeline(
    plan: Mapping[str, Any],
    *,
    checkpoint_status: Mapping[int, Mapping[str, Any]],
    cases: Sequence[Mapping[str, Any]],
    initial_pcm_sha256: str | None,
    initial_pcm_head_sha256: str | None = None,
) -> dict[str, Any]:
    """Build the descriptive summary and the sign-only hypothesis report.

    This function never fills a missing value.  An aggregate is produced only
    when both arms have a loaded checkpoint and all six paired cases completed.
    It never ranks, selects or promotes a checkpoint.
    """
    timeline = [int(value) for value in plan["timeline"]]
    episode_indices = [int(value) for value in plan["episode_indices"]]
    plan_episodes = {int(item["index"]): item for item in plan["episodes"]}
    case_index: dict[tuple[int, str, int], Mapping[str, Any]] = {}
    checkpoint_hashes: dict[tuple[int, str], str] = {}
    for case in cases:
        if not isinstance(case, Mapping):
            raise ProvenanceError("telemetry case is not an object")
        step = int(case["step"])
        arm = str(case["arm"])
        episode_index = int(case["episode_index"])
        key = (step, arm, episode_index)
        if key in case_index:
            raise ProvenanceError(f"duplicate telemetry case {key}")
        if step not in timeline or arm not in ("off", "on") or episode_index not in plan_episodes:
            raise ProvenanceError(f"telemetry case {key} is outside the frozen plan")
        checkpoint = case.get("checkpoint")
        if not isinstance(checkpoint, Mapping):
            raise ProvenanceError(f"telemetry case {key} lacks its checkpoint binding")
        if checkpoint.get("step") != step or checkpoint.get("arm") != arm:
            raise ProvenanceError(f"telemetry case {key} checkpoint step/arm differs")
        for field, expected in (
            ("source_sha256", plan["paired_plan"]["source_sha256"]),
            ("protocol_sha256", plan["paired_plan"]["protocol_sha256"]),
            ("manifest_sha256", plan["manifest"]["sha256"]),
            ("manifest_canonical_sha256", plan["manifest"]["canonical_sha256"]),
            ("teacher_sha256", plan["teacher"]["sha256"]),
            ("coco_sha256", plan["coco"]["sha256"]),
            ("seed", plan["paired_plan"]["seed"]),
        ):
            if checkpoint.get(field) != expected:
                raise ProvenanceError(
                    f"telemetry case {key} checkpoint {field} differs"
                )
        recipe_sha = checkpoint.get("recipe_sha256")
        if not isinstance(recipe_sha, str) or len(recipe_sha) != 64:
            raise ProvenanceError(f"telemetry case {key} lacks a recipe SHA-256")
        checkpoint_sha = checkpoint.get("checkpoint_sha256")
        if not isinstance(checkpoint_sha, str) or len(checkpoint_sha) != 64:
            raise ProvenanceError(f"telemetry case {key} lacks a checkpoint SHA-256")
        previous = checkpoint_hashes.setdefault((step, arm), checkpoint_sha)
        if previous != checkpoint_sha:
            raise ProvenanceError(
                f"telemetry cases for step {step} arm {arm} mix checkpoints"
            )
        episode = case.get("episode")
        expected_episode = plan_episodes[episode_index]
        if not isinstance(episode, Mapping):
            raise ProvenanceError(f"telemetry case {key} lacks its episode binding")
        if (
            episode.get("sha256") != expected_episode["sha256"]
            or int(episode.get("class_id", -1)) != int(expected_episode["class_id"])
        ):
            raise ProvenanceError(f"telemetry case {key} episode hash/class differs")
        case_index[key] = case

    rows: list[dict[str, Any]] = []
    for step in timeline:
        status = checkpoint_status.get(step, {})
        off_status = status.get("off", {"status": "missing"})
        on_status = status.get("on", {"status": "missing"})
        paired = (
            off_status.get("status") == "loaded"
            and on_status.get("status") == "loaded"
        )
        row: dict[str, Any] = {
            "step": step,
            "off_checkpoint": dict(off_status),
            "on_checkpoint": dict(on_status),
            "paired": paired,
            "checkpoint_state": "present" if paired else "absent",
            "data_state": None,
            "off_pcm_head_state": "frozen-untrained" if paired else None,
            "on_pcm_head_state": "learned" if paired else None,
            "on_pcm_head_changed_vs_initial": (
                None
                if not paired
                or initial_pcm_head_sha256 is None
                or on_status.get("pcm_head_sha256") is None
                else on_status["pcm_head_sha256"] != initial_pcm_head_sha256
            ),
            "status": "unobserved" if not paired else "incomplete",
            "missing_arms": [
                arm
                for arm, item in (("off", off_status), ("on", on_status))
                if item.get("status") != "loaded"
            ],
            "episodes": [],
            "aggregate": {
                "complete": False,
                "n_pairs": 0,
                "n_completed_pairs": 0,
                "agreement_delta_on_minus_off": None,
                "dice_delta_on_minus_off": None,
                "missing_pairs": [],
            },
        }
        if not paired:
            row["data_state"] = "absent"
            rows.append(row)
            continue

        delta_agreements: list[float | None] = []
        delta_dices: list[float | None] = []
        missing_pairs: list[dict[str, Any]] = []
        completed_pairs = 0
        for episode_index in episode_indices:
            off_case = case_index.get((step, "off", episode_index))
            on_case = case_index.get((step, "on", episode_index))
            off_metrics = _case_metrics(off_case, "off")
            on_metrics = _case_metrics(on_case, "on")
            off_agreement = off_metrics["agreement"]["value"]
            on_agreement = on_metrics["agreement"]["value"]
            off_dice = off_metrics["dice"]["value"]
            on_dice = on_metrics["dice"]["value"]
            delta_agreement = (
                float(on_agreement - off_agreement)
                if on_agreement is not None and off_agreement is not None
                else None
            )
            delta_dice = (
                float(on_dice - off_dice)
                if on_dice is not None and off_dice is not None
                else None
            )
            pair_complete = (
                off_case is not None
                and on_case is not None
                and off_case.get("status") == "completed"
                and on_case.get("status") == "completed"
                and off_agreement is not None
                and on_agreement is not None
                and off_dice is not None
                and on_dice is not None
            )
            if pair_complete:
                completed_pairs += 1
            else:
                missing_pairs.append(
                    {
                        "episode_index": episode_index,
                        "off_status": None if off_case is None else off_case.get("status"),
                        "on_status": None if on_case is None else on_case.get("status"),
                        "agreement_delta_available": delta_agreement is not None,
                        "dice_delta_available": delta_dice is not None,
                    }
                )
            delta_agreements.append(delta_agreement)
            delta_dices.append(delta_dice)
            row["episodes"].append(
                {
                    "episode_index": episode_index,
                    "off": off_metrics,
                    "on": on_metrics,
                    "difference_on_minus_off": {
                        "agreement": delta_agreement,
                        "dice": delta_dice,
                    },
                    "complete": pair_complete,
                }
            )
        aggregate = row["aggregate"]
        aggregate["n_pairs"] = len(episode_indices)
        aggregate["n_completed_pairs"] = completed_pairs
        aggregate["missing_pairs"] = missing_pairs
        if completed_pairs == len(episode_indices):
            aggregate["complete"] = True
            aggregate["agreement_delta_on_minus_off"] = _mean(delta_agreements)
            aggregate["dice_delta_on_minus_off"] = _mean(delta_dices)
            row["status"] = "complete"
            row["data_state"] = "complete"
        else:
            any_case = any(
                case_index.get((step, arm, episode_index)) is not None
                for arm in ("off", "on")
                for episode_index in episode_indices
            )
            row["data_state"] = "partial" if any_case else "no_data"
        rows.append(row)

    # Predeclared sign-only temporal pattern.  Only strictly adjacent entries
    # of the planned timeline are windows: a missing or incomplete planned
    # checkpoint breaks adjacency rather than shrinking the timeline.  A
    # complete six-episode aggregate is required at every participating entry.
    # No threshold is tuned and no checkpoint is selected.
    windows: list[dict[str, Any]] = []
    for position in range(len(rows) - 1):
        first = rows[position]
        second = rows[position + 1]
        if first["status"] != "complete" or second["status"] != "complete":
            continue
        first_delta = first["aggregate"]["agreement_delta_on_minus_off"]
        second_delta = second["aggregate"]["agreement_delta_on_minus_off"]
        if first_delta is None or second_delta is None:
            continue
        if not (first_delta < 0 and second_delta < 0):
            continue
        later_positive = [
            row["step"]
            for row in rows[position + 2 :]
            if row["status"] == "complete"
            and row["aggregate"]["dice_delta_on_minus_off"] is not None
            and row["aggregate"]["dice_delta_on_minus_off"] > 0
        ]
        if later_positive:
            windows.append(
                {
                    "consecutive_steps": [first["step"], second["step"]],
                    "adjacent_planned_steps": [first["step"], second["step"]],
                    "adjacency": (
                        "strictly adjacent planned timeline entries; a missing or "
                        "incomplete planned entry breaks the window"
                    ),
                    "agreement_deltas": [first_delta, second_delta],
                    "later_positive_dice_steps": later_positive,
                }
            )

    trajectories: dict[int, list[dict[str, Any]]] = {}
    episode_lookup: dict[tuple[int, int], Mapping[str, Any]] = {}
    for row in rows:
        for episode in row["episodes"]:
            episode_lookup[(row["step"], episode["episode_index"])] = episode
    for episode_index in episode_indices:
        sequence = []
        for step in timeline:
            episode = episode_lookup.get((step, episode_index))
            if episode is None:
                continue
            sequence.append(
                {
                    "step": step,
                    "complete": episode["complete"],
                    "off_agreement": episode["off"]["agreement"],
                    "on_agreement": episode["on"]["agreement"],
                    "agreement_delta": episode["difference_on_minus_off"]["agreement"],
                    "off_dice": episode["off"]["dice"],
                    "on_dice": episode["on"]["dice"],
                    "dice_delta": episode["difference_on_minus_off"]["dice"],
                }
            )
        trajectories[episode_index] = sequence

    unsupported_cases = [
        {
            "step": int(case["step"]),
            "arm": str(case["arm"]),
            "episode_index": int(case["episode_index"]),
            "status": case.get("status"),
            "reasons": case.get("reasons", []),
        }
        for case in cases
        if case.get("status") != "completed"
    ]
    diagnostics: dict[str, Any] = {
        "unsupported_or_partial_case_count": len(unsupported_cases),
        "unsupported_or_partial_cases": unsupported_cases,
        "unobserved_steps": [row["step"] for row in rows if row["status"] == "unobserved"],
        "incomplete_steps": [row["step"] for row in rows if row["status"] == "incomplete"],
        "absent_checkpoint_steps": [
            row["step"] for row in rows if row["checkpoint_state"] == "absent"
        ],
        "no_data_steps": [
            row["step"]
            for row in rows
            if row["checkpoint_state"] == "present" and row["data_state"] == "no_data"
        ],
        "raw_eq9_unavailable_count": 0,
        "gradient_norm_unavailable_count": 0,
        "gradient_cosine_unavailable_count": 0,
        "gradient_diagnostic_unsupported_count": 0,
        "pcm_head_changed_steps": [],
    }
    collapse: dict[str, Any] = {
        "all_background_prediction_cases": [],
        "zero_agreement_cases": [],
        "zero_dice_cases": [],
        "rank_collapse_cases": [],
        "note": (
            "case-level degeneracy indicators only; they are reported, not repaired, "
            "filtered or used to select a checkpoint"
        ),
    }
    for case in cases:
        if not isinstance(case, Mapping):
            continue
        agreement = case.get("agreement")
        if isinstance(agreement, Mapping):
            raw = agreement.get("raw_eq9")
            if isinstance(raw, Mapping) and not raw.get("available", False):
                diagnostics["raw_eq9_unavailable_count"] += 1
            gradients = agreement.get("gradients")
            if isinstance(gradients, Mapping):
                if gradients.get("status") == "unsupported":
                    diagnostics["gradient_diagnostic_unsupported_count"] += 1
                for key in ("adapted", "raw", "segmentation"):
                    metric = gradients.get(f"{key}_norm")
                    if isinstance(metric, Mapping) and not metric.get("available", False):
                        diagnostics["gradient_norm_unavailable_count"] += 1
                for key in (
                    "cosine_adapted_vs_segmentation",
                    "cosine_raw_vs_adapted",
                    "cosine_raw_vs_segmentation",
                ):
                    metric = gradients.get(key)
                    if isinstance(metric, Mapping) and not metric.get("available", False):
                        diagnostics["gradient_cosine_unavailable_count"] += 1
            segmentation = case.get("segmentation")
            if isinstance(segmentation, Mapping):
                predicted = segmentation.get("predicted_foreground_pixels")
                if predicted == 0:
                    collapse["all_background_prediction_cases"].append(
                        {
                            "step": int(case["step"]),
                            "arm": str(case["arm"]),
                            "episode_index": int(case["episode_index"]),
                        }
                    )
                if segmentation.get("dice") == 0.0:
                    collapse["zero_dice_cases"].append(
                        {
                            "step": int(case["step"]),
                            "arm": str(case["arm"]),
                            "episode_index": int(case["episode_index"]),
                        }
                    )
            adapted = agreement.get("adapted")
            if adapted == 0.0:
                collapse["zero_agreement_cases"].append(
                    {
                        "step": int(case["step"]),
                        "arm": str(case["arm"]),
                        "episode_index": int(case["episode_index"]),
                    }
                )
            ranks = agreement.get("ranks")
            if isinstance(ranks, Mapping):
                pcm_rank = ranks.get("pcm_effective_rank")
                plan_rank = ranks.get("transport_plan")
                plan_rank_value = (
                    plan_rank.get("rank") if isinstance(plan_rank, Mapping) else None
                )
                if pcm_rank == 0 or plan_rank_value == 0:
                    collapse["rank_collapse_cases"].append(
                        {
                            "step": int(case["step"]),
                            "arm": str(case["arm"]),
                            "episode_index": int(case["episode_index"]),
                            "pcm_effective_rank": pcm_rank,
                            "transport_plan_rank": plan_rank_value,
                        }
                    )
    for row in rows:
        on_checkpoint = row.get("on_checkpoint")
        if not isinstance(on_checkpoint, Mapping):
            continue
        pcm_head_hash = on_checkpoint.get("pcm_head_sha256")
        if (
            pcm_head_hash is not None
            and initial_pcm_head_sha256 is not None
            and pcm_head_hash != initial_pcm_head_sha256
        ):
            diagnostics["pcm_head_changed_steps"].append(row["step"])

    complete_rows = [row for row in rows if row["status"] == "complete"]
    complete_steps = [row["step"] for row in complete_rows]
    absent_checkpoint_steps = [
        row["step"] for row in rows if row["checkpoint_state"] == "absent"
    ]
    no_data_steps = [
        row["step"]
        for row in rows
        if row["checkpoint_state"] == "present" and row["data_state"] == "no_data"
    ]
    incomplete_steps = [
        row["step"] for row in rows if row["status"] == "incomplete"
    ]
    all_rows_complete = len(complete_rows) == len(rows)
    positive_window = bool(windows)
    criterion: bool | None
    if positive_window:
        criterion = True
        evaluability = "complete" if all_rows_complete else "partial"
        undecidable = False
        partial_caveat = None
        if not all_rows_complete:
            partial_caveat = (
                "A matched positive window was observed, but some planned timeline "
                "entries were missing or incomplete; the true result is reported with "
                "this partial-coverage caveat."
            )
        reason = (
            "a matched positive window was observed"
            if all_rows_complete
            else "a matched positive window was observed despite incomplete coverage"
        )
    elif all_rows_complete:
        criterion = False
        evaluability = "complete"
        undecidable = False
        partial_caveat = None
        reason = (
            "every planned timeline entry was completely observed and no positive "
            "window matched"
        )
    else:
        criterion = None
        evaluability = "insufficient" if not complete_rows else "partial"
        undecidable = True
        partial_caveat = None
        reason = (
            "no positive window was observed, but the claimed timeline scope is not "
            "fully observed; missing or incomplete planned entries could hide a pattern, "
            "so the criterion is undecidable rather than false"
        )
    evaluated = criterion is not None
    summary_status = "completed" if all_rows_complete else "partial"
    diagnostics["collapse"] = collapse
    return {
        "schema": SUMMARY_SCHEMA,
        "status": summary_status,
        "plan_sha256": plan["plan_sha256"],
        "source_sha256": plan["source_sha256"],
        "episode_metadata_sha256": plan["episode_metadata_sha256"],
        "heldout_data": False,
        "evaluation_started": False,
        "training_performed": False,
        "optimizer_constructed": False,
        "timeline": timeline,
        "episode_indices": episode_indices,
        "episode_count_note": "six repeated measures, not independent trials",
        "off_head_state": "frozen-untrained factory role/seed PCM head",
        "on_head_state": "learned checkpoint PCM head",
        "initial_pcm_head_sha256": initial_pcm_head_sha256,
        "initial_pcm_state_sha256": initial_pcm_sha256,
        "head_state_caveat": plan["head_state_caveat"],
        "timeline_rows": rows,
        "individual_episode_trajectories": {
            str(key): value for key, value in trajectories.items()
        },
        "degeneracy_diagnostics": diagnostics,
        "hypothesis_report": {
            "definition": plan["hypothesis"]["criterion"],
            "kind": plan["hypothesis"]["kind"],
            "sign_only": True,
            "no_threshold_optimization": True,
            "no_selection": True,
            "no_causation_claim": True,
            "evaluated": evaluated,
            "evaluability": evaluability,
            "evaluation_status": evaluability,
            "undecidable": undecidable,
            "criterion": criterion,
            "criterion_met": criterion,
            "positive_window_observed": positive_window,
            "partial_caveat": partial_caveat,
            "reason": reason,
            "adjacency": (
                "strictly adjacent planned timeline entries; a missing or incomplete "
                "planned entry breaks the window"
            ),
            "complete_steps": complete_steps,
            "incomplete_steps": incomplete_steps,
            "absent_checkpoint_steps": absent_checkpoint_steps,
            "no_data_steps": no_data_steps,
            "coverage": {
                "planned_steps": len(rows),
                "complete_steps": len(complete_rows),
                "incomplete_steps": len(incomplete_steps),
                "absent_checkpoint_steps": len(absent_checkpoint_steps),
                "no_data_steps": len(no_data_steps),
            },
            "matched_windows": windows,
            "note": (
                "A true sign-only pattern is descriptive. It cannot establish a meaningful "
                "effect, causation, robustness, generalization or inference accuracy. The "
                "off and on arms compare different PCM head states. A false result requires "
                "complete coverage of every planned timeline entry; partial coverage without "
                "a positive window is undecidable, not false."
            ),
        },
        "no_auto_selection": {
            "selection": False,
            "ranking": False,
            "promotion": False,
            "heldout": False,
            "inference_accuracy_claim": False,
        },
        "caveats": [
            "Six fixed training-only episodes are repeated measures, not independent trials.",
            "Agreement compares a frozen untrained PCM head (off) with a learned PCM head (on).",
            "The sign-only criterion is exploratory and does not establish effect or causation.",
            "No held-out data, checkpoint selection, promotion or user-facing inference is used.",
        ],
    }


__all__ = [
    "CASE_SCHEMA",
    "EPISODE_INDICES",
    "EXPERIMENT",
    "FAILURE_SCHEMA",
    "INPUT_SCHEMA",
    "MAX_BYTES",
    "MIN_DEFINED_NORM",
    "SCHEMA",
    "SUMMARY_SCHEMA",
    "TIMELINE",
    "ProvenanceError",
    "build_plan",
    "build_plan_document",
    "canonical_sha256",
    "episode_stream_seed",
    "load_live_inputs",
    "main",
    "plan_sha256",
    "protocol_document",
    "read_json",
    "sha256_file",
    "source_hashes",
    "summarize_timeline",
    "validate_live_inputs",
    "validate_plan_document",
    "verify_frozen_plan",
    "write_json_exclusive",
    "write_json_once",
]


if __name__ == "__main__":
    raise SystemExit(main())
