"""Plan-only provenance for the paired PCM-off / PCM-on GT experiment.

This module is deliberately importable without Torch, NumPy, a model, weights or
episode arrays.  Planning reads file bytes to compute SHA-256 hashes (sources,
teacher checkpoint, COCO weights and each frozen episode archive) and reads the
frozen JSON manifest / JSONL probe records.  It never calls ``np.load``,
``torch.load``, a model factory, an optimizer or a device.

The experiment itself is a single exploratory matched pair.  It is not a paper
reproduction, a hyperparameter search, or a held-out evaluation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from equation_pmcr.cli import audit_upstream
from equation_pmcr.protocol import ExecutionProtocol, validate_class_split
from equation_pmcr.registry import validate_choices

SCHEMA = "pmcr-paired-gt-plan-v1"
EXPERIMENT = "paired-gt-v1"
STEPS = 1000
SEED = 1234
LEARNING_RATE = 0.001
MOMENTUM = 0.9
WEIGHT_DECAY = 0.0005
STEP_SIZE = 1000
GAMMA = 0.95
MAX_BYTES = 4 * 1024**3
CHECKPOINT_STEPS = (0, 20, 50, 100, 200, 400, 700, 1000)
ARMS = ("off", "on")
PREFLIGHT_EPISODE_INDEX = 54
PREFLIGHT_EXPECTED_LATENT_FOREGROUND = 1
PREFLIGHT_EXPECTED_RANK = 1

TEACHER_PATH = ROOT / "experiments" / "continuation-v1" / "ssl-teacher" / "checkpoint.pt"
TEACHER_SHA256 = "27a2e6c5b00d70828ebca6cc026c2dcb298e2b2943fc4d78dca4de815bd96b28"
TEACHER_STATE_KEY = "upstream_model"
TEACHER_SUMMARY_PATH = ROOT / "experiments" / "continuation-v1" / "ssl-teacher" / "summary.json"
TEACHER_RECIPE_PATH = ROOT / "experiments" / "continuation-v1" / "ssl-teacher" / "recipe.json"

COCO_PATH = Path("/home/ayanp/courseWork/project-1/base/data/weights/deeplabv3_resnet101_coco-586e9e4e.pth")
COCO_SHA256 = "586e9e4e203fcbf17e1ad45533d8d33ab133fc762bf03101c5dd743995c08c0d"

MANIFEST_PATH = ROOT / "experiments" / "staged-v1" / "episodes-gt-v2" / "manifest.json"
MANIFEST_SHA256 = "cd10d4817c664a9dd840f08cbfb86011b3fc277885523d1e7fde20852842ab3c"
MANIFEST_CANONICAL_SHA256 = "6a6d7a4161c50e7c2b016286cfff07f4c5bd7e3e0e6f3f9fac56d4fe3a140f09"
MANIFEST_DIR = MANIFEST_PATH.parent

PROBES_PATH = ROOT / "experiments" / "pcm-ambiguity-probes-v1" / "comparison-run-v1" / "probes.jsonl"
PROBES_SHA256 = "d4858268b50de1d58ae641db9a47ebb8138da59b04e4a9884bb3eace04150b7f"
PROBE_PLAN_PATH = ROOT / "experiments" / "pcm-ambiguity-probes-v1" / "frozen-plan-v2.json"
PROBE_PLAN_SHA256 = "ff7be35bbd9e7f376e7ad679ba042bbef3b1cc3c2fe5aaf39d5f13fce494672a"
CANDIDATE_ID = "7b0eeef1f465a74b045f038a1ae9ad81cb642980e5c2bffc58ea7ab9ff5fa658"
CANDIDATE_SEQUENCES = (391, 392, 393, 394, 395, 396)
CANDIDATE_EPISODES = (0, 1, 2, 4, 7, 8)
CANDIDATE_EPISODE_SHA256 = (
    "e9d28ea4151cf0d773db21fa4f56160de5ef1a8d4ad0ce77fb29094b8ecb9073",
    "4ad6bededa7865c25ae5a18e1ebe802ff773cf3ee0ba83036565e7e0beab7fd2",
    "48ae60e1c2d459662feee34f74dfeff4dddc134c0d793f54da5db9f2e74b1a76",
    "2e493c9a0d0fc0a602aa35c0f1737ca19f5dcd5f6b36ba923aa47074aef2e601",
    "0bf5b52dc0fd2e5281e72d5a7bedfa6fe9e02a4b830ff91efc4fc35c007385b2",
    "60c37f32ecf17ea0a003319e59ce640970d6b74e5331cabf0b2aa94295f2d6d2",
)
CALIBRATION_MULTIPLIER = 0.1
CALIBRATION_COEFFICIENT = 0.05711696582864091

# Initialization is frozen by the six calibration probe records, not by the
# preflight (which is a separate check).  ``candidate_pcm_head_sha256`` is the
# probe's SHA-256 over sorted PCM named parameters; the author hash is the
# probe's SHA-256 over ``export_upstream_state()``.
CANDIDATE_PCM_HEAD_SHA256 = (
    "8931d0d77b0735127bbd1d3f268dd82f1339ab3731143a1f295cad44155aa81b"
)
CANDIDATE_AUTHOR_STATE_SHA256 = (
    "4fc9e9c0d85fa2333e65a7c320e760edf558a3f94cb5640b9c4fd9d214cff5f8"
)

CHOICES_ON = {
    "centroid_count_space": "input-mask",
    "centroid_init": "uniform-spatial-masked",
    "crr_linear_init": "torch-default",
    "crr_softmax": "spatial-per-pair",
    "graph_softmax": "nodes",
    "head_init": "torch-default",
    "kernel_init": "torch-default",
    "lifecycle": "ssl-to-gt",
    "mask_projection": "nearest",
    "memory_selection": "random-without-replacement",
    "normalizer": "squared-score-energy",
    "svd_convention": "native",
    "svd_gradient": "live",
    "transport": "standard-sinkhorn",
    "transport_gradient": "unrolled",
}

PROTOCOL = {
    "feature_hw": 32,
    "kernel_padding": 1,
    "kernel_size": 3,
    "num_organs": 4,
    "ot_iterations": 10000,
    "ot_tolerance": 0.001,
    "prototype_grid": 8,
    "query_descriptors": 16,
    "relation_dim": 256,
    "svd_backend": "cpu64",
    "transport_backend": "cpu64",
    "validation_window": 2,
}

SOURCE_FILES = (
    "run.py",
    "equation_pmcr/__init__.py",
    "equation_pmcr/cli.py",
    "equation_pmcr/crr.py",
    "equation_pmcr/data_upstream.py",
    "equation_pmcr/episodes.py",
    "equation_pmcr/evaluation_episodes.py",
    "equation_pmcr/factory.py",
    "equation_pmcr/losses.py",
    "equation_pmcr/model.py",
    "equation_pmcr/pcm.py",
    "equation_pmcr/protocol.py",
    "equation_pmcr/registry.py",
    "equation_pmcr/runner.py",
    "equation_pmcr/safety.py",
    "equation_pmcr/transport.py",
    "equation_pmcr/upstream.py",
    "experiments/adapted-pcm-v1/adapted_pcm_loss.py",
    "experiments/pcm-ambiguity-probes-v1/precision_policy.py",
    "experiments/paired-gt-v1/plan.py",
    "experiments/paired-gt-v1/training.py",
    "experiments/paired-gt-v1/preflight.py",
    "experiments/paired-gt-v1/run.py",
    "upstream/ssl-alpnet/LICENSE",
    "upstream/ssl-alpnet/models/grid_proto_fewshot.py",
    "upstream/ssl-alpnet/models/alpmodule.py",
    "upstream/ssl-alpnet/models/backbone/torchvision_backbones.py",
    "upstream/ssl-alpnet/training.py",
    "upstream/ssl-alpnet/validation.py",
    "upstream/ssl-alpnet/config_ssl_upload.py",
)


class ProvenanceError(ValueError):
    """A frozen input, source file, or calibration record is not what was planned."""


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verified_probe_plan_sha256() -> str:
    """Return the frozen probe-plan hash; a missing file is a provenance error."""
    if not PROBE_PLAN_PATH.is_file():
        raise ProvenanceError(f"missing frozen probe plan: {PROBE_PLAN_PATH}")
    actual = _sha256_file(PROBE_PLAN_PATH)
    if actual != PROBE_PLAN_SHA256:
        raise ProvenanceError(
            f"frozen probe plan SHA-256 differs from the frozen value: "
            f"{actual} != {PROBE_PLAN_SHA256}"
        )
    return actual


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def canonical_sha256(value: Any) -> str:
    return _sha256_bytes(_canonical_bytes(value))


def _read_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as stream:
        return json.load(stream)


def _require_sha256(value: Any, name: str) -> str:
    if not isinstance(value, str) or len(value) != 64:
        raise ProvenanceError(f"{name} must be a 64-character SHA-256 string")
    try:
        int(value, 16)
    except ValueError as error:
        raise ProvenanceError(f"{name} is not hexadecimal") from error
    return value


def _finite_positive(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ProvenanceError(f"{name} must be a finite positive number")
    number = float(value)
    if not math.isfinite(number) or number <= 0.0:
        raise ProvenanceError(f"{name} must be a finite positive number")
    return number


def extract_calibration(
    probe_path: str | Path = PROBES_PATH,
    *,
    expected_sha256: str = PROBES_SHA256,
    candidate_id: str = CANDIDATE_ID,
) -> dict[str, Any]:
    """Extract the frozen six-record coefficient and verify all provenance.

    Coefficient rule: ``0.1 * median_e(seg_norm_e / adapted_norm_e)``.  This is
    a conservative typical-ratio heuristic chosen from completed training-only
    probes; it is not ``aggregate_over_six`` and not a calibrated optimum.
    """
    path = Path(probe_path)
    if not path.is_file():
        raise FileNotFoundError(f"missing probe records: {path}")
    # Validate the probe plan before trusting any calibration row.
    _verified_probe_plan_sha256()
    actual_sha = _sha256_file(path)
    if actual_sha != expected_sha256:
        raise ProvenanceError(
            f"probe-record file changed: {actual_sha} != frozen {expected_sha256}"
        )
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ProvenanceError(
                    f"probe record line {line_number} is not valid JSON"
                ) from error
            if not isinstance(record, dict):
                raise ProvenanceError(f"probe record line {line_number} is not an object")
            if record.get("candidate_id") == candidate_id:
                rows.append(record)
    if len(rows) != len(CANDIDATE_SEQUENCES):
        raise ProvenanceError(
            f"expected exactly {len(CANDIDATE_SEQUENCES)} records for candidate "
            f"{candidate_id}, found {len(rows)}"
        )

    identities = [(row.get("sequence"), row.get("episode_index")) for row in rows]
    if len(set(identities)) != len(identities):
        raise ProvenanceError("candidate rows contain duplicate sequence/episode identities")

    expected_choice = {
        "normalizer": "squared-score-energy",
        "head_init": "torch-default",
        "svd_convention": "native",
        "svd_gradient": "live",
        "transport": "standard-sinkhorn",
        "transport_gradient": "unrolled",
    }
    observed: list[dict[str, Any]] = []
    for record, expected_sequence, expected_episode, expected_episode_sha in zip(
        rows,
        CANDIDATE_SEQUENCES,
        CANDIDATE_EPISODES,
        CANDIDATE_EPISODE_SHA256,
    ):
        sequence = record.get("sequence")
        episode_index = record.get("episode_index")
        if sequence != expected_sequence:
            raise ProvenanceError(
                f"candidate row sequence {sequence!r} != expected {expected_sequence}"
            )
        if episode_index != expected_episode:
            raise ProvenanceError(
                f"candidate row episode_index {episode_index!r} != expected {expected_episode}"
            )
        if record.get("episode_index") in {
            row["episode_index"] for row in observed
        }:
            raise ProvenanceError("candidate rows contain a duplicate episode_index")
        if record.get("episode_sha256") != expected_episode_sha:
            raise ProvenanceError(
                f"candidate row episode hash for index {expected_episode} changed"
            )
        if record.get("status") != "completed" or record.get("completed") is not True:
            raise ProvenanceError(
                f"candidate row {sequence} is not a completed probe record"
            )
        if record.get("failure") is not None:
            raise ProvenanceError(f"candidate row {sequence} records a failure")
        choices = record.get("choices")
        if not isinstance(choices, Mapping):
            raise ProvenanceError(f"candidate row {sequence} lacks choices")
        for key, value in expected_choice.items():
            if choices.get(key) != value:
                raise ProvenanceError(
                    f"candidate row {sequence} choice {key}={choices.get(key)!r} "
                    f"!= frozen {value!r}"
                )
        if record.get("candidate_loss") != "l1-normalized-adaptation":
            raise ProvenanceError(
                f"candidate row {sequence} did not use the adapted L1 loss"
            )
        head_sha = _require_sha256(
            record.get("candidate_pcm_head_sha256"),
            f"candidate row {sequence} candidate_pcm_head_sha256",
        )
        if head_sha != CANDIDATE_PCM_HEAD_SHA256:
            raise ProvenanceError(
                f"candidate row {sequence} PCM-head hash {head_sha} != frozen "
                f"{CANDIDATE_PCM_HEAD_SHA256}"
            )
        author_sha = _require_sha256(
            record.get("candidate_author_state_sha256"),
            f"candidate row {sequence} candidate_author_state_sha256",
        )
        if author_sha != CANDIDATE_AUTHOR_STATE_SHA256:
            raise ProvenanceError(
                f"candidate row {sequence} author hash {author_sha} != frozen "
                f"{CANDIDATE_AUTHOR_STATE_SHA256}"
            )
        gradient = record.get("metrics", {}).get("gradient", {})
        try:
            segmentation = _finite_positive(
                gradient["segmentation_eq15"]["value"],
                f"row {sequence} segmentation gradient norm",
            )
            adapted = _finite_positive(
                gradient["l1_normalized_adaptation"]["value"],
                f"row {sequence} adapted gradient norm",
            )
        except (KeyError, TypeError) as error:
            raise ProvenanceError(
                f"candidate row {sequence} lacks finite gradient metrics"
            ) from error
        observed.append(
            {
                "sequence": sequence,
                "episode_index": episode_index,
                "episode_sha256": expected_episode_sha,
                "candidate_pcm_head_sha256": head_sha,
                "candidate_author_state_sha256": author_sha,
                "segmentation_norm": segmentation,
                "adapted_norm": adapted,
                "ratio": segmentation / adapted,
            }
        )

    ratios = [row["ratio"] for row in observed]
    if len(set(ratios)) != len(ratios):
        raise ProvenanceError("candidate rows contain duplicate ratio values")
    median_ratio = float(statistics.median(ratios))
    coefficient = CALIBRATION_MULTIPLIER * median_ratio
    if coefficient != CALIBRATION_COEFFICIENT:
        raise ProvenanceError(
            f"computed coefficient {coefficient!r} != frozen {CALIBRATION_COEFFICIENT!r}"
        )
    return {
        "schema": "pmcr-paired-gt-calibration-v1",
        "source": {
            "path": str(path.resolve()),
            "sha256": actual_sha,
            "frozen_plan": {
                "path": str(PROBE_PLAN_PATH.resolve()),
                "sha256": _verified_probe_plan_sha256(),
            },
        },
        "candidate_id": candidate_id,
        "candidate_pcm_head_sha256": CANDIDATE_PCM_HEAD_SHA256,
        "candidate_author_state_sha256": CANDIDATE_AUTHOR_STATE_SHA256,
        "initial_state_binding": {
            "rows": len(observed),
            "candidate_pcm_head_sha256_all_rows": True,
            "candidate_author_state_sha256_all_rows": True,
            "author_scope": "state_dict_sha256(export_upstream_state())",
            "pcm_head_scope": "state_dict_sha256 over sorted PCM named parameters",
            "enforcement": (
                "each arm must reproduce the probe author hash and the PCM-on "
                "arm must reproduce the probe PCM-head hash; the preflight is "
                "not trusted as a substitute"
            ),
        },
        "rows": observed,
        "ratios": ratios,
        "median_ratio": median_ratio,
        "multiplier": CALIBRATION_MULTIPLIER,
        "coefficient": coefficient,
        "formula": "0.1 * median_e(segmentation_eq15_gradient_norm / adapted_l1_gradient_norm)",
        "interpretation": (
            "conservative typical-ratio heuristic from six completed training-only "
            "probe records; not aggregate_over_six, not a calibrated optimum, and "
            "not selected on held-out data"
        ),
        "lambda_semantics": "total = segmentation Eq.15 CE/C + coefficient * adapted_loss",
    }


def manifest_canonical_sha256(manifest: Mapping[str, Any]) -> str:
    return canonical_sha256(dict(manifest))


def load_manifest(
    manifest_path: str | Path = MANIFEST_PATH,
    *,
    expected_sha256: str = MANIFEST_SHA256,
    expected_canonical_sha256: str = MANIFEST_CANONICAL_SHA256,
) -> tuple[dict[str, Any], dict[str, Any]]:
    path = Path(manifest_path)
    if not path.is_file():
        raise FileNotFoundError(f"missing frozen GT manifest: {path}")
    raw = path.read_bytes()
    actual_raw = _sha256_bytes(raw)
    if actual_raw != expected_sha256:
        raise ProvenanceError(
            f"GT manifest raw SHA-256 changed: {actual_raw} != {expected_sha256}"
        )
    try:
        manifest = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ProvenanceError(f"GT manifest is not valid JSON: {path}") from error
    if not isinstance(manifest, dict):
        raise ProvenanceError("GT manifest must be a JSON object")
    actual_canonical = manifest_canonical_sha256(manifest)
    if actual_canonical != expected_canonical_sha256:
        raise ProvenanceError(
            f"GT manifest canonical SHA-256 changed: {actual_canonical} != "
            f"{expected_canonical_sha256}"
        )
    if manifest.get("schema") != "pmcr-staged-training-episodes-v1":
        raise ProvenanceError("unexpected GT manifest schema")
    if manifest.get("stage") != "gt":
        raise ProvenanceError("GT manifest stage is not 'gt'")
    if manifest.get("count") != 1000:
        raise ProvenanceError("GT manifest count is not 1000")
    if manifest.get("repeat_episodes") is not False:
        raise ProvenanceError("GT manifest must not repeat episodes")
    if manifest.get("seed") != SEED:
        raise ProvenanceError("GT manifest seed differs from the frozen experiment seed")
    if manifest.get("num_organs") != PROTOCOL["num_organs"]:
        raise ProvenanceError("GT manifest organ count differs from the protocol")
    split = manifest.get("split")
    if not isinstance(split, dict):
        raise ProvenanceError("GT manifest split is missing")
    validate_class_split(split, PROTOCOL["num_organs"])
    return manifest, {
        "path": str(path.resolve()),
        "sha256": actual_raw,
        "canonical_sha256": actual_canonical,
        "count": 1000,
    }


def bind_episode_records(
    manifest: Mapping[str, Any],
    *,
    steps: int = STEPS,
    manifest_dir: str | Path = MANIFEST_DIR,
) -> list[dict[str, Any]]:
    """Bind the string ``episodes`` list to the explicit ``episode_records`` hashes."""
    episodes = manifest.get("episodes")
    records = manifest.get("episode_records")
    if not isinstance(episodes, list) or not isinstance(records, list):
        raise ProvenanceError("manifest.episodes and manifest.episode_records must be lists")
    if len(episodes) != 1000 or len(records) != len(episodes):
        raise ProvenanceError("manifest episodes/records must each contain 1000 entries")
    if isinstance(steps, bool) or not isinstance(steps, int) or not 1 <= steps <= len(records):
        raise ProvenanceError("requested steps must be in [1, manifest count]")

    split = manifest["split"]
    train_ids = {str(value) for value in split["train_ids"]}
    query_ids = {str(value) for value in split["query_ids"]}
    train_classes = {int(value) for value in split["train_classes"]}
    novel_classes = {int(value) for value in split["novel_classes"]}
    if train_ids & query_ids:
        raise ProvenanceError("training and query patient roles overlap")
    base = Path(manifest_dir).resolve()
    bindings: list[dict[str, Any]] = []
    seen_indices: set[int] = set()
    seen_paths: set[str] = set()
    for position in range(steps):
        entry = episodes[position]
        record = records[position]
        if not isinstance(entry, str):
            raise ProvenanceError(
                f"manifest episode {position} is not a path string; record mapping is required"
            )
        if not isinstance(record, Mapping):
            raise ProvenanceError(f"manifest episode record {position} is not an object")
        if record.get("index") != position:
            raise ProvenanceError(
                f"episode record index {record.get('index')!r} != position {position}"
            )
        if record.get("path") != entry:
            raise ProvenanceError(
                f"episode record path {record.get('path')!r} != episodes[{position}] {entry!r}"
            )
        if record.get("stage") != "gt":
            raise ProvenanceError(f"episode record {position} is not a GT record")
        archive_sha = _require_sha256(record.get("sha256"), f"episode {position} sha256")
        path = Path(entry)
        if path.is_absolute() or ".." in path.parts:
            raise ProvenanceError(f"episode {position} path must be relative and contained")
        resolved = (base / path).resolve()
        try:
            resolved.relative_to(base)
        except ValueError as error:
            raise ProvenanceError(
                f"episode {position} path escapes the frozen manifest directory"
            ) from error
        if "episodes-evaluation" in resolved.parts or "evaluation" in resolved.name.lower():
            raise ProvenanceError(f"episode {position} points at an evaluation artifact")
        support_patient = str(record.get("support_patient"))
        query_patient = str(record.get("query_patient"))
        class_id = record.get("class_id")
        if not isinstance(class_id, int) or isinstance(class_id, bool) or class_id <= 0:
            raise ProvenanceError(f"episode {position} has an invalid class_id")
        if support_patient not in train_ids or query_patient not in train_ids:
            raise ProvenanceError(
                f"episode {position} uses a non-training patient; held-out patients are forbidden"
            )
        if support_patient == query_patient:
            raise ProvenanceError(f"episode {position} support/query patients are not distinct")
        if class_id not in train_classes or class_id in novel_classes:
            raise ProvenanceError(
                f"episode {position} uses a non-training or novel semantic class"
            )
        byte_count = record.get("bytes")
        if isinstance(byte_count, bool) or not isinstance(byte_count, int) or byte_count <= 0:
            raise ProvenanceError(f"episode {position} has an invalid byte count")
        if position in seen_indices or entry in seen_paths:
            raise ProvenanceError("duplicate episode index or path")
        seen_indices.add(position)
        seen_paths.add(entry)
        bindings.append(
            {
                "index": position,
                "path": str(path),
                "resolved_path": str(resolved),
                "sha256": archive_sha,
                "bytes": byte_count,
                "stage": "gt",
                "class_id": class_id,
                "support_patient": support_patient,
                "query_patient": query_patient,
                "support_augment_seed": record.get("support_augment_seed"),
                "query_augment_seed": record.get("query_augment_seed"),
                "rejected_draws": record.get("rejected_draws"),
            }
        )
    return bindings


def archive_mapping_digest(bindings: Sequence[Mapping[str, Any]]) -> str:
    return canonical_sha256(
        [
            {
                "index": int(item["index"]),
                "path": str(item["path"]),
                "sha256": str(item["sha256"]),
                "bytes": int(item["bytes"]),
            }
            for item in bindings
        ]
    )


def episode_order_digest(bindings: Sequence[Mapping[str, Any]]) -> str:
    return canonical_sha256([str(item["path"]) for item in bindings])


def verify_archive_files(
    bindings: Sequence[Mapping[str, Any]],
    *,
    base_dir: str | Path = MANIFEST_DIR,
) -> list[dict[str, Any]]:
    """Hash file bytes only; never load episode arrays."""
    base = Path(base_dir).resolve()
    verified: list[dict[str, Any]] = []
    for binding in bindings:
        path = Path(binding["resolved_path"])
        try:
            path.relative_to(base)
        except ValueError as error:
            raise ProvenanceError(
                f"episode {binding['index']} path is outside the frozen episode directory"
            ) from error
        if not path.is_file():
            raise FileNotFoundError(f"missing frozen episode archive: {path}")
        if path.stat().st_size != int(binding["bytes"]):
            raise ProvenanceError(
                f"episode {binding['index']} byte count changed: "
                f"{path.stat().st_size} != {binding['bytes']}"
            )
        actual = _sha256_file(path)
        if actual != binding["sha256"]:
            raise ProvenanceError(
                f"episode {binding['index']} archive SHA-256 changed: {actual} != "
                f"{binding['sha256']}"
            )
        verified.append({"index": int(binding["index"]), "path": str(path), "sha256": actual})
    return verified


def hash_file_set(paths: Sequence[str | Path], root: str | Path = ROOT) -> dict[str, str]:
    root_path = Path(root).resolve()
    result: dict[str, str] = {}
    for relative in paths:
        path = Path(relative)
        if not path.is_absolute():
            path = root_path / path
        if not path.is_file():
            raise FileNotFoundError(f"missing execution dependency: {path}")
        key = str(Path(relative)) if not Path(relative).is_absolute() else str(path)
        result[key] = _sha256_file(path)
    return result


def verify_file_set(
    expected: Mapping[str, str],
    paths: Sequence[str | Path],
    root: str | Path = ROOT,
) -> dict[str, str]:
    current = hash_file_set(paths, root)
    if dict(expected) != current:
        raise ProvenanceError("live source-file hashes differ from the frozen set")
    return current


def source_hashes(root: str | Path = ROOT) -> dict[str, str]:
    return hash_file_set(SOURCE_FILES, root)


def source_manifest_sha256(hashes: Mapping[str, str]) -> str:
    return canonical_sha256(dict(hashes))


def protocol_document() -> dict[str, Any]:
    choices = validate_choices(CHOICES_ON)
    protocol = ExecutionProtocol(**PROTOCOL)
    return {
        "schema": "pmcr-paired-gt-protocol-v1",
        "experiment": EXPERIMENT,
        "arms": list(ARMS),
        "pcm": {"off": False, "on": True},
        "crr": False,
        "dice": False,
        "augmentation": False,
        "steps": STEPS,
        "checkpoint_steps": list(CHECKPOINT_STEPS),
        "seed": SEED,
        "batch_size": 1,
        "optimizer": {
            "name": "SGD",
            "learning_rate": LEARNING_RATE,
            "momentum": MOMENTUM,
            "weight_decay": WEIGHT_DECAY,
        },
        "scheduler": {"name": "StepLR", "step_size": STEP_SIZE, "gamma": GAMMA},
        "choices": choices,
        "protocol": {
            **PROTOCOL,
            "execution_protocol": {
                key: value
                for key, value in vars(protocol).items()
                if key in PROTOCOL
            },
        },
        "loss": {
            "segmentation": "categorical spatial-mean CE / C (Eq.15)",
            "adapted": "sum((Mb*T)/absL1(Mb*T) - R/absL1(R))**2 (explicit adaptation, not Eq.9)",
            "lambda": CALIBRATION_COEFFICIENT,
            "lambda_semantics": "direct multiplier: total = segmentation + lambda * adapted",
            "off_total": "segmentation only",
            "raw_eq9": "always computed by the existing PaperPCM wrapper; not used by the adapted objective",
        },
        "heldout_data": False,
        "evaluation_started": False,
    }


def protocol_sha256(document: Mapping[str, Any] | None = None) -> str:
    return canonical_sha256(dict(protocol_document() if document is None else document))


def plan_sha256(plan: Mapping[str, Any]) -> str:
    detached = dict(plan)
    detached.pop("plan_sha256", None)
    return canonical_sha256(detached)


def build_plan(*, verify_archives: bool = True) -> dict[str, Any]:
    """Build and verify the frozen plan without importing Torch or NumPy."""
    calibration = extract_calibration()
    manifest, manifest_record = load_manifest()
    bindings = bind_episode_records(manifest, steps=STEPS)
    if len(bindings) != STEPS:
        raise ProvenanceError("episode binding count does not match the requested steps")
    verified_archives = verify_archive_files(bindings) if verify_archives else []
    if verify_archives and len(verified_archives) != STEPS:
        raise ProvenanceError("archive verification did not cover every training episode")
    sources = source_hashes()
    protocol = protocol_document()
    teacher_summary = _read_json(TEACHER_SUMMARY_PATH)
    teacher_recipe = _read_json(TEACHER_RECIPE_PATH)
    if teacher_summary.get("checkpoint_sha256") != TEACHER_SHA256:
        raise ProvenanceError("teacher summary checkpoint hash differs from the frozen teacher")
    if teacher_summary.get("checkpoint") != str(TEACHER_PATH.resolve()):
        raise ProvenanceError("teacher summary points at a different checkpoint")
    if teacher_recipe.get("manifest_sha256") != "643ed7b87af4ac1ce34a26696b25afa25085800e0e2d2a83ce03926a8c09608e":
        raise ProvenanceError("teacher recipe manifest hash changed")
    if not TEACHER_PATH.is_file() or _sha256_file(TEACHER_PATH) != TEACHER_SHA256:
        raise ProvenanceError("teacher checkpoint SHA-256 differs from the frozen value")
    if not COCO_PATH.is_file() or _sha256_file(COCO_PATH) != COCO_SHA256:
        raise ProvenanceError("COCO weight SHA-256 differs from the frozen value")
    _verified_probe_plan_sha256()

    preflight_binding = bindings[PREFLIGHT_EPISODE_INDEX]
    plan: dict[str, Any] = {
        "schema": SCHEMA,
        "experiment": EXPERIMENT,
        "status": "plan-only",
        "question": (
            "single exploratory matched PCM-off/PCM-on GT training pair testing a "
            "temporal hypothesis; not paper reproduction and not hyperparameter search"
        ),
        "steps": STEPS,
        "seed": SEED,
        "checkpoint_steps": list(CHECKPOINT_STEPS),
        "arms": [
            {"name": "off", "pcm_enabled": False, "crr_enabled": False, "dice_enabled": False},
            {"name": "on", "pcm_enabled": True, "crr_enabled": False, "dice_enabled": False},
        ],
        "initialization": {
            "seed": SEED,
            "author_role": "author",
            "pcm_role": "pcm",
            "component_rng": "SHA256(seed:role), isolated CPU parameter construction",
            "initial_pcm_head": "same frozen construction as the completed training-only probe",
            "probe_candidate_id": CANDIDATE_ID,
            "probe_author_state_sha256": calibration["candidate_author_state_sha256"],
            "probe_pcm_head_sha256": calibration["candidate_pcm_head_sha256"],
            "hash_scope": {
                "author_state_sha256": "state_dict_sha256(export_upstream_state())",
                "pcm_head_sha256": "state_dict_sha256 over sorted PCM named parameters",
            },
            "enforce_at_execution": True,
            "preflight_trusted_alone": False,
        },
        "choices_on": dict(CHOICES_ON),
        "protocol": protocol,
        "protocol_sha256": protocol_sha256(protocol),
        "calibration": calibration,
        "teacher": {
            "path": str(TEACHER_PATH.resolve()),
            "sha256": TEACHER_SHA256,
            "state_key": TEACHER_STATE_KEY,
            "summary_path": str(TEACHER_SUMMARY_PATH.resolve()),
            "summary_sha256": _sha256_file(TEACHER_SUMMARY_PATH),
            "recipe_path": str(TEACHER_RECIPE_PATH.resolve()),
            "recipe_sha256": _sha256_file(TEACHER_RECIPE_PATH),
            "checkpoint_hash_verified_at_plan_time": True,
            "state_equivalence_required_at_execution": True,
        },
        "coco": {
            "path": str(COCO_PATH.resolve()),
            "sha256": COCO_SHA256,
            "hash_verified_at_plan_time": True,
        },
        "manifest": {
            **manifest_record,
            "stage": "gt",
            "split": manifest["split"],
            "archive_hashes_sha256": archive_mapping_digest(bindings),
            "order_sha256": episode_order_digest(bindings),
            "archives_verified_at_plan_time": bool(verify_archives),
            "first": bindings[0],
            "preflight_episode": dict(preflight_binding),
        },
        "episode_stream": {
            "count": STEPS,
            "selection": "first 1000 recorded manifest episodes in declared order",
            "repeat_episodes": False,
            "augmentation": False,
            "archive_paths_are_relative_to_manifest": True,
            "archive_hashes_bound_from_episode_records": True,
            "heldout_paths_forbidden": True,
        },
        "preflight": {
            "separately_selectable": True,
            "episode_index": PREFLIGHT_EPISODE_INDEX,
            "episode": dict(preflight_binding),
            "expected_latent_foreground_pixels": PREFLIGHT_EXPECTED_LATENT_FOREGROUND,
            "expected_rank": PREFLIGHT_EXPECTED_RANK,
            "update_budget_consumed": 0,
            "optimizer_updates": 0,
            "bank_updates": 0,
            "max_bytes": MAX_BYTES,
            "requires_xpu": True,
            "restores_model_bn_rng_grads": True,
            "autograd": "torch.autograd.grad on the chosen adapted total",
        },
        "safety": {
            "max_bytes": MAX_BYTES,
            "checks": "max_memory_allocated and max_memory_reserved at each guard point",
            "scope": "per-process 4 GiB peak check, not a hard shared-device cap",
            "fallback": "none",
            "retry": "none",
            "resume": "none",
            "repair": "none",
            "clamp": "none",
            "epsilon": "none",
            "evaluation": "not started automatically",
        },
        "sources": sources,
        "source_sha256": source_manifest_sha256(sources),
        "upstream": audit_upstream(),
        "execution": {
            "plan_only_default": True,
            "requires_execute_flag": True,
            "separate_process_arms": True,
            "no_torch_on_plan_path": True,
            "interpreter_identity": (
                "recorded only (sys.executable/version); exact interpreter and "
                "package versions are not frozen or enforced"
            ),
            "hash_access": (
                "file-byte SHA-256 only: sources, teacher checkpoint, COCO weights, "
                "probe JSONL and the 1000 episode archives; no torch.load, no np.load, "
                "no model construction and no episode-array decoding"
            ),
        },
        "limitations": [
            "Single exploratory matched pair; no claim of paper reproduction, optimality or generalizability.",
            "The adapted L1-normalized objective is an adaptation, not raw Eq.9.",
            "Raw Eq.9 is still computed by the existing wrapper; a raw overflow is a fail-closed wrapper limitation, not necessarily a failure of the adapted objective.",
            "No held-out inference, scoring or automatic evaluation is part of this plan.",
            "We do not claim independent stochastic dropout or XPU determinism; both arms use the same seed and data order and the plan records RNG state.",
            "Offline per-checkpoint telemetry is separate work and is not started here.",
        ],
    }
    plan["plan_sha256"] = plan_sha256(plan)
    return plan


def verify_plan_document(plan: Mapping[str, Any], *, verify_archives: bool = True) -> dict[str, Any]:
    if not isinstance(plan, Mapping):
        raise ProvenanceError("frozen plan must be a JSON object")
    document = dict(plan)
    if document.get("schema") != SCHEMA:
        raise ProvenanceError("unexpected frozen-plan schema")
    actual_plan_sha = plan_sha256(document)
    if document.get("plan_sha256") != actual_plan_sha:
        raise ProvenanceError("frozen-plan SHA-256 does not match its contents")
    if document.get("experiment") != EXPERIMENT:
        raise ProvenanceError("frozen plan names a different experiment")
    if document.get("steps") != STEPS or document.get("seed") != SEED:
        raise ProvenanceError("frozen steps/seed differ from the declared experiment")
    if tuple(document.get("checkpoint_steps", ())) != CHECKPOINT_STEPS:
        raise ProvenanceError("frozen checkpoint trajectory differs")

    current_sources = source_hashes()
    if document.get("sources") != current_sources:
        raise ProvenanceError("live source hashes differ from the frozen plan")
    if document.get("source_sha256") != source_manifest_sha256(current_sources):
        raise ProvenanceError("live source-manifest digest differs from the frozen plan")

    current_protocol = protocol_document()
    if document.get("protocol") != current_protocol:
        raise ProvenanceError("live protocol document differs from the frozen plan")
    if document.get("protocol_sha256") != protocol_sha256(current_protocol):
        raise ProvenanceError("live protocol SHA-256 differs from the frozen plan")

    calibration = extract_calibration()
    if document.get("calibration") != calibration:
        raise ProvenanceError("live calibration record differs from the frozen plan")
    if document.get("protocol", {}).get("loss", {}).get("lambda") != CALIBRATION_COEFFICIENT:
        raise ProvenanceError("frozen plan lambda differs from the verified coefficient")

    manifest, manifest_record = load_manifest()
    frozen_manifest = document.get("manifest")
    if not isinstance(frozen_manifest, Mapping):
        raise ProvenanceError("frozen plan lacks manifest binding")
    for key in ("path", "sha256", "canonical_sha256", "count"):
        if frozen_manifest.get(key) != manifest_record[key]:
            raise ProvenanceError(f"frozen manifest {key} differs from the live manifest")
    bindings = bind_episode_records(manifest, steps=STEPS)
    if document.get("episode_stream", {}).get("count") != STEPS:
        raise ProvenanceError("frozen episode-stream count differs")
    if frozen_manifest.get("archive_hashes_sha256") != archive_mapping_digest(bindings):
        raise ProvenanceError("live episode-record hash mapping differs from the frozen plan")
    if frozen_manifest.get("order_sha256") != episode_order_digest(bindings):
        raise ProvenanceError("live episode order differs from the frozen plan")
    if document.get("manifest", {}).get("preflight_episode") != bindings[PREFLIGHT_EPISODE_INDEX]:
        raise ProvenanceError("frozen preflight episode binding differs")
    if verify_archives:
        verify_archive_files(bindings)

    teacher = document.get("teacher")
    if not isinstance(teacher, Mapping):
        raise ProvenanceError("frozen plan lacks teacher binding")
    if teacher.get("sha256") != TEACHER_SHA256:
        raise ProvenanceError("frozen teacher hash differs from the declared teacher")
    if teacher.get("state_key") != TEACHER_STATE_KEY:
        raise ProvenanceError("frozen teacher state key differs")
    if not TEACHER_PATH.is_file() or _sha256_file(TEACHER_PATH) != teacher["sha256"]:
        raise ProvenanceError("live teacher checkpoint SHA-256 differs from the frozen plan")
    if _sha256_file(TEACHER_SUMMARY_PATH) != teacher.get("summary_sha256"):
        raise ProvenanceError("live teacher summary differs from the frozen plan")
    if _sha256_file(TEACHER_RECIPE_PATH) != teacher.get("recipe_sha256"):
        raise ProvenanceError("live teacher recipe differs from the frozen plan")
    _verified_probe_plan_sha256()

    coco = document.get("coco")
    if not isinstance(coco, Mapping):
        raise ProvenanceError("frozen plan lacks COCO binding")
    if not COCO_PATH.is_file() or _sha256_file(COCO_PATH) != coco.get("sha256"):
        raise ProvenanceError("live COCO weight SHA-256 differs from the frozen plan")
    if document.get("upstream") != audit_upstream():
        raise ProvenanceError("live upstream source audit differs from the frozen plan")

    initialization = document.get("initialization")
    if not isinstance(initialization, Mapping):
        raise ProvenanceError("frozen plan lacks the probe initialization binding")
    if initialization.get("probe_author_state_sha256") != calibration[
        "candidate_author_state_sha256"
    ]:
        raise ProvenanceError("frozen probe author hash differs from the calibration")
    if initialization.get("probe_pcm_head_sha256") != calibration[
        "candidate_pcm_head_sha256"
    ]:
        raise ProvenanceError("frozen probe PCM-head hash differs from the calibration")
    if initialization.get("probe_candidate_id") != CANDIDATE_ID:
        raise ProvenanceError("frozen probe candidate id differs from the calibration")
    if initialization.get("enforce_at_execution") is not True:
        raise ProvenanceError("frozen plan does not require probe-state enforcement")
    if initialization.get("preflight_trusted_alone") is not False:
        raise ProvenanceError("frozen plan accepts the preflight as initialization evidence")
    return {"plan_sha256": actual_plan_sha, "source_sha256": source_manifest_sha256(current_sources)}


def write_plan_exclusive(path: str | Path, plan: Mapping[str, Any]) -> None:
    target = Path(path)
    if target.exists() or target.is_symlink():
        raise FileExistsError(f"refusing to overwrite frozen plan: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8") as stream:
        json.dump(plan, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()


def _load_frozen_plan(path: str | Path) -> dict[str, Any]:
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"missing frozen plan: {target}")
    plan = _read_json(target)
    if not isinstance(plan, dict):
        raise ProvenanceError("frozen plan must be a JSON object")
    return plan


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command")
    plan = commands.add_parser("plan", help="Build and print the frozen plan; no Torch/model/data execution")
    plan.add_argument("--out", help="Exclusive JSON output path; parent must exist")
    plan.add_argument(
        "--skip-archive-hash",
        action="store_true",
        help="Planning-only smoke check: do not hash the 1000 episode archives",
    )
    verify = commands.add_parser("verify", help="Verify a frozen plan against live bytes; no Torch/model execution")
    verify.add_argument("--plan", required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command in (None, "plan"):
        plan = build_plan(verify_archives=not getattr(args, "skip_archive_hash", False))
        if getattr(args, "out", None):
            write_plan_exclusive(args.out, plan)
        else:
            print(json.dumps(plan, indent=2, sort_keys=True, allow_nan=False))
        return 0
    if args.command == "verify":
        plan = _load_frozen_plan(args.plan)
        result = verify_plan_document(plan)
        print(json.dumps({"status": "verified", **result}, indent=2, sort_keys=True))
        return 0
    parser.error("unknown command")


if __name__ == "__main__":
    raise SystemExit(main())
