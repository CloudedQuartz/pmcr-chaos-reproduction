"""CPU/stdlib-only tests for the offline PCM probe analyzer.

No Torch, NumPy, model, weights, clinical arrays, XPU, evaluation manifest or
preflight artifact is used.  Synthetic plans/rows are written to temporary
directories.  One isolated subprocess test proves that importing the analyzer
does not import Torch or NumPy.
"""
from __future__ import annotations

import hashlib
import importlib.util
import io
import itertools
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ANALYZE_PATH = ROOT / "experiments" / "pcm-ambiguity-probes-v1" / "analyze.py"


def _load_analyze():
    name = "pcm_probe_analysis_test_module"
    spec = importlib.util.spec_from_file_location(name, ANALYZE_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {ANALYZE_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


analyze = _load_analyze()

AXES = {
    "normalizer": ["softmax-dot-mean", "l1-dot-mean", "squared-score-energy"],
    "head_init": ["torch-default", "xavier-uniform"],
    "svd_convention": ["native", "paired-sign-canonical"],
    "svd_gradient": ["live", "fixed-bases"],
    "transport_gradient": ["unrolled", "fixed-plan"],
    "loss": ["raw-eq9", "l1-normalized-adaptation"],
}
FIXED_CHOICES = {
    "transport": "standard-sinkhorn",
    "crr_linear_init": "torch-default",
}
LOSS_LABELS = {
    "raw-eq9": "raw Eq.9 squared-Frobenius sum",
    "l1-normalized-adaptation": "explicit live absolute-L1 normalized operands (adaptation)",
}
EPISODE_INDICES = (0, 1, 2, 4, 7, 8)
EPISODE_CLASSES = (4, 4, 1, 1, 3, 3)
EPISODE_PATIENTS = (
    ("21", "32"),
    ("13", "21"),
    ("19", "21"),
    ("13", "32"),
    ("10", "37"),
    ("38", "19"),
)


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _make_plan():
    candidates = []
    for values in itertools.product(*(AXES[axis] for axis in analyze.FACTOR_AXES)):
        factors = dict(zip(analyze.FACTOR_AXES, values))
        choices = dict(FIXED_CHOICES)
        for axis in analyze.CHOICE_FACTOR_AXES:
            choices[axis] = factors[axis]
        loss = factors["loss"]
        candidate_id = hashlib.sha256(
            _canonical({"choices": choices, "loss": loss}).encode("utf-8")
        ).hexdigest()
        interpretation_id = hashlib.sha256(
            json.dumps(choices, sort_keys=True).encode("utf-8")
        ).hexdigest()[:16]
        candidates.append({
            "candidate_id": candidate_id,
            "interpretation_id": interpretation_id,
            "choices": choices,
            "loss": loss,
            "loss_label": LOSS_LABELS[loss],
            "loss_is_paper_eq9": loss == "raw-eq9",
            "pcm_enabled": True,
            "crr_enabled": False,
            "dice_enabled": False,
        })

    episodes = []
    for position, index in enumerate(EPISODE_INDICES):
        support, query = EPISODE_PATIENTS[position]
        episodes.append({
            "index": index,
            "path": f"/synthetic/{index:04d}.npz",
            "stage": "gt",
            "class_id": EPISODE_CLASSES[position],
            "support_patient": support,
            "query_patient": query,
            "sha256": hashlib.sha256(f"synthetic-episode-{index}".encode()).hexdigest(),
        })

    plan = {
        "schema": analyze.PLAN_SCHEMA,
        "question": "synthetic question",
        "axes": {axis: list(levels) for axis, levels in AXES.items()},
        "fixed_choices": dict(FIXED_CHOICES),
        "candidate_count": len(candidates),
        "candidates": candidates,
        "feasibility": {
            "candidates": len(candidates),
            "episodes_per_candidate": len(episodes),
            "planned_probes": len(candidates) * len(episodes),
            "expected_planned_probes": 576,
        },
        "factors": {
            "pcm": True,
            "crr": False,
            "dice": False,
            "stage": "gt",
            "optimizer_updates": 0,
            "bank_updates": 0,
        },
        "random_stream_policy": {
            "design": "controlled-common-random-numbers",
            "seed": 1234,
            "per_probe_seeds": False,
        },
        "sources": {"synthetic-source.py": "a" * 64},
        "transport_policy": {
            "track": "standard-sinkhorn",
            "objective": "convex cost-minus-entropy",
            "explicitly_not": "printed Eq.6 positive-entropy",
            "label": "standard convex cost-minus-entropy Sinkhorn; NOT Eq.6",
            "solver_policy": {
                "scope": "per-instance precision adapter",
                "exact_coupling": False,
                "mathematical_caveat": (
                    "the precision adapter is numerical interface completion, "
                    "not an exact coupling"
                ),
            },
        },
        "frozen": {
            "seed": 1234,
            "device": "xpu",
            "training_only": True,
            "held_arrays_accessed": False,
            "evaluation_manifest_accessed": False,
            "scoring": False,
            "episodes": episodes,
            "episode_indices": list(EPISODE_INDICES),
            "episode_metadata_sha256": hashlib.sha256(
                _canonical(episodes).encode("utf-8")
            ).hexdigest(),
            "manifest": {"path": "/synthetic/manifest.json", "sha256": "b" * 64},
            "teacher": {"path": "/synthetic/teacher.pt", "sha256": "c" * 64},
            "coco": {"path": "/synthetic/coco.pth", "sha256": "d" * 64},
            "split": {
                "fold": 0,
                "train_ids": sorted({patient for pair in EPISODE_PATIENTS for patient in pair}),
                "query_ids": ["1", "2"],
                "support_id": "8",
                "train_classes": [1, 3, 4],
                "novel_classes": [2],
            },
        },
    }
    plan["source_sha256"] = hashlib.sha256(
        _canonical(plan["sources"]).encode("utf-8")
    ).hexdigest()
    plan["plan_sha256"] = analyze.plan_sha256(plan)
    return plan


def _metric(value):
    if value is None:
        return {"available": False, "value": None, "reason": "synthetic unavailable"}
    return {"available": True, "value": value}


def _metrics(candidate, episode_index, unavailable=frozenset()):
    raw_loss = 1.0 + 0.1 * episode_index
    adapted_loss = 2.0 + 0.1 * episode_index
    selected_loss = raw_loss if candidate["loss"] == "raw-eq9" else adapted_loss
    selected_label = (
        "raw Eq.9" if candidate["loss"] == "raw-eq9" else "adapted L1-normalized"
    )
    metrics = {
        "loss": {
            "label": candidate["loss_label"],
            "is_paper_eq9": candidate["loss_is_paper_eq9"],
            "raw_eq9": _metric(raw_loss),
            "l1_normalized_adaptation": _metric(adapted_loss),
            "selected_total": _metric(selected_loss),
            "segmentation_note": "synthetic",
            "raw_eq9_always_computed_by_paper_pcm": True,
        },
        "gradient": {
            "segmentation_eq15": _metric(3.0),
            "raw_eq9": _metric(4.0),
            "l1_normalized_adaptation": _metric(5.0),
            "cosine_segmentation_vs_raw": _metric(0.25),
            "cosine_segmentation_vs_adapted": _metric(0.5),
            "cosine_segmentation_vs_selected": _metric(
                0.25 if candidate["loss"] == "raw-eq9" else 0.5
            ),
            "cosine_raw_vs_adapted": _metric(0.75),
            "selected_pcm_gradient": selected_label,
        },
        "marginals": {
            "row": {"entropy": 0.6, "max_sum_error": 1e-7, "valid": True},
            "col": {"entropy": 0.7, "max_sum_error": 1e-7, "valid": True},
        },
        "transport_plan": {
            "row_l1_residual": 1e-5,
            "col_l1_residual": 1e-5,
            "outer_product_l1_deviation": 0.01,
            "outer_product_max_abs_deviation": 0.001,
            "entropy": 1.5,
            "mass": 1.0,
        },
        "transport_solver_policy": {
            "installed": True,
            "adapter_metrics": {
                "castback_row_l1": 1e-7,
                "castback_col_l1": 1e-7,
                "max_castback_l1": 1e-7,
                "total_mass_difference": 0.0,
                "absolute_mass_difference": 0.0,
                "original_to_work_adjustment_l1": 0.0,
            },
        },
        "ranks": {
            "pcm_effective_rank": 16,
            "requested_prototypes": 16,
            "svd_singular": {"available": True, "numeric_rank": 16, "positive_count": 16},
            "prototype_mb": {"available": True, "rank": 16},
            "prototype_reference": {"available": True, "rank": 16},
            "feature_support": {"available": True, "rank": 32},
            "feature_query": {"available": True, "rank": 32},
            "attention": {"available": False},
        },
    }
    if "raw_eq9_loss" in unavailable:
        metrics["loss"]["raw_eq9"] = _metric(None)
    if "adapted_l1_loss" in unavailable:
        metrics["loss"]["l1_normalized_adaptation"] = _metric(None)
    if "cosine_segmentation_vs_selected" in unavailable:
        metrics["gradient"]["cosine_segmentation_vs_selected"] = _metric(None)
    return metrics


def _state():
    return {
        "parameter_sha256_before": "a" * 64,
        "parameter_sha256_after": "a" * 64,
        "parameter_unchanged": True,
        "state_sha256_before": "b" * 64,
        "state_sha256_after": "b" * 64,
        "state_restored": True,
        "rng_restored": True,
        "changed_state_entries_before_restore": 0,
        "changed_buffers_before_restore": [],
        "training_mode_used": True,
        "original_training_mode": True,
        "gradients_untouched": True,
        "optimizer_updates": 0,
        "bank_updates": 0,
        "elapsed_seconds": 0.01,
    }


def _solver_policy():
    return {
        "installed": True,
        "scope": "per-instance precision adapter",
        "exact_coupling": False,
        "mathematical_caveat": "interface completion, not an exact coupling",
    }


def _guard(stage="after_restore", step=1, *, available=False):
    return {
        "sampled_stage": stage,
        "sampled_step": step,
        "available": available,
        "allocated": 1024 if available else None,
        "reserved": 2048 if available else None,
        "max_allocated": 1024 if available else None,
        "max_reserved": 2048 if available else None,
        "peak_scope": "running process peak; not a fresh per-episode peak",
        "per_episode_peak": False,
        "source": "execution guard allocator statistics",
        "reason": None if available else "guard returned no allocator statistics",
        "error": None,
    }


def _failure(status, subtype="synthetic", *, evidence=None, fatal=None):
    if evidence is None:
        evidence = status in {"unsupported", "invalid_marginal", "nonfinite", "solver_cap"}
    if fatal is None:
        fatal = status in analyze.FATAL_STATUSES
    return {
        "status": status,
        "fatal": fatal,
        "phase": "forward",
        "exception_type": "SyntheticError",
        "message": f"synthetic {status}",
        "subtype": subtype,
        "is_equation_evidence": evidence,
        "raw_eq9_overflow": False,
        "adapted_objective_reached": None,
        "details": None,
        "solver_policy": _solver_policy(),
    }


def _restoration_failure():
    return {
        "status": "implementation",
        "fatal": True,
        "phase": "restore",
        "exception_type": "RuntimeError",
        "record_count": 1,
        "message": "state restore: RuntimeError: synthetic restoration failure",
        "subtype": "state_restore",
        "is_equation_evidence": False,
        "raw_eq9_overflow": False,
        "adapted_objective_reached": None,
        "details": {"errors": [{
            "label": "state restore",
            "phase": "restore",
            "status": "implementation",
            "exception_type": "RuntimeError",
            "message": "state restore: synthetic restoration failure",
        }]},
        "solver_policy": _solver_policy(),
    }


def _row(candidate, episode, status="completed", *, sequence=1,
         unavailable=frozenset()):
    attempted = status != "not_attempted"
    completed = status == "completed"
    row = {
        "schema": analyze.ROW_SCHEMA,
        "sequence": -1 if status == "not_attempted" else sequence,
        "candidate_id": candidate["candidate_id"],
        "interpretation_id": candidate["interpretation_id"],
        "candidate_loss": candidate["loss"],
        "choices": candidate["choices"],
        "episode_index": episode["index"],
        "episode_sha256": episode["sha256"],
        "episode_class_id": episode["class_id"],
        "support_patient": episode["support_patient"],
        "query_patient": episode["query_patient"],
        "attempted": attempted,
        "completed": completed,
        "status": status,
        "metrics": _metrics(candidate, episode["index"], unavailable)
        if completed else None,
        "failure": None if completed or not attempted else _failure(status),
        "state": _state() if attempted else None,
        "candidate_author_state_sha256": "c" * 64 if attempted else None,
        "candidate_pcm_head_sha256": hashlib.sha256(
            candidate["candidate_id"].encode("utf-8")
        ).hexdigest() if attempted else None,
        "guard": _guard(
            "after_restore" if attempted else "not_attempted",
            sequence if attempted else -1,
        ),
    }
    if status == "not_attempted":
        row["skip_reason"] = "synthetic build failure"
    return row


def _restore_failure_row(candidate, episode):
    """Authentic executor shape: restoration failed after a completed probe."""
    row = _row(candidate, episode, status="implementation")
    row["completed"] = False
    row["metrics"] = None
    row["state"] = None
    row["failure"] = _restoration_failure()
    return row


def _source_integrity(plan, plan_file_sha256, *, include_metadata=True):
    hashes = {
        "sources": dict(plan["sources"]),
        "plan_file": plan_file_sha256,
        "manifest": plan["frozen"]["manifest"]["sha256"],
    }
    document = {
        "before": {"ok": True, "hashes": hashes},
        "after": {"ok": True, "hashes": hashes},
        "unchanged": True,
    }
    if include_metadata:
        document.update({
            "plan_sha256": plan["plan_sha256"],
            "source_sha256": plan["source_sha256"],
        })
    return document


def _summary_for(plan, rows, plan_file_sha256, *, status=None, fatal=None,
                 overrides=None):
    attempted = [row for row in rows if row["attempted"]]
    completed = [row for row in rows if row["completed"]]
    completed_pairs = {
        (row["candidate_id"], row["episode_index"]) for row in completed
    }
    candidates_completed = sum(
        1 for candidate in plan["candidates"]
        if all(
            (candidate["candidate_id"], episode["index"]) in completed_pairs
            for episode in plan["frozen"]["episodes"]
        )
    )
    status_counts = Counter(row["status"] for row in attempted)
    if status is None:
        if len(completed) == 576:
            status = "completed"
        elif completed:
            status = "partial"
        else:
            status = "failed"
    summary = {
        "schema": analyze.SUMMARY_SCHEMA,
        "status": status,
        "fatal": fatal,
        "plan_sha256": plan["plan_sha256"],
        "seed": 1234,
        "candidates_planned": len(plan["candidates"]),
        "candidates_started": len({row["candidate_id"] for row in rows}),
        "candidates_completed": candidates_completed,
        "episodes_per_candidate": len(plan["frozen"]["episodes"]),
        "episodes_planned": 576,
        "episodes_attempted": len(attempted),
        "episodes_completed": len(completed),
        "episodes_not_attempted": 576 - len(attempted),
        "episodes_attempted_noncompleted": len(attempted) - len(completed),
        "status_counts": dict(status_counts),
        "optimizer_updates": 0,
        "bank_updates": 0,
        "source_integrity": _source_integrity(
            plan, plan_file_sha256, include_metadata=False
        ),
    }
    if overrides:
        summary.update(overrides)
    return summary


def _plan_text(plan):
    return json.dumps(plan, indent=2, sort_keys=True, allow_nan=False) + "\n"


def _write_run(root, plan, rows, *, write_summary=True, summary_status=None,
               summary_fatal=None, summary_overrides=None, omit_summary_keys=(),
               write_source_integrity=True, write_results_plan=True,
               write_failure=None, failure_overrides=None, tail=None):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    results = root / "results"
    results.mkdir()
    plan_text = _plan_text(plan)
    plan_path = root / "plan.json"
    plan_path.write_text(plan_text, encoding="utf-8")
    plan_file_sha256 = hashlib.sha256(plan_text.encode("utf-8")).hexdigest()
    if write_results_plan:
        (results / "plan.json").write_text(plan_text, encoding="utf-8")
    if write_source_integrity:
        (results / "source-integrity.json").write_text(
            json.dumps(
                _source_integrity(plan, plan_file_sha256),
                sort_keys=True,
            ),
            encoding="utf-8",
        )
    summary = None
    if write_summary:
        summary = _summary_for(
            plan, rows, plan_file_sha256, status=summary_status,
            fatal=summary_fatal, overrides=summary_overrides,
        )
        for key in omit_summary_keys:
            summary.pop(key, None)
        (results / "summary.json").write_text(
            json.dumps(summary, sort_keys=True), encoding="utf-8"
        )
    if write_failure is None:
        write_failure = bool(
            summary is not None and (
                summary.get("status") == "aborted"
                or isinstance(summary.get("fatal"), dict)
            )
        )
    if write_failure:
        fatal = summary.get("fatal") if summary is not None else None
        failure_document = {
            "schema": analyze.FAILURE_SCHEMA,
            "status": "aborted",
            "failure": fatal if isinstance(fatal, dict) else _failure(
                "implementation", fatal=True
            ),
            "summary": str(results / "summary.json"),
        }
        if failure_overrides:
            failure_document.update(failure_overrides)
        (results / "failure.json").write_text(
            json.dumps(failure_document, sort_keys=True), encoding="utf-8"
        )
    text = "\n".join(
        json.dumps(row, sort_keys=True, allow_nan=False) for row in rows
    )
    if rows:
        text += "\n"
    if tail:
        text += tail
    (results / "probes.jsonl").write_text(text, encoding="utf-8")
    return results, plan_path, plan_file_sha256


class PcmProbeAnalysisTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = Path(tempfile.mkdtemp(prefix="pcm-probe-analysis-"))
        self.addCleanup(shutil.rmtree, self.tempdir, True)
        self.plan = _make_plan()

    def _run(self, name, rows, *, plan=None, **kwargs):
        return _write_run(
            self.tempdir / name, self.plan if plan is None else plan, rows, **kwargs
        )

    def test_import_is_torch_and_numpy_free(self):
        code = f"""
import importlib.util, sys
spec = importlib.util.spec_from_file_location("analyze_isolated", {str(ANALYZE_PATH)!r})
module = importlib.util.module_from_spec(spec)
sys.modules["analyze_isolated"] = module
spec.loader.exec_module(module)
print(module.ANALYSIS_SCHEMA)
print("torch" in sys.modules)
print("numpy" in sys.modules)
"""
        env = dict(os.environ)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        result = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, env=env,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            result.stdout.strip().splitlines(),
            [analyze.ANALYSIS_SCHEMA, "False", "False"],
        )

    def test_full_matrix_inventory_diagnostics_and_pairs(self):
        rows = [
            _row(candidate, episode)
            for candidate in self.plan["candidates"]
            for episode in self.plan["frozen"]["episodes"]
        ]
        results, plan_path, _ = self._run("full", rows)
        report = analyze.analyze_artifacts(
            results, plan_path, self.plan["plan_sha256"]
        )

        self.assertEqual(report["schema"], analyze.ANALYSIS_SCHEMA)
        self.assertEqual(report["coverage"]["planned_probes"], 576)
        self.assertEqual(report["coverage"]["rows_recorded"], 576)
        self.assertEqual(report["coverage"]["attempted"], 576)
        self.assertEqual(report["coverage"]["completed"], 576)
        self.assertEqual(report["coverage"]["unobserved"], 0)
        self.assertEqual(report["coverage"]["observed_failed"], 0)
        self.assertEqual(report["coverage"]["invalidated"], 0)
        self.assertEqual(report["coverage"]["matrix_state"], "completed")
        self.assertFalse(report["coverage"]["partial"])
        self.assertEqual(report["coverage"]["completion_fraction"], 1.0)
        self.assertFalse(report["incomplete"])
        self.assertEqual(report["incomplete_reasons"], [])
        self.assertTrue(report["artifacts"]["artifact_set_complete"])
        self.assertTrue(report["artifacts"]["coverage_complete"])

        inventory = report["inventory"]
        self.assertEqual(inventory["planned"], {
            "candidates": 96, "episodes": 6, "probes": 576,
        })
        self.assertEqual(len(inventory["candidates"]), 96)
        self.assertEqual(len(inventory["episodes"]), 6)
        self.assertEqual(
            [candidate["candidate_id"] for candidate in inventory["candidates"]],
            [candidate["candidate_id"] for candidate in self.plan["candidates"]],
        )
        self.assertEqual(inventory["overall"]["completed"], 576)
        self.assertEqual(inventory["overall"]["status_counts"]["completed"], 576)
        for status in analyze.FAILURE_STATUSES:
            self.assertEqual(inventory["overall"]["status_counts"][status], 0)
            self.assertEqual(inventory["overall"]["failure_status_counts"][status], 0)

        normalizer = inventory["factors"]["normalizer"]
        self.assertEqual([entry["level"] for entry in normalizer],
                         AXES["normalizer"])
        for entry in normalizer:
            self.assertEqual(entry["candidate_count"], 32)
            self.assertEqual(entry["planned"], 192)
            self.assertEqual(entry["completed"], 192)
        for axis in ("head_init", "svd_convention", "svd_gradient",
                     "transport_gradient", "loss"):
            for entry in inventory["factors"][axis]:
                self.assertEqual(entry["candidate_count"], 48)
                self.assertEqual(entry["planned"], 288)
                self.assertEqual(entry["completed"], 288)

        execution = report["execution"]
        self.assertEqual(execution["summary_status"], "completed")
        self.assertTrue(execution["summary_status_allowed"])
        self.assertTrue(execution["summary_status_complete_or_partial"])
        self.assertFalse(execution["summary_declares_abort"])
        self.assertEqual(execution["derived_status_from_rows"], "completed")
        self.assertTrue(execution["summary_reconciliation"]["summary_count_truth"])
        self.assertTrue(execution["summary_reconciliation"]["status_policy_match"])
        self.assertTrue(execution["state_restoration"]["contract_ok"])
        self.assertEqual(execution["state_restoration"]["state_trusted_rows"], 576)
        self.assertEqual(execution["state_restoration"]["state_untrusted_rows"], 0)
        self.assertEqual(execution["failure_rows"], 0)
        self.assertEqual(execution["observed_failure_rows"], 0)
        self.assertEqual(execution["invalidated_failure_rows"], 0)
        self.assertTrue(report["provenance"]["plan"]["verified"])
        summary_provenance = report["provenance"]["summary"]
        self.assertTrue(summary_provenance["plan_sha256_verified"])
        self.assertTrue(summary_provenance["seed_present"])
        self.assertTrue(summary_provenance["seed_verified"])
        self.assertTrue(summary_provenance["plan_and_seed_verified"])
        self.assertTrue(
            report["provenance"]["source_integrity"]["available"]
        )
        self.assertTrue(
            report["provenance"]["source_integrity"]["sources_match_plan"]
        )
        self.assertTrue(
            report["provenance"]["source_integrity"][
                "before_after_comparison_verified"
            ]
        )
        self.assertTrue(
            report["provenance"]["source_integrity"][
                "before_after_comparison_complete"
            ]
        )
        self.assertTrue(
            report["artifacts"]["files"]["source-integrity.json"]["file"][
                "before_after_unchanged"
            ]
        )
        self.assertFalse(report["artifacts"]["files"]["failure.json"]["present"])

        definitions = {
            entry["key"]: entry
            for entry in report["diagnostics"]["metric_definitions"]
        }
        selected_norm = definitions["selected_pcm_gradient_norm"]
        self.assertNotIn("path", selected_norm)
        self.assertEqual(
            selected_norm["selector_path"], "gradient.selected_pcm_gradient"
        )
        self.assertEqual(
            selected_norm["resolved_paths"]["raw Eq.9"],
            "gradient.raw_eq9.value",
        )
        self.assertEqual(
            selected_norm["resolved_paths"]["adapted L1-normalized"],
            "gradient.l1_normalized_adaptation.value",
        )
        self.assertFalse(selected_norm["independent_measurement"])
        selected_cosine = definitions["cosine_segmentation_vs_selected"]
        self.assertFalse(selected_cosine["independent_measurement"])
        self.assertEqual(
            set(selected_cosine["copy_of"]),
            {"cosine_segmentation_vs_raw", "cosine_segmentation_vs_adapted"},
        )
        self.assertIn("not an independent", selected_cosine["note"])

        diagnostics = report["diagnostics"]
        self.assertEqual(len(diagnostics["candidates"]), 96)
        first = diagnostics["candidates"][0]
        raw_metric = first["metrics"]["raw_eq9_loss"]
        self.assertEqual(raw_metric["n"], 6)
        self.assertEqual(raw_metric["missing"], 0)
        self.assertEqual(raw_metric["range"], [1.0, 1.8])
        self.assertAlmostEqual(raw_metric["median"], 1.3)
        self.assertEqual(
            list(raw_metric["by_episode"]),
            ["0", "1", "2", "4", "7", "8"],
        )
        self.assertEqual(
            diagnostics["availability"]["by_metric"]["raw_eq9_loss"]["available"],
            576,
        )
        self.assertEqual(
            diagnostics["availability"]["by_metric"]["raw_eq9_loss"]["unavailable"],
            0,
        )

        pairs = report["paired_differences"]["pairs"]
        self.assertEqual(report["paired_differences"]["pair_count"], 336)
        factor_counts = Counter(pair["factor"] for pair in pairs)
        self.assertEqual(factor_counts["normalizer"], 96)
        for axis in ("head_init", "svd_convention", "svd_gradient",
                     "transport_gradient", "loss"):
            self.assertEqual(factor_counts[axis], 48)
        for pair in pairs:
            self.assertEqual(len(pair["fixed_factors"]), 5)
            self.assertEqual(pair["matched_episode_count"], 6)
        transport_pair = next(
            pair for pair in pairs if pair["factor"] == "transport_gradient"
        )
        self.assertEqual(
            transport_pair["metric_differences"]["raw_eq9_loss"]["median"], 0.0
        )
        loss_pair = next(pair for pair in pairs if pair["factor"] == "loss")
        for difference in loss_pair["metric_differences"]["selected_total_loss"][
                "by_episode"].values():
            self.assertAlmostEqual(difference, 1.0)

        selection = report["candidate_selection"]
        self.assertIsNone(selection["selected_candidate"])
        self.assertFalse(selection["automatic_ranking"])
        self.assertFalse(selection["automatic_promotion"])
        self.assertFalse(selection["thresholds_applied"])
        self.assertEqual(report["design"]["study_status"], "held-informed-exploratory")
        self.assertTrue(
            report["design"]["common_random_stream"]["same_seed_reused_across_probes"]
        )
        self.assertFalse(
            report["design"]["common_random_stream"]["per_probe_seeds"]
        )
        self.assertTrue(
            report["design"]["loss_semantics"]["raw-eq9"]["literal_paper_eq9"]
        )
        self.assertFalse(
            report["design"]["loss_semantics"]["l1-normalized-adaptation"][
                "literal_paper_eq9"
            ]
        )
        notes = "\n".join(report["notes"])
        self.assertIn("partial matrix is not a failure", notes)
        self.assertIn("l1-normalized-adaptation", notes)
        self.assertIn("held-informed", notes)
        self.assertIn("No threshold, ranking", notes)
        self.assertIn("not independent per-probe replicates", notes)
        self.assertIn("before/after source hashes are present", notes)
        self.assertIn("standard-sinkhorn", notes)
        self.assertIn("not an exact coupling", notes)
        self.assertIn(
            "not directly comparable",
            report["paired_differences"]["note"],
        )
        self.assertIn(
            "different scales",
            report["paired_differences"]["loss_factor_scale_caveat"],
        )
        self.assertIn(
            "not an independent cosine measurement",
            report["paired_differences"]["duplicate_metric_caveats"][
                "cosine_segmentation_vs_selected"
            ],
        )
        limitations = "\n".join(report["limitations"])
        self.assertIn("Unobserved planned", limitations)
        self.assertIn("not part of the frozen plan source set", limitations)
        json.dumps(report, allow_nan=False)

    def test_missing_transport_declaration_makes_no_transport_claim(self):
        plan = json.loads(json.dumps(self.plan))
        plan.pop("transport_policy", None)
        plan["plan_sha256"] = analyze.plan_sha256(plan)
        candidate = plan["candidates"][0]
        episode = plan["frozen"]["episodes"][0]
        results, plan_path, _ = self._run(
            "no-transport-declaration", [_row(candidate, episode)], plan=plan
        )
        report = analyze.analyze_artifacts(
            results, plan_path, plan["plan_sha256"]
        )
        notes = "\n".join(report["notes"])
        self.assertIn("does not declare a transport track/objective here", notes)
        self.assertNotIn("standard-sinkhorn", notes)
        self.assertIsNone(report["design"]["transport_semantics"]["track"])

    def test_partial_inventory_keeps_missing_and_failures_distinct(self):
        candidates = self.plan["candidates"]
        episodes = self.plan["frozen"]["episodes"]
        rows = [
            _row(candidates[0], episodes[0]),
            _row(candidates[0], episodes[1], status="nonfinite"),
            _row(candidates[0], episodes[2], status="not_attempted"),
            _row(candidates[1], episodes[0], unavailable={"raw_eq9_loss"}),
        ]
        results, plan_path, _ = self._run("partial", rows)
        report = analyze.analyze_artifacts(
            results, plan_path, self.plan["plan_sha256"]
        )

        coverage = report["coverage"]
        self.assertEqual(coverage["rows_recorded"], 4)
        self.assertEqual(coverage["attempted"], 3)
        self.assertEqual(coverage["completed"], 2)
        self.assertEqual(coverage["attempted_noncompleted"], 1)
        self.assertEqual(coverage["observed_failed"], 1)
        self.assertEqual(coverage["invalidated"], 0)
        self.assertEqual(coverage["explicit_not_attempted"], 1)
        self.assertEqual(coverage["unobserved"], 572)
        self.assertEqual(coverage["matrix_state"], "partial")
        self.assertTrue(coverage["partial"])
        self.assertTrue(report["incomplete"])
        self.assertIn("partial_matrix", report["incomplete_reasons"])
        self.assertIn("unobserved_planned_cells", report["incomplete_reasons"])
        self.assertIn("explicit_not_attempted_cells", report["incomplete_reasons"])
        self.assertNotIn("failed", report["incomplete_reasons"])

        execution = report["execution"]
        self.assertEqual(execution["summary_status"], "partial")
        self.assertEqual(execution["status_counts"]["completed"], 2)
        self.assertEqual(execution["status_counts"]["nonfinite"], 1)
        self.assertEqual(execution["status_counts"]["not_attempted"], 1)
        self.assertEqual(execution["failure_rows"], 1)
        self.assertEqual(execution["observed_failure_rows"], 1)
        self.assertEqual(execution["invalidated_failure_rows"], 0)
        self.assertEqual(execution["failure_status_counts"]["nonfinite"], 1)
        self.assertEqual(execution["failure_status_counts"]["unsupported"], 0)
        self.assertNotIn("not_attempted", execution["failure_status_counts"])
        self.assertNotIn("completed", execution["failure_status_counts"])
        self.assertEqual(
            execution["failure_subtype_counts"],
            [{"status": "nonfinite", "subtype": "synthetic", "count": 1}],
        )
        self.assertEqual(
            execution["summary_reconciliation"]["derived_status_from_counts_and_fatal"],
            "partial",
        )
        self.assertTrue(execution["summary_reconciliation"]["summary_count_truth"])

        inventory = report["inventory"]["candidates"]
        first = next(
            entry for entry in inventory
            if entry["candidate_id"] == candidates[0]["candidate_id"]
        )
        self.assertEqual(first["completed"], 1)
        self.assertEqual(first["attempted_noncompleted"], 1)
        self.assertEqual(first["observed_failed"], 1)
        self.assertEqual(first["invalidated"], 0)
        self.assertEqual(first["explicit_not_attempted"], 1)
        self.assertEqual(first["unobserved"], 3)
        self.assertEqual(first["recorded"], 3)
        self.assertEqual(first["status_counts"]["nonfinite"], 1)
        self.assertEqual(first["failure_status_counts"]["nonfinite"], 1)
        self.assertEqual(first["failure_status_counts"]["implementation"], 0)
        self.assertNotIn("not_attempted", first["failure_status_counts"])
        second = next(
            entry for entry in inventory
            if entry["candidate_id"] == candidates[1]["candidate_id"]
        )
        self.assertEqual(second["completed"], 1)
        self.assertEqual(second["unobserved"], 5)
        self.assertEqual(second["recorded"], 1)

        diagnostics = {
            entry["candidate_id"]: entry
            for entry in report["diagnostics"]["candidates"]
        }
        first_metric = diagnostics[candidates[0]["candidate_id"]]["metrics"][
            "raw_eq9_loss"
        ]
        self.assertEqual(first_metric["n"], 1)
        self.assertEqual(first_metric["missing"], 5)
        self.assertEqual(first_metric["by_episode"]["0"], 1.0)
        self.assertIsNone(first_metric["by_episode"]["1"])
        self.assertIsNone(first_metric["by_episode"]["2"])
        second_metric = diagnostics[candidates[1]["candidate_id"]]["metrics"][
            "raw_eq9_loss"
        ]
        self.assertEqual(second_metric["n"], 0)
        self.assertEqual(second_metric["missing"], 6)
        self.assertIsNone(second_metric["range"])
        self.assertIsNone(second_metric["median"])
        self.assertTrue(all(
            value is None for value in second_metric["by_episode"].values()
        ))
        availability = report["diagnostics"]["availability"]["by_metric"][
            "raw_eq9_loss"
        ]
        self.assertEqual(availability["available"], 1)
        self.assertEqual(availability["unavailable"], 1)

    def test_truncated_jsonl_tail_is_flagged(self):
        candidates = self.plan["candidates"]
        episodes = self.plan["frozen"]["episodes"]
        rows = [
            _row(candidates[0], episodes[0]),
            _row(candidates[0], episodes[1]),
        ]
        tail = '{"schema": "pmcr-pcm-ambiguity-probe-row-v1", "candidate_id": "'
        results, plan_path, _ = self._run(
            "truncated", rows, write_summary=False, tail=tail
        )
        report = analyze.analyze_artifacts(
            results, plan_path, self.plan["plan_sha256"]
        )

        probes = report["artifacts"]["files"]["probes.jsonl"]
        self.assertEqual(probes["row_count"], 2)
        self.assertIsNotNone(probes["truncated_tail"])
        self.assertGreater(probes["truncated_tail"]["discarded_tail_bytes"], 0)
        self.assertIn("truncated_jsonl_tail", report["incomplete_reasons"])
        self.assertIn("summary_missing", report["incomplete_reasons"])
        self.assertIn("partial_matrix", report["incomplete_reasons"])
        self.assertIn("unobserved_planned_cells", report["incomplete_reasons"])
        self.assertEqual(report["coverage"]["rows_recorded"], 2)
        self.assertEqual(report["coverage"]["completed"], 2)
        self.assertEqual(report["coverage"]["unobserved"], 574)
        self.assertEqual(report["coverage"]["matrix_state"], "partial")
        self.assertFalse(report["execution"]["summary_available"])
        self.assertFalse(
            report["execution"]["summary_reconciliation"]["available"]
        )
        self.assertIsNone(
            report["execution"]["summary_reconciliation"]["summary_count_truth"]
        )
        self.assertTrue(report["incomplete"])

    def test_duplicate_and_unknown_ids_block(self):
        candidates = self.plan["candidates"]
        episodes = self.plan["frozen"]["episodes"]
        base = _row(candidates[0], episodes[0])

        results, plan_path, _ = self._run(
            "duplicate", [base, dict(base)], write_summary=False
        )
        with self.assertRaisesRegex(analyze.AnalysisBlocked, "duplicate"):
            analyze.analyze_artifacts(results, plan_path, self.plan["plan_sha256"])

        unknown_candidate = dict(base)
        unknown_candidate["candidate_id"] = "f" * 64
        results, plan_path, _ = self._run(
            "unknown-candidate", [unknown_candidate], write_summary=False
        )
        with self.assertRaisesRegex(analyze.AnalysisBlocked, "unknown candidate_id"):
            analyze.analyze_artifacts(results, plan_path, self.plan["plan_sha256"])

        unknown_episode = dict(base)
        unknown_episode["episode_index"] = 999
        results, plan_path, _ = self._run(
            "unknown-episode", [unknown_episode], write_summary=False
        )
        with self.assertRaisesRegex(analyze.AnalysisBlocked, "unknown episode_index"):
            analyze.analyze_artifacts(results, plan_path, self.plan["plan_sha256"])

    def test_ambiguous_row_schema_blocks(self):
        candidates = self.plan["candidates"]
        episodes = self.plan["frozen"]["episodes"]
        base = _row(candidates[0], episodes[0])

        wrong_schema = dict(base)
        wrong_schema["schema"] = "not-a-probe-row"
        results, plan_path, _ = self._run(
            "wrong-schema", [wrong_schema], write_summary=False
        )
        with self.assertRaisesRegex(analyze.AnalysisBlocked, "unrecognized row schema"):
            analyze.analyze_artifacts(results, plan_path, self.plan["plan_sha256"])

        wrong_status = dict(base)
        wrong_status["status"] = "mystery"
        wrong_status["completed"] = False
        wrong_status["attempted"] = True
        wrong_status["metrics"] = None
        wrong_status["failure"] = _failure("nonfinite")
        results, plan_path, _ = self._run(
            "wrong-status", [wrong_status], write_summary=False
        )
        with self.assertRaisesRegex(analyze.AnalysisBlocked, "unrecognized row status"):
            analyze.analyze_artifacts(results, plan_path, self.plan["plan_sha256"])

        missing_field = dict(base)
        missing_field.pop("guard")
        results, plan_path, _ = self._run(
            "missing-field", [missing_field], write_summary=False
        )
        with self.assertRaisesRegex(analyze.AnalysisBlocked, "lacks required row fields"):
            analyze.analyze_artifacts(results, plan_path, self.plan["plan_sha256"])

        missing_state = _row(candidates[0], episodes[0], status="nonfinite")
        missing_state["state"] = None
        results, plan_path, _ = self._run(
            "missing-state-nonfatal", [missing_state], write_summary=False
        )
        with self.assertRaisesRegex(
                analyze.AnalysisBlocked,
                "without an explicit restoration failure or fatal failstop"):
            analyze.analyze_artifacts(results, plan_path, self.plan["plan_sha256"])

        malformed_state = _row(candidates[0], episodes[0], status="nonfinite")
        malformed_state["state"] = "not-an-object"
        results, plan_path, _ = self._run(
            "malformed-state", [malformed_state], write_summary=False
        )
        with self.assertRaisesRegex(
                analyze.AnalysisBlocked,
                "state metadata is neither null nor an object"):
            analyze.analyze_artifacts(results, plan_path, self.plan["plan_sha256"])

        duplicate_key_line = json.dumps(base, sort_keys=True)
        duplicate_key_line = duplicate_key_line[:-1] + ', "status": "completed"}'
        results, plan_path, _ = self._run(
            "duplicate-key", [], write_summary=False,
            tail=duplicate_key_line + "\n",
        )
        with self.assertRaisesRegex(analyze.AnalysisBlocked, "duplicate JSON key"):
            analyze.analyze_artifacts(results, plan_path, self.plan["plan_sha256"])

    def test_mismatched_plan_results_summary_and_source_hashes_block(self):
        candidates = self.plan["candidates"]
        episodes = self.plan["frozen"]["episodes"]
        rows = [_row(candidates[0], episodes[0])]

        results, plan_path, _ = self._run("hash-plan", rows)
        with self.assertRaisesRegex(
                analyze.AnalysisBlocked, "does not match the explicitly supplied value"):
            analyze.analyze_artifacts(results, plan_path, "0" * 64)

        results, plan_path, _ = self._run("hash-results-plan", rows)
        bad_plan = dict(self.plan)
        bad_plan["plan_sha256"] = "0" * 64
        (results / "plan.json").write_text(_plan_text(bad_plan), encoding="utf-8")
        with self.assertRaisesRegex(analyze.AnalysisBlocked, "embedded SHA-256"):
            analyze.analyze_artifacts(results, plan_path, self.plan["plan_sha256"])

        results, plan_path, _ = self._run("hash-summary", rows)
        summary = json.loads((results / "summary.json").read_text(encoding="utf-8"))
        summary["plan_sha256"] = "0" * 64
        (results / "summary.json").write_text(
            json.dumps(summary, sort_keys=True), encoding="utf-8"
        )
        with self.assertRaisesRegex(analyze.AnalysisBlocked, "summary.json plan_sha256"):
            analyze.analyze_artifacts(results, plan_path, self.plan["plan_sha256"])

        results, plan_path, _ = self._run("hash-source", rows)
        integrity = json.loads(
            (results / "source-integrity.json").read_text(encoding="utf-8")
        )
        wrong_sources = {"other-source.py": "e" * 64}
        integrity["before"]["hashes"]["sources"] = wrong_sources
        integrity["after"]["hashes"]["sources"] = wrong_sources
        (results / "source-integrity.json").write_text(
            json.dumps(integrity, sort_keys=True), encoding="utf-8"
        )
        with self.assertRaisesRegex(
                analyze.AnalysisBlocked, "recorded source hashes differ"):
            analyze.analyze_artifacts(results, plan_path, self.plan["plan_sha256"])

    def test_plan_candidate_identity_tamper_blocks(self):
        bad = json.loads(json.dumps(self.plan))
        bad["candidates"][0]["candidate_id"] = "0" * 64
        bad["plan_sha256"] = analyze.plan_sha256(bad)
        results, plan_path, _ = self._run(
            "plan-tamper", [], plan=bad, write_summary=False
        )
        with self.assertRaisesRegex(analyze.AnalysisBlocked, "identity hash"):
            analyze.analyze_artifacts(results, plan_path, bad["plan_sha256"])

    def test_missing_source_integrity_file_uses_summary_and_flags(self):
        candidates = self.plan["candidates"]
        episodes = self.plan["frozen"]["episodes"]
        rows = [_row(candidates[0], episodes[0])]
        results, plan_path, _ = self._run(
            "source-summary", rows, write_source_integrity=False
        )
        report = analyze.analyze_artifacts(
            results, plan_path, self.plan["plan_sha256"]
        )
        integrity = report["provenance"]["source_integrity"]
        self.assertTrue(integrity["available"])
        self.assertEqual(integrity["source"], "summary.json")
        self.assertTrue(integrity["sources_match_plan"])
        self.assertTrue(integrity["before_after_comparison_verified"])
        self.assertIn("source_integrity_missing", report["incomplete_reasons"])
        self.assertTrue(report["incomplete"])

    def test_summary_count_contradiction_is_reported(self):
        rows = [
            _row(candidate, episode)
            for candidate in self.plan["candidates"]
            for episode in self.plan["frozen"]["episodes"]
        ]
        results, plan_path, _ = self._run(
            "counts", rows,
            summary_overrides={
                "episodes_completed": 575,
                "episodes_not_attempted": 1,
                "status_counts": {"completed": 575},
            },
        )
        report = analyze.analyze_artifacts(
            results, plan_path, self.plan["plan_sha256"]
        )
        reconciliation = report["execution"]["summary_reconciliation"]
        self.assertEqual(report["coverage"]["completed"], 576)
        self.assertFalse(reconciliation["counts"]["episodes_completed"]["match"])
        self.assertFalse(
            reconciliation["counts"]["episodes_not_attempted"]["match"]
        )
        self.assertFalse(reconciliation["status_counts"]["match"])
        self.assertFalse(reconciliation["summary_count_truth"])
        self.assertIn(
            "episodes_completed", reconciliation["summary_count_mismatches"]
        )
        self.assertIn(
            "episodes_not_attempted", reconciliation["summary_count_mismatches"]
        )
        self.assertIn("status_counts", reconciliation["summary_count_mismatches"])
        self.assertIn("summary_count_truth_mismatch", report["incomplete_reasons"])
        self.assertTrue(report["incomplete"])

    def test_aborted_prefix_is_analyzed_with_consistent_failure_record(self):
        candidates = self.plan["candidates"]
        episodes = self.plan["frozen"]["episodes"]
        fatal = _failure("implementation", subtype="probe_fatal", fatal=True)
        fatal_row = _row(candidates[0], episodes[2], status="implementation")
        fatal_row["failure"] = fatal
        rows = [
            _row(candidates[0], episodes[0]),
            _row(candidates[0], episodes[1]),
            fatal_row,
        ]
        results, plan_path, _ = self._run(
            "aborted-prefix", rows,
            summary_status="aborted",
            summary_fatal=fatal,
        )
        report = analyze.analyze_artifacts(
            results, plan_path, self.plan["plan_sha256"]
        )

        coverage = report["coverage"]
        self.assertEqual(coverage["rows_recorded"], 3)
        self.assertEqual(coverage["completed"], 2)
        self.assertEqual(coverage["observed_failed"], 1)
        self.assertEqual(coverage["invalidated"], 0)
        self.assertEqual(coverage["matrix_state"], "partial")
        self.assertTrue(report["incomplete"])
        self.assertIn("partial_matrix", report["incomplete_reasons"])
        self.assertIn("aborted_run", report["incomplete_reasons"])
        self.assertNotIn("no_completed_probes", report["incomplete_reasons"])

        execution = report["execution"]
        self.assertEqual(execution["summary_status"], "aborted")
        self.assertTrue(execution["summary_status_allowed"])
        self.assertFalse(execution["summary_status_complete_or_partial"])
        self.assertTrue(execution["summary_declares_abort"])
        self.assertEqual(execution["fatal"], fatal)
        self.assertEqual(execution["retained_prefix_rows"], 3)
        self.assertTrue(execution["abort_record"]["present"])
        self.assertTrue(execution["abort_record_verified"])
        self.assertTrue(execution["abort_record_consistent"])
        self.assertEqual(execution["failure_rows"], 1)
        self.assertEqual(execution["observed_failure_rows"], 1)
        self.assertEqual(
            execution["summary_reconciliation"]["derived_status_from_counts_and_fatal"],
            "aborted",
        )
        self.assertTrue(
            execution["summary_reconciliation"]["status_policy_match"]
        )
        self.assertTrue(
            execution["summary_reconciliation"]["counts"]["episodes_attempted"][
                "match"
            ]
        )
        self.assertTrue(
            execution["summary_reconciliation"]["counts"][
                "episodes_not_attempted"
            ]["match"]
        )
        self.assertTrue(
            execution["summary_reconciliation"]["summary_count_truth"]
        )
        self.assertTrue(execution["state_restoration"]["contract_ok"])
        self.assertEqual(execution["state_restoration"]["state_trusted_rows"], 3)
        self.assertTrue(report["provenance"]["summary"]["seed_verified"])
        self.assertIn(
            "aborted", "\n".join(report["limitations"])
        )

    def test_aborted_prefix_with_missing_failure_record_is_flagged(self):
        candidates = self.plan["candidates"]
        episodes = self.plan["frozen"]["episodes"]
        fatal = _failure("implementation", subtype="probe_fatal", fatal=True)
        rows = [
            _row(candidates[0], episodes[0]),
            _row(candidates[0], episodes[1]),
        ]
        results, plan_path, _ = self._run(
            "aborted-no-failure", rows,
            summary_status="aborted",
            summary_fatal=fatal,
            write_failure=False,
        )
        report = analyze.analyze_artifacts(
            results, plan_path, self.plan["plan_sha256"]
        )
        self.assertEqual(report["execution"]["summary_status"], "aborted")
        self.assertFalse(
            report["artifacts"]["files"]["failure.json"]["present"]
        )
        self.assertIn("failure_record_missing", report["incomplete_reasons"])
        self.assertIn(
            "failure_record_missing",
            {warning["code"] for warning in report["warnings"]},
        )
        self.assertTrue(report["incomplete"])

    def test_abort_before_any_rows_is_analyzed_as_empty_prefix(self):
        fatal = _failure("resource", subtype="probe_fatal", fatal=True)
        results, plan_path, _ = self._run(
            "aborted-empty", [],
            summary_status="aborted",
            summary_fatal=fatal,
        )
        report = analyze.analyze_artifacts(
            results, plan_path, self.plan["plan_sha256"]
        )
        self.assertEqual(report["coverage"]["rows_recorded"], 0)
        self.assertEqual(report["coverage"]["matrix_state"], "no_rows")
        self.assertIn("no_rows", report["incomplete_reasons"])
        self.assertIn("aborted_run", report["incomplete_reasons"])
        self.assertEqual(report["execution"]["retained_prefix_rows"], 0)
        self.assertTrue(report["execution"]["abort_record_verified"])
        state = report["execution"]["state_restoration"]
        self.assertEqual(state["attempted_rows"], 0)
        self.assertFalse(state["contract_ok"])
        notes = "\n".join(report["notes"])
        self.assertIn("No retained attempted probe row records restoration", notes)

    def test_inconsistent_failure_record_blocks(self):
        candidates = self.plan["candidates"]
        episodes = self.plan["frozen"]["episodes"]
        fatal = _failure("implementation", subtype="probe_fatal", fatal=True)
        rows = [_row(candidates[0], episodes[0])]
        results, plan_path, _ = self._run(
            "aborted-bad-failure", rows,
            summary_status="aborted",
            summary_fatal=fatal,
            failure_overrides={
                "failure": _failure(
                    "resource", subtype="probe_fatal", fatal=True
                ),
            },
        )
        with self.assertRaisesRegex(
                analyze.AnalysisBlocked, "failure record differs"):
            analyze.analyze_artifacts(results, plan_path, self.plan["plan_sha256"])

        results, plan_path, _ = self._run(
            "failure-without-abort", rows, write_failure=True,
        )
        with self.assertRaisesRegex(
                analyze.AnalysisBlocked, "does not declare an aborted run"):
            analyze.analyze_artifacts(results, plan_path, self.plan["plan_sha256"])

        nonfatal = _failure("nonfinite", fatal=False)
        results, plan_path, _ = self._run(
            "aborted-nonfatal-record", rows,
            summary_status="aborted",
            summary_fatal=nonfatal,
        )
        with self.assertRaisesRegex(
                analyze.AnalysisBlocked, "not fatal despite declaring an abort"):
            analyze.analyze_artifacts(results, plan_path, self.plan["plan_sha256"])

    def test_missing_state_restoration_failure_is_invalidated(self):
        candidates = self.plan["candidates"]
        episodes = self.plan["frozen"]["episodes"]
        fatal = _failure(
            "implementation", subtype="state_restore", fatal=True
        )
        fatal["phase"] = "restore"
        fatal["message"] = "state restore: RuntimeError: synthetic restoration failure"
        rows = [
            _row(candidates[0], episodes[0]),
            _restore_failure_row(candidates[0], episodes[1]),
        ]
        results, plan_path, _ = self._run(
            "restoration-failure", rows,
            summary_status="aborted",
            summary_fatal=fatal,
        )
        report = analyze.analyze_artifacts(
            results, plan_path, self.plan["plan_sha256"]
        )

        coverage = report["coverage"]
        self.assertEqual(coverage["attempted"], 2)
        self.assertEqual(coverage["completed"], 1)
        self.assertEqual(coverage["observed_failed"], 0)
        self.assertEqual(coverage["invalidated"], 1)
        self.assertIn("restoration_invalidated_rows", report["incomplete_reasons"])
        self.assertIn("state_metadata_untrusted", report["incomplete_reasons"])

        execution = report["execution"]
        self.assertEqual(execution["status_counts"]["implementation"], 1)
        self.assertEqual(execution["failure_rows"], 1)
        self.assertEqual(execution["observed_failure_rows"], 0)
        self.assertEqual(execution["invalidated_failure_rows"], 1)
        self.assertEqual(execution["restoration_failure_rows"], 1)
        state = execution["state_restoration"]
        self.assertEqual(state["rows_without_state"], 1)
        self.assertEqual(state["state_trusted_rows"], 1)
        self.assertEqual(state["state_untrusted_rows"], 1)
        self.assertFalse(state["contract_ok"])
        self.assertEqual(
            state["state_untrusted_reasons"],
            {"explicit_restoration_failure": 1},
        )
        diagnostics = {
            entry["candidate_id"]: entry
            for entry in report["diagnostics"]["candidates"]
        }
        candidate_entry = diagnostics[candidates[0]["candidate_id"]]
        self.assertEqual(candidate_entry["completed_episodes"], [0])
        self.assertEqual(candidate_entry["invalidated_episodes"], [1])
        self.assertEqual(
            candidate_entry["metrics"]["raw_eq9_loss"]["n"], 1
        )

    def test_nested_restoration_failure_after_primary_failure_is_invalidated(self):
        candidates = self.plan["candidates"]
        episodes = self.plan["frozen"]["episodes"]
        primary = _failure("nonfinite", fatal=False)
        restoration = _restoration_failure()
        combined = dict(primary)
        combined.update({
            "status": "implementation",
            "fatal": True,
            "message": primary["message"] + "; restoration failed: synthetic",
            "primary_failure": primary,
            "restoration_failure": restoration,
        })
        row = _row(candidates[0], episodes[0], status="nonfinite")
        row["status"] = "implementation"
        row["completed"] = False
        row["metrics"] = None
        row["state"] = None
        row["failure"] = combined
        fatal = _failure(
            "implementation", subtype="state_restore", fatal=True
        )
        fatal["phase"] = "restore"
        results, plan_path, _ = self._run(
            "nested-restoration-failure", [row],
            summary_status="aborted",
            summary_fatal=fatal,
        )
        report = analyze.analyze_artifacts(
            results, plan_path, self.plan["plan_sha256"]
        )
        self.assertEqual(report["coverage"]["invalidated"], 1)
        self.assertEqual(
            report["execution"]["state_restoration"][
                "state_untrusted_reasons"
            ],
            {"explicit_restoration_failure": 1},
        )
        self.assertEqual(
            report["execution"]["restoration_failure_rows"], 1
        )
        self.assertEqual(report["execution"]["failure_rows"], 1)

    def test_forward_guard_failure_with_state_is_not_invalidated(self):
        candidates = self.plan["candidates"]
        episodes = self.plan["frozen"]["episodes"]
        fatal = _failure("resource", subtype="guard", fatal=True)
        fatal["phase"] = "guard"
        row = _row(candidates[0], episodes[0], status="resource")
        row["failure"] = fatal
        results, plan_path, _ = self._run(
            "forward-guard-failure", [row],
            summary_status="aborted",
            summary_fatal=fatal,
        )
        report = analyze.analyze_artifacts(
            results, plan_path, self.plan["plan_sha256"]
        )
        self.assertEqual(report["coverage"]["invalidated"], 0)
        self.assertEqual(report["coverage"]["observed_failed"], 1)
        self.assertEqual(
            report["execution"]["restoration_failure_rows"], 0
        )
        self.assertTrue(
            report["execution"]["state_restoration"]["state_trusted_rows"],
        )

    def test_state_trust_requires_before_after_hash_evidence(self):
        candidates = self.plan["candidates"]
        episodes = self.plan["frozen"]["episodes"]

        completed = _row(candidates[0], episodes[0])
        completed["state"].pop("parameter_sha256_after")
        results, plan_path, _ = self._run("state-hash-absent", [completed])
        with self.assertRaisesRegex(
                analyze.AnalysisBlocked, "lacks trusted state restoration"):
            analyze.analyze_artifacts(
                results, plan_path, self.plan["plan_sha256"]
            )

        failed = _row(candidates[0], episodes[0], status="nonfinite")
        failed["state"].pop("state_sha256_after")
        results, plan_path, _ = self._run(
            "state-hash-absent-failed", [failed], write_summary=False
        )
        report = analyze.analyze_artifacts(
            results, plan_path, self.plan["plan_sha256"]
        )
        self.assertEqual(report["coverage"]["invalidated"], 1)
        self.assertEqual(report["coverage"]["observed_failed"], 0)
        state_restoration = report["execution"]["state_restoration"]
        self.assertEqual(state_restoration["state_trusted_rows"], 0)
        self.assertEqual(
            state_restoration["state_untrusted_reasons"],
            {"state_hash_missing:state_sha256_after": 1},
        )
        self.assertIn("state_metadata_untrusted", report["incomplete_reasons"])

        blank = _row(candidates[0], episodes[0], status="nonfinite")
        blank["state"]["parameter_sha256_before"] = ""
        results, plan_path, _ = self._run(
            "state-hash-blank", [blank], write_summary=False
        )
        report = analyze.analyze_artifacts(
            results, plan_path, self.plan["plan_sha256"]
        )
        self.assertEqual(
            report["execution"]["state_restoration"][
                "state_untrusted_reasons"
            ],
            {"state_hash_missing:parameter_sha256_before": 1},
        )

        malformed = _row(candidates[0], episodes[0], status="nonfinite")
        malformed["state"]["state_sha256_before"] = "not-a-sha256-digest"
        results, plan_path, _ = self._run(
            "state-hash-malformed", [malformed], write_summary=False
        )
        report = analyze.analyze_artifacts(
            results, plan_path, self.plan["plan_sha256"]
        )
        self.assertEqual(
            report["execution"]["state_restoration"][
                "state_untrusted_reasons"
            ],
            {"state_hash_malformed:state_sha256_before": 1},
        )

        mismatched = _row(candidates[0], episodes[0], status="nonfinite")
        mismatched["state"]["state_sha256_after"] = "d" * 64
        results, plan_path, _ = self._run(
            "state-hash-mismatched", [mismatched], write_summary=False
        )
        with self.assertRaisesRegex(
                analyze.AnalysisBlocked, "reports unequal state_sha256_before"):
            analyze.analyze_artifacts(
                results, plan_path, self.plan["plan_sha256"]
            )

    def test_invalid_restoration_record_is_not_treated_as_explicit(self):
        candidates = self.plan["candidates"]
        episodes = self.plan["frozen"]["episodes"]
        fatal = _failure("implementation", subtype="probe_fatal", fatal=True)
        row = _row(candidates[0], episodes[0], status="implementation")
        row["state"] = None
        malformed = dict(fatal)
        malformed["restoration_failure"] = {}
        row["failure"] = malformed
        results, plan_path, _ = self._run(
            "invalid-restoration-record", [row],
            summary_status="aborted",
            summary_fatal=fatal,
        )
        report = analyze.analyze_artifacts(
            results, plan_path, self.plan["plan_sha256"]
        )
        self.assertEqual(
            report["execution"]["state_restoration"][
                "state_untrusted_reasons"
            ],
            {"fatal_failstop_missing_state": 1},
        )
        self.assertEqual(
            report["execution"]["restoration_failure_rows"], 0
        )

    def test_fatal_failstop_without_state_is_invalidated(self):
        candidates = self.plan["candidates"]
        episodes = self.plan["frozen"]["episodes"]
        fatal = _failure("implementation", subtype="probe_fatal", fatal=True)
        fatal_row = _row(candidates[0], episodes[0], status="implementation")
        fatal_row["failure"] = fatal
        fatal_row["state"] = None
        results, plan_path, _ = self._run(
            "failstop-no-state", [fatal_row],
            summary_status="aborted",
            summary_fatal=fatal,
        )
        report = analyze.analyze_artifacts(
            results, plan_path, self.plan["plan_sha256"]
        )
        self.assertEqual(report["coverage"]["invalidated"], 1)
        self.assertEqual(report["execution"]["state_restoration"][
            "state_untrusted_reasons"
        ], {"fatal_failstop_missing_state": 1})
        self.assertEqual(report["coverage"]["completed"], 0)

    def test_failed_all_summary_is_analyzed_explicitly(self):
        rows = [
            _row(candidate, episode, status="nonfinite")
            for candidate in self.plan["candidates"]
            for episode in self.plan["frozen"]["episodes"]
        ]
        results, plan_path, _ = self._run("failed-all", rows)
        report = analyze.analyze_artifacts(
            results, plan_path, self.plan["plan_sha256"]
        )

        self.assertEqual(report["coverage"]["matrix_state"], "no_completed_probes")
        self.assertEqual(report["coverage"]["completed"], 0)
        self.assertEqual(report["coverage"]["observed_failed"], 576)
        self.assertEqual(report["coverage"]["invalidated"], 0)
        self.assertIn("no_completed_probes", report["incomplete_reasons"])
        self.assertIn("failed_run", report["incomplete_reasons"])
        execution = report["execution"]
        self.assertEqual(execution["summary_status"], "failed")
        self.assertTrue(execution["summary_status_allowed"])
        self.assertFalse(execution["summary_status_complete_or_partial"])
        self.assertTrue(execution["summary_declares_failure"])
        self.assertIsNone(execution["fatal"])
        self.assertEqual(execution["failure_rows"], 576)
        self.assertEqual(execution["observed_failure_rows"], 576)
        self.assertEqual(execution["invalidated_failure_rows"], 0)
        self.assertTrue(execution["state_restoration"]["contract_ok"])
        self.assertEqual(
            execution["summary_reconciliation"]["derived_status_from_counts_and_fatal"],
            "failed",
        )
        self.assertTrue(execution["summary_reconciliation"]["status_policy_match"])
        self.assertTrue(execution["summary_reconciliation"]["summary_count_truth"])
        self.assertFalse(
            report["artifacts"]["files"]["failure.json"]["present"]
        )

    def test_missing_seed_is_not_recorded_as_verified(self):
        candidates = self.plan["candidates"]
        episodes = self.plan["frozen"]["episodes"]
        rows = [_row(candidates[0], episodes[0])]
        results, plan_path, _ = self._run(
            "missing-seed", rows, omit_summary_keys=("seed",)
        )
        report = analyze.analyze_artifacts(
            results, plan_path, self.plan["plan_sha256"]
        )
        summary_provenance = report["provenance"]["summary"]
        self.assertTrue(summary_provenance["plan_sha256_verified"])
        self.assertFalse(summary_provenance["seed_present"])
        self.assertFalse(summary_provenance["seed_verified"])
        self.assertFalse(summary_provenance["plan_and_seed_verified"])
        self.assertIn("summary_seed_missing", report["incomplete_reasons"])
        self.assertIn(
            "summary_seed_missing",
            {warning["code"] for warning in report["warnings"]},
        )
        self.assertEqual(report["execution"]["summary_status"], "partial")

        results, plan_path, _ = self._run(
            "wrong-seed", rows, summary_overrides={"seed": 9999}
        )
        with self.assertRaisesRegex(
                analyze.AnalysisBlocked, "seed differs from the verified frozen seed"):
            analyze.analyze_artifacts(results, plan_path, self.plan["plan_sha256"])

    def test_one_sided_source_hash_comparison_is_unverified(self):
        candidates = self.plan["candidates"]
        episodes = self.plan["frozen"]["episodes"]
        rows = [_row(candidates[0], episodes[0])]
        results, plan_path, _ = self._run("one-sided-source", rows)
        integrity_path = results / "source-integrity.json"
        integrity = json.loads(integrity_path.read_text(encoding="utf-8"))
        integrity.pop("after", None)
        integrity_path.write_text(
            json.dumps(integrity, sort_keys=True), encoding="utf-8"
        )
        summary_path = results / "summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        summary["source_integrity"].pop("after", None)
        summary_path.write_text(
            json.dumps(summary, sort_keys=True), encoding="utf-8"
        )

        report = analyze.analyze_artifacts(
            results, plan_path, self.plan["plan_sha256"]
        )
        source_integrity = report["provenance"]["source_integrity"]
        self.assertTrue(source_integrity["available"])
        self.assertFalse(source_integrity["before_after_comparison_verified"])
        self.assertIsNone(source_integrity["before_after_unchanged"])
        self.assertTrue(source_integrity["sources_match_plan"])
        self.assertIn(
            "source_integrity_after_missing", report["incomplete_reasons"]
        )
        self.assertIn(
            "source_integrity_after_missing",
            {warning["code"] for warning in report["warnings"]},
        )
        notes = "\n".join(report["notes"])
        self.assertIn("one-sided or incomplete", notes)
        self.assertIn("unverified", notes)

        results, plan_path, _ = self._run("after-only-source", rows)
        integrity_path = results / "source-integrity.json"
        integrity = json.loads(integrity_path.read_text(encoding="utf-8"))
        integrity.pop("before", None)
        integrity_path.write_text(
            json.dumps(integrity, sort_keys=True), encoding="utf-8"
        )
        summary_path = results / "summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        summary["source_integrity"].pop("before", None)
        summary_path.write_text(
            json.dumps(summary, sort_keys=True), encoding="utf-8"
        )
        report = analyze.analyze_artifacts(
            results, plan_path, self.plan["plan_sha256"]
        )
        source_integrity = report["provenance"]["source_integrity"]
        self.assertFalse(
            source_integrity["file"]["before_hashes_available"]
        )
        self.assertTrue(
            source_integrity["file"]["after_hashes_available"]
        )
        self.assertFalse(source_integrity["before_after_comparison_verified"])
        self.assertIsNone(source_integrity["before_after_unchanged"])
        self.assertTrue(source_integrity["sources_match_plan"])
        self.assertIn(
            "source_integrity_before_missing", report["incomplete_reasons"]
        )

    def test_combined_source_match_requires_every_record(self):
        candidates = self.plan["candidates"]
        episodes = self.plan["frozen"]["episodes"]
        rows = [_row(candidates[0], episodes[0])]

        results, plan_path, _ = self._run("source-match-partial", rows)
        summary_path = results / "summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        for snapshot in ("before", "after"):
            summary["source_integrity"][snapshot]["hashes"].pop("sources")
        summary_path.write_text(
            json.dumps(summary, sort_keys=True), encoding="utf-8"
        )
        report = analyze.analyze_artifacts(
            results, plan_path, self.plan["plan_sha256"]
        )
        source_integrity = report["provenance"]["source_integrity"]
        self.assertTrue(source_integrity["file"]["sources_match_plan"])
        self.assertIsNone(source_integrity["summary"]["sources_match_plan"])
        self.assertIsNone(source_integrity["sources_match_plan"])
        self.assertIn(
            "source_integrity_sources_missing", report["incomplete_reasons"]
        )
        self.assertIn(
            "source_integrity_summary_mismatch", report["incomplete_reasons"]
        )
        notes = "\n".join(report["notes"])
        self.assertIn("source coverage is unverified", notes)
        self.assertNotIn("match the frozen plan sources", notes)

        results, plan_path, _ = self._run("source-match-absent", rows)
        for name in ("source-integrity.json", "summary.json"):
            path = results / name
            document = json.loads(path.read_text(encoding="utf-8"))
            target = (
                document
                if name == "source-integrity.json"
                else document["source_integrity"]
            )
            for snapshot in ("before", "after"):
                target[snapshot]["hashes"].pop("sources")
            path.write_text(
                json.dumps(document, sort_keys=True), encoding="utf-8"
            )
        report = analyze.analyze_artifacts(
            results, plan_path, self.plan["plan_sha256"]
        )
        source_integrity = report["provenance"]["source_integrity"]
        self.assertIsNone(source_integrity["file"]["sources_match_plan"])
        self.assertIsNone(source_integrity["summary"]["sources_match_plan"])
        self.assertIsNone(source_integrity["sources_match_plan"])
        notes = "\n".join(report["notes"])
        self.assertIn("source coverage is unverified", notes)
        self.assertNotIn("match the frozen plan sources", notes)

    def test_author_hash_consistency_is_null_without_full_evidence(self):
        candidates = self.plan["candidates"]
        episodes = self.plan["frozen"]["episodes"]
        rows = [
            _row(candidates[0], episodes[0]),
            _row(candidates[0], episodes[1]),
        ]

        results, plan_path, _ = self._run("author-hash-complete", rows)
        report = analyze.analyze_artifacts(
            results, plan_path, self.plan["plan_sha256"]
        )
        hashes = report["execution"]["state_restoration"]["row_state_hashes"]
        self.assertEqual(
            hashes["candidate_author_state_sha256_available_rows"], 2
        )
        self.assertTrue(hashes["candidate_author_state_sha256_consistent"])

        for row in rows:
            row["candidate_author_state_sha256"] = ""
        results, plan_path, _ = self._run("author-hash-none", rows)
        report = analyze.analyze_artifacts(
            results, plan_path, self.plan["plan_sha256"]
        )
        hashes = report["execution"]["state_restoration"]["row_state_hashes"]
        self.assertEqual(
            hashes["candidate_author_state_sha256_available_rows"], 0
        )
        self.assertEqual(hashes["candidate_author_state_sha256_unique"], [])
        self.assertIsNone(hashes["candidate_author_state_sha256_consistent"])

        rows[0]["candidate_author_state_sha256"] = "c" * 64
        results, plan_path, _ = self._run("author-hash-partial", rows)
        report = analyze.analyze_artifacts(
            results, plan_path, self.plan["plan_sha256"]
        )
        hashes = report["execution"]["state_restoration"]["row_state_hashes"]
        self.assertEqual(
            hashes["candidate_author_state_sha256_available_rows"], 1
        )
        self.assertEqual(
            hashes["candidate_author_state_sha256_unique"], ["c" * 64]
        )
        self.assertIsNone(hashes["candidate_author_state_sha256_consistent"])

    def test_empty_source_maps_do_not_hide_contradictions(self):
        candidates = self.plan["candidates"]
        episodes = self.plan["frozen"]["episodes"]
        rows = [_row(candidates[0], episodes[0])]
        results, plan_path, _ = self._run("empty-source-ok-false", rows)
        integrity_path = results / "source-integrity.json"
        integrity = json.loads(integrity_path.read_text(encoding="utf-8"))
        integrity["before"]["hashes"] = {}
        integrity["after"]["hashes"] = {}
        integrity["before"]["ok"] = False
        integrity_path.write_text(
            json.dumps(integrity, sort_keys=True), encoding="utf-8"
        )
        with self.assertRaisesRegex(
                analyze.AnalysisBlocked, "failed source-integrity check"):
            analyze.analyze_artifacts(results, plan_path, self.plan["plan_sha256"])

        results, plan_path, _ = self._run("empty-source-unchanged-false", rows)
        integrity_path = results / "source-integrity.json"
        integrity = json.loads(integrity_path.read_text(encoding="utf-8"))
        integrity["before"]["hashes"] = {}
        integrity["after"]["hashes"] = {}
        integrity["unchanged"] = False
        integrity_path.write_text(
            json.dumps(integrity, sort_keys=True), encoding="utf-8"
        )
        with self.assertRaisesRegex(
                analyze.AnalysisBlocked, "unchanged=false"):
            analyze.analyze_artifacts(results, plan_path, self.plan["plan_sha256"])

        results, plan_path, _ = self._run("empty-source-plan-sha", rows)
        integrity_path = results / "source-integrity.json"
        integrity = json.loads(integrity_path.read_text(encoding="utf-8"))
        integrity["before"]["hashes"] = {}
        integrity["after"]["hashes"] = {}
        integrity["plan_sha256"] = "0" * 64
        integrity_path.write_text(
            json.dumps(integrity, sort_keys=True), encoding="utf-8"
        )
        with self.assertRaisesRegex(
                analyze.AnalysisBlocked, "plan_sha256 differs"):
            analyze.analyze_artifacts(results, plan_path, self.plan["plan_sha256"])

        results, plan_path, _ = self._run("unrelated-source-fields", rows)
        unrelated = {"unrelated": "e" * 64}
        integrity_path = results / "source-integrity.json"
        integrity = json.loads(integrity_path.read_text(encoding="utf-8"))
        integrity["before"]["hashes"] = dict(unrelated)
        integrity["after"]["hashes"] = dict(unrelated)
        integrity_path.write_text(
            json.dumps(integrity, sort_keys=True), encoding="utf-8"
        )
        summary_path = results / "summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        summary["source_integrity"]["before"]["hashes"] = dict(unrelated)
        summary["source_integrity"]["after"]["hashes"] = dict(unrelated)
        summary_path.write_text(
            json.dumps(summary, sort_keys=True), encoding="utf-8"
        )
        report = analyze.analyze_artifacts(
            results, plan_path, self.plan["plan_sha256"]
        )
        source_integrity = report["provenance"]["source_integrity"]
        self.assertTrue(source_integrity["available"])
        self.assertFalse(source_integrity["before_after_comparison_verified"])
        self.assertFalse(
            source_integrity["before_after_comparison_complete"]
        )
        self.assertIn(
            "source_integrity_sources_missing", report["incomplete_reasons"]
        )

    def test_default_prints_without_writes_and_json_output_is_exclusive(self):
        candidates = self.plan["candidates"]
        episodes = self.plan["frozen"]["episodes"]
        rows = [
            _row(candidates[0], episodes[0]),
            _row(candidates[0], episodes[1]),
        ]
        results, plan_path, _ = self._run("cli", rows)
        before = sorted(
            str(path.relative_to(results)) for path in results.rglob("*")
        )
        argv = [
            "--results", str(results),
            "--plan", str(plan_path),
            "--plan-sha256", self.plan["plan_sha256"],
        ]
        stdout = io.StringIO()
        stderr = io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            returncode = analyze.main(argv)
        self.assertEqual(returncode, 0)
        self.assertEqual(stderr.getvalue(), "")
        first_text = stdout.getvalue()
        parsed = json.loads(first_text)
        self.assertEqual(parsed["schema"], analyze.ANALYSIS_SCHEMA)
        after = sorted(
            str(path.relative_to(results)) for path in results.rglob("*")
        )
        self.assertEqual(before, after)

        stdout_again = io.StringIO()
        with redirect_stdout(stdout_again), redirect_stderr(io.StringIO()):
            returncode = analyze.main(argv)
        self.assertEqual(returncode, 0)
        self.assertEqual(stdout_again.getvalue(), first_text)

        destination = self.tempdir / "report.json"
        stdout_write = io.StringIO()
        with redirect_stdout(stdout_write), redirect_stderr(io.StringIO()):
            returncode = analyze.main(argv + ["--json", str(destination)])
        self.assertEqual(returncode, 0)
        self.assertEqual(stdout_write.getvalue(), "")
        written = destination.read_text(encoding="utf-8")
        self.assertEqual(written, first_text)

        stderr_second = io.StringIO()
        with redirect_stdout(io.StringIO()), redirect_stderr(stderr_second):
            returncode = analyze.main(argv + ["--json", str(destination)])
        self.assertEqual(returncode, 3)
        self.assertIn("refusing to write output", stderr_second.getvalue())
        self.assertEqual(destination.read_text(encoding="utf-8"), written)


if __name__ == "__main__":
    unittest.main()
