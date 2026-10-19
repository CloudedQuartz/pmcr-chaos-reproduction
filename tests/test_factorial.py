"""Unit tests for the eight-cell failure-atomic PMCR factorial queue.

The queue (``pmcr/reproduction/factorial.py``) is exercised against *fabricated*
artifacts that reproduce the exact production schemas written by
``pmcr.reproduction.fit`` and the ``evaluate-pmcr`` CLI.  Training, evaluation,
free-space probing and accelerator release are injected, so no GPU, dataset,
download or subprocess is touched.  Every real validator inside the queue
(spec, source/manifest hashes, manifest, checkpoint payload, evaluation result,
journal, disk, symlink/freshness gates) still runs.

Run from the repository root with::

    .venv-xpu212/bin/python -m unittest tests.test_factorial
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

import torch

from pmcr.reproduction import factorial as fac
from pmcr.reproduction.fit import (
    GRADIENT_CONVENTION,
    PCM_NUMERICS,
    PMCR_CHECKPOINT_FORMAT,
    SCHEDULER_RECIPE,
    PMCRConfig,
)
from pmcr.reproduction.protocol import CANONICAL_PATIENT_IDS, leave_one_organ_classes

FINAL_NAME = f"checkpoint-{fac.FINAL_STEP:08d}.pt"
EPISODE_HASH = hashlib.sha256(b"factorial-test-episode").hexdigest()
OTHER_EPISODE_HASH = hashlib.sha256(b"factorial-test-other-episode").hexdigest()
SAMPLER_RNG = {
    "bit_generator": "PCG64",
    "state": {"state": 12345, "inc": 67890},
    "has_uint32": 0,
    "uinteger": 0,
}
OTHER_SAMPLER_RNG = dict(SAMPLER_RNG, state={"state": 999, "inc": 1})


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build_spec(processed: Path, ssl_init: Path, manifest: Path) -> dict:
    return {
        "kind": "independent-pmcr-controlled-factorial",
        "claim": "independent-reconstruction-not-author-identical",
        "factors_in_cell_id_order": list(fac.FACTORS),
        "execution_order": list(fac.EXPECTED_CELL_IDS),
        "initial_baseline_is_one_of_eight": True,
        "primary_contrast": {"baseline": fac.BASELINE_CELL, "full": "111"},
        "paper_component_baseline": "000",
        "common": {
            "processed": str(processed),
            "ssl_init": str(ssl_init),
            "ssl_init_sha256": sha256_file(ssl_init),
            "dataset_manifest_sha256": sha256_file(manifest),
            "fold": 0,
            "novel_class": 2,
            "setting": 1,
            "seed": 1234,
            "device": "xpu",
            "shots": 1,
            "steps": fac.FINAL_STEP,
            "snapshot_every": fac.FINAL_STEP,
            "log_every": fac.FINAL_STEP,
            "optimizer": fac.OPTIMIZER_SPEC,
            "scheduler": fac.SCHEDULER_SPEC,
            "evaluation": fac.EVALUATION_SPEC,
        },
    }


class FactorialTestCase(unittest.TestCase):
    """Synthetic production-shaped artifacts for one fresh experiment root."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name).resolve()
        self.processed = self.root / "processed"
        self.processed.mkdir()
        self.manifest = self.processed / "manifest.json"
        self.manifest.write_text(
            json.dumps({"patient_ids": list(CANONICAL_PATIENT_IDS)}), encoding="utf-8"
        )
        self.ssl_init = self.root / "ssl-init.pt"
        self.ssl_init.write_bytes(b"synthetic-ssl-init")
        self.spec = build_spec(self.processed, self.ssl_init, self.manifest)
        self.trained: list[str] = []
        self.evaluated: list[str] = []
        self.released: list[str] = []
        self.cell_overrides: dict[str, dict] = {}
        self.eval_overrides: dict[str, dict] = {}
        self.free = {"bytes": 200 * 1024 ** 3}

    def tearDown(self) -> None:
        self._tmp.cleanup()

    # -- fabricated production artifacts ----------------------------------

    def _cell_dir(self, cell: str) -> Path:
        return self.root / f"cell-{cell}"

    def _write_cell(self, cell: str, **overrides) -> dict:
        """Write manifest + checkpoint using the production payload shape."""
        config = fac.cell_config(self.spec, cell, self.root)
        cell_dir = self._cell_dir(cell)
        cell_dir.mkdir(parents=True, exist_ok=True)
        episode_hash = overrides.get("episode_hash", EPISODE_HASH)
        sampler = overrides.get("sampler", SAMPLER_RNG)
        sampler_sha = fac.sampling_rng_sha256({"sampler_rng": sampler})
        split = fac._expected_split(self.spec)
        protocol = fac._expected_protocol(config, split)
        recipe = fac.expected_model_recipe(config)
        manifest = {
            "kind": "pmcr-gt-reconstruction",
            "format": PMCR_CHECKPOINT_FORMAT,
            "state": "finished",
            "config": asdict(config),
            "source_sha256": self.spec["common"]["ssl_init_sha256"],
            "protocol": protocol,
            "pcm_numerics": PCM_NUMERICS,
            "model_recipe": recipe,
            "gradient_convention": GRADIENT_CONVENTION,
            "dataset_manifest_sha256": self.spec["common"]["dataset_manifest_sha256"],
            "device": "xpu",
            "device_properties": {"type": "xpu", "name": "synthetic", "index": 0},
            "steps_requested": fac.FINAL_STEP,
            "steps_executed": fac.FINAL_STEP,
            "resumed_from_step": None,
            "elapsed_seconds": 12.5,
            "steps_per_second": 160.0,
            "episode_hash": episode_hash,
            "checkpoints": [FINAL_NAME],
            "metrics_path": "metrics.jsonl",
        }
        payload = {
            "format": PMCR_CHECKPOINT_FORMAT,
            "global_step": fac.FINAL_STEP,
            "device": "xpu",
            "pcm_numerics": PCM_NUMERICS,
            "gradient_convention": GRADIENT_CONVENTION,
            "scheduler_recipe": dict(SCHEDULER_RECIPE),
            "source_sha256": self.spec["common"]["ssl_init_sha256"],
            "dataset_manifest_sha256": self.spec["common"]["dataset_manifest_sha256"],
            "config": asdict(config),
            "model_recipe": recipe,
            "protocol": protocol,
            "model": {"weight": 1},
            "episode_hash": episode_hash,
            "sampler_rng": sampler,
        }
        summary = {
            "state": "finished",
            "steps_executed": fac.FINAL_STEP,
            "steps_requested": fac.FINAL_STEP,
            "device": "xpu",
            "xpu_hard_executed": True,
            "episode_hash": episode_hash,
            "sampler_rng_sha256": sampler_sha,
            "source_sha256": self.spec["common"]["ssl_init_sha256"],
            "run_dir": str(cell_dir),
            "checkpoints": [FINAL_NAME],
        }
        manifest.update(overrides.get("manifest_patch", {}))
        payload.update(overrides.get("payload_patch", {}))
        summary.update(overrides.get("summary_patch", {}))
        if overrides.get("write_manifest", True):
            (cell_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        if overrides.get("write_checkpoint", True):
            torch.save(payload, cell_dir / FINAL_NAME)
        return {"summary": summary, "sampler_sha": sampler_sha}

    def _eval_result(self, checkpoint: Path, config: PMCRConfig) -> dict:
        novel = int(config.novel_class)
        train_classes, _ = leave_one_organ_classes(novel)
        return {
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": sha256_file(checkpoint),
            "global_step": fac.FINAL_STEP,
            "fold": int(config.fold),
            "novel_class": novel,
            "group": None,
            "device": "xpu",
            "support_protocol": "partition-matched-one-shot",
            "reconstruction_claim": "independent-not-author-code",
            "model_recipe": fac.expected_model_recipe(config),
            "train_classes": [int(c) for c in train_classes],
            "held_out_classes": [novel],
            "organ_scores": {str(novel): 0.75},
            "support_slices": {str(novel): [1, 2, 3]},
            "roi_volume_dice_fraction": 0.75,
            "split": fac._expected_split(self.spec),
            "cases": [
                {"patient_id": patient, "class_id": novel, "tp": 3, "fp": 1, "fn": 1, "dice": 0.75}
                for patient in fac._expected_split(self.spec)["query_ids"]
            ],
        }

    def _write_eval_dir(self, cell: str) -> dict:
        config = fac.cell_config(self.spec, cell, self.root)
        eval_dir = self.root / f"cell-{cell}-eval"
        eval_dir.mkdir(parents=True, exist_ok=True)
        checkpoint = self._cell_dir(cell) / FINAL_NAME
        result = self._eval_result(checkpoint, config)
        result.update(self.eval_overrides.get(cell, {}).get("result_patch", {}))
        path = eval_dir / f"eval_fold{config.fold}_novel{config.novel_class}.json"
        path.write_text(json.dumps(result), encoding="utf-8")
        return result

    # -- injected closures -------------------------------------------------

    def train_fn(self, config: PMCRConfig) -> dict:
        cell = Path(config.run_dir).name.split("-", 1)[1]
        self.trained.append(cell)
        overrides = self.cell_overrides.get(cell, {})
        failure = overrides.get("fail")
        if failure is not None:
            raise failure
        return self._write_cell(cell, **overrides)["summary"]

    def eval_fn(self, checkpoint: Path, eval_dir: Path, config: PMCRConfig, spec: dict) -> dict:
        cell = eval_dir.name[len("cell-"):-len("-eval")]
        self.evaluated.append(cell)
        override = self.eval_overrides.get(cell, {})
        failure = override.get("fail")
        if failure is not None:
            raise failure
        result = self._eval_result(checkpoint, config)
        result.update(override.get("result_patch", {}))
        eval_dir.mkdir(parents=True, exist_ok=True)
        path = eval_dir / f"eval_fold{config.fold}_novel{config.novel_class}.json"
        path.write_text(json.dumps(result), encoding="utf-8")
        return result

    def release_fn(self, device: str) -> None:
        self.released.append(str(device))
        override = self.eval_overrides.get("__release__", {})
        failure = override.get("fail")
        if failure is not None:
            raise failure

    def queue(self, **kwargs) -> fac.FactorialQueue:
        kwargs.setdefault("train", self.train_fn)
        kwargs.setdefault("eval_runner", self.eval_fn)
        kwargs.setdefault("free_bytes", lambda path: self.free["bytes"])
        kwargs.setdefault("release", self.release_fn)
        return fac.FactorialQueue(self.spec, self.root, **kwargs)

    def journal(self) -> list[dict]:
        path = self.root / fac.JOURNAL_NAME
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]

    def stop_reason(self, queue: fac.FactorialQueue) -> fac.QueueStop:
        with self.assertRaises(fac.QueueStop) as ctx:
            queue.run()
        return ctx.exception


class ConfigurationTests(FactorialTestCase):
    def test_cell_configs_flag_uniqueness_and_shared_common(self) -> None:
        expected_arm = {
            "001": ("baseline", True),
            "111": ("both", True),
            "000": ("baseline", False),
            "100": ("pcm", False),
            "010": ("crr", False),
            "110": ("both", False),
            "101": ("pcm", True),
            "011": ("crr", True),
        }
        seen: dict[tuple[str, bool], str] = {}
        shared: dict | None = None
        for cell in fac.EXPECTED_CELL_IDS:
            config = fac.cell_config(self.spec, cell, self.root)
            arm, dice = expected_arm[cell]
            self.assertEqual(config.arm, arm, cell)
            self.assertEqual(config.dice_enabled, dice, cell)
            self.assertEqual(config.run_dir, str(self.root / f"cell-{cell}"))
            key = (config.arm, config.dice_enabled)
            self.assertNotIn(key, seen, f"{cell} duplicates {seen.get(key)}")
            seen[key] = cell
            varied = asdict(config)
            varied.pop("run_dir")
            varied.pop("arm")
            varied.pop("dice_enabled")
            if shared is None:
                shared = varied
            else:
                self.assertEqual(shared, varied, f"{cell} common config differs")


class QueueTests(FactorialTestCase):
    def test_end_to_end_eight_cell_queue_and_journal_order(self) -> None:
        queue = self.queue()
        self.assertEqual(queue.run(), 0)
        self.assertEqual(self.trained, list(fac.EXPECTED_CELL_IDS))
        self.assertEqual(self.evaluated, list(fac.EXPECTED_CELL_IDS))
        self.assertEqual(self.released, ["xpu"] * 8)
        journal = self.journal()
        self.assertEqual(
            [rec["cell"] for rec in journal if rec["phase"] == "train_done"],
            list(fac.EXPECTED_CELL_IDS),
        )
        final = journal[-1]
        self.assertEqual(final["phase"], "stop")
        self.assertEqual(final["reason"], "completed")
        self.assertEqual(sorted(final["cells"]), sorted(fac.EXPECTED_CELL_IDS))
        phases = [rec["phase"] for rec in journal]
        self.assertEqual(phases[0], "start")
        for cell in fac.EXPECTED_CELL_IDS:
            self.assertIn(
                ("pending", cell),
                [(r["phase"], r["cell"]) for r in journal if r["phase"] == "pending"],
            )
        self.assertEqual(phases.count("eval_done"), 8)

    def test_baseline_reuse_trains_only_seven_and_reuses_eval(self) -> None:
        self._write_cell(fac.BASELINE_CELL)
        self._write_eval_dir(fac.BASELINE_CELL)
        queue = self.queue(reuse_baseline=True)
        self.assertEqual(queue.run(), 0)
        self.assertNotIn(fac.BASELINE_CELL, self.trained)
        self.assertEqual(len(self.trained), 7)
        self.assertEqual(self.trained, [c for c in fac.EXPECTED_CELL_IDS if c != fac.BASELINE_CELL])
        self.assertNotIn(fac.BASELINE_CELL, self.evaluated)
        journal = self.journal()
        baseline_pending = [
            r for r in journal if r["phase"] == "pending" and r["cell"] == fac.BASELINE_CELL
        ]
        self.assertEqual(len(baseline_pending), 1)
        self.assertTrue(baseline_pending[0]["reused"])
        eval_done = [r for r in journal if r["phase"] == "eval_done" and r["cell"] == fac.BASELINE_CELL]
        self.assertEqual(len(eval_done), 1)
        self.assertTrue(eval_done[0]["reused"])

    def test_interrupted_return_prevents_next_training(self) -> None:
        self.cell_overrides["111"] = {"summary_patch": {"state": "interrupted"}}
        stop = self.stop_reason(self.queue())
        self.assertEqual(stop.reason, "training_not_finished")
        self.assertEqual(self.trained, ["001", "111"])
        self.assertEqual(self.evaluated, ["001"])

    def test_keyboard_interrupt_in_training_stops(self) -> None:
        self.cell_overrides["001"] = {"fail": KeyboardInterrupt()}
        stop = self.stop_reason(self.queue())
        self.assertEqual(stop.reason, "training_interrupted")
        self.assertEqual(self.trained, ["001"])

    def test_keyboard_interrupt_in_evaluation_stops(self) -> None:
        self.eval_overrides["001"] = {"fail": KeyboardInterrupt()}
        stop = self.stop_reason(self.queue())
        self.assertEqual(stop.reason, "evaluation_interrupted")
        self.assertEqual(self.trained, ["001"])

    def test_keyboard_interrupt_between_phases_stops(self) -> None:
        self.eval_overrides["__release__"] = {"fail": KeyboardInterrupt()}
        with self.assertRaises(KeyboardInterrupt):
            self.queue().run()
        stop_records = [r for r in self.journal() if r["phase"] == "stop"]
        self.assertEqual(stop_records[-1]["reason"], "keyboard_interrupt")
        self.assertEqual(self.trained, ["001"])

    def test_missing_manifest_stops(self) -> None:
        self.cell_overrides["001"] = {"write_manifest": False}
        stop = self.stop_reason(self.queue())
        self.assertEqual(stop.reason, "artifact_missing")
        self.assertEqual(self.trained, ["001"])

    def test_missing_checkpoint_stops(self) -> None:
        self.cell_overrides["001"] = {"write_checkpoint": False}
        stop = self.stop_reason(self.queue())
        self.assertEqual(stop.reason, "final_checkpoint_missing")

    def test_wrong_manifest_field_stops(self) -> None:
        self.cell_overrides["001"] = {"manifest_patch": {"steps_executed": fac.FINAL_STEP - 1}}
        stop = self.stop_reason(self.queue())
        self.assertEqual(stop.reason, "manifest_mismatch")

    def test_wrong_global_step_stops(self) -> None:
        self.cell_overrides["001"] = {"payload_patch": {"global_step": fac.FINAL_STEP - 1}}
        stop = self.stop_reason(self.queue())
        self.assertEqual(stop.reason, "checkpoint_mismatch")

    def test_source_hash_mismatch_stops(self) -> None:
        self.spec["common"]["ssl_init_sha256"] = "0" * 64
        with self.assertRaises(ValueError):
            self.queue().run()
        self.assertEqual(self.trained, [])

    def test_dataset_manifest_hash_mismatch_stops(self) -> None:
        self.spec["common"]["dataset_manifest_sha256"] = "0" * 64
        with self.assertRaises(ValueError):
            self.queue().run()
        self.assertEqual(self.trained, [])

    def test_model_recipe_mismatch_stops(self) -> None:
        self.cell_overrides["001"] = {"manifest_patch": {"model_recipe": {"fake": True}}}
        stop = self.stop_reason(self.queue())
        self.assertEqual(stop.reason, "manifest_mismatch")

    def test_sampler_digest_mismatch_stops(self) -> None:
        self.cell_overrides["001"] = {"summary_patch": {"sampler_rng_sha256": "f" * 64}}
        stop = self.stop_reason(self.queue())
        self.assertEqual(stop.reason, "sampler_digest_mismatch")

    def test_episode_hash_parity_mismatch_stops(self) -> None:
        self.cell_overrides["111"] = {"episode_hash": OTHER_EPISODE_HASH}
        stop = self.stop_reason(self.queue())
        self.assertEqual(stop.reason, "episode_stream_mismatch")
        self.assertEqual(self.trained, ["001", "111"])


class IntegrityWindowTests(FactorialTestCase):
    def test_source_change_during_last_eval_prevents_completed(self) -> None:
        queue = self.queue()
        changed = {"value": False}
        queue._source_hashes_now = lambda: {"test": "changed" if changed["value"] else "original"}

        def evaluate(*args):
            result = self.eval_fn(*args)
            if args[1].name == "cell-011-eval":
                changed["value"] = True
            return result

        queue.eval_runner = evaluate
        stop = self.stop_reason(queue)
        self.assertEqual(stop.reason, "source_changed_during_queue")
        self.assertFalse(any(record.get("reason") == "completed" for record in self.journal()))

    def test_source_change_before_eval_prevents_child_spawn(self) -> None:
        queue = self.queue()
        changed = {"value": False}
        queue._source_hashes_now = lambda: {"test": "changed" if changed["value"] else "original"}

        def release(_device):
            changed["value"] = True

        queue.release = release
        stop = self.stop_reason(queue)
        self.assertEqual(stop.reason, "source_changed_during_queue")
        self.assertEqual(self.evaluated, [])
        self.assertEqual(self.trained, ["001"])

    def test_reused_checkpoint_changed_after_preflight_stops(self) -> None:
        self._write_cell("001")
        self._write_eval_dir("001")
        queue = self.queue(reuse_baseline=True)
        check_disk = queue._check_disk

        def mutate_checkpoint(minimum, *, phase):
            check_disk(minimum, phase=phase)
            if phase == "baseline_eval":
                (self._cell_dir("001") / FINAL_NAME).write_bytes(b"changed-after-gate")

        queue._check_disk = mutate_checkpoint
        stop = self.stop_reason(queue)
        self.assertEqual(stop.reason, "checkpoint_changed_after_gate")
        self.assertEqual(self.trained, [])
        self.assertEqual(self.evaluated, [])

    def test_bad_case_dice_or_identity_stops(self) -> None:
        config = fac.cell_config(self.spec, "001", self.root)
        self._write_cell("001")
        checkpoint = self._cell_dir("001") / FINAL_NAME
        evidence = {"checkpoint": str(checkpoint), "checkpoint_sha256": sha256_file(checkpoint)}
        for fault in ("range", "counts", "duplicate", "missing", "aggregate"):
            with self.subTest(fault=fault):
                result = self._eval_result(checkpoint, config)
                if fault == "range":
                    result["cases"][0]["dice"] = 2.0
                elif fault == "counts":
                    result["cases"][0]["dice"] = 0.7
                elif fault == "duplicate":
                    result["cases"][1]["patient_id"] = result["cases"][0]["patient_id"]
                elif fault == "missing":
                    result["cases"].pop()
                else:
                    result["roi_volume_dice_fraction"] = 0.5
                with self.assertRaises(fac.QueueStop) as caught:
                    self.queue()._validate_eval_result(result, "001", config, evidence)
                self.assertEqual(caught.exception.reason, "evaluation_result_mismatch")


class SafetyGateTests(FactorialTestCase):
    def test_symlink_path_refused(self) -> None:
        target = self.root / "real-111"
        target.mkdir()
        os.symlink(target, self._cell_dir("111"))
        stop = self.stop_reason(self.queue())
        self.assertEqual(stop.reason, "symlinked_path")

    def test_nonempty_cell_dir_refused(self) -> None:
        blocked = self._cell_dir("111")
        blocked.mkdir()
        (blocked / "leftover.bin").write_bytes(b"x")
        stop = self.stop_reason(self.queue())
        self.assertEqual(stop.reason, "path_not_empty")

    def test_existing_journal_refused(self) -> None:
        (self.root / fac.JOURNAL_NAME).write_text("{}\n", encoding="utf-8")
        with self.assertRaises(FileExistsError):
            self.queue().run()

    def test_insufficient_disk_and_cpu_device_refused(self) -> None:
        self.free["bytes"] = fac.MIN_START_FREE_BYTES - 1
        stop = self.stop_reason(self.queue())
        self.assertEqual(stop.reason, "insufficient_disk")
        self.assertEqual(self.trained, [])

        cpu_spec = json.loads(json.dumps(self.spec))
        cpu_spec["common"]["device"] = "cpu"
        with self.assertRaises(ValueError):
            fac.FactorialQueue(cpu_spec, self.root, train=self.train_fn,
                               eval_runner=self.eval_fn,
                               free_bytes=lambda path: 200 * 1024 ** 3,
                               release=self.release_fn).run()
        # The accelerator release itself never falls back to CPU.
        with self.assertRaises(ValueError):
            fac._release_accelerator("cpu")


if __name__ == "__main__":
    unittest.main()
