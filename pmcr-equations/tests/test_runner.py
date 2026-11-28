import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch
from torch import nn

from equation_pmcr.runner import (
    EVAL_PROTOCOL,
    NonFiniteError,
    checkpoint_binding,
    evaluate_episodes,
    state_sha256,
    train_episode_stream,
)

H = W = 4


def write_episode(
    path,
    support_patient,
    query_patient,
    class_id,
    *,
    query_slice=None,
    query_part=None,
    supports=1,
    target_positive=None,
):
    support = np.zeros((supports, 3, H, W), dtype=np.float32)
    for part in range(supports):
        support[part, 0, :, :] = float(part + 1)
    query = np.zeros((1, 3, H, W), dtype=np.float32)
    query[:, 0, :, :] = 0.75
    mask = np.zeros((supports, H, W), dtype=np.uint8)
    for part in range(supports):
        mask[part, part % H, 1] = 1
    target = np.zeros((1, H, W), dtype=np.int64)
    if target_positive is None:
        target[0, 2, 2] = 1
    else:
        for row, column in target_positive:
            target[0, row, column] = 1
    arrays = {
        "support": support,
        "query": query,
        "mask": mask,
        "target": target,
        "support_patient": np.array(str(support_patient)),
        "query_patient": np.array(str(query_patient)),
        "class_id": np.int64(class_id),
    }
    if query_slice is not None:
        arrays["query_slice"] = np.int64(query_slice)
    if query_part is not None:
        arrays["query_part"] = np.int64(query_part)
    np.savez(path, **arrays)


def write_manifest(path, stage, episodes, train_ids, query_ids, support_id, **extra):
    payload = {
        "split": {
            "train_ids": list(train_ids),
            "query_ids": list(query_ids),
            "support_id": support_id,
        },
        "stage": stage,
        "episodes": list(episodes),
    }
    payload.update(extra)
    Path(path).write_text(json.dumps(payload), encoding="utf-8")


class FakeModel(nn.Module):
    def __init__(
        self,
        *,
        logits=None,
        update_bank=True,
        export_upstream=False,
        bank_update_enabled=None,
        bank_failure=False,
    ):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(1.0))
        self.calls = []
        self.update_calls = 0
        self.logits = None if logits is None else list(logits)
        self._eval_index = 0
        self._has_update_bank = update_bank
        self.bank_failure = bank_failure
        if bank_update_enabled is not None:
            self.bank_update_enabled = bank_update_enabled
        if export_upstream:
            self.export_upstream_state = lambda: {"weight": self.weight.detach().clone()}

    def forward(self, support, query, mask, class_id):
        self.calls.append(
            {
                "support": tuple(support.shape),
                "query": tuple(query.shape),
                "mask": tuple(mask.shape),
                "mask_dtype": mask.dtype,
                "class_id": class_id,
                "support_value": float(support[0, 0, 0, 0].detach().cpu()),
                "mask_row": (
                    int(mask[0].detach().cpu().nonzero()[0, 0])
                    if bool(mask[0].any())
                    else None
                ),
            }
        )
        if self.logits is not None:
            result = self.logits[self._eval_index]
            self._eval_index += 1
            return {"logits": result}
        logits = torch.zeros(1, 2, H, W, device=support.device)
        logits[:, 1] = self.weight
        return {
            "logits": logits,
            "loss_be": self.weight * 0.0,
            "alignment_loss": self.weight * 0.0,
            "crr_centroids": None,
        }

    def update_bank(self):
        self.update_calls += 1
        if self.bank_failure:
            raise RuntimeError("bank update failed")


def scalar_loss(outputs, target):
    del target
    return {
        "total": outputs["logits"].mean(),
        "segmentation": outputs["logits"].mean().detach(),
        "pcm": torch.tensor(0.0),
        "dice": torch.tensor(0.0),
    }


class TrainerTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.output = self.root / "run"
        self.episode_a = self.root / "a.npz"
        self.episode_b = self.root / "b.npz"
        write_episode(self.episode_a, "p1", "p2", 1)
        write_episode(self.episode_b, "p2", "p1", 2)
        self.manifest = self.root / "train.json"
        write_manifest(
            self.manifest,
            "gt",
            [self.episode_a.name, self.episode_b.name],
            ["p1", "p2"],
            ["q1"],
            "s1",
        )

    def tearDown(self):
        self.temporary.cleanup()

    def train(self, model, manifest=None, **overrides):
        arguments = {
            "steps": 2,
            "device": "cpu",
            "seed": 7,
            "momentum": 0.9,
            "weight_decay": 0.01,
            "max_seconds": None,
            "record_choices": {"transport": "standard-negative"},
        }
        arguments.update(overrides)
        return train_episode_stream(
            model,
            scalar_loss,
            self.manifest if manifest is None else manifest,
            self.output,
            **arguments,
        )

    def test_two_steps_counts_evidence_and_no_held_reads(self):
        model = FakeModel(export_upstream=True)
        loaded = []
        original_load = np.load

        def record_load(path, *args, **kwargs):
            loaded.append(Path(path).resolve())
            self.assertFalse(kwargs.get("allow_pickle", False))
            return original_load(path, *args, **kwargs)

        with mock.patch("equation_pmcr.runner.np.load", side_effect=record_load):
            report = self.train(model, steps=2)

        self.assertEqual(report["status"], "completed")
        self.assertEqual(report["steps_completed"], 2)
        self.assertEqual(report["samples"], 2)
        self.assertEqual(report["optimizer_steps"], 2)
        self.assertEqual(report["bank_updates"], 2)
        self.assertEqual(len(model.calls), 2)
        self.assertEqual(model.update_calls, 2)
        self.assertTrue(all(call["mask_dtype"] == torch.bool for call in model.calls))
        self.assertTrue(all(isinstance(call["class_id"], int) for call in model.calls))
        self.assertEqual(set(loaded), {self.episode_a.resolve(), self.episode_b.resolve()})
        self.assertEqual(
            (self.output / "steps.jsonl").read_text(encoding="utf-8").count("\n"), 2
        )
        rows = [
            json.loads(line)
            for line in (self.output / "steps.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        self.assertEqual([row["steps_completed"] for row in rows], [1, 2])
        self.assertEqual([row["samples"] for row in rows], [1, 2])
        recipe = json.loads((self.output / "recipe.json").read_text(encoding="utf-8"))
        self.assertEqual(recipe["manifest_sha256"], report["manifest_sha256"])
        self.assertEqual(recipe["choices"], {"transport": "standard-negative"})
        self.assertEqual(
            recipe["episode_paths"], [str(self.episode_a), str(self.episode_b)]
        )
        checkpoint = Path(report["checkpoint"])
        self.assertTrue(checkpoint.is_file())
        self.assertEqual(report["checkpoint_sha256"], checkpoint_binding(checkpoint)["sha256"])
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        for key in (
            "model",
            "optimizer",
            "scheduler",
            "rng",
            "manifest_sha256",
            "choices",
            "upstream_model",
        ):
            self.assertIn(key, payload)
        self.assertIn("upstream_model", payload)
        self.assertTrue(torch.is_tensor(payload["upstream_model"]["weight"]))
        self.assertEqual(tuple(payload["upstream_model"]["weight"].shape), ())
        self.assertEqual(payload["manifest_sha256"], report["manifest_sha256"])
        self.assertEqual(payload["choices"], {"transport": "standard-negative"})
        summary = json.loads((self.output / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["status"], "completed")
        self.assertEqual(summary["checkpoint_sha256"], report["checkpoint_sha256"])
        self.assertEqual(summary["optimizer_steps"], 2)
        self.assertEqual(summary["bank_updates"], 2)
        self.assertFalse((self.output / "failure.json").exists())
        self.assertEqual(
            checkpoint_binding(
                checkpoint, {"checkpoint_sha256": report["checkpoint_sha256"]}
            )["sha256"],
            report["checkpoint_sha256"],
        )
        with self.assertRaises(ValueError):
            checkpoint_binding(checkpoint, {"checkpoint_sha256": "0" * 64})

    def test_nonfinite_before_backward_writes_failure_and_zero_steps(self):
        model = FakeModel()

        def nonfinite_loss(outputs, target):
            del outputs, target
            return {"total": torch.tensor(float("inf"))}

        with self.assertRaises(NonFiniteError):
            train_episode_stream(
                model,
                nonfinite_loss,
                self.manifest,
                self.output,
                steps=1,
                device="cpu",
                seed=1,
                momentum=0.9,
                weight_decay=0.0,
                max_seconds=None,
                record_choices={},
            )
        failure = json.loads((self.output / "failure.json").read_text(encoding="utf-8"))
        self.assertEqual(failure["status"], "failed")
        self.assertEqual(failure["steps_completed"], 0)
        self.assertEqual(failure["samples"], 0)
        self.assertEqual(failure["optimizer_steps"], 0)
        self.assertEqual(failure["bank_updates"], 0)
        self.assertEqual(failure["error"]["type"], "NonFiniteError")
        self.assertFalse((self.output / "checkpoint.pt").exists())
        self.assertFalse((self.output / "summary.json").exists())
        self.assertEqual(len(model.calls), 1)
        self.assertEqual(model.update_calls, 0)

    def test_nonfinite_gradient_is_rejected_after_backward(self):
        model = FakeModel()

        def infinite_gradient_loss(outputs, target):
            del target
            difference = outputs["logits"] - outputs["logits"].detach()
            return {"total": torch.sqrt(difference.abs()).sum()}

        with self.assertRaises(NonFiniteError):
            train_episode_stream(
                model,
                infinite_gradient_loss,
                self.manifest,
                self.output,
                steps=1,
                device="cpu",
                seed=1,
                momentum=0.9,
                weight_decay=0.0,
                max_seconds=None,
                record_choices={},
            )
        failure = json.loads((self.output / "failure.json").read_text(encoding="utf-8"))
        self.assertEqual(failure["steps_completed"], 0)
        self.assertIn("gradient", failure["error"]["message"])

    def test_existing_output_refuses_before_manifest_or_model_read(self):
        self.output.mkdir()
        model = FakeModel()
        with self.assertRaises(FileExistsError):
            train_episode_stream(
                model,
                scalar_loss,
                self.root / "does-not-exist.json",
                self.output,
                steps=1,
                device="cpu",
                seed=1,
                momentum=0.9,
                weight_decay=0.0,
                max_seconds=None,
                record_choices={},
            )
        self.assertEqual(model.calls, [])

    def test_held_patient_rejected_before_forward_and_output_creation(self):
        held = self.root / "held.npz"
        write_episode(held, "p1", "q1", 1)
        manifest = self.root / "held.json"
        write_manifest(manifest, "gt", [held.name], ["p1", "p2"], ["q1"], "s1")
        model = FakeModel()
        with self.assertRaises(ValueError):
            self.train(model, manifest=manifest, steps=1)
        self.assertEqual(model.calls, [])
        self.assertFalse(self.output.exists())

    def test_gt_rejects_zero_class_and_same_patient(self):
        zero = self.root / "zero.npz"
        write_episode(zero, "p1", "p2", 0)
        zero_manifest = self.root / "zero.json"
        write_manifest(zero_manifest, "gt", [zero.name], ["p1", "p2"], ["q1"], "s1")
        with self.assertRaises(ValueError):
            self.train(FakeModel(), manifest=zero_manifest, steps=1)

        same = self.root / "same.npz"
        write_episode(same, "p1", "p1", 1)
        same_manifest = self.root / "same.json"
        write_manifest(same_manifest, "gt", [same.name], ["p1", "p2"], ["q1"], "s1")
        with self.assertRaises(ValueError):
            self.train(FakeModel(), manifest=same_manifest, steps=1)
        self.assertFalse(self.output.exists())

    def test_ssl_allows_same_patient_and_class_zero_without_bank_update(self):
        ssl = self.root / "ssl.npz"
        write_episode(ssl, "p1", "p1", 0)
        manifest = self.root / "ssl.json"
        write_manifest(manifest, "ssl", [ssl.name], ["p1"], ["q1"], "s1")
        model = FakeModel()
        report = self.train(model, manifest=manifest, steps=1)
        self.assertEqual(report["status"], "completed")
        self.assertEqual(report["steps_completed"], 1)
        self.assertEqual(model.calls[0]["class_id"], 0)
        self.assertEqual(model.update_calls, 0)

    def test_max_seconds_stops_at_boundary_without_failure(self):
        payload = json.loads(self.manifest.read_text())
        payload['repeat_episodes'] = True
        self.manifest.write_text(json.dumps(payload))
        model = FakeModel()
        report = self.train(model, steps=10, max_seconds=0.0)
        self.assertEqual(report["status"], "max_seconds")
        self.assertEqual(report["stopped_reason"], "max_seconds")
        self.assertEqual(report["steps_completed"], 0)
        self.assertEqual(report["optimizer_steps"], 0)
        self.assertEqual(len(model.calls), 0)
        self.assertTrue(Path(report["checkpoint"]).is_file())
        summary = json.loads((self.output / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["status"], "max_seconds")
        self.assertFalse((self.output / "failure.json").exists())

    def test_explicit_bank_disabled_skips_callable_update(self):
        model = FakeModel(bank_update_enabled=False)
        report = self.train(model, steps=1)
        self.assertEqual(report["status"], "completed")
        self.assertEqual(report["optimizer_steps"], 1)
        self.assertEqual(report["bank_updates"], 0)
        self.assertEqual(model.update_calls, 0)

    def test_bank_failure_counts_optimizer_step_without_completing_step(self):
        model = FakeModel(bank_update_enabled=True, bank_failure=True)
        with self.assertRaises(RuntimeError):
            self.train(model, steps=1)
        failure = json.loads((self.output / "failure.json").read_text(encoding="utf-8"))
        self.assertEqual(failure["optimizer_steps"], 1)
        self.assertEqual(failure["bank_updates"], 0)
        self.assertEqual(failure["steps_completed"], 0)
        self.assertEqual(model.update_calls, 1)
        self.assertFalse((self.output / "checkpoint.pt").exists())
        self.assertFalse((self.output / "summary.json").exists())

    def test_episode_change_after_preflight_is_rejected_before_forward(self):
        from equation_pmcr import runner

        model = FakeModel()
        original_load = runner._load_train_tensors

        def change_then_load(path, device):
            write_episode(path, "p1", "p2", 1, target_positive=[(3, 3)])
            return original_load(path, device)

        with mock.patch(
            "equation_pmcr.runner._load_train_tensors", side_effect=change_then_load
        ):
            with self.assertRaises(RuntimeError):
                self.train(model, steps=1)
        self.assertEqual(model.calls, [])
        failure = json.loads((self.output / "failure.json").read_text(encoding="utf-8"))
        self.assertEqual(failure["optimizer_steps"], 0)
        self.assertIn("changed after preflight", failure["error"]["message"])


    def test_frozen_archive_hash_and_identity_metadata_are_enforced(self):
        import hashlib

        payload = json.loads(self.manifest.read_text())
        payload['episodes'][0] = {'path': self.episode_a.name,
                                  'sha256': hashlib.sha256(self.episode_a.read_bytes()).hexdigest(),
                                  'support_patient': 'p2'}
        self.manifest.write_text(json.dumps(payload))
        model = FakeModel()
        with self.assertRaisesRegex(ValueError, 'conflicts'):
            self.train(model)
        payload['episodes'][0].pop('support_patient')
        self.manifest.write_text(json.dumps(payload))
        write_episode(self.episode_a, 'p1', 'p2', 1, target_positive=[(3, 3)])
        with self.assertRaisesRegex(RuntimeError, 'frozen manifest'):
            self.train(model)
        self.assertEqual(model.calls, [])
        self.assertFalse(self.output.exists())

    def test_episode_stream_is_not_silently_repeated(self):
        model = FakeModel()
        with self.assertRaisesRegex(ValueError, 'frozen episode stream'):
            self.train(model, steps=3)
        self.assertEqual(model.calls, [])
        self.assertFalse(self.output.exists())

    def test_gt_semantic_class_holdout_is_enforced_before_forward(self):
        payload = json.loads(self.manifest.read_text())
        payload['split']['train_classes'] = [1, 3, 4]
        payload['split']['novel_classes'] = [2]
        self.manifest.write_text(json.dumps(payload))
        model = FakeModel()
        with self.assertRaisesRegex(ValueError, 'held-out'):
            self.train(model)
        self.assertEqual(model.calls, [])
        self.assertFalse(self.output.exists())


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.slice_a = self.root / "slice-a.npz"
        self.slice_b = self.root / "slice-b.npz"
        write_episode(
            self.slice_a,
            "s1",
            "q1",
            1,
            query_slice=0,
            query_part=0,
            supports=3,
            target_positive=[(0, 1), (0, 2)],
        )
        write_episode(
            self.slice_b,
            "s1",
            "q1",
            1,
            query_slice=1,
            query_part=1,
            supports=3,
            target_positive=[(1, 1), (1, 2)],
        )
        self.manifest = self.root / "eval.json"
        write_manifest(
            self.manifest,
            "gt",
            [self.slice_a.name, self.slice_b.name],
            ["t1"],
            ["q1"],
            "s1",
            protocol=EVAL_PROTOCOL,
        )

    def tearDown(self):
        self.temporary.cleanup()

    @staticmethod
    def logits():
        first = torch.zeros(1, 2, H, W)
        first[0, 1, 0, 1] = 1.0
        first[0, 1, 0, 2] = 1.0
        second = torch.zeros(1, 2, H, W)
        second[0, 1, 1, 1] = 1.0
        return [first, second]

    def test_volume_dice_from_summed_counts_and_frozen_state(self):
        model = FakeModel(logits=self.logits())
        before = state_sha256(model)
        report = evaluate_episodes(
            model,
            self.manifest,
            device="cpu",
            protocol=EVAL_PROTOCOL,
            expected_state_sha256=before,
        )
        self.assertEqual(report["episodes"], 2)
        self.assertEqual(len(report["cases"]), 1)
        case = report["cases"][0]
        self.assertEqual((case["patient_id"], case["class_id"]), ("q1", 1))
        self.assertEqual((case["tp"], case["fp"], case["fn"]), (3, 0, 1))
        self.assertEqual(case["slices"], [0, 1])
        self.assertEqual(case["query_parts"], [0, 1])
        self.assertEqual(report["query_parts"], [0, 1])
        self.assertAlmostEqual(case["dice"], 6 / 7)
        self.assertAlmostEqual(report["volume_dice"], 6 / 7)
        self.assertAlmostEqual(report["organ_dice"]["1"], 6 / 7)
        self.assertAlmostEqual(report["pooled_organ_dice"]["1"], 6 / 7)
        self.assertEqual(report["frozen_state_sha256"], before)
        self.assertEqual(state_sha256(model), before)
        self.assertFalse(model.training)
        self.assertEqual([call["class_id"] for call in model.calls], [1, 1])
        self.assertTrue(all(call["mask_dtype"] == torch.bool for call in model.calls))
        self.assertIsNone(report["checkpoint_sha256"])

    def test_duplicate_patient_slice_class_is_rejected_before_forward(self):
        manifest = self.root / "duplicate.json"
        write_manifest(
            manifest,
            "gt",
            [self.slice_a.name, self.slice_a.name],
            ["t1"],
            ["q1"],
            "s1",
            protocol=EVAL_PROTOCOL,
        )
        model = FakeModel(logits=self.logits())
        with self.assertRaises(ValueError):
            evaluate_episodes(model, manifest)
        self.assertEqual(model.calls, [])

    def test_support_query_overlap_is_rejected_before_forward(self):
        overlap = self.root / "overlap.npz"
        write_episode(
            overlap,
            "q1",
            "q1",
            1,
            query_slice=0,
            query_part=0,
            supports=3,
        )
        manifest = self.root / "overlap.json"
        write_manifest(
            manifest,
            "gt",
            [overlap.name],
            ["t1"],
            ["q1"],
            "s1",
            protocol=EVAL_PROTOCOL,
        )
        model = FakeModel(logits=self.logits())
        with self.assertRaises(ValueError):
            evaluate_episodes(model, manifest)
        self.assertEqual(model.calls, [])

    def test_eval_requires_exactly_three_supports(self):
        one_support = self.root / "one-support.npz"
        write_episode(
            one_support,
            "s1",
            "q1",
            1,
            query_slice=0,
            query_part=0,
            supports=1,
        )
        manifest = self.root / "one-support.json"
        write_manifest(
            manifest,
            "gt",
            [one_support.name],
            ["t1"],
            ["q1"],
            "s1",
            protocol=EVAL_PROTOCOL,
        )
        model = FakeModel(logits=self.logits())
        with self.assertRaises(ValueError):
            evaluate_episodes(model, manifest)
        self.assertEqual(model.calls, [])

    def test_partition_matched_support_selection_for_parts_0_1_2(self):
        paths = []
        for part in range(3):
            path = self.root / f"part-{part}.npz"
            write_episode(
                path,
                "s1",
                "q1",
                1,
                query_slice=part,
                query_part=part,
                supports=3,
                target_positive=[(part, 1)],
            )
            paths.append(path.name)
        manifest = self.root / "parts.json"
        write_manifest(
            manifest,
            "gt",
            paths,
            ["t1"],
            ["q1"],
            "s1",
            protocol=EVAL_PROTOCOL,
        )
        model = FakeModel(logits=[torch.zeros(1, 2, H, W) for _ in range(3)])
        report = evaluate_episodes(model, manifest)
        self.assertEqual([call["support"] for call in model.calls], [(1, 3, H, W)] * 3)
        self.assertEqual([call["mask"] for call in model.calls], [(1, H, W)] * 3)
        self.assertEqual([call["support_value"] for call in model.calls], [1.0, 2.0, 3.0])
        self.assertEqual([call["mask_row"] for call in model.calls], [0, 1, 2])
        self.assertEqual(report["query_parts"], [0, 1, 2])

    def test_missing_query_part_rejected_before_forward(self):
        missing = self.root / "missing-part.npz"
        write_episode(
            missing,
            "s1",
            "q1",
            1,
            query_slice=0,
            supports=3,
        )
        manifest = self.root / "missing-part.json"
        write_manifest(
            manifest,
            "gt",
            [missing.name],
            ["t1"],
            ["q1"],
            "s1",
            protocol=EVAL_PROTOCOL,
        )
        model = FakeModel(logits=self.logits())
        with self.assertRaises(ValueError):
            evaluate_episodes(model, manifest)
        self.assertEqual(model.calls, [])

    def test_unknown_protocol_is_rejected(self):
        manifest = self.root / "unknown-protocol.json"
        write_manifest(
            manifest,
            "gt",
            [self.slice_a.name],
            ["t1"],
            ["q1"],
            "s1",
            protocol="invented-protocol",
        )
        model = FakeModel(logits=self.logits())
        with self.assertRaises(ValueError):
            evaluate_episodes(model, manifest)
        with self.assertRaises(ValueError):
            evaluate_episodes(model, self.manifest, protocol="invented-protocol")
        self.assertEqual(model.calls, [])

    def test_unexpected_query_patient_rejected_before_forward(self):
        extra = self.root / "extra-query.npz"
        write_episode(
            extra,
            "s1",
            "q2",
            1,
            query_slice=0,
            query_part=0,
            supports=3,
        )
        manifest = self.root / "extra-query.json"
        write_manifest(
            manifest,
            "gt",
            [extra.name],
            ["t1"],
            ["q1"],
            "s1",
            protocol=EVAL_PROTOCOL,
        )
        model = FakeModel(logits=self.logits())
        with self.assertRaises(ValueError):
            evaluate_episodes(model, manifest)
        self.assertEqual(model.calls, [])

    def test_support_patient_must_equal_declared_support_id(self):
        wrong_support = self.root / "wrong-support.npz"
        write_episode(
            wrong_support,
            "t1",
            "q1",
            1,
            query_slice=0,
            query_part=0,
            supports=3,
        )
        manifest = self.root / "wrong-support.json"
        write_manifest(
            manifest,
            "gt",
            [wrong_support.name],
            ["t1"],
            ["q1"],
            "s1",
            protocol=EVAL_PROTOCOL,
        )
        model = FakeModel(logits=self.logits())
        with self.assertRaises(ValueError):
            evaluate_episodes(model, manifest)
        self.assertEqual(model.calls, [])

    def test_eval_archive_change_after_preflight_is_rejected_before_forward(self):
        from equation_pmcr import runner

        original_load = runner._load_eval_arrays
        calls = {"count": 0}

        def change_then_load(record):
            calls["count"] += 1
            if calls["count"] == 3:
                write_episode(
                    record["query_path"],
                    "s1",
                    "q1",
                    1,
                    query_slice=0,
                    query_part=0,
                    supports=3,
                    target_positive=[(3, 3)],
                )
            return original_load(record)

        model = FakeModel(logits=self.logits())
        with mock.patch(
            "equation_pmcr.runner._load_eval_arrays", side_effect=change_then_load
        ):
            with self.assertRaises(RuntimeError):
                evaluate_episodes(model, self.manifest)
        self.assertEqual(model.calls, [])

    def test_organ_dice_is_patient_macro_and_pooled_is_secondary(self):
        q2 = self.root / "q2.npz"
        write_episode(
            q2,
            "s1",
            "q2",
            1,
            query_slice=0,
            query_part=0,
            supports=3,
            target_positive=[(2, 1), (2, 2)],
        )
        manifest = self.root / "two-patients.json"
        write_manifest(
            manifest,
            "gt",
            [self.slice_a.name, self.slice_b.name, q2.name],
            ["t1"],
            ["q1", "q2"],
            "s1",
            protocol=EVAL_PROTOCOL,
        )
        logits = self.logits() + [torch.zeros(1, 2, H, W)]
        model = FakeModel(logits=logits)
        report = evaluate_episodes(model, manifest)
        q1_case, q2_case = report["cases"]
        self.assertEqual(q1_case["patient_id"], "q1")
        self.assertEqual(q2_case["patient_id"], "q2")
        self.assertAlmostEqual(q1_case["dice"], 6 / 7)
        self.assertEqual(q2_case["dice"], 0.0)
        self.assertAlmostEqual(report["organ_dice"]["1"], 3 / 7)
        self.assertAlmostEqual(report["pooled_organ_dice"]["1"], 2 / 3)
        self.assertAlmostEqual(report["volume_dice"], 3 / 7)

    def test_checkpoint_binding_records_sha_without_loading(self):
        checkpoint = self.root / "checkpoint.pt"
        torch.save({"value": 1}, checkpoint)
        digest = checkpoint_binding(checkpoint)["sha256"]
        report = evaluate_episodes(
            self.model_for_binding(),
            self.manifest,
            checkpoint=checkpoint,
            checkpoint_metadata={"manifest_sha256": self.manifest_sha()},
        )
        self.assertEqual(report["checkpoint_sha256"], digest)
        self.assertFalse(report["checkpoint"]["metadata"].get("loaded", False))

    def test_eval_class_holdout_and_binary_encoding_are_explicit(self):
        payload = json.loads(self.manifest.read_text())
        payload['split']['train_classes'] = [1, 3, 4]
        payload['split']['novel_classes'] = [2]
        self.manifest.write_text(json.dumps(payload))
        model = FakeModel(logits=self.logits())
        with self.assertRaisesRegex(ValueError, 'novel class'):
            evaluate_episodes(model, self.manifest)
        self.assertEqual(model.calls, [])
        payload['split']['train_classes'] = [2, 3, 4]
        payload['split']['novel_classes'] = [1]
        self.manifest.write_text(json.dumps(payload))
        with np.load(self.slice_a, allow_pickle=False) as archive:
            arrays = {key: archive[key] for key in archive.files}
        arrays['target'] = arrays['target'] * 2
        np.savez(self.slice_a, **arrays)
        with self.assertRaisesRegex(ValueError, 'binary episode'):
            evaluate_episodes(model, self.manifest)
        self.assertEqual(model.calls, [])

    def test_eval_binds_author_validation_mode_kwargs(self):
        class Spy(FakeModel):
            def forward(self, support, query, mask, class_id, **kwargs):
                self.validation_kwargs = kwargs
                return super().forward(support, query, mask, class_id)
        model = Spy(logits=self.logits())
        result = evaluate_episodes(model, self.manifest, model_kwargs={'isval': True, 'val_wsize': 2})
        self.assertEqual(model.validation_kwargs, {'isval': True, 'val_wsize': 2})
        self.assertEqual(result['model_forward_kwargs'], model.validation_kwargs)

    def model_for_binding(self):
        return FakeModel(logits=self.logits())

    def manifest_sha(self):
        import hashlib

        return hashlib.sha256(self.manifest.read_bytes()).hexdigest()


if __name__ == "__main__":
    unittest.main()
