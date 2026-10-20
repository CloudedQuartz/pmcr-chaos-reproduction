"""CPU-only orchestration/failure controls; no real volumes or checkpoints."""
from __future__ import annotations

import copy
import io
import json
import signal
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

from pmcr import chaos_benchmark as benchmark
from pmcr import simple_repro as simple
from pmcr.reproduction.protocol import patient_split


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(mock.patch.object(torch.xpu, "is_available", return_value=False))
        self.enterContext(mock.patch.object(torch.cuda, "is_available", return_value=False))
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name) / "new-run"
        self.plan = benchmark.build_plan("fixture", "coco-fixture")
        self.events = []

    def ssl(self, spec, plan, root, budget, volumes, **_kwargs):
        self.events.append(("ssl", spec["id"]))
        budget.attempted += benchmark.SSL_STEPS
        budget.completed += benchmark.SSL_STEPS
        checkpoint, digest = self._teacher_checkpoint(spec)
        return {"status": "finished", "completed_steps": benchmark.SSL_STEPS,
                "resumed_from_step": 0, "checkpoint": checkpoint, "sha256": digest}

    def _teacher_checkpoint(self, spec):
        from pmcr.reproduction import ssl_execution

        directory = self.root / ("ssl-" + spec["id"])
        directory.mkdir(parents=True, exist_ok=True)
        metadata = ssl_execution.ssl_execution_policy_metadata(
            ssl_execution.STRICT_SSL_EXECUTION_POLICY)
        payload = {"global_step": benchmark.SSL_STEPS,
                   "config": {"execution_policy": ssl_execution.STRICT_SSL_EXECUTION_POLICY},
                   "execution_policy": metadata,
                   "model_recipe": {"kind": ssl_execution.SSL_MODEL_RECIPE_KIND,
                                    "execution_policy": metadata}}
        path = directory / f"checkpoint-{benchmark.SSL_STEPS:08d}.pt"
        torch.save(payload, path)
        return str(path), benchmark.sha256(path)

    def gt(self, cell, arm, teacher, plan, root, budget, volumes, **_kwargs):
        self.events.append(("gt", cell["id"], arm, teacher["sha256"]))
        budget.attempted += benchmark.GT_STEPS
        budget.completed += benchmark.GT_STEPS
        return {"status": "finished", "completed_steps": benchmark.GT_STEPS,
                "initial_state_sha256": "same-initial-state",
                "episode_stream_sha256": "same-stream",
                "evaluation": {"mean_foreground_dice": 0.5 if arm == "baseline" else 0.6}}

    def execute(self, ssl=None, gt=None):
        with mock.patch.object(benchmark, "source_hashes", return_value={"source": "fixed"}):
            return benchmark.execute(self.plan, self.root, ssl_worker=ssl or self.ssl,
                                     gt_worker=gt or self.gt, volumes=object())

    def test_plan_only_has_no_model_tensor_hardware_or_output_effect(self):
        with mock.patch.object(benchmark, "execute", side_effect=AssertionError("execute")), \
                mock.patch.object(simple, "build_model", side_effect=AssertionError("model")), \
                mock.patch("torch.load", side_effect=AssertionError("tensor load")), \
                mock.patch.object(torch.xpu, "is_available",
                                  side_effect=AssertionError("hardware query")), \
                mock.patch("sys.stdout", new_callable=io.StringIO):
            result = benchmark.main(["--weights", "nonexistent", "--out", str(self.root)])
        self.assertFalse(self.root.exists())
        self.assertEqual(len(result["teachers"]), 25)
        self.assertEqual(len(result["cells"]), 40)
        self.assertEqual(result["maximum_optimizer_calls"], 105000)
        for fold in range(5):
            cells = [row for row in result["cells"] if row["fold"] == fold]
            self.assertEqual(len({c["teacher"] for c in cells if c["setting"] == 1}), 1)
            self.assertEqual(len({c["teacher"] for c in cells if c["setting"] == 2}), 4)
        scarce = [c for c in result["cells"] if c["pair_policy"] != "strict"]
        self.assertEqual({(c["fold"], c["novel_class"], c["setting"]) for c in scarce},
                         set(benchmark.SCARCE))

    def test_full_dependency_order_coverage_counts_and_aggregates(self):
        previous = signal.getsignal(signal.SIGINT)
        result = self.execute()
        self.assertEqual(signal.getsignal(signal.SIGINT), previous)
        self.assertEqual(result["status"], "completed-fixed-40-config-paired-coverage")
        self.assertEqual(len(result["teachers"]), 25)
        self.assertEqual(len(result["pairs"]), 40)
        self.assertEqual(len(self.events), 105)
        # Fold-major: each fold's five teachers precede that fold's eight paired cells.
        for fold in range(5):
            teachers = {t["id"] for t in self.plan["teachers"] if t["fold"] == fold}
            cells = {c["id"] for c in self.plan["cells"] if c["fold"] == fold}
            first_pair = min(index for index, event in enumerate(self.events)
                             if event[0] == "gt" and event[1] in cells)
            last_teacher = max(index for index, event in enumerate(self.events)
                               if event[0] == "ssl" and event[1] in teachers)
            self.assertLess(last_teacher, first_pair)
        self.assertEqual([(e[1], e[2]) for e in self.events if e[0] == "gt"],
                         [(c["id"], arm) for c in self.plan["cells"]
                          for arm in ("baseline", "full")])
        for pair in result["pairs"]:
            cell = pair["cell"]
            events = [e for e in self.events if e[0] == "gt" and e[1] == cell["id"]]
            self.assertEqual([e[2] for e in events], ["baseline", "full"])
            self.assertEqual({e[3] for e in events},
                             {result["teachers"][cell["teacher"]]["sha256"]})
        self.assertEqual(result["budget"]["attempted"], 105000)
        self.assertEqual(result["budget"]["completed"], 105000)
        for summary in result["aggregates"].values():
            for row in summary:
                self.assertAlmostEqual(row["baseline"], 0.5)
                self.assertAlmostEqual(row["full"], 0.6)
        saved = json.loads((self.root / "report.json").read_text())
        self.assertEqual(saved["status"], result["status"])
        with self.assertRaises(FileExistsError):
            self.execute()
        self.assertEqual(json.loads((self.root / "report.json").read_text()), saved)

    def test_failed_semantic_teacher_never_promotes_even_after_return(self):
        def bad(*args, **kwargs):
            result = self.ssl(*args, **kwargs)
            result["completed_steps"] -= 1
            return result
        with self.assertRaisesRegex(RuntimeError, "semantic stage completion"):
            self.execute(ssl=bad)
        self.assertEqual(len(self.events), 1)
        self.assertEqual(json.loads((self.root / "report.json").read_text())["status"], "failed")

    def test_interrupted_teacher_and_gt_stop_all_later_stages(self):
        def interrupted(*args, **kwargs):
            result = self.ssl(*args, **kwargs)
            result["status"] = "interrupted"
            return result
        with self.assertRaises(benchmark.Stopped):
            self.execute(ssl=interrupted)
        self.assertEqual(len(self.events), 1)
        self.root = Path(self.temporary.name) / "gt-interrupted"
        self.events.clear()

        def interrupted_gt(*args, **kwargs):
            result = self.gt(*args, **kwargs)
            result["status"] = "interrupted"
            return result
        with self.assertRaises(benchmark.Stopped):
            self.execute(gt=interrupted_gt)
        # Fold 0's five teachers run, then the first interrupted GT arm stops everything.
        self.assertEqual(sum(e[0] == "ssl" for e in self.events), 5)
        self.assertEqual(sum(e[0] == "gt" for e in self.events), 1)
        self.assertEqual(json.loads((self.root / "report.json").read_text())["status"],
                         "interrupted")

    def test_paired_stream_or_initial_state_mismatch_rejects(self):
        for key in ("initial_state_sha256", "episode_stream_sha256"):
            self.root = Path(self.temporary.name) / key
            self.events.clear()

            def mismatch(cell, arm, *args, key=key, **kwargs):
                result = self.gt(cell, arm, *args, **kwargs)
                if arm == "full":
                    result[key] = "different"
                return result
            with self.subTest(key=key), self.assertRaisesRegex(RuntimeError, "paired"):
                self.execute(gt=mismatch)
            self.assertEqual(len(self.events), 7)

    def test_signal_latch_does_not_promote_next_teacher(self):
        def signal_during_stage(spec, plan, root, budget, volumes, **kwargs):
            result = self.ssl(spec, plan, root, budget, volumes, **kwargs)
            budget.request_stop()
            return result
        with self.assertRaises(benchmark.Stopped):
            self.execute(ssl=signal_during_stage)
        self.assertEqual(len(self.events), 1)
        self.assertEqual(json.loads((self.root / "report.json").read_text())["budget"]
                         ["stop_reason"], "SIGINT")

    def test_source_change_and_exception_never_report_completed(self):
        with mock.patch.object(benchmark, "source_hashes",
                               side_effect=[{"x": "old"}, {"x": "new"}]), \
                self.assertRaisesRegex(RuntimeError, "source or input changed"):
            benchmark.execute(self.plan, self.root, ssl_worker=self.ssl, gt_worker=self.gt,
                              volumes=object())
        self.assertEqual(self.events, [])
        self.root = Path(self.temporary.name) / "exception"
        with self.assertRaisesRegex(OSError, "injected"):
            self.execute(ssl=mock.Mock(side_effect=OSError("injected")))
        self.assertEqual(json.loads((self.root / "report.json").read_text())["status"], "failed")

    def test_budget_hooks_count_failed_attempt_and_finish_inflight_stop(self):
        self.root.mkdir()
        budget = benchmark.Budget(self.root, self.plan)
        self.addCleanup(budget.files.close)
        model = torch.nn.Linear(1, 1)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        handles = budget.attach(optimizer, "cpu")
        self.addCleanup(lambda: [h.remove() for h in handles])
        budget.request_stop()  # In-flight stop must not abort a partially computed iteration.
        model(torch.ones(1, 1)).sum().backward()
        optimizer.step()
        self.assertEqual((budget.attempted, budget.completed), (1, 1))
        with mock.patch.object(optimizer, "_optimizer_step_code", side_effect=OSError("step")), \
                self.assertRaises(OSError):
            optimizer.step()
        self.assertEqual((budget.attempted, budget.completed), (2, 1))
        budget.plan = {**self.plan, "maximum_optimizer_calls": 2}
        with self.assertRaisesRegex(RuntimeError, "call cap"):
            optimizer.step()
        self.assertEqual((budget.attempted, budget.completed), (2, 1))

    def test_storage_and_wall_time_caps(self):
        self.root.mkdir()
        plan = {**self.plan, "maximum_artifact_bytes": 1, "maximum_seconds": 0}
        budget = benchmark.Budget(self.root, plan)
        self.addCleanup(budget.files.close)
        self.assertTrue(budget.stop_requested())
        with self.assertRaisesRegex(RuntimeError, "artifact cap"):
            budget.storage_check()

    def test_model_only_partial_and_fixed_endpoint_finite_logits(self):
        class TinyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.tensor(1.0))
                self.crr = torch.nn.Module()
                self.crr.register_buffer("memory", torch.zeros(4, 5, 1))
                self.crr.register_buffer("valid", torch.zeros(4, 5, dtype=torch.bool))

            def forward(self):
                return {"logits": self.weight.reshape(1, 1, 1, 1)}

        volumes = mock.Mock(patient_ids=tuple(str(i) for i in range(1, 21)))
        cell = self.plan["cells"][0]
        split = patient_split(volumes.patient_ids, 0)
        self.root.mkdir()
        budget = benchmark.Budget(self.root, self.plan)
        self.addCleanup(budget.files.close)
        model = TinyModel()

        def train(model, *_args, optimizer_observer, log, **_kwargs):
            optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
            optimizer_observer(optimizer)
            model().get("logits").sum().backward()
            optimizer.step()
            entry = {"episode": {"fingerprint": "a" * 64}, "total": 1.0}
            log(1, entry)
            return [entry]

        bad_logits = False

        def evaluate(*_args):
            if bad_logits:
                model.forward = lambda: {"logits": torch.full((1, 2, 1, 1), float("nan"))}
            model()  # Exercise the real registered finite-logit hook.
            return {"patients": [{"patient_id": p, "dice": 0.5} for p in split["query_ids"]],
                    "mean_foreground_dice": 0.5}

        with mock.patch.object(benchmark, "GT_STEPS", 1), \
                mock.patch.object(benchmark, "validate_pair_pools", return_value=(split, (2, 3, 4))), \
                mock.patch.object(simple, "build_model", return_value=(model, {})), \
                mock.patch.object(simple, "train_gt", side_effect=train), \
                mock.patch.object(simple, "evaluate", side_effect=evaluate):
            result = benchmark.run_gt(cell, "baseline", {"checkpoint": "unused", "sha256": "x"},
                                      self.plan, self.root, budget, volumes)
        self.assertEqual(result["status"], "finished")
        artifact = torch.load(self.root / (cell["id"] + "-baseline") / "endpoint.pt",
                              map_location="cpu", weights_only=True)
        self.assertFalse(artifact["resume_supported"])
        self.assertNotIn("optimizer", artifact)
        self.assertEqual((budget.attempted, budget.completed), (1, 1))
        bad_logits = True
        invalid = {**cell, "id": cell["id"] + "-nonfinite"}
        with mock.patch.object(benchmark, "GT_STEPS", 1), \
                mock.patch.object(benchmark, "validate_pair_pools", return_value=(split, (2, 3, 4))), \
                mock.patch.object(simple, "build_model", return_value=(model, {})), \
                mock.patch.object(simple, "train_gt", side_effect=train), \
                mock.patch.object(simple, "evaluate", side_effect=evaluate), \
                self.assertRaisesRegex(RuntimeError, "nonfinite fixed-endpoint"):
            benchmark.run_gt(invalid, "baseline", {"checkpoint": "unused", "sha256": "x"},
                             self.plan, self.root, budget, volumes)
        self.assertFalse((self.root / (invalid["id"] + "-baseline") / "result.json").exists())
        # A pre-requested stop writes an explicit partial, never evaluates or advances.
        budget.request_stop()
        other = copy.deepcopy(cell)
        other["id"] += "-partial"
        with mock.patch.object(benchmark, "validate_pair_pools", return_value=(split, (2, 3, 4))), \
                mock.patch.object(simple, "build_model", return_value=(TinyModel(), {})), \
                mock.patch.object(simple, "train_gt", return_value=[]), \
                mock.patch.object(simple, "evaluate", side_effect=AssertionError("partial eval")):
            # The real trainer always invokes the observer, even for a pre-requested stop.
            def stopped_train(model, *_args, optimizer_observer, **_kwargs):
                optimizer_observer(torch.optim.SGD(model.parameters(), lr=0.1))
                return []
            with mock.patch.object(simple, "train_gt", side_effect=stopped_train):
                partial = benchmark.run_gt(other, "baseline", {"checkpoint": "unused", "sha256": "x"},
                                           self.plan, self.root, budget, volumes)
        self.assertEqual(partial["status"], "interrupted")
        self.assertTrue((self.root / (other["id"] + "-baseline") / "partial.pt").is_file())

    def test_ssl_worker_wires_audited_controller_hooks_and_saved_schema_validation(self):
        from pmcr.reproduction import ssl_execution, train

        instances = []

        class FakeController:
            def __init__(self, config, model, volumes, **kwargs):
                self.config, self.model = config, model
                self.optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
                self.step = 0
                self._interrupted = False
                self._validate_resume = mock.Mock()
                instances.append(self)

            def run(self):
                directory = Path(self.config.run_dir)
                directory.mkdir()
                for _ in range(self.config.steps):
                    self.optimizer.zero_grad()
                    self.model(torch.ones(1, 1)).sum().backward()
                    self.optimizer.step()
                    self.step += 1
                metadata = ssl_execution.ssl_execution_policy_metadata(
                    ssl_execution.STRICT_SSL_EXECUTION_POLICY)
                payload = {"global_step": self.step,
                           "config": {"execution_policy": ssl_execution.STRICT_SSL_EXECUTION_POLICY},
                           "execution_policy": metadata,
                           "model_recipe": {"kind": ssl_execution.SSL_MODEL_RECIPE_KIND,
                                            "execution_policy": metadata}}
                torch.save(payload, directory / f"checkpoint-{self.step:08d}.pt")
                return {"state": "finished", "steps_executed": self.step,
                        "resumed_from_step": None}

        self.root.mkdir()
        budget = benchmark.Budget(self.root, self.plan)
        self.addCleanup(budget.files.close)
        volumes = mock.Mock(patient_ids=tuple(str(i) for i in range(1, 21)))
        with mock.patch.object(benchmark, "SSL_STEPS", 2), \
                mock.patch.object(train, "resolve_device", return_value=torch.device("cpu")), \
                mock.patch.object(train, "build_model", return_value=torch.nn.Linear(1, 1)), \
                mock.patch.object(train, "SSLController", FakeController):
            result = benchmark.run_ssl(self.plan["teachers"][0], self.plan,
                                       self.root, budget, volumes)
        self.assertEqual((budget.attempted, budget.completed), (2, 2))
        self.assertEqual(result["completed_steps"], 2)
        instances[0]._validate_resume.assert_called_once()
        self.assertEqual(result["sha256"], benchmark.sha256(result["checkpoint"]))
        self.assertEqual(instances[0].config.execution_policy,
                         ssl_execution.STRICT_SSL_EXECUTION_POLICY)
        self.assertEqual(instances[0].config.snapshot_every, 500)
        self.assertFalse((Path(instances[0].config.run_dir) / "optimizer-calls.jsonl").exists())

    def test_resume_reuses_validated_teacher_and_completes(self):
        calls = []

        def fail_second(spec, *args, **kwargs):
            calls.append(spec["id"])
            if len(calls) == 2:
                raise OSError("injected interruption")
            return self.ssl(spec, *args, **kwargs)

        with self.assertRaisesRegex(OSError, "injected interruption"):
            self.execute(ssl=fail_second)
        self.assertEqual(len(calls), 2)
        first = self.plan["teachers"][0]["id"]
        self.assertTrue((self.root / ("teacher-" + first + ".json")).is_file())
        self.assertEqual(json.loads((self.root / "report.json").read_text())["status"],
                         "failed")
        (self.root / "run.lock").unlink()  # The interrupted owner is gone.
        self.events.clear()
        with mock.patch.object(benchmark, "source_hashes", return_value={"source": "fixed"}):
            result = benchmark.execute(self.plan, self.root, ssl_worker=self.ssl,
                                       gt_worker=self.gt, volumes=object(), resume=True)
        self.assertEqual(result["status"], "completed-fixed-40-config-paired-coverage")
        self.assertTrue(result["teachers"][first]["reused"])
        self.assertNotIn(("ssl", first), self.events)
        self.assertEqual(result["budget"]["planned_completed"], benchmark.MAX_CALLS)
        self.assertTrue((self.root / "report-resume-1.json").is_file())
        self.assertTrue((self.root / "progress.json").is_file())

    def test_resume_refuses_changed_scientific_source(self):
        self.execute()
        (self.root / "run.lock").unlink()
        with mock.patch.object(benchmark, "source_hashes",
                               side_effect=[{"pmcr/model.py": "new"}]), \
                mock.patch.object(benchmark, "_load_prior",
                                  return_value=({"pmcr/model.py": "old"}, {})), \
                self.assertRaisesRegex(RuntimeError, "scientific source changed"):
            benchmark.execute(self.plan, self.root, ssl_worker=self.ssl,
                              gt_worker=self.gt, volumes=object(), resume=True)

    def test_prior_ledger_counts_carry_into_a_resumed_budget(self):
        self.root.mkdir()
        journal = self.root / "optimizer-calls.jsonl"
        journal.write_text("".join(
            json.dumps({"event": event, "stage": "ssl-f0-s1"}) + "\n"
            for event in ("attempt", "complete", "attempt", "complete", "attempt")))
        budget = benchmark.Budget(self.root, self.plan, resume=True)
        self.addCleanup(budget.files.close)
        self.assertEqual(budget.prior, {"attempted": 3, "completed": 2})
        budget.record("complete", "ssl-f0-s1")
        budget.files.close()
        lines = journal.read_text().splitlines()
        self.assertEqual(len(lines), 6)  # Appended, never truncated.
        self.assertEqual(json.loads(lines[-1])["event"], "complete")

    def test_load_prior_refuses_a_changed_plan(self):
        self.execute()
        stored = json.loads((self.root / "plan.json").read_text())
        pins = stored.pop("source_sha256")
        self.assertEqual(stored, self.plan)
        (self.root / "plan.json").write_text(json.dumps(
            {**stored, "gt_steps": stored["gt_steps"] + 1, "source_sha256": pins}))
        with self.assertRaisesRegex(ValueError, "stored plan"):
            benchmark._load_prior(self.root, self.plan)

    def test_wrong_single_source_image_rejected_even_under_named_policy(self):
        volumes = mock.Mock(patient_ids=tuple(str(i) for i in range(1, 21)))
        cell = next(c for c in self.plan["cells"] if c["fold"] == 2
                    and c["novel_class"] == 1 and c["setting"] == 2)
        pools = {2: [("32", 1), ("33", 1)], 3: [("32", 2), ("33", 2)], 4: [("37", 13)]}
        with mock.patch.object(simple, "_ground_truth_pools", return_value=pools), \
                self.assertRaisesRegex(ValueError, "named image"):
            benchmark.validate_pair_pools(volumes, cell)


if __name__ == "__main__":
    unittest.main()
