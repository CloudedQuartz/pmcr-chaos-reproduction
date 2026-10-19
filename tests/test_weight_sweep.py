"""CPU-only checks for pmcr.weight_sweep (no XPU, data or checkpoints)."""
import contextlib
import copy
import io
import json
import tempfile
import types
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from pmcr.reproduction.ablation_model import PMCRALPNet
from pmcr.reproduction.episodes import EpisodeProvenance, SupervisedEpisode
from pmcr.reproduction.protocol import patient_split
from pmcr.weight_sweep import (
    TrainOnlyVolumes,
    checkpoint,
    digest_tree,
    episode_digest,
    parse_args,
    probe,
    publish_json,
    require_finite_training_state,
)


class SmallEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 8, 3, padding=1)

    def forward(self, images):
        return F.adaptive_avg_pool2d(self.conv(images), (4, 4))


def make_model():
    torch.manual_seed(17)
    return PMCRALPNet(SmallEncoder(), arm="both", channels=8, feature_size=(4, 4),
                      pcm_numerics="rms_cosine", seed=7, shots=1)


def make_episode(class_id=2):
    generator = torch.Generator().manual_seed(class_id)
    support = torch.randn(1, 3, 16, 16, generator=generator)
    query = torch.randn(1, 3, 16, 16, generator=generator)
    support_mask = torch.zeros(1, 16, 16)
    support_mask[:, 4:12, 4:12] = 1
    query_mask = torch.zeros(1, 16, 16, dtype=torch.long)
    query_mask[:, 3:11, 5:13] = 1
    provenance = EpisodeProvenance(
        class_id=class_id, support_patient_id="1", support_slice=3,
        query_patient_id="2", query_slice=4, support_area=64, query_area=64,
    )
    return SupervisedEpisode(
        support_images=support, support_masks=support_mask, query_image=query,
        query_mask=query_mask, class_id=class_id, provenance=provenance,
    )


class FakeVolumes:
    def __init__(self):
        self.patient_ids = tuple(str(index) for index in range(1, 21))
        self.read = []

    def get(self, patient_id):
        self.read.append(patient_id)
        return {"patient_id": patient_id}


class ArgumentTests(unittest.TestCase):
    def test_initial_sweep_defaults_do_not_touch_accelerator(self):
        with patch("torch.xpu.is_available", side_effect=AssertionError("no GPU query")):
            args = parse_args(["--out", "unused-output"])
        self.assertEqual(args.steps, 94)
        self.assertEqual(tuple(args.lambdas), (0.0, 0.005, 0.05, 0.5))
        self.assertEqual(args.steps * len(args.lambdas), 376)

    def test_fixed_long_pair_is_bounded(self):
        args = parse_args(["--out", "unused-output", "--steps", "2000",
                           "--lambdas", "0", "0.05", "--max-seconds", "7200"])
        self.assertEqual(args.steps * len(args.lambdas), 4000)
        self.assertEqual(args.lambdas, [0.0, 0.05])
        self.assertEqual(args.max_seconds, 7200)

    def test_invalid_or_duplicate_requests_fail_before_io(self):
        requests = (["--steps", "0"], ["--steps", "2001"], ["--steps", "2000"],
                    ["--lambdas", "0", "0"], ["--lambdas", "nan"],
                    ["--lambdas", "-0.05"], ["--max-seconds", "7201"],
                    ["--max-seconds", "nan"])
        for request in requests:
            with self.subTest(request=request), contextlib.redirect_stderr(io.StringIO()), \
                    self.assertRaises(SystemExit):
                parse_args(["--out", "unused-output", *request])


class TrainOnlyVolumesTests(unittest.TestCase):
    def test_retains_full_cohort_and_forbids_held_reads(self):
        volumes = FakeVolumes()
        split = patient_split(volumes.patient_ids, 0)
        wrapper = TrainOnlyVolumes(volumes, 0)
        self.assertEqual(wrapper.patient_ids, volumes.patient_ids)
        self.assertEqual(wrapper.allowed, set(split["train_ids"]))
        for held in (split["query_ids"][0], split["support_id"]):
            with self.assertRaises(RuntimeError):
                wrapper.get(held)
        self.assertEqual(wrapper.read_ids, set())
        record = wrapper.get(split["train_ids"][0])
        self.assertEqual(record, {"patient_id": split["train_ids"][0]})
        self.assertEqual(wrapper.read_ids, {split["train_ids"][0]})


class DigestTests(unittest.TestCase):
    def test_digest_tree_clone_exact_change_rejected(self):
        model = make_model()
        state = model.state_dict()
        extra_keys = [key for key, value in state.items() if isinstance(value, dict)]
        self.assertTrue(extra_keys)
        clone = copy.deepcopy(state)
        self.assertEqual(digest_tree(state), digest_tree(clone))
        clone[extra_keys[0]] = copy.deepcopy(clone[extra_keys[0]])
        tensor = next(value for value in clone[extra_keys[0]].values()
                      if isinstance(value, torch.Tensor))
        tensor.view(-1)[0] ^= 1
        self.assertNotEqual(digest_tree(state), digest_tree(clone))
        other = copy.deepcopy(state)
        flat = next(value for value in other.values()
                    if isinstance(value, torch.Tensor) and value.numel() and value.ndim)
        flat.view(-1)[0] += 1
        self.assertNotEqual(digest_tree(state), digest_tree(other))

    def test_episode_digest_covers_query_mask_and_provenance(self):
        episode = make_episode()
        self.assertEqual(episode_digest(episode), episode_digest(make_episode()))
        masked = episode.query_mask.clone()
        masked[0, 0, 0] = 1
        self.assertNotEqual(episode_digest(episode),
                            episode_digest(replace(episode, query_mask=masked)))
        provenance = replace(episode.provenance, query_slice=episode.provenance.query_slice + 1)
        self.assertNotEqual(episode_digest(episode),
                            episode_digest(replace(episode, provenance=provenance)))


class ProbeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def test_real_tiny_model_probe_is_readonly_and_uses_hard_dice(self):
        episode = make_episode()
        model = make_model()
        observed_parameter = next(model.encoder.parameters())
        pending_gradient = torch.ones_like(observed_parameter)
        observed_parameter.grad = pending_gradient.clone()
        before = digest_tree(model.state_dict())
        memory = model.crr.memory.clone()
        valid = model.crr.valid.clone()
        rng = model.crr._generator.get_state().clone()
        captured = {}
        original = model.forward

        def recording_forward(*args, **kwargs):
            captured["args"], captured["kwargs"] = args, kwargs
            captured["outputs"] = original(*args, **kwargs)
            return captured["outputs"]

        model.forward = recording_forward
        result = probe(model, [episode], torch.device("cpu"), 0.0)

        self.assertTrue(model.training)
        self.assertEqual(digest_tree(model.state_dict()), before)
        self.assertTrue(torch.equal(model.crr.memory, memory))
        self.assertTrue(torch.equal(model.crr.valid, valid))
        self.assertTrue(torch.equal(model.crr._generator.get_state(), rng))
        assert observed_parameter.grad is not None
        self.assertTrue(torch.equal(observed_parameter.grad, pending_gradient))

        args, kwargs = captured["args"], captured["kwargs"]
        self.assertEqual(len(args), 3)
        self.assertEqual(kwargs, {"bank_class_id": episode.bank_class_id})
        self.assertTrue(torch.equal(args[1], episode.support_masks))
        self.assertTrue(torch.equal(args[2], episode.query_image))
        self.assertTrue(all(argument.shape != episode.query_mask.shape or not argument.is_floating_point()
                            for argument in args[2:]))

        outputs = captured["outputs"]
        prediction = outputs["logits"].argmax(dim=1) == 1
        truth = episode.query_mask == 1
        tp = int((prediction & truth).sum())
        fp = int((prediction & ~truth).sum())
        fn = int((~prediction & truth).sum())
        hard = 2 * tp / (2 * tp + fp + fn)
        row = result["examples"][0]
        self.assertEqual((row["tp"], row["fp"], row["fn"]), (tp, fp, fn))
        self.assertAlmostEqual(row["hard_foreground_dice"], hard, places=12)
        self.assertAlmostEqual(result["mean_hard_foreground_dice"], hard, places=12)

        probabilities = F.softmax(outputs["logits"], dim=1)
        onehot = F.one_hot(episode.query_mask, num_classes=2).permute(0, 3, 1, 2).float()
        soft = 1 - 2 * (probabilities * onehot).sum() / (probabilities.sum() + onehot.sum())
        self.assertAlmostEqual(row["dice"], float(soft), places=6)
        self.assertGreater(float(row["pcm"]), 0.0)
        self.assertAlmostEqual(row["total"], row["segmentation"] + row["dice"], places=6)
        self.assertNotAlmostEqual(row["total"], row["pcm"], places=6)
        log_probabilities = F.log_softmax(outputs["logits"], dim=1)
        selected = torch.where(episode.query_mask == 0, log_probabilities[:, 0],
                               log_probabilities[:, 1])
        self.assertAlmostEqual(row["segmentation"], float(-selected.mean() / 2), places=6)
        self.assertEqual(row["episode"], episode_digest(episode))
        self.assertEqual(row["class_id"], episode.class_id)


class FiniteStateTests(unittest.TestCase):
    def test_model_and_momentum_must_remain_finite(self):
        model = make_model()
        optimizer = torch.optim.SGD(model.parameters(), lr=.001, momentum=.9)
        parameter = next(model.parameters())
        parameter.grad = torch.ones_like(parameter)
        optimizer.step()
        require_finite_training_state(model, optimizer)
        optimizer.state[parameter]["momentum_buffer"].fill_(float("inf"))
        with self.assertRaisesRegex(RuntimeError, "optimizer"):
            require_finite_training_state(model, optimizer)

    def test_nonfinite_memory_is_rejected(self):
        model = make_model()
        optimizer = torch.optim.SGD(model.parameters(), lr=.001)
        model.crr.memory[0, 0, 0] = float("nan")
        with self.assertRaisesRegex(RuntimeError, "crr.memory"):
            require_finite_training_state(model, optimizer)


class ArtifactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def make_checkpoint_args(self):
        model = make_model()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.001)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10)
        sampler = types.SimpleNamespace(rng=np.random.RandomState(3))
        return model, optimizer, scheduler, sampler

    def test_checkpoint_atomic_no_clobber_and_partial_preserved(self):
        model, optimizer, scheduler, sampler = self.make_checkpoint_args()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "endpoint.pt"
            partial = path.with_suffix(".partial")
            xpu_state = torch.arange(16, dtype=torch.uint8)
            with patch("torch.xpu.get_rng_state", return_value=xpu_state) as rng_mock:
                checkpoint(path, model, optimizer, scheduler, sampler, 0.005, 3, {"arm": "both"})
                self.assertEqual(rng_mock.call_count, 1)
            self.assertFalse(partial.exists())
            saved = torch.load(path, map_location="cpu", weights_only=True)
            self.assertEqual(saved["lambda_be"], 0.005)
            self.assertEqual(saved["completed_steps"], 3)
            self.assertEqual(saved["xpu_rng"].device.type, "cpu")
            self.assertTrue(torch.equal(saved["xpu_rng"], xpu_state))
            state = sampler.rng.get_state()
            self.assertEqual(saved["sampler_rng"], {
                "name": state[0], "keys": state[1].tolist(), "pos": state[2],
                "has_gauss": state[3], "cached_gaussian": state[4],
            })

            original = path.read_bytes()
            with patch("torch.xpu.get_rng_state", return_value=xpu_state), \
                    self.assertRaises(FileExistsError):
                checkpoint(path, model, optimizer, scheduler, sampler, 0.005, 3, {})
            self.assertEqual(path.read_bytes(), original)
            self.assertFalse(partial.exists())

            partial.write_bytes(b"sentinel-partial")
            with patch("torch.xpu.get_rng_state", return_value=xpu_state), \
                    self.assertRaises(FileExistsError):
                checkpoint(path, model, optimizer, scheduler, sampler, 0.05, 1, {})
            self.assertEqual(partial.read_bytes(), b"sentinel-partial")
            self.assertEqual(path.read_bytes(), original)

    def test_publish_json_is_exclusive(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "report.json"
            publish_json(path, {"status": "completed"})
            self.assertEqual(json.loads(path.read_text()), {"status": "completed"})
            original = path.read_bytes()
            with self.assertRaises(FileExistsError):
                publish_json(path, {"status": "overwritten"})
            self.assertEqual(path.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
