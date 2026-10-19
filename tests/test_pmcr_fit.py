"""CPU unit tests for the supervised PMCR fine-tuning stage (``fit.py``).

The historical tests run entirely on a tiny deterministic fake encoder/model and
an injected fake GT sampler; the experimental-recipe cases additionally drive the
actual PMCRALPNet/RealPCM/RealCRR modules on the tiny fake encoder.  The real
COCO/CHAOS paths and XPU are never touched.  Run from the repository root::

    .venv-xpu212/bin/python -m unittest discover -s tests -p 'test_pmcr_fit.py'
"""

import copy
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from pmcr.reproduction import fit
from pmcr.reproduction.episodes import EpisodeProvenance, SupervisedEpisode
from pmcr.reproduction.protocol import patient_split
from pmcr.reproduction.train import (
    CHECKPOINT_FORMAT as SSL_CHECKPOINT_FORMAT,
)
from pmcr.reproduction.train import (
    _sha256_file,
    _write_json_atomic,
)

SEED = 1234
SIZE = 16


class _FakeVolumes:
    """Minimal accessor: the injected sampler never reads the volumes."""

    def __init__(self, count=20):
        self._ids = tuple(str(index) for index in range(1, count + 1))

    @property
    def patient_ids(self):
        return self._ids

    def get(self, patient_id):
        raise KeyError(patient_id)


class _FakeEncoder(nn.Module):
    def __init__(self, channels=8):
        super().__init__()
        self.conv = nn.Conv2d(3, channels, 3, padding=1)

    def forward(self, images):
        return F.adaptive_avg_pool2d(self.conv(images), (4, 4))


class _FakeModel(nn.Module):
    """Fake PMCRALPNet exposing the full documented model contract."""

    bank: torch.Tensor
    bank_valid: torch.Tensor

    def __init__(self, arm="both", channels=8, seed=SEED):
        super().__init__()
        torch.manual_seed(seed)
        self.arm = arm
        self.pcm_enabled = arm in ("pcm", "both")
        self.crr_enabled = arm in ("crr", "both")
        self.encoder = _FakeEncoder(channels)
        self.head = nn.Conv2d(channels, 2, 1)
        self.register_buffer("bank", torch.zeros(4, channels))
        self.register_buffer("bank_valid", torch.zeros(4, dtype=torch.bool))
        self.ssl_loaded = False

    def shared_state(self):
        return {
            key: value
            for key, value in self.state_dict().items()
            if not key.startswith("bank")
        }

    def load_ssl_state_dict(self, state):
        shared = self.shared_state()
        if set(state) != set(shared):
            raise ValueError("SSL initializer keys do not match the shared model")
        self.load_state_dict(dict(state), strict=False)
        self.ssl_loaded = True

    def forward(self, support_images, support_masks, query_image, *,
                bank_class_id=None, compute_auxiliary=True):
        features = self.encoder(query_image)
        logits = F.interpolate(
            self.head(features), size=query_image.shape[-2:],
            mode="bilinear", align_corners=False,
        )
        loss_be = (features ** 2).mean() if self.pcm_enabled else features.new_zeros(())
        centroids = F.adaptive_avg_pool2d(features, 1).reshape(features.shape[0], features.shape[1])
        return {"logits": logits, "loss_be": loss_be, "centroids": centroids}

    def update_memory(self, bank_class_id, outputs):
        if not self.training:
            raise RuntimeError("evaluation cannot update class memory")
        if self.crr_enabled:
            self.bank[int(bank_class_id)] = outputs["centroids"].detach().mean(dim=0)
            self.bank_valid[int(bank_class_id)] = True


class _FakeSampler:
    """Deterministic rng-driven GT episode stream (no volumes needed)."""

    def __init__(self, seed=SEED, class_id=None):
        self.rng = np.random.RandomState(seed)
        self.class_id = class_id

    def _view(self):
        image = self.rng.rand(1, SIZE, SIZE).astype(np.float32)
        mask = (self.rng.rand(SIZE, SIZE) > 0.5).astype(np.int64)
        if int(mask.sum()) == 0 or int(mask.sum()) == mask.size:
            mask[0, 0] = 1 - mask[0, 0]
        return image, mask

    def sample(self):
        class_id = int(self.class_id) if self.class_id is not None else int(self.rng.randint(1, 5))
        support_image, support_mask = self._view()
        query_image, query_mask = self._view()
        return SupervisedEpisode(
            support_images=torch.from_numpy(np.tile(support_image, (3, 1, 1))).unsqueeze(0),
            support_masks=torch.from_numpy(support_mask.astype(np.float32)).unsqueeze(0),
            query_image=torch.from_numpy(np.tile(query_image, (3, 1, 1))).unsqueeze(0),
            query_mask=torch.from_numpy(query_mask).unsqueeze(0),
            class_id=class_id,
            provenance=EpisodeProvenance(
                class_id=class_id,
                support_patient_id="1",
                support_slice=0,
                query_patient_id="2",
                query_slice=0,
                support_area=int(support_mask.sum()),
                query_area=int(query_mask.sum()),
            ),
        )


def _factory(config, device):
    return _FakeModel(arm=config.arm, seed=config.seed).to(device)


def _make_processed(root: Path) -> Path:
    processed = root / "processed"
    processed.mkdir(parents=True, exist_ok=True)
    _write_json_atomic(processed / "manifest.json", {"files": ["synthetic"]})
    return processed


def _make_weights(root: Path) -> Path:
    weights = root / "coco.pth"
    weights.write_bytes(b"synthetic-coco-checkpoint")
    return weights


def _config(root: Path, *, run_dir, steps, processed, source, resume=None, arm="both",
            novel_class=2, setting=1, dice_enabled=True, shots=1, recipe=None):
    extra = {} if recipe is None else {"recipe": recipe}
    return fit.PMCRConfig(
        processed=str(processed),
        run_dir=str(run_dir),
        resume=resume,
        arm=arm,
        novel_class=novel_class,
        setting=setting,
        steps=steps,
        seed=SEED,
        device="cpu",
        dice_enabled=dice_enabled,
        shots=shots,
        snapshot_every=100,
        log_every=100,
        **source,
        **extra,
    )


class PMCRFitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        torch.manual_seed(SEED)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def setUp(self):
        self.volumes = _FakeVolumes(20)

    # -- construction / validation -----------------------------------------

    def test_config_requires_exactly_one_initial_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            processed = str(_make_processed(root))
            with self.assertRaises(ValueError):
                fit.PMCRConfig(processed=processed, run_dir=str(root / "a"))
            with self.assertRaises(ValueError):
                fit.PMCRConfig(
                    processed=processed, run_dir=str(root / "a"),
                    ssl_init="x.pt", weights="y.pth",
                )
            config = fit.PMCRConfig(
                processed=processed, run_dir=str(root / "a"), weights="y.pth",
            )
            self.assertEqual(config.setting_number, 1)
            self.assertEqual(fit.PCM_NUMERICS, "rms_cosine")

    def test_read_checkpoint_rejects_other_formats(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.pt"
            torch.save({"format": SSL_CHECKPOINT_FORMAT}, path)
            with self.assertRaises(ValueError):
                fit.read_checkpoint(path)

    # -- determinism / resume ----------------------------------------------

    def test_uninterrupted_matches_resume_exactly(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            processed = _make_processed(root)
            weights = _make_weights(root)
            source = {"weights": str(weights)}

            uninterrupted = fit.train(
                _config(root, run_dir=root / "a", steps=3, processed=processed, source=source),
                model_factory=_factory, volumes=self.volumes, sampler=_FakeSampler(SEED),
            )
            fit.train(
                _config(root, run_dir=root / "b", steps=1, processed=processed, source=source),
                model_factory=_factory, volumes=self.volumes, sampler=_FakeSampler(SEED),
            )
            resumed = fit.train(
                _config(
                    root, run_dir=root / "b", steps=3, processed=processed, source=source,
                    resume=str(root / "b" / "checkpoint-00000001.pt"),
                ),
                model_factory=_factory, volumes=self.volumes, sampler=_FakeSampler(SEED),
            )

            self.assertEqual(uninterrupted["state"], "finished")
            self.assertEqual(uninterrupted["steps_executed"], 3)
            self.assertEqual(resumed["steps_executed"], 3)
            self.assertEqual(resumed["resumed_from_step"], 1)
            self.assertEqual(uninterrupted["episode_hash"], resumed["episode_hash"])

            left = fit.read_checkpoint(root / "a" / "checkpoint-00000003.pt")
            right = fit.read_checkpoint(root / "b" / "checkpoint-00000003.pt")
            for key, value in left["model"].items():
                torch.testing.assert_close(value, right["model"][key], rtol=0, atol=0)
            self.assertEqual(left["sampler_rng"], right["sampler_rng"])
            self.assertEqual(left["episode_hash"], right["episode_hash"])
            self.assertEqual(left["scheduler_last_epoch"], 3)
            self.assertEqual(right["scheduler_last_epoch"], 3)
            torch.testing.assert_close(
                left["optimizer"]["param_groups"][0]["lr"],
                right["optimizer"]["param_groups"][0]["lr"], rtol=0, atol=0,
            )

    def test_ssl_init_is_strict_and_starts_a_fresh_stage(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            processed = _make_processed(root)
            raw_split = patient_split(self.volumes.patient_ids, 0)
            # Real SSLController checkpoints encode both patient sequences as lists.
            split = {"train_ids": list(raw_split["train_ids"]),
                     "query_ids": list(raw_split["query_ids"]),
                     "support_id": raw_split["support_id"]}
            template = _FakeModel(arm="both", seed=SEED)
            ssl_path = root / "ssl.pt"
            torch.save(
                {
                    "format": SSL_CHECKPOINT_FORMAT,
                    "global_step": 5,
                    "config": {"fold": 0, "setting": 1, "novel_class": None, "group": 0},
                    "model": template.shared_state(),
                    "split": split,
                    "classes": {"train": [1, 4], "test": [2, 3]},
                    "dataset_manifest_sha256": _sha256_file(processed / "manifest.json"),
                    "coco_sha256": None,
                },
                ssl_path,
            )
            created = {}

            def factory(config, device):
                model = _FakeModel(arm=config.arm, seed=config.seed)
                created["model"] = model
                return model.to(device)

            summary = fit.train(
                _config(root, run_dir=root / "run", steps=1, processed=processed,
                        source={"ssl_init": str(ssl_path)}),
                model_factory=factory, volumes=self.volumes, sampler=_FakeSampler(SEED),
            )
            self.assertTrue(created["model"].ssl_loaded)
            # The SSL global step is metadata only; the GT stage starts fresh at 0.
            self.assertEqual(summary["steps_executed"], 1)
            self.assertEqual(summary["resumed_from_step"], None)
            checkpoint = fit.read_checkpoint(root / "run" / "checkpoint-00000001.pt")
            self.assertEqual(checkpoint["global_step"], 1)
            self.assertEqual(checkpoint["source"]["global_step"], 5)
            self.assertEqual(checkpoint["protocol"]["split"], split)
            self.assertEqual(checkpoint["source"]["kind"], "ssl-init")
            self.assertEqual(checkpoint["optimizer"]["param_groups"][0]["lr"], 1e-3)

    def test_setting2_ssl_misconfiguration_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            processed = _make_processed(root)
            split = patient_split(self.volumes.patient_ids, 0)
            template = _FakeModel(seed=SEED)
            dataset_sha = _sha256_file(processed / "manifest.json")

            def ssl_path(name, novel_class):
                path = root / name
                torch.save(
                    {
                        "format": SSL_CHECKPOINT_FORMAT,
                        "global_step": 0,
                        "config": {"fold": 0, "setting": 2, "novel_class": novel_class},
                        "model": template.shared_state(),
                        "split": split,
                        "classes": {"train": [1, 3, 4], "test": [2]},
                        "dataset_manifest_sha256": dataset_sha,
                        "coco_sha256": None,
                    },
                    path,
                )
                return path

            for name, novel_class in (("legacy.pt", None), ("wrong.pt", 3)):
                with self.subTest(novel_class=novel_class), self.assertRaises(ValueError):
                    fit.train(
                        _config(root, run_dir=root / f"reject-{name}", steps=1,
                                processed=processed,
                                source={"ssl_init": str(ssl_path(name, novel_class))},
                                novel_class=2, setting=2),
                        model_factory=_factory, volumes=self.volumes,
                        sampler=_FakeSampler(SEED),
                    )
            summary = fit.train(
                _config(root, run_dir=root / "accept", steps=1, processed=processed,
                        source={"ssl_init": str(ssl_path("ok.pt", 2))},
                        novel_class=2, setting=2),
                model_factory=_factory, volumes=self.volumes, sampler=_FakeSampler(SEED),
            )
            self.assertEqual(summary["state"], "finished")
            self.assertEqual(summary["setting"], 2)

    def test_resume_rejects_tampered_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            processed = _make_processed(root)
            weights = _make_weights(root)
            source = {"weights": str(weights)}
            fit.train(
                _config(root, run_dir=root / "run", steps=1, processed=processed, source=source),
                model_factory=_factory, volumes=self.volumes, sampler=_FakeSampler(SEED),
            )
            original = fit.read_checkpoint(root / "run" / "checkpoint-00000001.pt")
            for field, value in (
                ("dataset_manifest_sha256", "0" * 64),
                ("pcm_numerics", "raw"),
                ("gradient_convention", "anything"),
                ("source_sha256", "0" * 64),
            ):
                with self.subTest(field=field):
                    tampered = dict(original)
                    tampered[field] = value
                    path = root / f"tampered-{field}.pt"
                    torch.save(tampered, path)
                    with self.assertRaises(ValueError):
                        fit.train(
                            _config(root, run_dir=root / "run", steps=1,
                                    processed=processed, source=source, resume=str(path)),
                            model_factory=_factory, volumes=self.volumes,
                            sampler=_FakeSampler(SEED),
                        )

    # -- safe outputs -------------------------------------------------------

    def test_run_dir_safety(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            processed = _make_processed(root)
            weights = _make_weights(root)
            source = {"weights": str(weights)}

            non_empty = root / "nonempty"
            non_empty.mkdir()
            (non_empty / "artifact.txt").write_text("keep")
            with self.assertRaises(FileExistsError):
                fit.train(
                    _config(root, run_dir=non_empty, steps=1, processed=processed,
                            source=source),
                    model_factory=_factory, volumes=self.volumes, sampler=_FakeSampler(SEED),
                )
            self.assertEqual((non_empty / "artifact.txt").read_text(), "keep")

            real = root / "real"
            real.mkdir()
            link = root / "link"
            link.symlink_to(real, target_is_directory=True)
            with self.assertRaises(ValueError):
                fit.train(
                    _config(root, run_dir=link, steps=1, processed=processed, source=source),
                    model_factory=_factory, volumes=self.volumes, sampler=_FakeSampler(SEED),
                )

    # -- ablation stream / parameter isolation ------------------------------

    def test_two_arms_share_the_exact_episode_stream(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            processed = _make_processed(root)
            weights = _make_weights(root)
            source = {"weights": str(weights)}
            hashes = {}
            for arm in ("baseline", "pcm", "crr", "both"):
                summary = fit.train(
                    _config(root, run_dir=root / arm, steps=2, processed=processed,
                            source=source, arm=arm),
                    model_factory=_factory, volumes=self.volumes, sampler=_FakeSampler(SEED),
                )
                hashes[arm] = summary["episode_hash"]
            self.assertEqual(len(set(hashes.values())), 1)

    def test_encoder_updates_and_only_current_class_memory_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            processed = _make_processed(root)
            weights = _make_weights(root)
            created = {}

            def factory(config, device):
                model = _FakeModel(arm=config.arm, seed=config.seed)
                created["model"] = model
                created["before"] = {
                    key: value.detach().clone() for key, value in model.state_dict().items()
                }
                return model.to(device)

            fit.train(
                _config(root, run_dir=root / "run", steps=1, processed=processed,
                        source={"weights": str(weights)}, arm="both"),
                model_factory=factory, volumes=self.volumes,
                sampler=_FakeSampler(SEED, class_id=3),
            )
            model = created["model"]
            before = created["before"]
            self.assertFalse(torch.equal(model.encoder.conv.weight, before["encoder.conv.weight"]))
            self.assertTrue(model.bank_valid[2])
            self.assertFalse(bool(model.bank_valid[0]))
            self.assertFalse(bool(model.bank_valid[1]))
            self.assertFalse(bool(model.bank_valid[3]))
            for index in (0, 1, 3):
                torch.testing.assert_close(
                    model.bank[index], before["bank"][index], rtol=0, atol=0,
                )


# ---------------------------------------------------------------------------
# experimental recipe: actual tiny PMCRALPNet coverage
# ---------------------------------------------------------------------------

TINY_CHANNELS = 8
TINY_FEATURE_SIZE = (4, 4)


def _tiny_experimental_model(arm="both", channels=TINY_CHANNELS,
                             pcm_numerics=fit.EXPERIMENTAL_PCM_NUMERICS):
    """Actual PMCRALPNet over the 4x4 fake encoder; no COCO/SSL weights loaded."""
    from pmcr.reproduction.ablation_model import PMCRALPNet

    return PMCRALPNet(
        _FakeEncoder(channels), arm=arm, channels=channels,
        feature_size=TINY_FEATURE_SIZE, pcm_numerics=pcm_numerics,
        seed=SEED, shots=1,
    )


def _assert_value_equal(test, value, expected):
    if isinstance(value, torch.Tensor):
        torch.testing.assert_close(value, expected, rtol=0, atol=0)
    elif isinstance(value, dict):
        test.assertEqual(set(value), set(expected))
        for key in value:
            _assert_value_equal(test, value[key], expected[key])
    else:
        test.assertEqual(value, expected)


def _assert_state_dict_equal(test, left, right):
    test.assertEqual(set(left), set(right))
    for key in left:
        _assert_value_equal(test, left[key], right[key])


def _clone_optimizer_state(state):
    cloned = {"state": {}, "param_groups": []}
    for key, fields in state["state"].items():
        cloned["state"][key] = {
            field: (value.detach().clone() if isinstance(value, torch.Tensor)
                    else copy.deepcopy(value))
            for field, value in fields.items()
        }
    for group in state["param_groups"]:
        cloned["param_groups"].append(
            {key: (list(value) if isinstance(value, list) else value)
             for key, value in group.items()}
        )
    return cloned


def _assert_optimizer_state_equal(test, left, right):
    test.assertEqual(set(left["state"]), set(right["state"]))
    for key in left["state"]:
        test.assertEqual(set(left["state"][key]), set(right["state"][key]))
        for field, value in left["state"][key].items():
            _assert_value_equal(test, value, right["state"][key][field])
    test.assertEqual(left["param_groups"], right["param_groups"])


def _synthetic_experimental_step(controller):
    """Populate real head weights and SGD momentum without a PCM/CRR forward.

    This synthetic state fixture exists only for the resume/restore contract;
    the synthetic gradients make no claim about the raw-step geometry.
    """
    generator = torch.Generator().manual_seed(SEED + 1)
    episode = controller.sampler.sample()
    fingerprint = fit._episode_fingerprint(episode)
    controller.optimizer.zero_grad(set_to_none=True)
    for parameter in controller.model.parameters():
        parameter.grad = torch.randn(parameter.shape, generator=generator)
    controller.optimizer.step()
    controller.scheduler.step()
    controller.step += 1
    controller.episode_hash = fit._roll_episode_hash(controller.episode_hash, fingerprint)


class ExperimentalRecipeTests(unittest.TestCase):
    """Focused actual-model coverage of the experimental recipe API."""

    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        torch.manual_seed(SEED)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def setUp(self):
        self.volumes = _FakeVolumes(20)

    def _controller(self, config, *, model=None, sampler=None):
        return fit.PMCRController(
            config, model=model or _tiny_experimental_model(
                arm=config.arm, pcm_numerics=config.pcm_numerics),
            volumes=self.volumes, sampler=sampler or _FakeSampler(SEED, class_id=1),
        )

    def _experimental_checkpoint(self, root):
        processed = _make_processed(root)
        weights = _make_weights(root)
        config = _config(root, run_dir=root / "source-run", steps=4, processed=processed,
                         source={"weights": str(weights)}, arm="both",
                         recipe=fit.EXPERIMENTAL_RECIPE)
        controller = self._controller(config)
        controller._initialize_source()
        _synthetic_experimental_step(controller)
        (root / "source-run").mkdir(parents=True, exist_ok=True)
        path = controller._snapshot(root / "source-run")
        return config, processed, weights, controller, path

    def test_config_recipe_validation_and_properties(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            processed = str(_make_processed(root))
            legacy = fit.PMCRConfig(processed=processed, run_dir=str(root / "legacy"),
                                    weights="coco.pth")
            self.assertEqual(legacy.recipe, fit.LEGACY_RECIPE)
            self.assertFalse(legacy.experimental)
            self.assertEqual(legacy.pcm_numerics, fit.PCM_NUMERICS)
            self.assertEqual(legacy.gradient_convention, fit.GRADIENT_CONVENTION)

            experimental = fit.PMCRConfig(processed=processed, run_dir=str(root / "exp"),
                                          weights="coco.pth",
                                          recipe=fit.EXPERIMENTAL_RECIPE)
            self.assertTrue(experimental.experimental)
            self.assertEqual(experimental.pcm_numerics, fit.EXPERIMENTAL_PCM_NUMERICS)
            self.assertEqual(experimental.gradient_convention,
                             fit.EXPERIMENTAL_GRADIENT_CONVENTION)

            with self.assertRaises(ValueError):
                fit.PMCRConfig(processed=processed, run_dir=str(root / "bad"),
                               weights="coco.pth", recipe="historical-rms-v2")

    def test_old_checkpoint_without_recipe_resumes_under_legacy_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            processed = _make_processed(root)
            weights = _make_weights(root)
            source = {"weights": str(weights)}
            legacy = self._controller(_config(root, run_dir=root / "legacy", steps=2,
                                              processed=processed, source=source))
            legacy._initialize_source()
            (root / "legacy").mkdir(parents=True, exist_ok=True)
            path = legacy._snapshot(root / "legacy")
            payload = fit.read_checkpoint(path)
            payload["config"] = dict(payload["config"])
            del payload["config"]["recipe"]
            old_path = root / "old-checkpoint.pt"
            torch.save(payload, old_path)

            resumed = self._controller(_config(root, run_dir=root / "new", steps=2,
                                               processed=processed, source=source,
                                               resume=str(old_path)))
            self.assertEqual(resumed._restore(old_path), 0)
            self.assertEqual(resumed.step, 0)

            with self.assertRaises(ValueError):
                experimental = self._controller(_config(
                    root, run_dir=root / "exp", steps=2, processed=processed,
                    source=source, resume=str(old_path),
                    recipe=fit.EXPERIMENTAL_RECIPE))
                experimental._restore(old_path)

    def test_fresh_initialization_scales_only_the_three_value_projections(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            processed = _make_processed(root)
            weights = _make_weights(root)
            config = _config(root, run_dir=root / "run", steps=2, processed=processed,
                             source={"weights": str(weights)}, arm="both",
                             recipe=fit.EXPERIMENTAL_RECIPE)
            controller = self._controller(config)
            model = controller.model
            self.assertTrue(model.pcm_enabled)
            self.assertTrue(model.crr_enabled)
            self.assertEqual(model.pcm.numerics, config.pcm_numerics)
            before = copy.deepcopy(model.state_dict())
            controller._initialize_source()
            after = model.state_dict()
            changed = set()
            for key, value in before.items():
                if isinstance(value, torch.Tensor):
                    if not torch.equal(after[key], value):
                        changed.add(key)
                else:
                    _assert_value_equal(self, after[key], value)
            self.assertEqual(changed, {"pcm.v_support.weight", "pcm.v_query.weight",
                                       "pcm.v_joint.weight"})
            for key, multiplier in (
                ("pcm.v_support.weight", 1.0 / math.sqrt(1024)),
                ("pcm.v_query.weight", 1.0 / math.sqrt(1024)),
                ("pcm.v_joint.weight", 1.0 / math.sqrt(32)),
            ):
                torch.testing.assert_close(after[key], before[key] * multiplier,
                                           rtol=0, atol=0)
            self.assertIsNotNone(controller.source)
            assert controller.source is not None
            self.assertEqual(controller.source["kind"], "coco-init")
            self.assertEqual(controller.source["global_step"], 0)

    def test_initialize_value_fanin_requires_experimental_numerics(self):
        from pmcr.reproduction.pcm import RealPCM

        rms = RealPCM(channels=TINY_CHANNELS, prototypes=16, numerics="rms_cosine")
        with self.assertRaises(ValueError):
            rms.initialize_value_fanin_(grid_tokens=1024)

        pcm = RealPCM(channels=TINY_CHANNELS, prototypes=16,
                      numerics=fit.EXPERIMENTAL_PCM_NUMERICS)
        before = {name: parameter.detach().clone()
                  for name, parameter in pcm.named_parameters()}
        metadata = pcm.initialize_value_fanin_(grid_tokens=1024)
        after = dict(pcm.named_parameters())
        changed = {name for name, parameter in after.items()
                   if not torch.equal(parameter, before[name])}
        self.assertEqual(changed, {"v_support.weight", "v_query.weight", "v_joint.weight"})
        self.assertEqual(metadata["policy"], "context-fanin-v1")
        self.assertEqual(metadata["grid_tokens"], 1024)
        self.assertEqual(metadata["joint_tokens"], 32)
        self.assertEqual(metadata["multipliers"], {
            "v_support.weight": 1.0 / math.sqrt(1024),
            "v_query.weight": 1.0 / math.sqrt(1024),
            "v_joint.weight": 1.0 / math.sqrt(32)})
        for name, multiplier in metadata["multipliers"].items():
            torch.testing.assert_close(after[name], before[name] * multiplier,
                                       rtol=0, atol=0)

    def test_ssl_init_restores_actual_shared_weights_then_value_fanin(self):
        from pmcr.reproduction.model import SSLALPNet

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            processed = _make_processed(root)
            torch.manual_seed(SEED + 7)
            ssl_model = SSLALPNet(_FakeEncoder(TINY_CHANNELS), channels=TINY_CHANNELS)
            for parameter in ssl_model.parameters():
                parameter.data.normal_()
            ssl_path = root / "ssl.pt"
            torch.save({
                "format": SSL_CHECKPOINT_FORMAT,
                "global_step": 5,
                "config": {"fold": 0, "setting": 1, "novel_class": None, "group": 0},
                "model": ssl_model.state_dict(),
                "split": fit._canonical_split(patient_split(self.volumes.patient_ids, 0)),
                "classes": {"train": [1, 4], "test": [2, 3]},
                "dataset_manifest_sha256": _sha256_file(processed / "manifest.json"),
                "coco_sha256": None,
            }, ssl_path)

            config = _config(root, run_dir=root / "run", steps=2, processed=processed,
                             source={"ssl_init": str(ssl_path)}, arm="both",
                             recipe=fit.EXPERIMENTAL_RECIPE)
            controller = self._controller(config)
            before = copy.deepcopy(controller.model.state_dict())
            controller._initialize_source()

            shared = {key: value for key, value in controller.model.state_dict().items()
                      if not key.startswith(("pcm.", "crr."))}
            self.assertEqual(set(shared), set(ssl_model.state_dict()))
            for key, value in ssl_model.state_dict().items():
                torch.testing.assert_close(shared[key], value, rtol=0, atol=0)
            for key, multiplier in (
                ("pcm.v_support.weight", 1.0 / math.sqrt(1024)),
                ("pcm.v_query.weight", 1.0 / math.sqrt(1024)),
                ("pcm.v_joint.weight", 1.0 / math.sqrt(32)),
            ):
                torch.testing.assert_close(controller.model.state_dict()[key],
                                           before[key] * multiplier, rtol=0, atol=0)
            self.assertIsNotNone(controller.source)
            assert controller.source is not None
            self.assertEqual(controller.source["kind"], "ssl-init")
            self.assertEqual(controller.source["global_step"], 5)

    def test_experimental_metadata_replaces_rms_claims_and_legacy_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            processed = _make_processed(root)
            weights = _make_weights(root)
            source = {"weights": str(weights)}
            parent = fit._parent_model_recipe()

            legacy = self._controller(_config(root, run_dir=root / "legacy", steps=2,
                                              processed=processed, source=source))
            legacy_recipe = legacy._model_recipe()
            self.assertEqual(legacy_recipe["version"], parent["version"])
            self.assertEqual(legacy_recipe["claim"], parent["claim"])
            self.assertEqual(legacy_recipe["pcm_numerics"], "rms_cosine")
            for key in ("value_initialization", "gradient_max_norm",
                        "maximum_relative_sgd_update", "gradient_convention"):
                self.assertNotIn(key, legacy_recipe)
            legacy_checkpoint = legacy._checkpoint_payload()
            self.assertEqual(legacy_checkpoint["pcm_numerics"], fit.PCM_NUMERICS)
            self.assertEqual(legacy_checkpoint["gradient_convention"],
                             fit.GRADIENT_CONVENTION)
            legacy_manifest = legacy._manifest_payload("running")
            self.assertEqual(legacy_manifest["pcm_numerics"], fit.PCM_NUMERICS)
            self.assertEqual(legacy_manifest["gradient_convention"],
                             fit.GRADIENT_CONVENTION)

            experimental = self._controller(_config(
                root, run_dir=root / "exp", steps=2, processed=processed, source=source,
                recipe=fit.EXPERIMENTAL_RECIPE))
            recipe = experimental._model_recipe()
            self.assertEqual(recipe["version"], fit.EXPERIMENTAL_RECIPE)
            self.assertEqual(recipe["claim"],
                             "experimental-stabilization-not-author-implementation")
            self.assertEqual(recipe["pcm_numerics"], fit.EXPERIMENTAL_PCM_NUMERICS)
            self.assertNotEqual(recipe["pcm_numerics"], "rms_cosine")
            self.assertEqual(recipe["gradient_convention"],
                             experimental.config.gradient_convention)
            self.assertEqual(recipe["gradient_max_norm"], 1.0)
            self.assertEqual(recipe["maximum_relative_sgd_update"], 0.1)
            self.assertEqual(recipe["value_initialization"], {
                "policy": "context-fanin-v1", "grid_tokens": 1024,
                "joint_tokens": 32, "fresh_only": True})
            self.assertNotIn("rms-sqrt-C", json.dumps(recipe, sort_keys=True))

            checkpoint = experimental._checkpoint_payload()
            self.assertEqual(checkpoint["pcm_numerics"], fit.EXPERIMENTAL_PCM_NUMERICS)
            self.assertEqual(checkpoint["gradient_convention"],
                             fit.EXPERIMENTAL_GRADIENT_CONVENTION)
            manifest = experimental._manifest_payload("running")
            self.assertEqual(manifest["pcm_numerics"], fit.EXPERIMENTAL_PCM_NUMERICS)
            self.assertEqual(manifest["gradient_convention"],
                             fit.EXPERIMENTAL_GRADIENT_CONVENTION)
            self.assertEqual(manifest["model_recipe"], recipe)
            self.assertNotIn("rms_cosine",
                             json.dumps(manifest["model_recipe"], sort_keys=True))

    def test_experimental_resume_restores_weights_and_momentum_without_rescale(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config, processed, weights, source_controller, path = self._experimental_checkpoint(root)
            payload = fit.read_checkpoint(path)
            self.assertTrue(payload["optimizer"]["state"])

            resumed = self._controller(_config(
                root, run_dir=root / "resumed", steps=config.steps, processed=processed,
                source={"weights": str(weights)}, arm="both", resume=str(path),
                recipe=fit.EXPERIMENTAL_RECIPE))
            self.assertEqual(resumed._restore(path), 1)
            _assert_state_dict_equal(self, resumed.model.state_dict(), payload["model"])
            _assert_optimizer_state_equal(self, resumed.optimizer.state_dict(),
                                          source_controller.optimizer.state_dict())
            self.assertEqual(resumed.scheduler.last_epoch, 1)
            self.assertEqual(resumed.episode_hash, payload["episode_hash"])
            self.assertEqual(resumed.source, payload["source"])
            # `_restore` must not re-run the fresh-only value fan-in init.
            torch.testing.assert_close(resumed.model.pcm.v_support.weight,
                                       payload["model"]["pcm.v_support.weight"],
                                       rtol=0, atol=0)
            torch.testing.assert_close(source_controller.model.pcm.v_support.weight,
                                       payload["model"]["pcm.v_support.weight"],
                                       rtol=0, atol=0)

    def test_full_scheduler_state_roundtrip_and_tamper_rejection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config, processed, weights, original, path = self._experimental_checkpoint(root)
            payload = fit.read_checkpoint(path)
            self.assertEqual(payload["scheduler"], original.scheduler.state_dict())
            resumed = self._controller(_config(
                root, run_dir=root / "scheduler-resume", steps=config.steps,
                processed=processed, source={"weights": str(weights)},
                resume=str(path), recipe=fit.EXPERIMENTAL_RECIPE))
            resumed._restore(path)
            self.assertEqual(resumed.scheduler.state_dict(), original.scheduler.state_dict())
            for case in ("missing", "epoch", "rate", "count"):
                with self.subTest(case=case):
                    bad = copy.deepcopy(payload)
                    if case == "missing":
                        del bad["scheduler"]
                    elif case == "epoch":
                        bad["scheduler"]["last_epoch"] += 1
                    elif case == "rate":
                        bad["scheduler"]["_last_lr"][0] *= 2
                    else:
                        bad["scheduler"]["_step_count"] = True
                    target = root / f"bad-scheduler-{case}.pt"
                    torch.save(bad, target)
                    controller = self._controller(_config(
                        root, run_dir=root / f"reject-scheduler-{case}", steps=config.steps,
                        processed=processed, source={"weights": str(weights)},
                        resume=str(target), recipe=fit.EXPERIMENTAL_RECIPE))
                    before = copy.deepcopy(controller.model.state_dict())
                    scheduler_before = copy.deepcopy(controller.scheduler.state_dict())
                    with self.assertRaises(ValueError):
                        controller._restore(target)
                    _assert_state_dict_equal(self, controller.model.state_dict(), before)
                    self.assertEqual(controller.scheduler.state_dict(), scheduler_before)
                    self.assertEqual(controller.step, 0)

    def test_experimental_resume_rejects_mismatches_before_mutating_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config, processed, weights, _, path = self._experimental_checkpoint(root)
            payload = fit.read_checkpoint(path)
            legacy_recipe = self._controller(_config(
                root, run_dir=root / "legacy-recipe", steps=config.steps,
                processed=processed,
                source={"weights": str(weights)}))._model_recipe()

            def tamper_recipe(original):
                tampered = dict(original)
                tampered["config"] = dict(original["config"])
                tampered["config"]["recipe"] = fit.LEGACY_RECIPE
                return tampered

            def tamper_numerics(original):
                tampered = dict(original)
                tampered["pcm_numerics"] = fit.PCM_NUMERICS
                return tampered

            def tamper_convention(original):
                tampered = dict(original)
                tampered["gradient_convention"] = fit.GRADIENT_CONVENTION
                return tampered

            def tamper_model_recipe(original):
                tampered = dict(original)
                tampered["model_recipe"] = legacy_recipe
                return tampered

            def tamper_init_metadata(original):
                tampered = dict(original)
                recipe = copy.deepcopy(original["model_recipe"])
                recipe["value_initialization"]["grid_tokens"] = 512
                tampered["model_recipe"] = recipe
                return tampered

            for name, tamper in (("recipe", tamper_recipe),
                                 ("pcm_numerics", tamper_numerics),
                                 ("gradient_convention", tamper_convention),
                                 ("model_recipe", tamper_model_recipe),
                                 ("init_metadata", tamper_init_metadata)):
                with self.subTest(name=name):
                    tampered_path = root / f"tampered-{name}.pt"
                    torch.save(tamper(payload), tampered_path)
                    resumed = self._controller(_config(
                        root, run_dir=root / f"changed-{name}", steps=config.steps,
                        processed=processed, source={"weights": str(weights)},
                        resume=str(tampered_path), recipe=fit.EXPERIMENTAL_RECIPE))
                    before_state = copy.deepcopy(resumed.model.state_dict())
                    before_optimizer = _clone_optimizer_state(resumed.optimizer.state_dict())
                    before_step = resumed.step
                    before_hash = resumed.episode_hash
                    before_epoch = resumed.scheduler.last_epoch
                    with self.assertRaises(ValueError):
                        resumed._restore(tampered_path)
                    _assert_state_dict_equal(self, resumed.model.state_dict(), before_state)
                    _assert_optimizer_state_equal(self, resumed.optimizer.state_dict(),
                                                  before_optimizer)
                    self.assertEqual(resumed.step, before_step)
                    self.assertEqual(resumed.episode_hash, before_hash)
                    self.assertEqual(resumed.scheduler.last_epoch, before_epoch)

    def test_actual_tiny_experimental_step_clips_and_updates_private_memory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            processed = _make_processed(root)
            weights = _make_weights(root)
            config = _config(root, run_dir=root / "run", steps=2, processed=processed,
                             source={"weights": str(weights)}, arm="both",
                             recipe=fit.EXPERIMENTAL_RECIPE)
            controller = self._controller(config)
            controller._initialize_source()
            rng_before = controller.model.crr._generator.get_state().clone()

            first = controller.train_step()
            second = controller.train_step()

            self.assertEqual(controller.step, 2)
            for record in (first, second):
                for key in ("total", "segmentation", "pcm", "dice", "grad_norm"):
                    self.assertTrue(math.isfinite(record[key]), key)
                clipping = record["optimization"]["clipping"]
                self.assertTrue(math.isfinite(clipping["raw_norm"]))
                self.assertGreater(clipping["raw_norm"], 0.0)
                self.assertTrue(record["optimization"]["proposed_sgd"]["passed"])
                self.assertLessEqual(
                    record["optimization"]["proposed_sgd"]["groups"]["all"]["relative_update"],
                    0.1)
            self.assertFalse(torch.equal(controller.model.crr._generator.get_state(),
                                         rng_before))
            self.assertTrue(controller.model.crr.valid[0].all())
            self.assertFalse(controller.model.crr.valid[1:].any())
            self.assertGreater(controller.model.crr.memory[0].abs().sum().item(), 0.0)
            self.assertTrue(all(torch.isfinite(parameter).all()
                                for parameter in controller.model.parameters()))
            self.assertEqual(first["bank_class_id"], 0)

    def test_guard_failure_blocks_optimizer_memory_scheduler_and_hash_updates(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            processed = _make_processed(root)
            weights = _make_weights(root)
            config = _config(root, run_dir=root / "run", steps=2, processed=processed,
                             source={"weights": str(weights)}, arm="both",
                             recipe=fit.EXPERIMENTAL_RECIPE)
            controller = self._controller(config)
            controller._initialize_source()
            before_parameters = {name: parameter.detach().clone()
                                 for name, parameter in controller.model.named_parameters()}
            before_optimizer = _clone_optimizer_state(controller.optimizer.state_dict())
            before_memory = controller.model.crr.memory.detach().clone()
            before_valid = controller.model.crr.valid.detach().clone()
            before_step = controller.step
            before_hash = controller.episode_hash
            before_epoch = controller.scheduler.last_epoch

            def failing_guard(*args, **kwargs):
                raise RuntimeError("synthetic guard failure")

            with self.assertRaises(RuntimeError), \
                 mock.patch("pmcr.reproduction.optimization.guard_sgd_step",
                            side_effect=failing_guard), \
                 mock.patch.object(controller.optimizer, "step",
                                   wraps=controller.optimizer.step) as step_spy, \
                 mock.patch.object(controller.scheduler, "step",
                                   wraps=controller.scheduler.step) as scheduler_spy, \
                 mock.patch.object(controller.model, "update_memory",
                                   wraps=controller.model.update_memory) as memory_spy:
                controller.train_step()

            self.assertEqual(step_spy.call_count, 0)
            self.assertEqual(scheduler_spy.call_count, 0)
            self.assertEqual(memory_spy.call_count, 0)
            self.assertEqual(controller.step, before_step)
            self.assertEqual(controller.episode_hash, before_hash)
            self.assertEqual(controller.scheduler.last_epoch, before_epoch)
            # The forward pass may legitimately update normalization running
            # buffers before the failure, so only parameters/memory are asserted.
            for name, parameter in controller.model.named_parameters():
                torch.testing.assert_close(parameter, before_parameters[name],
                                           rtol=0, atol=0)
            torch.testing.assert_close(controller.model.crr.memory, before_memory,
                                       rtol=0, atol=0)
            torch.testing.assert_close(controller.model.crr.valid, before_valid,
                                       rtol=0, atol=0)
            _assert_optimizer_state_equal(self, controller.optimizer.state_dict(),
                                          before_optimizer)


if __name__ == "__main__":
    unittest.main()
