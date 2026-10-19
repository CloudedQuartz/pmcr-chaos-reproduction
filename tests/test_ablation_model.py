"""Integration checks for real PMCR's four switch configurations."""
import copy
import unittest

import torch
from torch import nn
from torch.nn import functional as F

from pmcr.reproduction.ablation_model import ARMS, PMCRALPNet
from pmcr.reproduction.losses import ablation_loss
from pmcr.reproduction.model import SSLALPNet


class SmallEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 8, 3, padding=1)

    def forward(self, images):
        return F.adaptive_avg_pool2d(self.conv(images), (4, 4))


class AblationModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def setUp(self):
        torch.manual_seed(31)
        self.support = torch.randn(1, 3, 32, 32)
        self.query = torch.randn(1, 3, 32, 32)
        self.mask = torch.zeros(1, 32, 32)
        self.mask[:, 8:24, 8:24] = 1
        self.target = torch.zeros(1, 32, 32, dtype=torch.long)
        self.target[:, 10:26, 6:22] = 1
        self.ssl = SSLALPNet(SmallEncoder(), channels=8)
        self.ssl_state = copy.deepcopy(self.ssl.state_dict())

    def make_model(self, arm):
        torch.manual_seed(42)
        model = PMCRALPNet(SmallEncoder(), channels=8, feature_size=(4, 4),
                          arm=arm, pcm_numerics="rms_cosine")
        model.load_ssl_state_dict(self.ssl_state)
        return model

    def test_baseline_exactly_preserves_shared_classifier(self):
        for training in (True, False):
            original = self.ssl.train(training)
            model = self.make_model("baseline").train(training)
            expected = original(self.support, self.mask, self.query, compute_alignment=False)
            actual = model(self.support, self.mask, self.query, bank_class_id=0)
            torch.testing.assert_close(actual["logits"], expected["logits"], rtol=0, atol=0)
            self.assertIsNone(actual["alignment_loss"])

    def test_four_arms_have_same_seeded_initial_weights(self):
        models = [self.make_model(arm) for arm in ARMS]
        reference = models[0].state_dict()
        for model in models[1:]:
            for key, tensor in reference.items():
                if isinstance(tensor, torch.Tensor):
                    torch.testing.assert_close(tensor, model.state_dict()[key], rtol=0, atol=0)
        for model in models:
            self.assertTrue(all(p.requires_grad for p in model.encoder.parameters()))
            self.assertEqual(any(p.requires_grad for p in model.pcm.parameters()), model.pcm_enabled)
            self.assertEqual(any(p.requires_grad for p in model.crr.parameters()), model.crr_enabled)

    def test_all_arms_train_encoder_and_class_memory_is_explicit(self):
        for arm in ARMS:
            with self.subTest(arm=arm):
                model = self.make_model(arm).train()
                memory_before = model.crr.memory.clone()
                outputs = model(self.support, self.mask, self.query, bank_class_id=0)
                torch.testing.assert_close(model.crr.memory, memory_before, rtol=0, atol=0)
                losses = ablation_loss(outputs, self.target, pcm_enabled=model.pcm_enabled)
                losses["total"].backward()
                gradients = [p.grad for p in model.encoder.parameters() if p.grad is not None]
                self.assertTrue(gradients)
                self.assertTrue(all(bool(torch.isfinite(g).all()) for g in gradients))
                self.assertGreater(sum(float(g.abs().sum()) for g in gradients), 0)
                if model.pcm_enabled:
                    self.assertGreater(float(losses["pcm"]), 0)
                else:
                    self.assertEqual(float(losses["pcm"]), 0)
                model.update_memory(0, outputs)
                if model.crr_enabled:
                    self.assertTrue(bool(model.crr.valid[0].any()))
                    self.assertFalse(bool(model.crr.valid[1:].any()))
                else:
                    self.assertFalse(bool(model.crr.valid.any()))

    def test_evaluation_never_runs_pcm_or_mutates_bank(self):
        model = self.make_model("both").train()
        outputs = model(self.support, self.mask, self.query, bank_class_id=0)
        model.update_memory(0, outputs)
        model.eval()
        before = copy.deepcopy(model.state_dict())
        with torch.no_grad():
            result = model(self.support, self.mask, self.query, bank_class_id=1)
        self.assertEqual(float(result["loss_be"]), 0)
        self.assertNotIn("pcm_diagnostics", result)
        for key, value in before.items():
            if isinstance(value, torch.Tensor):
                torch.testing.assert_close(value, model.state_dict()[key], rtol=0, atol=0)
        with self.assertRaises(RuntimeError):
            model.update_memory(1, result)

    def test_full_model_supports_multiple_shots_with_explicit_capacity(self):
        model = PMCRALPNet(SmallEncoder(), channels=8, feature_size=(4, 4), shots=2)
        model.load_ssl_state_dict(self.ssl_state)
        outputs = model(self.support.repeat(2, 1, 1, 1), self.mask.repeat(2, 1, 1),
                        self.query, bank_class_id=0)
        self.assertEqual(outputs["logits"].shape, (1, 2, 32, 32))
        self.assertEqual(outputs["pcm_diagnostics"]["num_shots"], 2)
        self.assertGreater(len(outputs["centroids"]), 0)
        ablation_loss(outputs, self.target, pcm_enabled=True, dice_enabled=True)["total"].backward()
        self.assertGreater(sum(float(parameter.grad.abs().sum())
                               for parameter in model.encoder.parameters()
                               if parameter.grad is not None), 0)

    def test_strict_ssl_and_configured_shot_contract(self):
        model = self.make_model("both")
        damaged = dict(self.ssl_state)
        damaged.pop(next(iter(damaged)))
        with self.assertRaises(ValueError):
            model.load_ssl_state_dict(damaged)
        with self.assertRaises(ValueError):
            model(self.support.repeat(3, 1, 1, 1), self.mask.repeat(3, 1, 1),
                  self.query, bank_class_id=0)
        with self.assertRaises(ValueError):
            model(self.support, self.mask, self.query)


if __name__ == "__main__":
    unittest.main()
