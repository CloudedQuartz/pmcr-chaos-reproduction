"""Exact scheduler validation must follow actual StepLR recurrence, not pow()."""
import copy
import math
import unittest
from types import SimpleNamespace
from typing import Any

import torch

from pmcr.reproduction.fit import PMCRController


class SchedulerRoundingTests(unittest.TestCase):
    def state_after(self, steps):
        parameter = torch.nn.Parameter(torch.ones(1, device='cpu'))
        optimizer = torch.optim.SGD([parameter], lr=.001, momentum=.9,
                                    weight_decay=.0005, foreach=False)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1000, gamma=.95)
        for _ in range(steps):
            optimizer.step()  # No gradients: synthetic scheduler progress, not model training.
            scheduler.step()
        payload = {'scheduler': copy.deepcopy(scheduler.state_dict()),
                   'scheduler_last_epoch': steps, 'global_step': steps,
                   'optimizer': optimizer.state_dict()}
        owner: Any = SimpleNamespace(optimizer=optimizer, scheduler=scheduler)
        return owner, payload

    def test_actual_recursive_rates_remain_valid_after_six_and_eight_decays(self):
        for steps in (6000, 8000):
            with self.subTest(steps=steps):
                owner, payload = self.state_after(steps)
                actual = payload['optimizer']['param_groups'][0]['lr']
                self.assertNotEqual(actual, .001*.95**(steps//1000))
                PMCRController._validate_experimental_scheduler(owner, payload)

    def test_one_ulp_coordinated_rate_tamper_still_rejected(self):
        owner, payload = self.state_after(6000)
        wrong = math.nextafter(payload['scheduler']['_last_lr'][0], math.inf)
        payload['scheduler']['_last_lr'][0] = wrong
        payload['optimizer']['param_groups'][0]['lr'] = wrong
        with self.assertRaisesRegex(ValueError, 'SGD policy differs'):
            PMCRController._validate_experimental_scheduler(owner, payload)


if __name__ == '__main__':
    unittest.main()
