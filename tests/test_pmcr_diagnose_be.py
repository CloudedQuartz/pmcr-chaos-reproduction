"""Pure CPU unit tests for the native weighted-BE decomposition diagnostic.

Uses analytic tensors plus a tiny synthetic ``RealPCM`` on CPU: no CNN, no real
CHAOS data, no optimizer, no ``backward`` and no parameter writes.  Run from the
repo root::

    .venv-xpu212/bin/python -m unittest discover -s tests \
        -p 'test_pmcr_diagnose_be.py'
"""

import math
import unittest
from typing import Any, cast
from unittest import mock

import torch
from torch import nn

from pmcr.reproduction.diagnose import _method_capture
from pmcr.reproduction.diagnose_be import (
    build_be_components,
    capture_live_sinkhorn,
    decomposition_summary,
)
from pmcr.reproduction.diagnose_history import _scan_report
from pmcr.reproduction.pcm import RealPCM


def _tiny_pcm_run():
    """Run one tiny real PCM shot under both capture contexts on CPU."""
    torch.manual_seed(3)
    pcm = RealPCM(channels=4, prototypes=2, numerics="rms_cosine",
                  epsilon=0.5, sinkhorn_iterations=60, tolerance=1e-2)
    support = torch.randn(1, 4, 5, 6, requires_grad=True)
    query = torch.randn(1, 4, 5, 6, requires_grad=True)
    masks = torch.zeros(1, 5, 6)
    masks[0, 1:4, 2:5] = 1.0
    with _method_capture(pcm) as basis, capture_live_sinkhorn(pcm) as live:
        result = pcm(support, query, masks)
    outputs = {"support_features": support, "query_features": query,
               "loss_be": result["loss_be"]}
    return pcm, outputs, masks, basis, live, result


class _SinkhornProbe(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.tensor([0.75]))

    def _sinkhorn(self, cost, row_marginal, col_marginal):
        return torch.sigmoid(self.weight[0] * cost) * 0.25


class CaptureLiveSinkhornTests(unittest.TestCase):
    def test_captures_live_tensors_and_restores_instance_method(self):
        probe = _SinkhornProbe()
        cost = 1.0 - 2.0 * probe.weight[0]
        with capture_live_sinkhorn(probe) as live:
            returned = probe._sinkhorn(cost, None, None)

        self.assertIs(live["cost"], cost)
        self.assertIs(live["transport"], returned)
        self.assertEqual(live["calls"], 1)
        self.assertTrue(returned.requires_grad)
        self.assertIsNotNone(returned.grad_fn)
        gradient = torch.autograd.grad(returned, [probe.weight], retain_graph=True)[0]
        self.assertGreater(float(gradient.abs().sum()), 0.0)
        self.assertNotIn("_sinkhorn", probe.__dict__)
        self.assertTrue(callable(probe._sinkhorn))

    def test_nests_inside_an_outer_instance_wrapper(self):
        probe = _SinkhornProbe()
        cost = 1.0 - probe.weight[0]
        original = probe._sinkhorn
        seen: list[torch.Tensor] = []

        def outer(c, row_marginal, col_marginal):
            result = original(c, row_marginal, col_marginal)
            seen.append(result)
            return result

        with mock.patch.object(probe, "_sinkhorn", outer):
            with capture_live_sinkhorn(probe) as live:
                probe._sinkhorn(cost, None, None)
            self.assertIs(probe._sinkhorn, outer)
        self.assertNotIn("_sinkhorn", probe.__dict__)
        self.assertEqual(live["calls"], 1)
        self.assertIs(live["transport"], seen[0])

    def test_multiple_calls_are_rejected_and_method_restored(self):
        probe = _SinkhornProbe()
        cost = 0.0 * probe.weight[0] + 1.0
        stores: list[dict[str, Any]] = []
        with (
            self.assertRaisesRegex(RuntimeError, "exactly one"),
            capture_live_sinkhorn(probe) as live,
        ):
            stores.append(live)
            probe._sinkhorn(cost, None, None)
            probe._sinkhorn(cost, None, None)
        self.assertEqual(stores[0]["calls"], 2)
        self.assertNotIn("_sinkhorn", probe.__dict__)

    def test_zero_calls_are_rejected_and_method_restored(self):
        probe = _SinkhornProbe()
        stores: list[dict[str, Any]] = []
        with (
            self.assertRaisesRegex(RuntimeError, "exactly one"),
            capture_live_sinkhorn(probe) as live,
        ):
            stores.append(live)
        self.assertEqual(stores[0]["calls"], 0)
        self.assertNotIn("_sinkhorn", probe.__dict__)

    def test_body_error_restores_instance_method(self):
        probe = _SinkhornProbe()
        stores: list[dict[str, Any]] = []
        with (
            self.assertRaisesRegex(ValueError, "boom"),
            capture_live_sinkhorn(probe) as live,
        ):
            stores.append(live)
            raise ValueError("boom")
        self.assertEqual(stores[0]["calls"], 0)
        self.assertNotIn("_sinkhorn", probe.__dict__)
        self.assertTrue(callable(probe._sinkhorn))


class BuildBeComponentsTests(unittest.TestCase):
    def test_components_match_native_and_keep_live_gradients(self):
        pcm, outputs, masks, basis, live, result = _tiny_pcm_run()
        components, geometry = build_be_components(pcm, outputs, masks, basis, live)

        total = components["reference"] + components["coupled"] + components["cross"]
        self.assertTrue(torch.allclose(total.detach(), 0.5 * result["loss_be"].detach(),
                                       atol=1e-4, rtol=1e-5))
        for name, value in components.items():
            self.assertTrue(value.requires_grad, name)
            self.assertIsNotNone(value.grad_fn, name)
        self.assertTrue(live["cost"].requires_grad)
        self.assertTrue(live["transport"].requires_grad)
        self.assertIsNotNone(live["transport"].grad_fn)

        transport_grad = torch.autograd.grad(
            live["transport"].sum(), [pcm.k_support.weight], retain_graph=True)[0]
        self.assertGreater(float(transport_grad.abs().sum()), 0.0)
        cross_grad = torch.autograd.grad(
            components["cross"], [pcm.q_joint.weight], retain_graph=True)[0]
        self.assertGreater(float(cross_grad.abs().sum()), 0.0)

        self.assertEqual(geometry["effective_rank"],
                         int(result["diagnostics"]["effective_s"][0]))
        self.assertAlmostEqual(geometry["transport_mass"], 1.0, delta=0.05)
        for value in geometry.values():
            self.assertIsInstance(value, (float, int))

        native_grad = torch.autograd.grad(0.5 * result["loss_be"],
                                          [pcm.v_joint.weight], retain_graph=True)[0]
        self.assertIsNotNone(native_grad)
        self.assertTrue(all(parameter.grad is None for parameter in pcm.parameters()))

    def test_component_sum_mismatch_is_rejected(self):
        pcm, outputs, masks, basis, live, _ = _tiny_pcm_run()
        tampered = {**live, "transport": live["transport"] * 1.25}
        with self.assertRaisesRegex(RuntimeError, "native weighted BE"):
            build_be_components(pcm, outputs, masks, basis, tampered)

    def test_non_finite_live_cost_is_rejected(self):
        pcm, outputs, masks, basis, live, _ = _tiny_pcm_run()
        bad_cost = live["cost"].clone()
        with torch.no_grad():
            bad_cost.fill_(float("nan"))
        with self.assertRaisesRegex(RuntimeError, "non-finite"):
            build_be_components(pcm, outputs, masks, basis, {**live, "cost": bad_cost})

    def test_multi_shot_features_are_rejected(self):
        pcm, outputs, masks, basis, live, _ = _tiny_pcm_run()
        repeated = {**outputs,
                    "support_features": outputs["support_features"].repeat(2, 1, 1, 1)}
        with self.assertRaisesRegex(ValueError, "one-shot"):
            build_be_components(pcm, repeated, masks, basis, live)


class DecompositionSummaryTests(unittest.TestCase):
    def test_signed_projection_fractions_and_direction_additivity(self):
        parameter = nn.Parameter(torch.tensor([1.0, 2.0]))
        reference = 3.0 * parameter[0]
        coupled = parameter[1]
        cross = 0.0 * parameter[0]
        native = reference + coupled + cross
        report = decomposition_summary(
            {"reference": reference, "coupled": coupled, "cross": cross},
            native,
            {"foreground": parameter[0] - parameter[1], "background": None},
            [("p", parameter)],
        )

        self.assertAlmostEqual(report["native"]["norm"], math.sqrt(10.0))
        self.assertEqual(report["components"]["cross"]["norm"], 0.0)
        self.assertAlmostEqual(
            report["components"]["reference"]["signed_projection_fraction"], 0.9)
        self.assertAlmostEqual(report["components"]["coupled"]["signed_projection_fraction"], 0.1)
        self.assertAlmostEqual(report["components"]["reference"]["cosine_with_native"],
                               3.0 / math.sqrt(10.0))
        self.assertAlmostEqual(report["components"]["reference"]["direction"]["foreground"], -3.0)
        self.assertAlmostEqual(report["components"]["coupled"]["direction"]["foreground"], 1.0)
        self.assertAlmostEqual(report["native"]["direction"]["foreground"], -2.0)
        self.assertIsNone(report["native"]["direction"]["background"])
        self.assertTrue(report["checks"]["gradient_additivity"]["ok"])
        self.assertTrue(report["checks"]["scalar_additivity"]["ok"])
        self.assertTrue(report["checks"]["directional_additivity"]["foreground"]["ok"])
        self.assertIsNone(parameter.grad)
        self.assertEqual(_scan_report(report)["tensors"], [])
        self.assertEqual(_scan_report(report)["non_finite"], [])

    def test_strong_cancellation_reports_residual_and_keeps_graph(self):
        parameter = nn.Parameter(torch.tensor([2.0, -1.0]))
        positive = parameter[0] ** 2
        negative = -(parameter[0] ** 2)
        zero = 0.0 * parameter[1]
        native = positive + negative + zero
        report = decomposition_summary(
            {"reference": positive, "coupled": negative, "cross": zero},
            native, {"foreground": None}, [("p", parameter)],
        )

        cancellation = report["cancellation"]
        self.assertAlmostEqual(cancellation["component_norm_sum"], 8.0)
        self.assertAlmostEqual(cancellation["max_component_norm"], 4.0)
        self.assertEqual(cancellation["residual_native_norm"], 0.0)
        self.assertEqual(cancellation["residual_over_component_sum"], 0.0)
        self.assertEqual(cancellation["residual_over_max_component"], 0.0)
        self.assertIsNone(report["components"]["reference"]["cosine_with_native"])
        self.assertTrue(report["checks"]["gradient_additivity"]["ok"])
        retained = torch.autograd.grad(native, [parameter])[0]
        self.assertTrue(torch.equal(retained, torch.zeros(2)))

    def test_unused_parameter_is_zero_and_grads_stay_unset(self):
        used = nn.Parameter(torch.tensor([0.5]))
        unused = nn.Parameter(torch.tensor([3.0]))
        native = 2.0 * used[0]
        report = decomposition_summary(
            {"reference": native, "coupled": 0.0 * used[0], "cross": 0.0 * used[0]},
            native, {}, [("used", used), ("unused", unused)],
        )

        self.assertEqual(report["native"]["norm"], 2.0)
        self.assertEqual(report["components"]["reference"]["norm"], 2.0)
        self.assertTrue(report["checks"]["gradient_additivity"]["ok"])
        self.assertIsNone(used.grad)
        self.assertIsNone(unused.grad)

    def test_named_groups_reduce_by_prefix_and_exact_name(self):
        left = nn.Parameter(torch.tensor([1.0]))
        right = nn.Parameter(torch.tensor([2.0]))
        native = left[0] + 2.0 * right[0]
        report = decomposition_summary(
            {"reference": 2.0 * left[0], "coupled": 2.0 * right[0], "cross": -left[0]},
            native,
            {"foreground": left[0] - right[0]},
            [("block.left", left), ("head.right", right)],
            groups={"block": "block", "head": ["head.right"]},
        )

        block = report["groups"]["block"]
        self.assertEqual(block["n_parameters"], 1)
        self.assertAlmostEqual(block["native"]["norm"], 1.0)
        self.assertAlmostEqual(block["components"]["reference"]["norm"], 2.0)
        self.assertAlmostEqual(block["components"]["coupled"]["norm"], 0.0)
        self.assertAlmostEqual(block["components"]["reference"]["direction"]["foreground"], -2.0)
        self.assertAlmostEqual(block["native"]["direction"]["foreground"], -1.0)
        self.assertAlmostEqual(report["groups"]["head"]["native"]["norm"], 2.0)
        self.assertAlmostEqual(report["groups"]["head"]["components"]["coupled"]["norm"], 2.0)
        self.assertTrue(report["groups"]["head"]["checks"]["gradient_additivity"]["ok"])

    def test_real_tiny_pcm_report_and_retained_graph(self):
        pcm, outputs, masks, basis, live, _result = _tiny_pcm_run()
        components, _geometry = build_be_components(pcm, outputs, masks, basis, live)
        parameters = list(pcm.parameters())
        before = [parameter.detach().clone() for parameter in parameters]
        report = decomposition_summary(
            components, 0.5 * outputs["loss_be"],
            {"foreground": (pcm.q_joint.weight ** 2).sum(), "background": None},
            list(pcm.named_parameters()), groups={"joint": "q_joint"},
        )

        self.assertGreater(report["native"]["norm"], 0.0)
        self.assertTrue(report["checks"]["gradient_additivity"]["ok"])
        self.assertTrue(report["checks"]["scalar_additivity"]["ok"])
        self.assertTrue(report["checks"]["directional_additivity"]["foreground"]["ok"])
        self.assertTrue(report["groups"]["joint"]["checks"]["gradient_additivity"]["ok"])
        self.assertEqual(_scan_report(report)["tensors"], [])
        for parameter, value in zip(parameters, before, strict=True):
            self.assertTrue(torch.equal(parameter.detach(), value))
            self.assertIsNone(parameter.grad)
        native_grad = torch.autograd.grad(0.5 * outputs["loss_be"], [pcm.v_joint.weight])[0]
        self.assertIsNotNone(native_grad)

    def test_inactive_native_be_is_out_of_scope(self):
        parameter = nn.Parameter(torch.tensor([1.0]))
        components: dict[str, Any] = {
            "reference": 0.0 * parameter[0],
            "coupled": 0.0 * parameter[0],
            "cross": 0.0 * parameter[0],
        }
        for native in (None, torch.zeros(())):
            with (
                self.subTest(native=native),
                self.assertRaisesRegex(ValueError, "active weighted native BE"),
            ):
                decomposition_summary(components, cast(torch.Tensor, native),
                                      {}, [("p", parameter)])

    def test_non_finite_component_and_margin_are_rejected(self):
        parameter = nn.Parameter(torch.tensor([1.0]))
        native = 1.0 * parameter[0]
        zeros = 0.0 * parameter[0]
        with self.assertRaisesRegex(RuntimeError, "non-finite component"):
            decomposition_summary(
                {"reference": parameter[0] * float("nan"), "coupled": zeros, "cross": zeros},
                native, {}, [("p", parameter)],
            )
        with self.assertRaisesRegex(RuntimeError, "non-finite margin"):
            decomposition_summary(
                {"reference": native, "coupled": zeros, "cross": zeros},
                native, {"foreground": parameter[0] * float("nan")}, [("p", parameter)],
            )

    def test_scalar_and_gradient_additivity_violations_are_rejected(self):
        parameter = nn.Parameter(torch.tensor([1.0, 2.0]))
        reference = 3.0 * parameter[0]
        coupled = parameter[1]
        cross = 0.0 * parameter[0]
        with self.assertRaisesRegex(RuntimeError, "scalar_additivity"):
            decomposition_summary(
                {"reference": reference, "coupled": coupled, "cross": cross},
                reference + coupled + cross + 1.0, {}, [("p", parameter)],
            )
        with self.assertRaisesRegex(RuntimeError, "gradient_additivity"):
            decomposition_summary(
                {"reference": 25.0 * parameter[0] ** 0,
                 "coupled": 0.0 * parameter[0], "cross": 0.0 * parameter[0]},
                (3.0 * parameter[0] + parameter[1]) ** 2, {}, [("p", parameter)],
            )


if __name__ == "__main__":
    unittest.main()
