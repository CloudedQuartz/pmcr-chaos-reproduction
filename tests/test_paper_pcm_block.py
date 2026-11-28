"""CPU-only tests for the residual-block column policy.

The frozen residual-block prototype is the numerical reference.  Production
must reproduce its stage/block/unit counts, full-size float32 plan, and VJPs
through the real ``_solve_transport`` wrapper.  The historical single-column
policy must stay exact against the archived module.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import sys
import unittest
from pathlib import Path
from unittest import mock

import torch

from pmcr.reproduction.paper_pcm import (
    PaperPCM,
    PaperPCMConfig,
    _ColumnBlockRefusal,
)

REPO = Path(__file__).resolve().parents[1]
PROTOTYPE = REPO / "runs/pmcr-residual-block-prototype-v2.py"
PROTOTYPE_SHA = "1571deebcf6f3a4e9cabd96194a5fc547c740bd6b6f7dd03c18ab417dd9cb77c"
ARCHIVE = (REPO / "runs/pmcr-column-sources-v5/files/pmcr/reproduction"
           / "paper_pcm.py")
FIXTURES = (
    ("v5", 699, 6, 0.0008600512064318305, 0.000860057189129293),
    ("v4", 1655, 20, 7.934997711522688e-06, 7.93760409578681e-06),
    ("v3", 799, 6, 8.804155169742176e-05, 8.800183422863483e-05),
    ("v1", 1190, 10, 0.0006568365696214876, 0.0006568604148924351),
)
SINGLE_FIXTURES = (
    ("v4", 1655, 20),
    ("v3", 799, 6),
    ("v1", 1628, 7),
)
_PROTOTYPE = None


def load_module(name: str, path: Path):
    """Load a standalone module with a registered name (dataclass-safe)."""
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def frozen_prototype():
    global _PROTOTYPE
    if _PROTOTYPE is None:
        digest = hashlib.sha256(PROTOTYPE.read_bytes()).hexdigest()
        if digest != PROTOTYPE_SHA:
            raise AssertionError(f"frozen prototype SHA mismatch: {digest}")
        _PROTOTYPE = load_module(
            "_pmcr_residual_block_prototype_v2", PROTOTYPE)
    return _PROTOTYPE


def config(**overrides):
    values = {
        "channels": 4,
        "prototypes": 2,
        "mu": 0.1,
        "iterations": 10000,
        "tolerance": 1e-3,
        "transport_backend": "cpu64",
        "adaptive_sinkhorn": True,
        "sinkhorn_check_interval": 25,
        "log_floor": None,
        "transport_convention": "standard_convex",
        "kernel_shift": "row",
        "epsilon_scaling": True,
        "column_preconditioner": True,
        "column_policy": "residual-block-per-check",
    }
    values.update(overrides)
    return PaperPCMConfig(**values)


def single_config(**overrides):
    values = {"column_policy": "single-column-once"}
    values.update(overrides)
    return config(**values)


def fixture_path(tag: str) -> Path:
    return (REPO / f"runs/pmcr-scale-invariant-f0-n2-s1-1000-{tag}"
            / "transport-failure-inputs.json")


def load_fixture(tag: str):
    data = json.loads(fixture_path(tag).read_text())
    leaves = tuple(
        torch.tensor(data[name], dtype=torch.float32).requires_grad_()
        for name in ("cost", "log_u", "log_v"))
    return data, leaves


def block_events(residuals: dict) -> list[dict]:
    return [event for event in residuals["column_preconditioner_events"]
            if event.get("root_units") == 53]


class CPUOnlyTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(mock.patch.object(
            torch.xpu, "is_available", return_value=False))
        self.enterContext(mock.patch.object(
            torch.cuda, "is_available", return_value=False))


class ConfigTests(CPUOnlyTests):
    def test_policy_is_last_and_defaults_to_single(self):
        fields = list(PaperPCMConfig.__dataclass_fields__)
        self.assertEqual(fields[-1], "column_policy")
        self.assertEqual(PaperPCMConfig().column_policy, "single-column-once")

    def test_bad_policy_rejected(self):
        with self.assertRaisesRegex(ValueError, "column_policy"):
            config(column_policy="block-every-stage")

    def test_residual_policy_requires_column_mode(self):
        with self.assertRaisesRegex(ValueError, "column_preconditioner=True"):
            PaperPCMConfig(column_policy="residual-block-per-check")
        self.assertTrue(config().column_preconditioner)


class WrapperParityTests(CPUOnlyTests):
    def test_all_fixtures_match_frozen_prototype(self):
        prototype = frozen_prototype()
        for tag, units, blocks, mass, cast in FIXTURES:
            with self.subTest(tag=tag):
                data, leaves = load_fixture(tag)
                proto_leaves = tuple(
                    leaf.detach().double().requires_grad_()
                    for leaf in leaves)
                proto_kernel = prototype.H.MODEL._kernel_logits(proto_leaves[0])
                solution = prototype.solve(
                    proto_kernel, proto_leaves[1], proto_leaves[2],
                    tol=1e-3, dtype=torch.float32)
                self.assertTrue(solution["success"])
                self.assertEqual(solution["total_units"], units)
                self.assertEqual(len(solution["blocks"]), blocks)

                model = PaperPCM(config(mu=data.get("mu", 0.1)))
                residuals: dict = {}
                with mock.patch.object(
                        model, "_solve_transport_impl",
                        side_effect=AssertionError("old staged path used")):
                    transport, log_l1, floor_active = model._solve_transport(
                        *leaves, check_log=True, residuals=residuals)
                self.assertFalse(floor_active)
                self.assertEqual(transport.dtype, torch.float32)
                self.assertEqual(tuple(transport.shape), (16, 16))
                self.assertEqual(residuals["iterations_used"], units)
                events = block_events(residuals)
                self.assertEqual(len(events), blocks)
                self.assertEqual(
                    residuals["iterations_used"],
                    sum(stage["rounds"]
                        for stage in residuals["homotopy_stages"])
                    + sum(event["row_elim_units"] + event["root_units"]
                          for event in events))
                self.assertAlmostEqual(residuals["mass_l1"], mass, places=12)
                self.assertAlmostEqual(
                    residuals["column_preconditioner_cast_mass_l1"],
                    cast, places=12)
                self.assertLessEqual(residuals["returned_mass_l1"], 1e-3)
                self.assertEqual(
                    len(residuals["homotopy_stages"]),
                    len(solution["scales"]))
                self.assertEqual(
                    [stage["rounds"]
                     for stage in residuals["homotopy_stages"]],
                    [stage["rounds"] for stage in solution["stages"]])
                self.assertEqual(
                    [stage["scale"] for stage in residuals["homotopy_stages"]],
                    [float(scale) for scale in solution["scales"]])
                for event in events:
                    record = event["block"]
                    self.assertEqual(record["original_ncols"], 16)
                    self.assertEqual(record["internal_ncols"], 2)
                    self.assertEqual(record["root_tolerance"], 0.000125)
                    self.assertEqual(
                        record["coordinate_residual_limit"], 0.00003125)
                    self.assertEqual(record["plan_shape"], [16, 16])
                    self.assertTrue(record["phi_nonincreasing"])
                assert log_l1 is not None
                self.assertLessEqual(float(log_l1), math.log(1e-3))

                weights = torch.linspace(
                    0.25, 1.0, leaves[0].numel(),
                    dtype=torch.float32).reshape(leaves[0].shape)
                (transport * weights).sum().backward()
                (solution["T"] * weights.double()).sum().backward()
                self.assertLessEqual(
                    float((transport.detach().double()
                           - solution["T"].detach()).abs().max()), 1e-6)
                for gradient, expected in zip(
                        (leaf.grad for leaf in leaves),
                        (leaf.grad for leaf in proto_leaves), strict=True):
                    assert gradient is not None and expected is not None
                    self.assertTrue(bool(torch.isfinite(gradient).all()))
                    self.assertLessEqual(
                        float((gradient.double() - expected).abs().max()),
                        1e-6)

    def test_v1_repeats_blocks_within_a_stage(self):
        _data, leaves = load_fixture("v1")
        model = PaperPCM(config())
        residuals: dict = {}
        model._solve_transport(*leaves, check_log=True, residuals=residuals)
        self.assertGreater(
            max(len(stage.get("preconditioners", []))
                for stage in residuals["homotopy_stages"]), 1)
        self.assertEqual(len(block_events(residuals)), 10)

    def test_synthetic_3x3_repeats_blocks_in_final_stage(self):
        prototype = frozen_prototype()
        cost = torch.tensor(prototype.MOD[3][0], dtype=torch.float64)
        log_u = torch.log_softmax(torch.tensor(
            prototype.MOD[3][1], dtype=torch.float64), dim=0)
        log_v = torch.log_softmax(torch.tensor(
            prototype.MOD[3][2], dtype=torch.float64), dim=0)
        model = PaperPCM(config(tolerance=1e-10))
        residuals: dict = {}
        model._solve_transport(
            cost, log_u, log_v, check_log=True, residuals=residuals)
        final = residuals["homotopy_stages"][-1]
        self.assertEqual(final["scale"], 1.0)
        self.assertGreater(len(final["preconditioners"]), 1)
        self.assertEqual(len(block_events(residuals)), 5)


class BlockHelperTests(CPUOnlyTests):
    def setUp(self):
        super().setUp()
        self.model = PaperPCM(config())

    def test_singleton_block_equals_single_column_root(self):
        kernel = torch.tensor(
            [[0.0, 8.0], [8.0, 0.0]], dtype=torch.float64)
        log_u = torch.log(torch.tensor([1.0, 1.0], dtype=torch.float64))
        log_v = torch.log(torch.tensor([1.5, 0.5], dtype=torch.float64))
        tolerance = 1e-10
        old = self.model._column_root(
            kernel, log_u, log_v, 1, tolerance=tolerance)
        new = self.model._column_block_root(
            kernel, log_u, log_v, torch.zeros_like(log_v),
            tolerance=tolerance)
        self.assertEqual(new["record"]["selected"], [1])
        self.assertEqual(old["stats"]["coordinate_residual_limit"],
                         new["record"]["coordinate_residual_limit"])
        self.assertLessEqual(
            float((old["delta"] - new["delta"]).abs()), 1e-12)
        old_plan = torch.exp(
            kernel + old["alpha"].unsqueeze(1) + old["beta"].unsqueeze(0))
        new_plan = torch.exp(
            kernel + new["alpha"].unsqueeze(1) + new["beta"].unsqueeze(0))
        self.assertLessEqual(
            float((old_plan.detach() - new_plan.detach()).abs().max()), 1e-12)

    def test_tolerance_pairs_are_exact(self):
        kernel = torch.tensor(
            [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.5, 0.5, 0.0]],
            dtype=torch.float64)
        log_u = torch.log(torch.tensor([1.0, 1.0, 1.0], dtype=torch.float64))
        log_v = torch.log(torch.tensor([0.2, 0.2, 1.6], dtype=torch.float64))
        result = self.model._column_block_root(
            kernel, log_u, log_v, torch.zeros_like(log_v),
            tolerance=1e-10)
        record = result["record"]
        self.assertEqual(record["selected"], [0, 1])
        self.assertEqual(record["root_tolerance"], 6.666666666666667e-11)
        self.assertEqual(
            record["coordinate_residual_limit"], 1.6666666666666667e-11)
        self.assertEqual(record["plan_shape"], [3, 3])
        self.assertEqual(len(result["beta"]), 3)

    def test_refuses_improper_blocks(self):
        kernel = torch.zeros(2, 2, dtype=torch.float64)
        log_u = torch.log(torch.tensor([1.0, 1.0], dtype=torch.float64))
        with self.assertRaisesRegex(_ColumnBlockRefusal, "complement"):
            self.model._column_block_root(
                kernel, log_u,
                torch.log(torch.tensor([0.5, 0.5], dtype=torch.float64)),
                torch.zeros(2, dtype=torch.float64), tolerance=1e-10)
        with self.assertRaisesRegex(_ColumnBlockRefusal, "empty"):
            self.model._column_block_root(
                kernel, log_u,
                torch.log(torch.tensor([1.5, 1.5], dtype=torch.float64)),
                torch.zeros(2, dtype=torch.float64), tolerance=1e-10)
        with self.assertRaisesRegex(_ColumnBlockRefusal, "0 < VG < U"):
            self.model._column_block_root(
                kernel, log_u,
                torch.log(torch.tensor([2.5, 0.5], dtype=torch.float64)),
                torch.zeros(2, dtype=torch.float64), tolerance=1e-10,
                mask=torch.tensor([True, False]))

    def test_mask_uses_current_beta_after_row_elimination(self):
        kernel = torch.tensor(
            [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.5, 0.5, 0.0]],
            dtype=torch.float64)
        log_u = torch.log(torch.tensor([1.0, 1.0, 1.0], dtype=torch.float64))
        log_v = torch.log(torch.tensor([0.5, 0.5, 0.5], dtype=torch.float64))
        beta = torch.tensor([0.0, 1.0, -1.0], dtype=torch.float64)
        result = self.model._column_block_root(
            kernel, log_u, log_v, beta, tolerance=1e-10)
        with torch.no_grad():
            work = kernel + beta.unsqueeze(0)
            current = (
                torch.exp(log_u)[:, None] * torch.softmax(work, dim=1)
            ).sum(dim=0) - torch.exp(log_v)
            zero_beta = (
                torch.exp(log_u)[:, None] * torch.softmax(kernel, dim=1)
            ).sum(dim=0) - torch.exp(log_v)
        expected = [int(i) for i in torch.nonzero(current > 0)]
        self.assertEqual(result["record"]["selected"], expected)
        self.assertNotEqual(
            expected, [int(i) for i in torch.nonzero(zero_beta > 0)])

    def test_physical_3x3_block_matches_native_plan_and_partials(self):
        prototype = frozen_prototype()
        cost = torch.tensor(
            prototype.MOD[3][0], dtype=torch.float64, requires_grad=True)
        u_logits = torch.tensor(
            prototype.MOD[3][1], dtype=torch.float64, requires_grad=True)
        v_logits = torch.tensor(
            prototype.MOD[3][2], dtype=torch.float64, requires_grad=True)
        log_u = torch.log_softmax(u_logits, dim=0)
        log_v = torch.log_softmax(v_logits, dim=0)
        kernel = prototype.H.MODEL._kernel_logits(cost)
        model = PaperPCM(config(tolerance=1e-10))
        residuals: dict = {}
        transport, _, _ = model._solve_transport(
            cost, log_u, log_v, check_log=True, residuals=residuals)
        native, alpha, beta = prototype.H.native_fixed(
            kernel.detach(), log_u.detach(), log_v.detach(), 1000)
        gate = prototype.gate_at(
            kernel.detach(), alpha, beta, log_u.detach(), log_v.detach(),
            1e-10, torch.float64)
        self.assertTrue(gate["passed_all"])
        self.assertLessEqual(
            float((transport.detach() - native.detach()).abs().max()), 1e-6)
        block = self.model._column_block_root(
            kernel, log_u, log_v, torch.zeros_like(log_v),
            tolerance=1e-10)
        self.assertEqual(tuple(block["alpha"].shape), (3,))
        self.assertEqual(len(block["beta"]), 3)

        mask = torch.zeros(3, dtype=torch.bool)
        mask[block["record"]["selected"]] = True
        u, v = torch.exp(log_u), torch.exp(log_v)
        work = kernel + torch.zeros_like(log_v).unsqueeze(0)
        lse_s = torch.logsumexp(work[:, mask], dim=1)
        lse_c = torch.logsumexp(work[:, ~mask], dim=1)
        x = lse_s - lse_c + block["delta"]
        sigmoid = torch.sigmoid(x)
        derivative = (u * sigmoid * torch.sigmoid(-x)).sum()
        grad_u, grad_v = torch.autograd.grad(
            block["delta"], [log_u, log_v])
        expected_u = -u * sigmoid / derivative
        expected_v = torch.where(
            mask, v / derivative, torch.zeros_like(v))
        self.assertLessEqual(
            float((grad_u.detach() - expected_u.detach()).abs().max()), 1e-6)
        self.assertLessEqual(
            float((grad_v.detach() - expected_v.detach()).abs().max()), 1e-6)
        self.assertEqual(float(grad_v[~mask].abs().max()), 0.0)
        block_mass = float(v[mask].sum())
        self.assertGreater(block_mass, 0.0)
        self.assertLess(block_mass, float(u.sum()))
        self.assertNotAlmostEqual(block_mass, float(u.sum()) / 2.0)


class SinglePolicyArchiveTests(CPUOnlyTests):
    def test_state_and_fixture_results_match_archive_exactly(self):
        archive = load_module("_pmcr_paper_pcm_archive_v5", ARCHIVE)
        self.assertEqual(
            list(PaperPCMConfig.__dataclass_fields__),
            list(archive.PaperPCMConfig.__dataclass_fields__)
            + ["column_policy"])
        for seed in (17, 23):
            torch.manual_seed(seed)
            current = PaperPCM(PaperPCMConfig(channels=8, prototypes=4))
            torch.manual_seed(seed)
            previous = archive.PaperPCM(
                archive.PaperPCMConfig(channels=8, prototypes=4))
            for (name, left), (other, right) in zip(
                    current.state_dict().items(),
                    previous.state_dict().items(), strict=True):
                self.assertEqual(name, other)
                self.assertTrue(torch.equal(left, right))

        for tag, units, roots in SINGLE_FIXTURES:
            with self.subTest(tag=tag):
                data, leaves = load_fixture(tag)
                archive_leaves = tuple(
                    leaf.detach().clone().requires_grad_()
                    for leaf in leaves)
                current = PaperPCM(single_config(mu=data.get("mu", 0.1)))
                previous = archive.PaperPCM(archive.PaperPCMConfig(
                    channels=4, prototypes=2, mu=data.get("mu", 0.1),
                    iterations=10000, tolerance=1e-3,
                    transport_backend="cpu64", adaptive_sinkhorn=True,
                    sinkhorn_check_interval=25, log_floor=None,
                    transport_convention="standard_convex",
                    kernel_shift="row", epsilon_scaling=True,
                    column_preconditioner=True))
                residuals: dict = {}
                transport, _, _ = current._solve_transport(
                    *leaves, check_log=True, residuals=residuals)
                reference, _, _ = previous._solve_transport(
                    *archive_leaves, check_log=True)
                self.assertEqual(residuals["iterations_used"], units)
                self.assertEqual(len(block_events(residuals)), roots)
                self.assertTrue(torch.equal(transport, reference))
                weights = torch.linspace(
                    0.25, 1.0, leaves[0].numel(),
                    dtype=torch.float32).reshape(leaves[0].shape)
                (transport * weights).sum().backward()
                (reference * weights).sum().backward()
                for gradient, expected in zip(
                        (leaf.grad for leaf in leaves),
                        (leaf.grad for leaf in archive_leaves), strict=True):
                    assert gradient is not None and expected is not None
                    self.assertTrue(torch.equal(gradient, expected))


if __name__ == "__main__":
    unittest.main()
