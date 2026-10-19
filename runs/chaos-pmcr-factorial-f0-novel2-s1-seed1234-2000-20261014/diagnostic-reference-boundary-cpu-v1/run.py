"""One CPU-only gradient counterfactual: detach R, without adopting a model fix.

All native checks remain authoritative. Uses one forward of the same frozen
failed case; no SGD, frozen-T comparison, initializer change or threshold change.
"""
from __future__ import annotations

from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import runpy
import sys
import time
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parent
PARENT = ROOT.parent
REPO = ROOT.parents[2]
sys.path.insert(0, str(REPO))
from pmcr.reproduction import diagnose as diag, diagnose_be as be, diagnose_history as history, fit
from pmcr.reproduction.losses import ablation_loss

V2 = PARENT/'diagnostic-failed-case-cpu-forensic-v2'
V2_SOURCE_SHA = '12a6d7e63e921db87b55f90ee1b004f8dc161b498ab4d69e86edd3af38e7d6cb'
FAILED = '31c3384b01ae5a6ca15d5ac443a2e1fe42e46d0509aaf3697eb83557db7033dd'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    if {p.name for p in ROOT.iterdir()} != {'run.py'}:
        raise ValueError('reference-boundary diagnostic is single-use')
    if sha(V2/'run.py') != V2_SOURCE_SHA:
        raise ValueError('reviewed forensic-v2 driver changed')
    start = time.monotonic()
    pins = {str(V2/'run.py'): V2_SOURCE_SHA, str(Path(__file__).resolve()): sha(__file__)}
    for path in (V2/'forensic_report.json', V2/'cpu_parity_report.json'):
        pins[str(path)] = sha(path)
    report = {'kind': 'reference-boundary-cpu-counterfactual-v1', 'device': 'cpu',
              'scope': 'one R.detach differentiation-boundary observation; not an adopted fix',
              'real_optimizer_calls': 0, 'real_forward_calls': 0,
              'forward_objective_changed': False, 'production_gradients_changed': False,
              'experiment_limits': 'inherited CPU probe: 120 seconds, 1 GiB artifacts, one forward',
              'native_rejection_remains_authoritative': True}
    state = {}
    original_initialize = fit.PMCRController._initialize_source
    original_freeze = diag.freeze_episodes
    original_summary = be.decomposition_summary
    error = None
    stack = ExitStack()

    def freeze_once(episodes):
        if 'spec' in state:
            raise RuntimeError('frozen episodes were captured more than once')
        specs = original_freeze(episodes)
        if len(specs) != 6 or specs[1]['fingerprint'] != FAILED or specs[1]['class_id'] != 3:
            raise ValueError('counterfactual input is not the failed class-3 episode')
        state['spec'] = specs[1]
        return specs

    def initialize_once(controller):
        if 'controller' in state:
            raise RuntimeError('more than one initialized controller')
        original_initialize(controller)
        if controller.device.type != 'cpu' or controller.config.recipe != fit.EXPERIMENTAL_RECIPE:
            raise ValueError('wrong CPU model or declared recipe')
        state['controller'] = controller
        state['basis'] = stack.enter_context(diag._method_capture(controller.model.pcm))
        state['live'] = stack.enter_context(be.capture_live_sinkhorn(controller.model.pcm))
        def outputs_once(module, args, output):
            report['real_forward_calls'] += 1
            if report['real_forward_calls'] != 1 or module is not controller.model:
                raise RuntimeError('unexpected or repeated forward capture')
            state['outputs'] = output
        handle = controller.model.register_forward_hook(outputs_once)
        stack.callback(handle.remove)

    def observe_native_then_counterfactual(components, native_be, margins, named_parameters, groups=None):
        if 'native_observed' in state:
            raise RuntimeError('more than one native decomposition')
        state['native_observed'] = True
        named = list(named_parameters)
        native_failure = None
        try:
            report['native_decomposition'] = original_summary(components, native_be, margins, named, groups)
            report['native_decomposition_status'] = 'passed'
        except be.DecompositionAdditivityError as failure:
            native_failure = failure
            report['native_decomposition'] = failure.report
            report['native_decomposition_status'] = 'rejected_unchanged_additivity_check'
            report['native_failed_checks'] = list(failure.failures)
        try:
            controller, outputs, spec = state['controller'], state['outputs'], state['spec']
            basis, live = state['basis'], state['live']
            if basis['bases_calls'] != 1 or live['calls'] != 1 or report['real_forward_calls'] != 1:
                raise RuntimeError('nested observational capture count differs')
            support, query = outputs['support_features'], outputs['query_features']
            channels, height, width = support.shape[1:]
            pcm = controller.model.pcm
            selected = pcm._foreground_mask(spec['support_masks'][0], (height, width))
            fs = support[0].reshape(channels, -1)[:, selected]
            fq = query[0].reshape(channels, -1)
            effective, _ = pcm._effective_rank(basis['s'], (fq.shape[1], fs.shape[1]), fs.shape[1], fq.shape[1])
            reference = (basis['vh'][:effective] @ fs.T) @ (basis['u'][:, :effective].T @ fq.T).T
            weighted = (1 - live['cost']) * live['transport']
            active_native = 0.5 * (weighted - reference).square().sum()
            counterfactual = 0.5 * (weighted - reference.detach()).square().sum()
            if not torch.equal(active_native.detach(), counterfactual.detach()):
                raise RuntimeError('detachment changed the reconstructed forward objective')
            if not torch.allclose(active_native.detach(), native_be.detach(), atol=1e-4, rtol=1e-5):
                raise RuntimeError('reconstructed forward value differs from actual native BE')
            report['forward_checks'] = {'detach_bitwise_equal': True,
                                         'native_value_matches_existing_component_bounds': True,
                                         'actual_weighted_BE': float(native_be.detach()),
                                         'reconstructed_weighted_BE': float(active_native.detach()),
                                         'counterfactual_weighted_BE': float(counterfactual.detach())}
            parameters = [parameter for _, parameter in named]
            margin = margins['foreground']
            if margin is None:
                raise ValueError('failed positive case has no foreground margin')
            losses = ablation_loss(outputs, spec['query_mask'], pcm_enabled=True, dice_enabled=True)
            segmentation = losses['segmentation'] + losses['dice']
            g_margin = torch.autograd.grad(margin, parameters, retain_graph=True, allow_unused=True)
            directions = {}
            for label, value in (('segmentation', segmentation),
                                 ('native_total', segmentation + native_be),
                                 ('reference_detached_total', segmentation + counterfactual)):
                gradient = torch.autograd.grad(value, parameters, retain_graph=True, allow_unused=True)
                directions[label] = -history._dot(g_margin, gradient, list(range(len(parameters))))
                del gradient
            del g_margin
            report['foreground_direction'] = directions
            report['local_reversal_removed'] = (directions['segmentation'] > 0 and
                                                directions['native_total'] < 0 and
                                                directions['reference_detached_total'] >= 0)
            # The reference is constant in this counterfactual. A finite zero
            # anchor supplies graph connectivity for the existing strict API;
            # it does not add a value or a reference-dependent gradient.
            if not bool(torch.isfinite(weighted).all()):
                raise RuntimeError('nonfinite zero-anchor input')
            constant_reference = 0.5 * reference.detach().square().sum() + 0 * weighted.sum()
            zero = torch.autograd.grad(constant_reference, parameters, retain_graph=True, allow_unused=True)
            if any(gradient is not None and bool(gradient.any()) for gradient in zero):
                raise RuntimeError('constant-reference component has a nonzero gradient')
            del zero
            report['constant_reference_zero_gradient_verified'] = True
            cf_components = {'reference': constant_reference,
                             'coupled': 0.5 * weighted.square().sum(),
                             'cross': -(weighted * reference.detach()).sum()}
            try:
                report['counterfactual_decomposition'] = original_summary(
                    cf_components, counterfactual, margins, named, groups)
                report['counterfactual_decomposition_status'] = 'passed'
            except be.DecompositionAdditivityError as failure:
                report['counterfactual_decomposition'] = failure.report
                report['counterfactual_decomposition_status'] = 'rejected_unchanged_additivity_check'
                report['counterfactual_failed_checks'] = list(failure.failures)
            report['status'] = 'observed_gradient_counterfactual'
        except BaseException as counterfactual_error:
            report['counterfactual_error'] = f'{type(counterfactual_error).__name__}: {counterfactual_error}'
            report['status'] = 'aborted_gradient_counterfactual'
            if native_failure is None:
                raise
        if native_failure is not None:
            raise native_failure
        return report['native_decomposition']

    try:
        v2 = runpy.run_path(str(V2/'run.py'), run_name='import_reviewed_forensics')
        function = v2['main']
        function.__globals__['ROOT'] = ROOT
        with patch.object(fit.PMCRController, '_initialize_source', initialize_once), \
                patch.object(diag, 'freeze_episodes', side_effect=freeze_once), \
                patch.object(be, 'decomposition_summary', side_effect=observe_native_then_counterfactual):
            function()
    except BaseException as failure:
        error = failure
        report['underlying_probe_error'] = f'{type(failure).__name__}: {failure}'
    finally:
        try:
            stack.close()
        except BaseException as cleanup_error:
            report['capture_cleanup_error'] = f'{type(cleanup_error).__name__}: {cleanup_error}'
            if error is None:
                error = cleanup_error
        state.clear()
        report['elapsed_seconds'] = time.monotonic() - start
        try:
            report['protected_prior_artifacts_unchanged'] = all(sha(path) == value for path, value in pins.items())
            if not report['protected_prior_artifacts_unchanged']:
                raise RuntimeError('protected counterfactual artifact changed')
            if (ROOT/'cpu_parity_report.json').exists():
                probe = json.loads((ROOT/'cpu_parity_report.json').read_text())
                report['probe_checks'] = {key: probe.get(key) for key in (
                    'real_forward_calls', 'real_optimizer_calls', 'exact_initial_state_matched',
                    'episode_fingerprint', 'cpu_global_rng_restored', 'cleanup_errors')}
            scan = history._scan_report(report)
            if scan['tensors'] or scan['non_finite']:
                raise RuntimeError(f'invalid counterfactual report: {scan}')
            if 'status' not in report:
                report['status'] = 'aborted_before_counterfactual'
        except BaseException as final_error:
            report['finalization_error'] = f'{type(final_error).__name__}: {final_error}'
            report['status'] = 'aborted_gradient_counterfactual'
            if error is None:
                error = final_error
        try:
            with open(ROOT/'reference_boundary_report.json', 'x', encoding='utf-8') as stream:
                json.dump(report, stream, indent=2, sort_keys=True, allow_nan=False)
            print(json.dumps({key: report.get(key) for key in (
                'status', 'counterfactual_error', 'foreground_direction', 'local_reversal_removed',
                'forward_checks', 'counterfactual_decomposition_status', 'probe_checks',
                'elapsed_seconds')}, indent=2), flush=True)
        except BaseException as publication_error:
            if error is None:
                error = publication_error
    if error is not None:
        raise error


if __name__ == '__main__':
    main()
