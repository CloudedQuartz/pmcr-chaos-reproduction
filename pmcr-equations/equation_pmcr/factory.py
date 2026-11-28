"""Bind registered names to actual helpers; no data or weight I/O until build_model.

This module is imported only by execution paths. The plan CLI uses registry.py,
which does not import Torch. No old reproduction module is used here.
"""
from __future__ import annotations

import hashlib
from dataclasses import asdict
from functools import partial
from pathlib import Path
from typing import Callable

import torch
from torch import nn
from torch.nn import functional as F

from . import crr as crr_equations
from . import pcm as pcm_equations
from . import transport
from .losses import pmcr_objective, ssl_objective
from .model import PMCR, nearest_mask_projector
from .protocol import ExecutionProtocol
from .registry import validate_choices
from .upstream import _upstream_baseline


def isolated_initialize(constructor, seed, role, *args, **kwargs):
    """Common-component initialization independent of ablation construction order.

    This is a declared RNG protocol, not a different initializer distribution.
    None explicitly retains the caller's global construction stream.
    """
    if seed is None:
        return constructor(*args, **kwargs)
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError('initialization seed must be a nonnegative integer')
    derived = int.from_bytes(hashlib.sha256(f'{seed}:{role}'.encode()).digest()[:8], 'big') % (2**63)
    with torch.random.fork_rng(devices=[]):
        torch.random.set_rng_state(torch.Generator(device='cpu').manual_seed(derived).get_state())
        return constructor(*args, **kwargs)


def bilinear_positive_mask_projector(mask, size):
    return F.interpolate(mask.float().unsqueeze(1), size=size, mode='bilinear', align_corners=False)[:, 0] > 0


def cpu64_svd_wrapper(decomposition: Callable[..., tuple[torch.Tensor, torch.Tensor, torch.Tensor]]):
    def decompose(matrix: torch.Tensor, *, full_matrices: bool = False) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        u, singular, vh = decomposition(matrix.to(device='cpu', dtype=torch.float64), full_matrices=full_matrices)
        return (u.to(device=matrix.device, dtype=matrix.dtype), singular.to(device=matrix.device, dtype=matrix.dtype), vh.to(device=matrix.device, dtype=matrix.dtype))
    decompose.__name__ = 'live_cpu64_' + decomposition.__name__
    return decompose


def fixed_svd_bases_wrapper(decomposition: Callable[..., tuple[torch.Tensor, torch.Tensor, torch.Tensor]]):
    def decompose(matrix: torch.Tensor, *, full_matrices: bool = False) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        u, singular, vh = decomposition(matrix, full_matrices=full_matrices)
        return u.detach(), singular.detach(), vh.detach()
    decompose.__name__ = 'fixed_bases_' + decomposition.__name__
    return decompose


def cpu64_transport_wrapper(solver, tolerance):
    def solve(cost, row, col, mu):
        plan = solver(cost.to(device='cpu', dtype=torch.float64), row.to(device='cpu', dtype=torch.float64), col.to(device='cpu', dtype=torch.float64), mu)
        plan = plan.to(device=cost.device, dtype=cost.dtype)
        row_error = (plan.double().sum(1) - row.double()).abs().sum()
        col_error = (plan.double().sum(0) - col.double()).abs().sum()
        if max(float(row_error.detach()), float(col_error.detach())) > tolerance:
            raise RuntimeError('Explicit CPU64 transport cast-back failed marginal tolerance')
        return plan
    solve.__name__ = 'live_cpu64_transport'
    return solve


def random_with_replacement(centroids, count=5):
    if centroids.shape[1] == 0:
        raise ValueError('cannot sample an empty centroid set')
    return torch.randint(centroids.shape[1], (count,), device=centroids.device)


def random_without_replacement(centroids, count=5):
    if centroids.shape[1] == 0:
        raise ValueError('cannot sample an empty centroid set')
    return torch.randperm(centroids.shape[1], device=centroids.device)[:count]


class ExplicitCRR(nn.Module):
    """Declared count resolution and paper-stated random memory selection."""
    def __init__(self, module, count_space, selector):
        super().__init__()
        self.equations = module
        self.count_space = count_space
        self.selector = selector
        self.num_classes = module.num_classes

    def forward(self, support, query, mask, *, class_id, foreground_area):
        count = int(mask.sum()) if self.count_space == 'latent-foreground' else int(foreground_area)
        return self.equations(support, query, mask, class_id=class_id, foreground_area=count)

    def update_bank(self, class_id, centroids):
        self.equations.update_bank(class_id, centroids, indices=self.selector(centroids, 5))


def _load_teacher(author_model, path, expected_sha256, state_key):
    if path is None or expected_sha256 is None:
        raise ValueError('ssl-to-gt requires an explicit author-compatible teacher path and SHA-256')
    path = Path(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != expected_sha256:
        raise ValueError('SSL teacher SHA-256 mismatch')
    payload = torch.load(path, map_location='cpu', weights_only=True)
    state = payload if state_key is None else payload[state_key]
    author_model.load_state_dict(state, strict=True)
    return {'path': str(path.resolve()), 'sha256': digest, 'state_key': state_key, 'strict': True}


def build_model(choices, protocol: ExecutionProtocol, *, pcm_enabled: bool, crr_enabled: bool,
                stage: str, coco_weights=None, coco_sha256=None, teacher=None,
                teacher_sha256=None, teacher_state_key=None, test_author=None,
                architecture_only_for_restore=False, initialization_seed=None):
    choices = validate_choices(choices)
    if not isinstance(pcm_enabled, bool) or not isinstance(crr_enabled, bool):
        raise TypeError('PCM and CRR flags must be explicit booleans')
    if stage not in ('gt', 'ssl'):
        raise ValueError('stage must be gt or ssl')
    if stage == 'ssl' and (teacher is not None or teacher_sha256 is not None):
        raise ValueError('The original SSL stage does not silently consume an SSL teacher')
    if stage == 'ssl' and (pcm_enabled or crr_enabled):
        raise ValueError('upstream SSL stage excludes PMCR; joint lifecycle is not implemented, not disproved')
    if stage == 'ssl' and choices['lifecycle'] != 'ssl-to-gt':
        raise ValueError('SSL stage must declare the ssl-to-gt lifecycle')
    if stage == 'gt' and choices['lifecycle'] == 'coco-to-gt' and teacher is not None:
        raise ValueError('coco-to-gt forbids an SSL teacher')
    # Reject incapable solver/gradient combinations before constructing a CNN.
    if pcm_enabled:
        transport.require_transport_capability(choices['transport'], choices['transport_gradient'])
    author = test_author
    if author is None:
        author = isolated_initialize(_upstream_baseline, initialization_seed, 'author', coco_weights, coco_sha256, align=stage == 'ssl',
                                    coco_init=not architecture_only_for_restore, proto_grid_size=protocol.prototype_grid,
                                    feature_hw=protocol.feature_hw)
    elif not hasattr(author, 'config'):
        raise TypeError('test_author must expose the actual upstream FewShotSeg contract')
    if bool(author.config.get('align', False)) != (stage == 'ssl'):
        raise ValueError('author alignment flag does not match the stage')
    teacher_record = None
    if stage == 'gt' and choices['lifecycle'] == 'ssl-to-gt' and not architecture_only_for_restore:
        teacher_record = _load_teacher(author, teacher, teacher_sha256, teacher_state_key)
    pcm = None
    if pcm_enabled:
        normalizers = {'softmax-dot-mean': pcm_equations.softmax_dot_mean,
                       'l1-dot-mean': pcm_equations.l1_dot_mean,
                       'squared-score-energy': pcm_equations.squared_score_energy}
        initializers = {'torch-default': pcm_equations.torch_default_head_initializer,
                        'xavier-uniform': pcm_equations.xavier_uniform_head_initializer}
        decompositions = {'native': pcm_equations.native_svd,
                          'paired-sign-canonical': pcm_equations.canonical_paired_svd}
        solver = transport.printed_positive_transport if choices['transport'] == 'printed-positive' else partial(
            transport.log_sinkhorn, max_iter=protocol.ot_iterations, tol=protocol.ot_tolerance)
        if protocol.transport_backend == 'cpu64':
            solver = cpu64_transport_wrapper(solver, protocol.ot_tolerance)
        decomposition = decompositions[choices['svd_convention']]
        if protocol.svd_backend == 'cpu64':
            decomposition = cpu64_svd_wrapper(decomposition)
        if choices['svd_gradient'] == 'fixed-bases':
            decomposition = fixed_svd_bases_wrapper(decomposition)
        loss_transport = transport.transport_identity if choices['transport_gradient'] == 'unrolled' else transport.transport_fixed_detach
        pcm = isolated_initialize(pcm_equations.PaperPCM, initialization_seed, 'pcm', channels=256, prototypes=16, heads=1, mu=.1,
                                    normalizer=normalizers[choices['normalizer']],
                                    head_initializer=initializers[choices['head_init']],
                                    svd_fn=decomposition,
                                    transport_solver=solver, transport_for_loss=loss_transport)
    crr = None
    if crr_enabled:
        seeds = choices['centroid_init'].replace('-', '_')
        axes = crr_equations.make_crr_softmax_hook(eq13=choices['graph_softmax'], eq14=choices['crr_softmax'].replace('-', '_'))
        crr_initializers = {'torch-default': crr_equations.torch_default_linear_init,
                            'xavier-uniform': crr_equations.xavier_linear_init}
        module = isolated_initialize(crr_equations.CRR, initialization_seed, 'crr', 256, num_classes=protocol.num_organs, bank_slots=5,
                                  num_query_descriptors=protocol.query_descriptors,
                                  relation_dim=protocol.relation_dim,
                                  query_spatial_size=(protocol.feature_hw, protocol.feature_hw),
                                  kernel_size=protocol.kernel_size, padding=protocol.kernel_padding,
                                  centroid_initializer=seeds, softmax_axis_hook=axes,
                                  base_kernel_init=choices['kernel_init'].replace('-', '_'),
                                  foreground_area_resolution='latent' if choices['centroid_count_space'] == 'latent-foreground' else 'input',
                                  node_projection=crr_equations.prefix_node_projection,
                                  linear_initializer=crr_initializers[choices['crr_linear_init']])
        selectors = {'random-with-replacement': random_with_replacement,
                     'random-without-replacement': random_without_replacement}
        crr = ExplicitCRR(module, choices['centroid_count_space'], selectors[choices['memory_selection']])
    projector = nearest_mask_projector if choices['mask_projection'] == 'nearest' else bilinear_positive_mask_projector
    model = PMCR(author, pcm=pcm, crr=crr, mask_projector=projector,
                 num_classes=protocol.num_organs, ssl=stage == 'ssl')
    model.equation_recipe = {'choices': choices, 'protocol': asdict(protocol),
                             'pcm_enabled': pcm_enabled, 'crr_enabled': crr_enabled,
                             'stage': stage, 'teacher': teacher_record,
                             'test_author_injected': test_author is not None,
                             'architecture_only_for_checkpoint_restore': architecture_only_for_restore,
                             'initialization_seed': initialization_seed,
                             'component_rng': 'global construction stream' if initialization_seed is None else 'SHA256(seed:role), isolated CPU parameter construction',
                             'numeric_policy': {'svd_backend': protocol.svd_backend,
                                                 'svd_gradient': choices['svd_gradient'],
                                                 'transport_backend': protocol.transport_backend,
                                                 'transport_track': choices['transport'],
                                                 'scaling': 'no feature or loss-operand scaling',
                                                 'native_backend': 'delegated to PyTorch; internal operation-level fallback is not ruled out'},
                             'variable_bag_projection': 'prefix of a capacity-sized learned node-to-spatial matrix; local weight-sharing completion'}
    return model


def make_loss(*, stage, pcm_enabled, dice_enabled):
    if not isinstance(pcm_enabled, bool) or not isinstance(dice_enabled, bool):
        raise TypeError('PCM and Dice flags must be explicit booleans')
    if stage == 'ssl':
        if pcm_enabled or dice_enabled:
            raise ValueError('upstream SSL objective has neither PCM nor Dice loss')
        def ssl_loss(outputs, target):
            logits = outputs['logits']
            align = outputs['align_loss']
            total = ssl_objective(logits, target, logits.new_tensor([.05, 1.]), align)
            return {'total': total, 'alignment': align}
        return ssl_loss
    if stage != 'gt':
        raise ValueError('stage must be gt or ssl')
    def gt_loss(outputs, target):
        logits = outputs['logits']
        be = outputs['loss_be'] if pcm_enabled else logits.new_zeros(())
        terms = pmcr_objective(logits.softmax(dim=1).permute(0, 2, 3, 1), target, be,
                               lambda_be=.5 if pcm_enabled else 0., lambda_dice=1. if dice_enabled else 0.)
        result = terms.as_dict()
        result['pcm'] = be
        result['dice'] = terms.dice if dice_enabled else logits.new_zeros(())
        return result
    return gt_loss
