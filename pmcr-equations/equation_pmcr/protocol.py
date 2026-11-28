"""Explicit execution parameters; safe to import without Torch or data."""
import math
from dataclasses import dataclass


@dataclass(frozen=True)
class ExecutionProtocol:
    ot_iterations: int
    ot_tolerance: float
    query_descriptors: int
    relation_dim: int
    kernel_size: int
    kernel_padding: int
    feature_hw: int = 32
    prototype_grid: int = 8
    num_organs: int = 4
    transport_backend: str = 'native'
    svd_backend: str = 'native'
    validation_window: int = 2

    def __post_init__(self):
        for name in ('ot_iterations', 'query_descriptors', 'relation_dim', 'kernel_size', 'feature_hw', 'prototype_grid', 'num_organs', 'validation_window'):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f'{name} must be a positive integer')
        if isinstance(self.ot_tolerance, bool) or not math.isfinite(self.ot_tolerance) or not 0 < self.ot_tolerance < 1:
            raise ValueError('ot_tolerance must be finite and in (0,1)')
        if isinstance(self.kernel_padding, bool) or not isinstance(self.kernel_padding, int) or self.kernel_padding < 0:
            raise ValueError('kernel_padding must be a nonnegative integer')
        if self.transport_backend not in ('native', 'cpu64') or self.svd_backend not in ('native', 'cpu64'):
            raise ValueError('numerical backends must be native or explicit cpu64')
        if self.feature_hw % self.prototype_grid:
            raise ValueError('prototype grid must divide the feature grid')
        if 2 * self.kernel_padding != self.kernel_size - 1:
            raise NotImplementedError('This bridge requires shape-preserving scalar padding; asymmetric kernel-padding readings are not implemented, not disproved')


def validate_class_split(split, num_organs):
    """Explicit semantic class holdout; independent of binary episode labels."""
    if not isinstance(split, dict):
        raise ValueError('Manifest requires a split object')
    result = {}
    for key in ('train_classes', 'novel_classes'):
        values = split.get(key)
        if not isinstance(values, list) or not values or any(isinstance(v, bool) or not isinstance(v, int) or not 1 <= v <= num_organs for v in values):
            raise ValueError(f'{key} must list semantic organ IDs 1..{num_organs}')
        if len(set(values)) != len(values):
            raise ValueError(f'{key} contains duplicates')
        result[key] = list(values)
    train, novel = set(result['train_classes']), set(result['novel_classes'])
    if train & novel or train | novel != set(range(1, num_organs + 1)):
        raise ValueError('Train and novel organ classes must be disjoint and cover the declared organ set')
    return result
