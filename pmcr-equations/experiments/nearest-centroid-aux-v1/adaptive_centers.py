"""Support-only angular grouping for the nearest-centroid auxiliary."""

import math

import torch
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist

from objective import normalized_rows


@torch.no_grad()
def adaptive_foreground_centers(support, *, radius, min_members=2):
    """Cut complete-linkage groups by cosine distance, not a chosen k.

    A single available row represents itself. Otherwise only groups with at
    least min_members rows are retained. Report rather than reassign
    unrepresented rows. There is no center-count parameter or cap.
    """
    if not math.isfinite(radius) or not 0 < radius < 1:
        raise ValueError('cosine radius must lie in (0, 1)')
    if min_members < 2:
        raise ValueError('minimum group occupancy must be at least two')
    if support.device.type != 'cpu':
        raise ValueError('adaptive complete linkage requires explicit host features')
    pixels = normalized_rows(support.detach())
    if len(pixels) == 1:
        return pixels, {'members': [1], 'groups_before_filter': 1, 'unsupported_rows': 0}
    distances = pdist(pixels.double().numpy(), metric='cosine')
    labels = torch.from_numpy(fcluster(linkage(distances, method='complete'), t=radius, criterion='distance'))
    groups = [(labels == label).nonzero().flatten() for label in labels.unique()]
    retained = sorted((rows for rows in groups if len(rows) >= min_members), key=lambda rows: int(rows[0]))
    if not retained:
        raise ValueError('no recurring foreground group satisfies the declared radius and occupancy')
    centers = normalized_rows(torch.stack([pixels[rows].mean(0) for rows in retained]))
    return centers, {'members': list(map(len, retained)), 'groups_before_filter': len(groups),
                     'unsupported_rows': sum(len(rows) for rows in groups if len(rows) < min_members),
                     'member_indices': [rows.tolist() for rows in retained]}
