"""Training-only nearest support-centroid distance on labeled query foreground."""

import torch


def normalized_rows(x: torch.Tensor) -> torch.Tensor:
    if x.ndim != 2 or not x.is_floating_point() or min(x.shape) == 0:
        raise ValueError('expected a nonempty floating point feature matrix')
    norms = torch.linalg.vector_norm(x, dim=-1, keepdim=True)
    if not torch.isfinite(norms).all() or (norms == 0).any():
        raise ValueError('feature rows must have finite, positive norms')
    return x / norms


def nearest_foreground_distance(query: torch.Tensor, foreground: torch.Tensor,
                                support_centroids: torch.Tensor) -> torch.Tensor:
    """Mean squared chordal distance; only query FG receives direct gradients."""
    if foreground.dtype != torch.bool or foreground.shape != (len(query),):
        raise ValueError('foreground must name one boolean per query feature row')
    selected = normalized_rows(query[foreground])
    centers = normalized_rows(support_centroids.detach())
    nearest = (selected @ centers.T).argmax(dim=1)
    return (selected - centers[nearest]).square().sum(dim=1).mean()
