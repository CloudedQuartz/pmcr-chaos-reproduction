"""Label-free scoring for an offline frozen-feature comparison (not a decoder)."""

import torch


def unit_rows(vectors: torch.Tensor) -> torch.Tensor:
    if vectors.ndim != 2 or min(vectors.shape) == 0 or not vectors.is_floating_point():
        raise ValueError("expected a nonempty floating point matrix of feature rows")
    norms = torch.linalg.vector_norm(vectors, dim=1, keepdim=True)
    if not torch.isfinite(norms).all() or (norms == 0).any():
        raise ValueError("feature rows must have finite, positive norms")
    return vectors / norms


def spherical_centers(pixels: torch.Tensor, count: int, *, max_iter: int = 50) -> torch.Tensor:
    """Deterministic spherical Lloyd with farthest-first seeding, no repairs."""
    pixels = unit_rows(pixels)
    if not 1 <= count <= len(pixels) or max_iter < 1:
        raise ValueError("invalid cluster count or iteration budget")

    # Start with a representative of the dominant direction, then cover the
    # least represented pixel. argmax/argmin break ties by support raster order.
    first = (pixels @ pixels.mean(dim=0)).argmax()
    seeds = [pixels[first]]
    similarity = pixels @ seeds[0]
    for _ in range(1, count):
        index = similarity.argmin()
        if similarity[index] >= 1 - 8 * torch.finfo(pixels.dtype).eps:
            raise ValueError("fewer distinguishable support directions than requested centers")
        seeds.append(pixels[index])
        similarity = torch.maximum(similarity, pixels @ seeds[-1])

    centers = torch.stack(seeds)
    previous = None
    for _ in range(max_iter):
        assignments = (pixels @ centers.T).argmax(dim=1)
        if previous is not None and torch.equal(assignments, previous):
            return centers
        groups = [pixels[assignments == index] for index in range(count)]
        if any(len(group) == 0 for group in groups):
            raise ValueError("spherical clustering produced an empty cluster")
        centers = unit_rows(torch.stack([group.mean(dim=0) for group in groups]))
        previous = assignments
    raise RuntimeError("spherical clustering did not stabilize within its iteration budget")


def cosine_scores(query: torch.Tensor, background: torch.Tensor, foreground: torch.Tensor) -> torch.Tensor:
    """Return [background, foreground] nearest-center scores for each query row."""
    query = unit_rows(query)
    return torch.stack([(query @ unit_rows(centers).T).max(dim=1).values
                        for centers in (background, foreground)], dim=1)


def affinity_scores(query: torch.Tensor, background: torch.Tensor, foreground: torch.Tensor,
                    *, rank: int | None = None) -> torch.Tensor:
    """Max cosine affinity / reconstructed affinity over the same support rows."""
    support = torch.cat((unit_rows(background), unit_rows(foreground)))
    affinity = unit_rows(query) @ support.T
    if rank is not None:
        if not 1 <= rank <= min(affinity.shape):
            raise ValueError("rank must fit the affinity dimensions")
        u, sigma, vh = torch.linalg.svd(affinity, full_matrices=False)
        # At a tie across the cutoff the truncated subspace isn't unique.
        eps = torch.finfo(sigma.dtype).eps
        if rank < len(sigma) and sigma[rank - 1] - sigma[rank] <= eps * max(affinity.shape) * sigma[0]:
            raise ValueError("singular-value tie at the rank cutoff")
        affinity = (u[:, :rank] * sigma[:rank]) @ vh[:rank]
    bg, fg = affinity.split((len(background), len(foreground)), dim=1)
    return torch.stack((bg.max(dim=1).values, fg.max(dim=1).values), dim=1)
