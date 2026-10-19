"""Full class-relation reasoning (CRR) module for the PMCR reproduction.

Source equations: PMCR, arXiv:2406.05054, Eqs. (10)-(14). This is an
independent reconstruction (no import of the legacy ``pmcr.crr`` prototype).

Declared choices where the paper is silent/ambiguous
----------------------------------------------------
* Superpixel count uses the *original-resolution* mask area:
  ``Ns = min(max_centroids, max(1, floor(area / pixels_per_centroid)), N_latent)``
  with ``N_latent`` the foreground pixel count of the adaptive-pooled latent
  mask. The paper only writes ``Ns = min(floor(Ni/G), Nsmax)`` and leaves
  whether ``Ni`` is the original or latent count unstated; the original-area
  count plus the min-1 repair is the reviewed policy. The final ``min`` against
  ``N_latent`` clamps tiny masks so seeds never exceed available latent pixels.
* Clustering is feature-only (Eqs. 10/11): ``exp(-||pixel - centroid||^2)``
  normalized with softmax over pixels (``dim=0``), five iterations. No spatial
  distance enters the affinity; the 2D mask geometry is used only to place the
  initial seeds (deterministic farthest-point, starting from the pixel closest
  to the mask mean position, ties broken by lowest flat order).
* Eq. (13) repurposes ``B^a`` so nodes are node-major: ``E`` is raw dot-product
  (Eq. 12) with invalid rows/columns zeroed, the graph gate is a softmax over
  the node axis (``dim=0``) restricted to valid nodes, and the residual is
  ``nodes + gate * nodes``.
* Eq. (14) is evaluated with logits ``M1[:, None, :] + M2[None, :, :]`` and a
  softmax over the ``k^2`` spatial axis only, separately per
  ``(out_channel, in_channel)`` pair. The paper does not state the softmax
  axis; a spatial-only softmax preserves both the channel (``Fn``) and spatial
  (``refined``) branches, whereas reducing over a channel axis would cancel
  one branch.
* ``Q_base`` is a full learned ``[C, C, k, k]`` convolution weight initialized
  with a Dirac delta (the paper does not specify the initializer; the delta is
  an operational identity that keeps a self-supervised warm-start stable).
  ``Wc`` is an identity-initialized channel transform; ``Wc1``/``Wc2`` start as
  small normal (std ``1e-3``) weights so the Eq. (14) gate starts near uniform.
* The query bag is a fixed spatial linear layer ``Wq`` (``Hf*Wf -> Nq``,
  bias-free) applied to every feature channel; it is not a content-dependent
  convolution.

Randomness is confined to :meth:`RealCRR.update_memory`, which draws from a
private CPU ``torch.Generator``. ``forward`` never mutates buffers and never
touches the generator; memory is only written by an explicit, detached
``update_memory`` call made after the optimizer step.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def _positive_int(name: str, value) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _odd_positive_int(name: str, value) -> int:
    value = _positive_int(name, value)
    if value % 2 == 0:
        raise ValueError(f"{name} must be odd")
    return value


def _class_id(value, num_classes: int) -> int:
    """Validate a semantic class id: an integral index, never bool/None."""
    if value is None or isinstance(value, bool):
        raise ValueError("class_id must be an integer class index")
    if not isinstance(value, int):
        raise ValueError("class_id must be an integer class index")
    if not 0 <= value < num_classes:
        raise ValueError("class_id must index a configured class")
    return value


def _finite_float(tensor, name: str) -> None:
    if not isinstance(tensor, torch.Tensor) or not tensor.is_floating_point():
        raise ValueError(f"{name} must be a floating-point tensor")
    if not torch.isfinite(tensor).all():
        raise ValueError(f"{name} must be finite")


class RealCRR(nn.Module):
    """Class-relation reasoning with explicit per-class prototype memory.

    ``forward`` consumes latent support/query features and support masks and
    returns the refined query feature, the support centroids, and JSON-scalar
    diagnostics. Memory is read-only during ``forward``; only a training-mode
    :meth:`update_memory` call changes it.
    """

    channels: int
    feature_size: tuple[int, int]
    num_classes: int
    memory_per_class: int
    max_centroids: int
    pixels_per_centroid: int
    query_nodes: int
    graph_channels: int
    kernel_size: int
    max_shots: int
    clustering_iterations: int
    max_centroids_per_shot: int
    num_nodes: int
    memory: torch.Tensor
    valid: torch.Tensor
    query_linear: nn.Linear
    graph_query: nn.Linear
    graph_key: nn.Linear
    graph_transform: nn.Linear
    channel_transform: nn.Linear
    channel_weight: nn.Parameter
    spatial_weight: nn.Parameter
    base_kernel: nn.Parameter

    def __init__(
        self,
        channels: int = 256,
        feature_size=(32, 32),
        num_classes: int = 4,
        memory_per_class: int = 5,
        max_centroids: int = 10,
        pixels_per_centroid: int = 80,
        query_nodes: int = 16,
        graph_channels=None,
        kernel_size: int = 3,
        seed: int = 1234,
        max_shots: int = 1,
    ):
        super().__init__()
        self.channels = _positive_int("channels", channels)
        if (
            not isinstance(feature_size, (tuple, list))
            or len(feature_size) != 2
        ):
            raise ValueError("feature_size must be a (height, width) pair")
        self.feature_size = (
            _positive_int("feature_size[0]", feature_size[0]),
            _positive_int("feature_size[1]", feature_size[1]),
        )
        self.num_classes = _positive_int("num_classes", num_classes)
        self.memory_per_class = _positive_int("memory_per_class", memory_per_class)
        self.max_centroids = _positive_int("max_centroids", max_centroids)
        self.pixels_per_centroid = _positive_int("pixels_per_centroid", pixels_per_centroid)
        self.query_nodes = _positive_int("query_nodes", query_nodes)
        self.graph_channels = (
            self.channels if graph_channels is None else _positive_int("graph_channels", graph_channels)
        )
        self.kernel_size = _odd_positive_int("kernel_size", kernel_size)
        self.max_shots = _positive_int("max_shots", max_shots)
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError("seed must be an integer")
        self.clustering_iterations = 5
        self.max_centroids_per_shot = self.max_centroids
        self.num_nodes = (
            self.max_shots * self.max_centroids
            + self.num_classes * self.memory_per_class
            + self.query_nodes
        )

        # --- memory buffers (registration names fixed by the interface). ---
        self.register_buffer(
            "memory", torch.zeros(self.num_classes, self.memory_per_class, self.channels)
        )
        self.register_buffer(
            "valid",
            torch.zeros(self.num_classes, self.memory_per_class, dtype=torch.bool),
        )

        spatial = self.feature_size[0] * self.feature_size[1]
        self.query_linear = nn.Linear(spatial, self.query_nodes, bias=False)
        self.graph_query = nn.Linear(self.channels, self.graph_channels, bias=False)
        self.graph_key = nn.Linear(self.channels, self.graph_channels, bias=False)
        self.graph_transform = nn.Linear(self.channels, self.channels, bias=False)
        self.channel_transform = nn.Linear(self.channels, self.channels, bias=False)
        with torch.no_grad():
            self.channel_transform.weight.copy_(torch.eye(self.channels))

        self.channel_weight = nn.Parameter(
            torch.empty(self.num_nodes, self.kernel_size**2)
        )
        self.spatial_weight = nn.Parameter(
            torch.empty(self.num_nodes, self.kernel_size**2)
        )
        nn.init.normal_(self.channel_weight, mean=0.0, std=1e-3)
        nn.init.normal_(self.spatial_weight, mean=0.0, std=1e-3)

        self.base_kernel = nn.Parameter(
            torch.empty(self.channels, self.channels, self.kernel_size, self.kernel_size)
        )
        nn.init.dirac_(self.base_kernel)

        # Private CPU generator: the only source of randomness, consumed only
        # by update_memory. It participates in state_dict via extra state.
        self._generator = torch.Generator(device="cpu")
        self._generator.manual_seed(seed)

    # ------------------------------------------------------------------ state
    def get_extra_state(self):
        """Expose the private generator so checkpoints replay updates exactly."""
        return {"rng_state": self._generator.get_state()}

    def set_extra_state(self, state) -> None:
        if not isinstance(state, dict) or "rng_state" not in state:
            raise ValueError("extra state must contain 'rng_state'")
        self._generator.set_state(state["rng_state"])

    # ------------------------------------------------------------ validation
    def _validate_features(self, support_features, query_features):
        _finite_float(support_features, "support_features")
        _finite_float(query_features, "query_features")
        if support_features.ndim != 4:
            raise ValueError("support_features must have shape [K,C,h,w]")
        shots, channels, height, width = support_features.shape
        if not 1 <= shots <= self.max_shots:
            raise ValueError("support_features shot count exceeds max_shots")
        if channels != self.channels:
            raise ValueError("support_features channel count mismatch")
        if (height, width) != self.feature_size:
            raise ValueError("support_features spatial size must equal feature_size")
        if query_features.ndim != 4 or query_features.shape != (1, channels, height, width):
            raise ValueError("query_features must have shape [1,C,h,w] matching support")
        if query_features.device != support_features.device:
            raise ValueError("support and query must share a device")
        if query_features.dtype != support_features.dtype:
            raise ValueError("support and query must share a dtype")

    def _validate_masks(self, support_masks, shots, device):
        if not isinstance(support_masks, torch.Tensor):
            raise ValueError("support_masks must be a tensor")
        if support_masks.ndim != 3 or support_masks.shape[0] != shots:
            raise ValueError("support_masks must have shape [K,H,W]")
        if support_masks.device != device:
            raise ValueError("support_masks must share the feature device")
        if support_masks.dtype not in (torch.bool,) and not support_masks.is_floating_point():
            raise ValueError("support_masks must be bool or floating point")
        if not ((support_masks == 0) | (support_masks == 1)).all():
            raise ValueError("support_masks must be binary")

    # ------------------------------------------------------------- centroids
    def _seed_indices(self, positions: torch.Tensor, count: int) -> list[int]:
        """Deterministic 2D farthest-point seeds; ties break to lowest order."""
        coordinates = positions.to(dtype=torch.float64)
        mean = coordinates.mean(dim=0)
        distances = (coordinates - mean).square().sum(dim=-1)
        selected = [int(torch.argmin(distances).item())]
        min_distance = (coordinates - coordinates[selected[0]]).square().sum(dim=-1)
        min_distance[selected[0]] = -1.0
        for _ in range(count - 1):
            best = min_distance.max()
            tied = torch.nonzero(min_distance == best, as_tuple=False).flatten()
            index = int(tied[0].item())
            selected.append(index)
            new_distance = (coordinates - coordinates[index]).square().sum(dim=-1)
            min_distance = torch.minimum(min_distance, new_distance)
            min_distance[selected] = -1.0
        return selected

    def _shot_centroids(self, feature: torch.Tensor, mask: torch.Tensor):
        """SLIC-style feature clustering inside one support mask (Eqs. 10/11)."""
        height, width = feature.shape[1], feature.shape[2]
        latent = (
            F.adaptive_avg_pool2d(mask[None, None].to(feature.dtype), (height, width))[0, 0] > 0
        )
        positions = torch.nonzero(latent, as_tuple=False)
        latent_foreground = positions.shape[0]
        if latent_foreground == 0:
            raise ValueError("each support mask must contain latent foreground")
        original_area = int(mask.sum().item())
        count = min(
            self.max_centroids,
            max(1, original_area // self.pixels_per_centroid),
            latent_foreground,
        )
        pixels = feature[:, positions[:, 0], positions[:, 1]].T
        selected = self._seed_indices(positions, count)
        centers = pixels[selected]
        for _ in range(self.clustering_iterations):
            distances = (pixels[:, None, :] - centers[None, :, :]).square().sum(dim=-1)
            weights = torch.softmax(-distances, dim=0)
            centers = weights.T @ pixels
        return centers, positions, count

    # ------------------------------------------------------------- reasoning
    def _reason(self, nodes: torch.Tensor, valid: torch.Tensor):
        """Eq. (12) raw similarity and Eq. (13) node-axis gate + residual."""
        active = nodes.masked_fill(~valid[:, None], 0)
        projected1 = self.graph_query(active)
        projected2 = self.graph_key(active)
        edges = projected1 @ projected2.T
        edges = edges.masked_fill(~valid[:, None] | ~valid[None, :], 0)
        message = edges @ self.graph_transform(active)
        logits = message.masked_fill(~valid[:, None], -torch.inf)
        gate = torch.softmax(logits, dim=0)
        refined = active + gate * active
        return refined

    def _kernel(self, refined: torch.Tensor):
        """Eq. (14): spatial-only softmax over the two branches."""
        transformed = self.channel_transform(refined)
        channel_branch = transformed.T @ self.channel_weight
        spatial_branch = refined.T @ self.spatial_weight
        logits = channel_branch[:, None, :] + spatial_branch[None, :, :]
        attention = torch.softmax(logits, dim=-1)
        attention = attention.reshape(
            self.channels, self.channels, self.kernel_size, self.kernel_size
        )
        return attention, channel_branch, spatial_branch

    # ---------------------------------------------------------------- forward
    def forward(self, support_features, query_features, support_masks, bank_class_id: int):
        bank = _class_id(bank_class_id, self.num_classes)
        self._validate_features(support_features, query_features)
        shots = support_features.shape[0]
        self._validate_masks(support_masks, shots, support_features.device)

        device = support_features.device
        dtype = support_features.dtype

        centroids = []
        support_nodes = torch.zeros(
            self.max_shots * self.max_centroids, self.channels, device=device, dtype=dtype
        )
        support_valid = torch.zeros(
            self.max_shots * self.max_centroids, dtype=torch.bool, device=device
        )
        counts = []
        for shot in range(shots):
            shot_centroids, _, count = self._shot_centroids(
                support_features[shot], support_masks[shot]
            )
            centroids.append(shot_centroids)
            start = shot * self.max_centroids
            support_nodes[start : start + count] = shot_centroids
            support_valid[start : start + count] = True
            counts.append(count)

        # Class memory blocks: read every valid slot of the *other* classes.
        # The query class is already represented by its support foreground.
        memory_nodes = self.memory.reshape(-1, self.channels)
        memory_valid = self.valid.reshape(-1).clone()
        memory_valid = memory_valid.view(self.num_classes, self.memory_per_class)
        memory_valid[bank] = False
        memory_valid = memory_valid.reshape(-1)

        # Fixed spatial linear over the flattened query, per feature channel.
        flattened = query_features[0].flatten(1)  # [C, Hf*Wf]
        query_nodes = self.query_linear(flattened).T  # [Nq, C]

        nodes = torch.cat((support_nodes, memory_nodes, query_nodes), dim=0)
        valid = torch.cat(
            (
                support_valid,
                memory_valid,
                torch.ones(self.query_nodes, dtype=torch.bool, device=device),
            )
        )

        refined = self._reason(nodes, valid)
        attention, _, _ = self._kernel(refined)
        kernel = attention * self.base_kernel
        features = F.conv2d(
            query_features, kernel, padding=self.kernel_size // 2
        )

        all_centroids = (
            torch.cat(centroids, dim=0)
            if centroids
            else torch.zeros(0, self.channels, device=device, dtype=dtype)
        )
        diagnostics = {
            "num_shots": int(shots),
            "num_support_centroids": int(all_centroids.shape[0]),
            "num_valid_memory": int(memory_valid.sum().item()),
            "num_query_nodes": int(self.query_nodes),
            "num_valid_nodes": int(valid.sum().item()),
            "num_classes": int(self.num_classes),
        }
        return {
            "features": features,
            "centroids": all_centroids,
            "diagnostics": diagnostics,
        }

    # ----------------------------------------------------------------- memory
    @torch.no_grad()
    def update_memory(self, class_id: int, centroids) -> None:
        """Explicitly replace the five slots of one class (training only).

        Five candidates are drawn from the private CPU generator: without
        replacement when at least ``memory_per_class`` are supplied, otherwise
        with replacement. Candidates are detached before writing, so no
        gradient flows into memory. Nested generators/global RNG are never
        touched.
        """
        bank = _class_id(class_id, self.num_classes)
        if not self.training:
            raise RuntimeError("update_memory is only allowed in training mode")
        _finite_float(centroids, "centroids")
        if centroids.ndim != 2 or centroids.shape[1] != self.channels:
            raise ValueError("centroids must have shape [N,C]")
        if centroids.shape[0] == 0:
            raise ValueError("centroids must be non-empty")
        candidates = centroids.detach().to(device="cpu", dtype=self.memory.dtype)
        total = candidates.shape[0]
        if total >= self.memory_per_class:
            picked = torch.randperm(total, generator=self._generator)[: self.memory_per_class]
        else:
            picked = torch.randint(
                low=0,
                high=total,
                size=(self.memory_per_class,),
                generator=self._generator,
            )
        rows = candidates[picked].to(self.memory.device)
        self.memory[bank] = rows
        self.valid[bank] = True

    def extra_repr(self) -> str:
        return (
            f"channels={self.channels}, num_classes={self.num_classes}, "
            f"max_shots={self.max_shots}, query_nodes={self.query_nodes}, "
            f"num_nodes={self.num_nodes}"
        )
