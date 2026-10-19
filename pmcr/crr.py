"""Class-relation reasoning with explicit, checkpointed class memory.

Prototype choices where PMCR is underspecified: feature-only soft clustering
(not SLIC), learned spatial-attention query pooling instead of a fixed spatial
Wq, and kernel attention normalized jointly over the output and input channel
axes at each kernel position. The paper leaves the kernel-softmax axis
unspecified, so this is a chosen variant rather than a recovered detail: the
joint softmax spreads unit mass over C*C channel cells per kernel position, so
the kernel starts at a correspondingly lower scale than per-row input-channel
normalization. That lower init scale is accepted rather than compensated by a
gain factor (no C or C*C gain), and the ALP decoder scores cosine similarity,
which is scale-invariant. The additive logits stay exactly separable, so the
joint softmax factorizes into an outer product of the two per-branch channel
softmaxes (see _make_kernel). Memory is updated only by an explicit
update_memory call, never by forward (including training).
"""

import math

import torch
from torch import nn
from torch.nn import functional as F


class ClassRelationReasoning(nn.Module):
    """Adapt query convolution using support, other-class memory, and query nodes."""

    channels: int
    num_classes: int
    max_shots: int
    max_centroids: int
    memory_per_class: int
    query_nodes: int
    pixels_per_centroid: int
    clustering_iterations: int
    kernel_size: int
    node_capacity: int
    memory: torch.Tensor
    memory_valid: torch.Tensor
    query_pool: nn.Conv2d
    graph_left: nn.Linear
    graph_right: nn.Linear
    graph_transform: nn.Linear
    kernel_features: nn.Linear
    node_projection1: nn.Parameter
    node_projection2: nn.Parameter
    base_kernel: nn.Parameter

    def __init__(
        self,
        channels: int,
        num_classes: int,
        max_shots: int = 1,
        max_centroids: int = 10,
        memory_per_class: int = 5,
        query_nodes: int = 4,
        pixels_per_centroid: int = 80,
        clustering_iterations: int = 5,
        kernel_size: int = 3,
    ):
        super().__init__()
        config = locals().copy()
        for name in (
            "channels", "num_classes", "max_shots", "max_centroids",
            "memory_per_class", "query_nodes", "pixels_per_centroid",
            "clustering_iterations", "kernel_size",
        ):
            value = config[name]
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
            setattr(self, name, value)
        if kernel_size % 2 != 1:
            raise ValueError("kernel_size must be odd")
        self.node_capacity = (
            max_shots * max_centroids + num_classes * memory_per_class + query_nodes
        )
        self.query_pool = nn.Conv2d(channels, query_nodes, 1)
        self.graph_left = nn.Linear(channels, channels, bias=False)
        self.graph_right = nn.Linear(channels, channels, bias=False)
        self.graph_transform = nn.Linear(channels, channels, bias=False)
        self.kernel_features = nn.Linear(channels, channels, bias=False)
        self.node_projection1 = nn.Parameter(torch.empty(self.node_capacity, kernel_size**2))
        self.node_projection2 = nn.Parameter(torch.empty(self.node_capacity, kernel_size**2))
        self.base_kernel = nn.Parameter(torch.empty(channels, channels, kernel_size, kernel_size))
        nn.init.xavier_uniform_(self.node_projection1)
        nn.init.xavier_uniform_(self.node_projection2)
        nn.init.kaiming_uniform_(self.base_kernel, a=math.sqrt(5))
        self.register_buffer("memory", torch.zeros(num_classes, memory_per_class, channels))
        self.register_buffer("memory_valid", torch.zeros(num_classes, memory_per_class, dtype=torch.bool))

    def _validate_class(self, class_id):
        if isinstance(class_id, bool) or not isinstance(class_id, int) or not 0 <= class_id < self.num_classes:
            raise ValueError("class_id must index a configured class")

    @staticmethod
    def _finite_float(value, name):
        if not isinstance(value, torch.Tensor) or not value.is_floating_point():
            raise ValueError(f"{name} must be a floating-point tensor")
        if not torch.isfinite(value).all():
            raise ValueError(f"{name} must be finite")

    def _support_centroids(self, features, masks):
        """Spatial farthest-point seeds, then feature-only soft updates.

        Weights are exp(-||pixel-centroid||^2), normalized over pixels
        separately for each centroid. Masks and seed selection are discrete;
        selected feature values and every subsequent update retain gradients.
        """
        centroids, valid = [], []
        for feature, mask in zip(features, masks, strict=True):
            positions = torch.nonzero(mask.detach(), as_tuple=False)
            count = positions.shape[0]
            if count == 0:
                raise ValueError("each support mask must contain foreground")
            n = max(1, min(count // self.pixels_per_centroid, self.max_centroids, count))
            pixels = feature[:, positions[:, 0], positions[:, 1]].T
            # nonzero is lexicographic; argmax breaks ties by earliest pixel.
            with torch.no_grad():
                coordinates = positions.to(dtype=torch.float64)
                selected = []
                distances = torch.full((count,), float("inf"), device=feature.device, dtype=torch.float64)
                index = 0
                for _ in range(n):
                    selected.append(index)
                    distances = torch.minimum(distances, (coordinates - coordinates[index]).square().sum(-1))
                    distances[selected] = -1
                    index = int(distances.argmax().item())
            centers = pixels[selected]
            for _ in range(self.clustering_iterations):
                log_weights = -(pixels[:, None, :] - centers[None, :, :]).square().sum(-1)
                weights = torch.exp(log_weights - torch.logsumexp(log_weights, dim=0, keepdim=True))
                centers = weights.T @ pixels
            centroids.append(F.pad(centers, (0, 0, 0, self.max_centroids - n)))
            valid.append(torch.arange(self.max_centroids, device=feature.device) < n)
        return torch.stack(centroids), torch.stack(valid)

    def _reason_nodes(self, bag, valid):
        """Eq. 13 on a C x N bag, with softmax across valid nodes.

        PyTorch Linear(X) = X @ weight.T: graph_transform.weight.T is Wg
        in (E @ Ba.T @ Wg).T. E is raw similarity, not degree-normalized.
        """
        bag = bag.masked_fill(~valid[None, :], 0)
        nodes = bag.T
        edges = self.graph_left(nodes) @ self.graph_right(nodes).T
        logits = self.graph_transform(edges @ nodes).T
        attention = logits.masked_fill(~valid[None, :], -torch.inf).softmax(dim=-1)
        reasoned = (bag + attention * bag).masked_fill(~valid[None, :], 0)
        return reasoned, attention

    def _make_kernel(self, reasoned):
        transformed = self.kernel_features(reasoned.T).T
        first = (transformed @ self.node_projection1).reshape(self.channels, self.kernel_size, self.kernel_size)
        second = (reasoned @ self.node_projection2).reshape(self.channels, self.kernel_size, self.kernel_size)
        # [output channel, input channel, kernel row, kernel column].
        # Chosen axis (unspecified in the paper): one joint softmax over the
        # C*C output/input channel cells of each kernel position. Because the
        # additive logits are separable, this equals the outer product
        # softmax(first, dim=0) x softmax(second, dim=0), so both branches keep
        # a non-cancelling learning signal. No gain factor is applied.
        logits = first[:, None] + second[None, :]
        attention = logits.reshape(
            self.channels**2, self.kernel_size, self.kernel_size
        ).softmax(dim=0).reshape(self.channels, self.channels, self.kernel_size, self.kernel_size)
        return attention * self.base_kernel, attention

    def forward(self, support_features, query_features, support_masks, class_id: int):
        self._validate_class(class_id)
        self._finite_float(support_features, "support_features")
        self._finite_float(query_features, "query_features")
        if support_features.ndim != 4:
            raise ValueError("support_features must have shape [K,C,h,w]")
        shots, channels, height, width = support_features.shape
        if not 1 <= shots <= self.max_shots or channels != self.channels or min(height, width) < 1:
            raise ValueError("support shape exceeds configured shots/channels or has empty spatial axes")
        if query_features.shape != (1, channels, height, width):
            raise ValueError("query_features must have shape [1,C,h,w] matching support")
        if query_features.device != support_features.device or query_features.dtype != support_features.dtype:
            raise ValueError("support and query must share device and dtype")
        if not isinstance(support_masks, torch.Tensor) or support_masks.shape != (shots, height, width):
            raise ValueError("support_masks must have shape [K,h,w]")
        if support_masks.device != support_features.device:
            raise ValueError("support masks must share the feature device")
        if not ((support_masks == 0) | (support_masks == 1)).all():
            raise ValueError("support_masks must be binary")
        centroids, centroid_valid = self._support_centroids(support_features, support_masks)
        support_nodes = F.pad(centroids.reshape(-1, channels), (0, 0, 0, (self.max_shots - shots) * self.max_centroids))
        support_valid = F.pad(centroid_valid.reshape(-1), (0, (self.max_shots - shots) * self.max_centroids), value=False)
        memory_valid = self.memory_valid.clone()
        memory_valid[class_id] = False
        query_weights = self.query_pool(query_features).flatten(2).softmax(dim=-1)[0]
        query_nodes = query_weights @ query_features[0].flatten(1).T
        bag = torch.cat((support_nodes, self.memory.reshape(-1, channels), query_nodes), dim=0).T
        valid = torch.cat((support_valid, memory_valid.flatten(), torch.ones(self.query_nodes, dtype=torch.bool, device=bag.device)))
        reasoned, node_attention = self._reason_nodes(bag, valid)
        kernel, kernel_attention = self._make_kernel(reasoned)
        output = F.conv2d(query_features, kernel, padding=self.kernel_size // 2)
        return {
            "query_features": output,
            "centroids": centroids,
            "centroid_valid": centroid_valid,
            "kernel": kernel,
            "kernel_attention": kernel_attention,
            "node_attention": node_attention,
            "node_valid": valid,
        }

    @torch.no_grad()
    def update_memory(self, class_id: int, centroids, valid, generator=None):
        """Randomly replace up to memory_per_class slots of one class.

        Both candidate centroids and destination slots are sampled without
        replacement. An empty valid set is a no-op; untouched slots persist.
        A supplied torch.Generator controls both permutations (on its device).
        All copies are detached and buffers are included in state_dict.
        """
        self._validate_class(class_id)
        self._finite_float(centroids, "centroids")
        if centroids.ndim != 3 or centroids.shape[1:] != (self.max_centroids, self.channels) or not 1 <= centroids.shape[0] <= self.max_shots:
            raise ValueError("centroids must have shape [K,max_centroids,C] within max_shots")
        if not isinstance(valid, torch.Tensor) or valid.shape != centroids.shape[:2] or valid.dtype != torch.bool or valid.device != centroids.device:
            raise ValueError("valid must be a boolean mask matching centroids on the same device")
        candidates = centroids.detach()[valid].to(self.memory)
        n = min(candidates.shape[0], self.memory_per_class)
        if n == 0:
            return
        random_device = generator.device if generator is not None else self.memory.device
        source = torch.randperm(candidates.shape[0], generator=generator, device=random_device)[:n].to(self.memory.device)
        destination = torch.randperm(self.memory_per_class, generator=generator, device=random_device)[:n].to(self.memory.device)
        self.memory[class_id, destination] = candidates[source]
        self.memory_valid[class_id, destination] = True
