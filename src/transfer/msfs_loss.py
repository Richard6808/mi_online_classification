from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class MSFSConfig:
    loss_min: float = 0.5
    weight: float = 1.0
    eps: float = 1e-12


class MSFSLoss(nn.Module):
    """Silhouette-optimized per-feature target positions from Xu & Yu (2026)."""

    def __init__(self, config: MSFSConfig | None = None):
        super().__init__()
        self.config = config or MSFSConfig()

    def optimal_positions(self, features: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        if features.ndim != 2 or labels.ndim != 1 or features.shape[0] != labels.shape[0]:
            raise ValueError("features must be (batch, feature) and labels must be (batch,)")
        n, n_features = features.shape
        labels = labels.to(device=features.device, dtype=torch.long)
        classes, inverse, counts = torch.unique(labels, sorted=True, return_inverse=True, return_counts=True)
        if classes.numel() < 2 or torch.any(counts <= 1):
            raise ValueError("MSFS requires at least two classes and at least two samples per class")

        # D[j,f,k] is the one-dimensional distance from candidate position j
        # to sample k along feature dimension f.
        values = features.detach()
        distances = torch.abs(values[:, None, :] - values[None, :, :]).permute(0, 2, 1)
        same = inverse[:, None] == inverse[None, :]
        same.fill_diagonal_(False)
        within_count = same.sum(dim=1).to(features.dtype)
        a = torch.einsum("jfk,ik->ifj", distances, same.to(features.dtype))
        a = a / within_count[:, None, None]

        class_mask = inverse[:, None] == torch.arange(classes.numel(), device=features.device)[None, :]
        class_counts = class_mask.sum(dim=0).to(features.dtype)
        class_means = torch.einsum("jfk,kq->jfq", distances, class_mask.to(features.dtype))
        class_means = class_means / class_counts[None, None, :]
        # For each target sample i and candidate position j, take the nearest
        # other class mean-distance as b_i.
        different_class = inverse[:, None] != torch.arange(classes.numel(), device=features.device)[None, :]
        means_for_samples = class_means[:, :, None, :].expand(-1, -1, n, -1)
        means_for_samples = means_for_samples.masked_fill(~different_class[None, None, :, :], torch.inf)
        b = means_for_samples.min(dim=-1).values.permute(2, 1, 0)
        denom = torch.maximum(a, b)
        silhouettes = torch.where(denom > self.config.eps, (b - a) / denom.clamp_min(self.config.eps), 0.0)
        best_candidate = silhouettes.argmax(dim=-1)  # (sample, feature)
        candidate_values = values.T[torch.arange(n_features, device=features.device)[None, :], best_candidate]
        return candidate_values.detach()

    def forward(self, features: torch.Tensor, labels: torch.Tensor, ce_loss: torch.Tensor):
        if float(ce_loss.detach()) >= self.config.loss_min:
            return ce_loss, ce_loss.new_zeros(()), False
        labels = labels.to(device=features.device, dtype=torch.long)
        _, _, counts = torch.unique(labels, return_inverse=True, return_counts=True)
        if counts.numel() < 2 or torch.any(counts <= 1):
            return ce_loss, ce_loss.new_zeros(()), False
        targets = self.optimal_positions(features, labels)
        position_loss = torch.mean((features - targets) ** 2)
        return ce_loss + self.config.weight * position_loss, position_loss, True

\n