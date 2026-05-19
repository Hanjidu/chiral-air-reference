from __future__ import annotations

import torch
from torch import nn


def l2_normalize(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return x / x.norm(dim=-1, keepdim=True).clamp_min(eps)


class IdentityOperator(nn.Module):
    """No-op operator used as a retrieval baseline."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


class HouseholderOperator(nn.Module):
    """Single Householder reflection H(x)=x-2vv^T x / ||v||^2."""

    def __init__(self, dim: int):
        super().__init__()
        self.v = nn.Parameter(torch.randn(dim) * 0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        v = self.v
        denom = torch.dot(v, v).clamp_min(1e-8)
        projection = (x @ v).unsqueeze(-1) * v / denom
        return x - 2.0 * projection


class LinearOperator(nn.Module):
    """Unconstrained linear readout used as an expressive AIR reference."""

    def __init__(self, dim: int):
        super().__init__()
        self.weight = nn.Parameter(torch.eye(dim) + 0.01 * torch.randn(dim, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.weight.T


def contrastive_loss(
    query: torch.Tensor,
    target: torch.Tensor,
    temperature: float = 0.05,
) -> torch.Tensor:
    query = l2_normalize(query)
    target = l2_normalize(target)
    logits = query @ target.T / temperature
    labels = torch.arange(query.shape[0], device=query.device)
    return nn.functional.cross_entropy(logits, labels)

