from __future__ import annotations

import torch

from .operators import l2_normalize


def random_orthogonal(dim: int, seed: int = 0) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    matrix = torch.randn(dim, dim, generator=generator)
    q, r = torch.linalg.qr(matrix)
    sign = torch.sign(torch.diag(r)).clamp(min=0) * 2 - 1
    return q * sign


def make_toy_embeddings(
    n_examples: int = 512,
    n_bank: int = 2048,
    dim: int = 64,
    noise: float = 0.05,
    seed: int = 0,
) -> dict[str, torch.Tensor]:
    """Create a synthetic inverse-retrieval problem with a hidden adjoint map."""
    generator = torch.Generator().manual_seed(seed)
    bank = l2_normalize(torch.randn(n_bank, dim, generator=generator))
    gold = torch.randperm(n_bank, generator=generator)[:n_examples]
    subjects = bank[gold]
    transform = random_orthogonal(dim, seed=seed + 13)
    inverse_query = l2_normalize(subjects @ transform.T + noise * torch.randn(n_examples, dim, generator=generator))
    forward_query = l2_normalize(subjects + noise * torch.randn(n_examples, dim, generator=generator))
    return {
        "bank": bank,
        "gold": gold,
        "subject": subjects,
        "forward_query": forward_query,
        "inverse_query": inverse_query,
        "transform": transform,
    }

