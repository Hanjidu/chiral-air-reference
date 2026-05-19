from __future__ import annotations

import torch

from .operators import l2_normalize


def retrieval_metrics(
    query: torch.Tensor,
    bank: torch.Tensor,
    gold_indices: torch.Tensor,
    top_k: tuple[int, ...] = (1, 5, 10),
) -> dict[str, float]:
    """Compute cosine top-k accuracy and MRR@max(top_k)."""
    query = l2_normalize(query)
    bank = l2_normalize(bank)
    k_max = max(top_k)
    scores = query @ bank.T
    ranking = scores.topk(k=k_max, dim=-1).indices

    result: dict[str, float] = {"num_examples": float(query.shape[0])}
    gold = gold_indices.view(-1, 1)
    for k in top_k:
        hit = (ranking[:, :k] == gold).any(dim=1).float().mean().item()
        result[f"top_{k}_accuracy"] = hit

    rr = torch.zeros(query.shape[0], device=query.device)
    matches = ranking == gold
    rows, cols = torch.where(matches)
    if rows.numel() > 0:
        rr[rows] = 1.0 / (cols.float() + 1.0)
    result[f"mrr_at_{k_max}"] = rr.mean().item()
    return result

