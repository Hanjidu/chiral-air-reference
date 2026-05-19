import torch

from chiral_air.metrics import retrieval_metrics
from chiral_air.toy import make_toy_embeddings


def test_toy_shapes_and_metrics():
    data = make_toy_embeddings(n_examples=16, n_bank=64, dim=8, seed=1)
    assert data["inverse_query"].shape == (16, 8)
    result = retrieval_metrics(data["forward_query"], data["bank"], data["gold"], top_k=(1, 5))
    assert 0.0 <= result["top_1_accuracy"] <= 1.0
    assert 0.0 <= result["top_5_accuracy"] <= 1.0
    assert torch.isfinite(data["bank"]).all()

