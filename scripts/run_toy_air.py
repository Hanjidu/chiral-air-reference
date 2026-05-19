from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from tqdm import trange

from chiral_air.metrics import retrieval_metrics
from chiral_air.operators import (
    HouseholderOperator,
    IdentityOperator,
    LinearOperator,
    contrastive_loss,
)
from chiral_air.toy import make_toy_embeddings


def build_operator(name: str, dim: int) -> torch.nn.Module:
    if name == "identity":
        return IdentityOperator()
    if name == "householder":
        return HouseholderOperator(dim)
    if name == "linear":
        return LinearOperator(dim)
    raise ValueError(f"unknown operator: {name}")


def train_operator(
    operator: torch.nn.Module,
    query: torch.Tensor,
    target: torch.Tensor,
    epochs: int,
    lr: float,
) -> torch.nn.Module:
    if not any(p.requires_grad for p in operator.parameters()):
        return operator
    optimizer = torch.optim.AdamW(operator.parameters(), lr=lr, weight_decay=1e-4)
    for _ in trange(epochs, desc="training"):
        optimizer.zero_grad(set_to_none=True)
        loss = contrastive_loss(operator(query), target)
        loss.backward()
        optimizer.step()
    return operator


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--operator", choices=["identity", "householder", "linear"], default="linear")
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--n-examples", type=int, default=512)
    parser.add_argument("--n-bank", type=int, default=2048)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out", default="outputs/toy_air_metrics.json")
    args = parser.parse_args()

    data = make_toy_embeddings(
        n_examples=args.n_examples,
        n_bank=args.n_bank,
        dim=args.dim,
        seed=args.seed,
    )
    train_n = int(args.n_examples * 0.8)
    train_slice = slice(0, train_n)
    test_slice = slice(train_n, args.n_examples)

    operator = build_operator(args.operator, args.dim)
    operator = train_operator(
        operator,
        data["inverse_query"][train_slice],
        data["subject"][train_slice],
        epochs=args.epochs,
        lr=args.lr,
    )

    with torch.no_grad():
        direct = retrieval_metrics(
            data["inverse_query"][test_slice],
            data["bank"],
            data["gold"][test_slice],
        )
        mapped = retrieval_metrics(
            operator(data["inverse_query"][test_slice]),
            data["bank"],
            data["gold"][test_slice],
        )

    result = {
        "setting": vars(args),
        "direct_inverse": direct,
        "mapped_inverse": mapped,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
