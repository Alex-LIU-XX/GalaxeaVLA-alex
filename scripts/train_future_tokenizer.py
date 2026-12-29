#!/usr/bin/env python3
"""Train the LFT future-latent tokenizer from precomputed teacher latents.

Input: a `.pt`/`.npy` tensor (or `{"latents": ...}` checkpoint) with shape
`[N, L, D]`. Teacher extraction (e.g. V-JEPA Policy) is intentionally outside
this repository; this script only learns the latent -> code mapping.

Example:
    .venv/bin/python scripts/train_future_tokenizer.py \
      --latents data/lft/libero_future_latents.pt \
      --output checkpoints/future_tokenizer.pt \
      --num-tokens 8 --codebook-size 1024
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from g05.future.tokenizer import FutureLatentTokenizer


def _load_tensor(path: str) -> torch.Tensor:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"latent file not found: {p}")
    if p.suffix.lower() == ".npy":
        data = torch.as_tensor(np.load(p))
    else:
        data = torch.load(p, map_location="cpu", weights_only=False)
    if isinstance(data, dict):
        for key in ("latents", "future_latents", "data"):
            if key in data:
                data = data[key]
                break
    if not isinstance(data, torch.Tensor):
        raise TypeError(f"expected a tensor of latents, got {type(data).__name__}")
    if data.ndim != 3:
        raise ValueError(f"latents must be [N, L, D], got {tuple(data.shape)}")
    return data.float()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--latents", required=True, help="teacher latents [N,L,D] (.pt/.npy)")
    parser.add_argument("--output", required=True, help="tokenizer checkpoint path")
    parser.add_argument("--num-tokens", type=int, default=8)
    parser.add_argument("--codebook-size", type=int, default=1024)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--val-fraction", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device(
        args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    latents = _load_tensor(args.latents)
    n = latents.shape[0]
    if n < 2:
        raise ValueError("need at least 2 latent samples to train a tokenizer")

    val_n = max(1, int(n * args.val_fraction)) if args.val_fraction > 0 else 0
    if n - val_n < 1:
        val_n = 0
    train_t = latents[: n - val_n]
    val_t = latents[n - val_n :] if val_n else None

    model = FutureLatentTokenizer(
        latent_dim=latents.shape[-1],
        hidden_dim=args.hidden_dim,
        codebook_size=args.codebook_size,
        num_tokens=args.num_tokens,
        num_heads=args.num_heads,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    train_loader = DataLoader(
        TensorDataset(train_t),
        batch_size=min(args.batch_size, len(train_t)),
        shuffle=True,
        drop_last=False,
    )

    for epoch in range(args.epochs):
        model.train()
        total = 0.0
        batches = 0
        for (batch,) in train_loader:
            batch = batch.to(device)
            out = model(batch)
            optimizer.zero_grad(set_to_none=True)
            out["loss"].backward()
            optimizer.step()
            total += float(out["loss"].item())
            batches += 1
        msg = f"epoch {epoch + 1}/{args.epochs} loss={total / max(batches, 1):.4f}"
        if val_t is not None:
            model.eval()
            with torch.no_grad():
                val_out = model(val_t.to(device))
            msg += f" val_loss={float(val_out['loss'].item()):.4f}"
        print(msg)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "state_dict": model.state_dict(),
        "config": {
            "latent_dim": int(latents.shape[-1]),
            "hidden_dim": args.hidden_dim,
            "codebook_size": args.codebook_size,
            "num_tokens": args.num_tokens,
            "num_heads": args.num_heads,
        },
    }
    torch.save(payload, out_path)
    print(f"saved tokenizer to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
