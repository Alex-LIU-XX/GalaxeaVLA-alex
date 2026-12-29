#!/usr/bin/env python3
"""Encode precomputed future latents into the LFT code-index cache.

The output `.pt` is a `[N, K]` tensor of code indices (0..C-1), which
`FutureTokenCache` / `GalaxeaCoTProcessor` load by sample `idx`.

Example:
    .venv/bin/python scripts/precompute_future_tokens.py \
      --latents data/lft/libero_future_latents.pt \
      --tokenizer checkpoints/future_tokenizer.pt \
      --output data/lft/libero_future_tokens.pt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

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
    if not isinstance(data, torch.Tensor) or data.ndim != 3:
        raise ValueError("latents must be a [N, L, D] tensor")
    return data.float()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--latents", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    device = torch.device(
        args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    checkpoint = torch.load(args.tokenizer, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict) or "state_dict" not in checkpoint or "config" not in checkpoint:
        raise ValueError(
            "tokenizer checkpoint must contain {'state_dict', 'config'}; "
            "train it with scripts/train_future_tokenizer.py"
        )
    model = FutureLatentTokenizer(**checkpoint["config"]).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    latents = _load_tensor(args.latents)
    chunks = []
    with torch.no_grad():
        for start in range(0, len(latents), args.batch_size):
            batch = latents[start : start + args.batch_size].to(device)
            out = model(batch)
            chunks.append(out["token_ids"].cpu())
    tokens = torch.cat(chunks, dim=0)
    expected_k = int(checkpoint["config"].get("num_tokens", tokens.shape[1]))
    if tokens.shape[1] != expected_k:
        raise RuntimeError(f"expected K={expected_k}, got {tokens.shape[1]}")

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(tokens, out_path)
    print(
        f"saved {tuple(tokens.shape)} code indices to {out_path} "
        f"(codebook_size={checkpoint['config'].get('codebook_size')})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
