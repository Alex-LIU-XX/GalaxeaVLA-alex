# SPDX-License-Identifier: LicenseRef-G0.5-Community-1.0
# Copyright (c) 2026 Galaxea

"""Read future token code-index caches for LFT training."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Union

import numpy as np
import torch


class FutureTokenCache:
    """Read-only cache of K future code indices per sample.

    Supported file forms:
      - `.pt`: a tensor `[N, K]`, a dict of `{key: [K]}` rows, or
        `{"future_tokens": tensor_or_dict}`.
      - `.npy`: an array `[N, K]`.

    Tensor caches are indexed by the dataset's global sample `idx`. Dict caches
    accept `idx`, `str(idx)`, or a `dataset_locator` key.
    """

    def __init__(self, path: Union[str, Path]) -> None:
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(
                f"future token cache not found: {self.path}\n"
                "  Hint: generate it with scripts/precompute_future_tokens.py "
                "or set G05_FUTURE_TOKEN_CACHE."
            )
        if self.path.suffix.lower() == ".npy":
            data = torch.as_tensor(np.load(self.path))
        else:
            data = torch.load(self.path, map_location="cpu", weights_only=False)
        if isinstance(data, dict) and "future_tokens" in data:
            data = data["future_tokens"]
        if not isinstance(data, (torch.Tensor, dict)):
            raise TypeError(
                f"future token cache must be a tensor or dict, got {type(data).__name__}"
            )
        self.data: Any = data

    def __len__(self) -> int:
        if isinstance(self.data, dict):
            return len(self.data)
        return int(self.data.shape[0])

    def get(
        self,
        idx: int,
        dataset_locator: Optional[str] = None,
    ) -> Optional[torch.Tensor]:
        """Return the K code indices for one sample, or None when absent."""
        if isinstance(self.data, dict):
            keys = []
            if dataset_locator is not None:
                keys.extend([dataset_locator, str(dataset_locator)])
            keys.extend([idx, str(idx)])
            for key in keys:
                if key in self.data:
                    return torch.as_tensor(self.data[key], dtype=torch.long)
            return None
        if idx < 0 or idx >= self.data.shape[0]:
            return None
        return self.data[idx].to(torch.long)

    def __getitem__(self, idx: int) -> torch.Tensor:
        row = self.get(idx)
        if row is None:
            raise KeyError(f"future token cache has no row for idx={idx}")
        return row


def attach_future_tokens(
    data: Dict[str, Any],
    cache: Optional[FutureTokenCache],
    num_tokens: Optional[int] = None,
) -> Dict[str, Any]:
    """Attach `future_tokens` to a raw sample before SamplesBuilder.build.

    If the dataset already supplies `future_tokens`, it is validated but not
    overwritten. Missing cache rows and wrong lengths fail loudly rather than
    silently training on a different number of future tokens.
    """
    tokens = data.get("future_tokens")
    if tokens is None:
        if cache is None:
            raise KeyError(
                "future token training requires either data['future_tokens'] or "
                "a configured future_token_cache_path"
            )
        tokens = cache.get(data.get("idx"), data.get("dataset_locator"))
        if tokens is None:
            raise KeyError(
                "future token cache has no row for sample "
                f"idx={data.get('idx')!r}, dataset_locator={data.get('dataset_locator')!r}"
            )
    tokens = torch.as_tensor(tokens, dtype=torch.long)
    if tokens.ndim != 1:
        raise ValueError(f"future_tokens must be 1D, got shape {tuple(tokens.shape)}")
    if num_tokens is not None and tokens.numel() != int(num_tokens):
        raise ValueError(
            f"future_tokens length {tokens.numel()} != configured future.num_tokens {num_tokens}"
        )
    data["future_tokens"] = tokens
    return data
