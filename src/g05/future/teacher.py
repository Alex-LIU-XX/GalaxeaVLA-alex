# SPDX-License-Identifier: LicenseRef-G0.5-Community-1.0
# Copyright (c) 2026 Galaxea

"""Minimal contract for an offline future-latent teacher.

LFT does not include a V-JEPA encoder/predictor. A teacher implementation only
needs to expose future latents `[B, L, D]` for a batch of observations; its
outputs are then encoded by `FutureLatentTokenizer` into the code cache consumed
by G05 training. Keeping this a Protocol avoids coupling GalaxeaVLA to an
external teacher package or checkpoint format.
"""

from __future__ import annotations

from typing import Any, Optional, Protocol

import torch


class FutureLatentTeacher(Protocol):
    """Protocol implemented by an external V-JEPA/teacher adapter."""

    def predict_future_latents(
        self,
        observations: Any,
        *,
        instructions: Optional[Any] = None,
        proprio: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Return future latents with shape `[B, L, D]`."""
        ...
