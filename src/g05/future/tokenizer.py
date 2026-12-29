# SPDX-License-Identifier: LicenseRef-G0.5-Community-1.0
# Copyright (c) 2026 Galaxea

"""Lightweight latent-to-token tokenizer for LFT teacher targets.

The teacher (for example V-JEPA Policy) produces future latents. This module
compresses them into K discrete code indices with a small cross-attention
resampler + vector quantizer + linear reconstructor. It is intentionally
standalone: G05 training only consumes the resulting code cache, so the
tokenizer is not part of the policy graph and adds no inference parameters.
"""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class FutureLatentTokenizer(nn.Module):
    """Map `[B, L, D]` future latents to `[B, K]` code indices.

    Args:
        latent_dim: teacher latent width.
        hidden_dim: internal resampler width.
        codebook_size: number of `<future_i>` tokens (C).
        num_tokens: number of future tokens per sample (K).
        num_heads: cross-attention heads.
        commitment_weight: VQ commitment loss weight.
        codebook_weight: VQ codebook loss weight.
    """

    def __init__(
        self,
        latent_dim: int,
        hidden_dim: int = 256,
        codebook_size: int = 1024,
        num_tokens: int = 8,
        num_heads: int = 4,
        commitment_weight: float = 0.25,
        codebook_weight: float = 1.0,
    ) -> None:
        super().__init__()
        if num_tokens <= 0:
            raise ValueError(f"num_tokens must be positive, got {num_tokens}")
        if codebook_size <= 0:
            raise ValueError(f"codebook_size must be positive, got {codebook_size}")
        if hidden_dim % num_heads != 0:
            raise ValueError(
                f"hidden_dim ({hidden_dim}) must be divisible by num_heads ({num_heads})"
            )

        self.latent_dim = int(latent_dim)
        self.hidden_dim = int(hidden_dim)
        self.codebook_size = int(codebook_size)
        self.num_tokens = int(num_tokens)
        self.commitment_weight = float(commitment_weight)
        self.codebook_weight = float(codebook_weight)

        self.latent_proj = nn.Linear(latent_dim, hidden_dim)
        self.queries = nn.Parameter(torch.randn(num_tokens, hidden_dim) * 0.02)
        self.cross_attn = nn.MultiheadAttention(
            hidden_dim,
            num_heads,
            batch_first=True,
        )
        self.norm = nn.LayerNorm(hidden_dim)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.codebook = nn.Embedding(codebook_size, hidden_dim)
        nn.init.normal_(self.codebook.weight, mean=0.0, std=0.02)
        self.decoder = nn.Linear(hidden_dim, latent_dim)

    def _quantize(self, z: torch.Tensor):
        # [B, K, H] -> [B, K, C]
        distances = torch.cdist(z, self.codebook.weight)
        token_ids = distances.argmin(dim=-1)
        quantized = self.codebook(token_ids)
        codebook_loss = F.mse_loss(quantized, z.detach())
        commitment_loss = F.mse_loss(quantized.detach(), z)
        vq_loss = (
            self.codebook_weight * codebook_loss
            + self.commitment_weight * commitment_loss
        )
        quantized_st = z + (quantized - z).detach()
        return token_ids, quantized_st, vq_loss

    def forward(
        self,
        latents: torch.Tensor,
        latent_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Encode future latents.

        Args:
            latents: `[B, L, D]` teacher future latents.
            latent_mask: optional `[B, L]` bool mask (True = valid).
        Returns:
            dict with `token_ids [B,K]`, `quantized [B,K,H]`, `recon [B,K,D]`,
            `loss`, `recon_loss`, `vq_loss`, and `code_usage` (fraction of K
            tokens in each code; useful for detecting codebook collapse).
        """
        if latents.ndim != 3:
            raise ValueError(f"latents must be [B, L, D], got {tuple(latents.shape)}")
        batch_size, seq_len, latent_dim = latents.shape
        if latent_dim != self.latent_dim:
            raise ValueError(
                f"latent_dim mismatch: expected {self.latent_dim}, got {latent_dim}"
            )
        if seq_len <= 0:
            raise ValueError("latents must have at least one token")

        projected = self.latent_proj(latents)
        queries = self.queries.unsqueeze(0).expand(batch_size, -1, -1)
        key_padding_mask = None
        if latent_mask is not None:
            if latent_mask.shape != (batch_size, seq_len):
                raise ValueError(
                    f"latent_mask must be [B, L]={tuple((batch_size, seq_len))}, "
                    f"got {tuple(latent_mask.shape)}"
                )
            key_padding_mask = ~latent_mask.bool()

        attn_out, _ = self.cross_attn(
            queries,
            projected,
            projected,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        z = self.norm(queries + attn_out)
        z = z + self.mlp(z)

        token_ids, quantized, vq_loss = self._quantize(z)
        recon = self.decoder(quantized)
        if seq_len == self.num_tokens:
            target = latents
        else:
            # Pool the variable-length teacher sequence to K targets so the
            # resampler is trained to summarize, not merely copy.
            target = F.adaptive_avg_pool1d(
                latents.transpose(1, 2), self.num_tokens
            ).transpose(1, 2)
        recon_loss = F.mse_loss(recon, target)
        loss = recon_loss + vq_loss

        with torch.no_grad():
            counts = torch.bincount(
                token_ids.reshape(-1),
                minlength=self.codebook_size,
            ).to(torch.float32)
            code_usage = counts / counts.sum().clamp_min(1.0)

        return {
            "token_ids": token_ids,
            "quantized": quantized,
            "recon": recon,
            "loss": loss,
            "recon_loss": recon_loss,
            "vq_loss": vq_loss,
            "code_usage": code_usage,
        }
