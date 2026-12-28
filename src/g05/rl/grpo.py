"""GRPO core math for G0.5 autoregressive policies.

Reference: Group Relative Policy Optimization (Shao et al., 2024) adapted to
token-level autoregressive action chunks without a critic:

  A_i = (R_i - mean(R_group)) / (std(R_group) + eps)
  ratio_t = exp(logp_t - old_logp_t)
  L = -mean_t[min(ratio_t * A, clip(ratio_t, 1-c, 1+c) * A)]
      + kl_beta * KL_t(pi || pi_ref)

Only valid action tokens are included (mask=True); stop delimiters and padding
are excluded by the caller's mask.
"""
from __future__ import annotations

import math
from typing import Dict, Tuple

import torch
import torch.nn.functional as F


def group_relative_advantages(
    rewards: torch.Tensor,
    group_size: int,
    *,
    eps: float = 1e-6,
    min_group_std: float = 1e-6,
    normalize: bool = True,
    filter_zero_variance: bool = True,
) -> Dict[str, torch.Tensor]:
    """Compute group-relative advantages for GRPO.

    Args:
        rewards: [num_groups, group_size] or flat [num_groups * group_size].
        group_size: number of candidates sampled per prompt.
        eps: numerical epsilon for standardization.
        min_group_std: groups with std below this are marked invalid when
            filter_zero_variance is True.
        normalize: if False, use R_i - mean(R_group) without dividing by std.
        filter_zero_variance: discard groups with (near) zero variance.

    Returns:
        dict with:
          advantages: [num_groups, group_size]
          valid: [num_groups] bool
          mean/std: [num_groups]
    """
    if group_size < 2:
        raise ValueError(f"group_size must be >= 2, got {group_size}")
    r = torch.as_tensor(rewards, dtype=torch.float32)
    if r.ndim == 1:
        if r.numel() % group_size != 0:
            raise ValueError(
                f"flat rewards length {r.numel()} is not divisible by group_size={group_size}"
            )
        r = r.view(-1, group_size)
    elif r.ndim != 2 or r.shape[1] != group_size:
        raise ValueError(f"rewards must have shape [num_groups, {group_size}], got {tuple(r.shape)}")

    mean = r.mean(dim=1, keepdim=True)
    std = r.std(dim=1, keepdim=True, unbiased=False)
    if filter_zero_variance:
        valid = std.squeeze(1) >= float(min_group_std)
    else:
        valid = torch.ones(r.shape[0], dtype=torch.bool, device=r.device)

    if normalize:
        adv = (r - mean) / (std + float(eps))
    else:
        adv = r - mean
    adv = adv * valid.unsqueeze(1).to(adv.dtype)
    return {
        "advantages": adv,
        "valid": valid,
        "mean": mean.squeeze(1),
        "std": std.squeeze(1),
    }


def gather_token_logprobs(logits: torch.Tensor, target_ids: torch.Tensor) -> torch.Tensor:
    """Return log-softmax probability of target tokens.

    Args:
        logits: [..., V] float logits
        target_ids: [...] long token ids
    Returns:
        logprobs: [...] float32
    """
    if target_ids.shape != logits.shape[:-1]:
        raise ValueError(
            f"target_ids shape {tuple(target_ids.shape)} must equal logits shape[:-1] "
            f"{tuple(logits.shape[:-1])}"
        )
    logp = F.log_softmax(logits.float(), dim=-1)
    return logp.gather(-1, target_ids.long().unsqueeze(-1)).squeeze(-1)


def grpo_token_loss(
    logp: torch.Tensor,
    old_logp: torch.Tensor,
    ref_logp: torch.Tensor | None,
    advantages: torch.Tensor,
    mask: torch.Tensor,
    *,
    clip_ratio: float = 0.2,
    kl_beta: float = 0.01,
    kl_type: str = "k3",
    loss_agg: str = "token_mean",
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Token-level clipped GRPO objective with reference KL penalty.

    Args:
        logp: [B, T] current policy per-token logprobs (requires grad).
        old_logp: [B, T] behaviour policy per-token logprobs (stop-grad).
        ref_logp: [B, T] reference policy per-token logprobs, or None when
            kl_beta == 0.
        advantages: [B] group-relative advantage for each sequence.
        mask: [B, T] bool/float mask; True/1 for valid action tokens.
        clip_ratio: PPO-style epsilon around ratio=1.
        kl_beta: KL penalty coefficient.
        kl_type: "k3" (Schulman unbiased-ish estimator) or "k1".
        loss_agg: "token_mean" or "sequence_mean".

    Returns:
        (loss, stats)
    """
    if logp.shape != old_logp.shape or logp.shape != mask.shape:
        raise ValueError(
            f"shape mismatch: logp={tuple(logp.shape)} old={tuple(old_logp.shape)} mask={tuple(mask.shape)}"
        )
    if advantages.ndim != 1 or advantages.shape[0] != logp.shape[0]:
        raise ValueError(
            f"advantages must be [B]={logp.shape[0]}, got {tuple(advantages.shape)}"
        )
    if kl_type not in ("k3", "k1"):
        raise ValueError(f"kl_type must be 'k3' or 'k1', got {kl_type!r}")
    if loss_agg not in ("token_mean", "sequence_mean"):
        raise ValueError(f"loss_agg must be 'token_mean' or 'sequence_mean', got {loss_agg!r}")
    if clip_ratio < 0 or kl_beta < 0:
        raise ValueError("clip_ratio and kl_beta must be non-negative")

    mask_f = mask.to(dtype=torch.float32)
    if mask_f.ndim != 2:
        raise ValueError(f"mask must be 2D, got {tuple(mask.shape)}")
    valid_tokens = mask_f.sum()
    adv = advantages.to(dtype=logp.dtype).unsqueeze(1)

    logp_f = logp.float()
    old_f = old_logp.detach().float()
    log_ratio = (logp_f - old_f).clamp(-20.0, 20.0)
    ratio = torch.exp(log_ratio)
    surr1 = ratio * adv.float()
    surr2 = torch.clamp(ratio, 1.0 - clip_ratio, 1.0 + clip_ratio) * adv.float()
    policy_tok = -torch.minimum(surr1, surr2)

    if kl_beta > 0:
        if ref_logp is None:
            raise ValueError("ref_logp is required when kl_beta > 0")
        if ref_logp.shape != logp.shape:
            raise ValueError(
                f"ref_logp shape {tuple(ref_logp.shape)} != logp shape {tuple(logp.shape)}"
            )
        ref_f = ref_logp.detach().float()
        diff = (ref_f - logp_f).clamp(-20.0, 20.0)
        if kl_type == "k3":
            kl_tok = torch.exp(diff) - diff - 1.0
        else:
            kl_tok = -diff  # logp - ref_logp
        kl_tok = kl_tok.clamp(min=0.0) if kl_type == "k3" else kl_tok
    else:
        kl_tok = torch.zeros_like(logp_f)

    total_tok = policy_tok + float(kl_beta) * kl_tok

    if valid_tokens.item() == 0:
        loss = (logp_f * 0.0).sum() + (old_f * 0.0).sum()
        if ref_logp is not None:
            loss = loss + (ref_logp.float() * 0.0).sum()
        zeros = {
            "policy_loss": 0.0, "kl_loss": 0.0, "ratio_mean": 1.0, "ratio_min": 1.0,
            "ratio_max": 1.0, "clip_frac": 0.0, "approx_kl": 0.0, "valid_tokens": 0.0,
            "advantage_mean": float(adv.mean().item()) if adv.numel() else 0.0,
            "masked_frac": 1.0,
        }
        return loss, zeros

    if loss_agg == "token_mean":
        loss = (total_tok * mask_f).sum() / valid_tokens
    else:
        per_seq = (total_tok * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)
        loss = per_seq.mean()

    with torch.no_grad():
        denom = valid_tokens.clamp(min=1.0)
        clipped = ((ratio > 1.0 + clip_ratio) | (ratio < 1.0 - clip_ratio)).float()
        ratio_masked = (ratio * mask_f).sum() / denom
        approx_kl = ((logp_f - ref_f) * mask_f).sum() / denom if ref_logp is not None else torch.zeros((), device=logp.device)
        stats = {
            "policy_loss": float(((policy_tok * mask_f).sum() / denom).item()),
            "kl_loss": float(((kl_tok * mask_f).sum() / denom).item()),
            "ratio_mean": float(ratio_masked.item()),
            "ratio_min": float(ratio[mask_f > 0].min().item()),
            "ratio_max": float(ratio[mask_f > 0].max().item()),
            "clip_frac": float(((clipped * mask_f).sum() / denom).item()),
            "approx_kl": float(approx_kl.item()),
            "valid_tokens": float(valid_tokens.item()),
            "advantage_mean": float(adv.mean().item()),
            "masked_frac": float(1.0 - valid_tokens.item() / max(1, mask_f.numel())),
        }
    return loss, stats
