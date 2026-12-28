"""Minimal, dependency-light LoRA wrapper for G05 AR GRPO.

Why not peft: G05 uses custom MixtureQwen35 modules with custom embed/decode and
SparseKVCache methods; wrapping individual nn.Linear layers keeps all existing
methods intact, guarantees exact zero-init behavior, and makes reference logprobs
available by simply disabling the low-rank term on the same model copy.
"""
from __future__ import annotations

import contextlib
import math
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    """Frozen Linear + trainable low-rank residual (zero-initialized B)."""

    def __init__(self, base: nn.Linear, rank: int = 8, alpha: float = 16.0, dropout: float = 0.0):
        super().__init__()
        if not isinstance(base, nn.Linear):
            raise TypeError(f"LoRALinear expects nn.Linear, got {type(base)}")
        if rank <= 0:
            raise ValueError(f"rank must be > 0, got {rank}")
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.rank = int(rank)
        self.scaling = float(alpha) / float(rank)
        self.dropout_p = float(dropout)
        weight = base.weight
        self.lora_A = nn.Parameter(torch.empty(rank, self.in_features, dtype=weight.dtype, device=weight.device))
        self.lora_B = nn.Parameter(torch.zeros(self.out_features, rank, dtype=weight.dtype, device=weight.device))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self._lora_enabled = True

    @property
    def weight(self) -> torch.Tensor:
        return self.base.weight

    @property
    def bias(self):
        return self.base.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if self._lora_enabled:
            h = F.dropout(x, p=self.dropout_p, training=self.training) if self.dropout_p > 0 else x
            delta = F.linear(F.linear(h, self.lora_A), self.lora_B) * self.scaling
            out = out + delta.to(out.dtype)
        return out

    def extra_repr(self) -> str:
        return (
            f"in={self.in_features}, out={self.out_features}, rank={self.rank}, "
            f"scaling={self.scaling}, enabled={self._lora_enabled}"
        )


def inject_lora(
    root: nn.Module,
    target_names: Sequence[str],
    *,
    rank: int = 8,
    alpha: float = 16.0,
    dropout: float = 0.0,
    include_output_proj: bool = True,
) -> Dict[str, LoRALinear]:
    """Freeze all parameters of ``root`` and wrap matching nn.Linear children.

    Args:
        root: module to modify in place (typically ``policy.model`` or ``policy.model.vlm``).
        target_names: leaf module names to wrap (e.g. q_proj/k_proj/v_proj/o_proj).
        rank, alpha, dropout: LoRA hyperparameters.
        include_output_proj: whether to also wrap linear layer named ``output_proj``.

    Returns:
        dict mapping full module path -> LoRALinear adapter.
    """
    targets = set(target_names)
    if not targets:
        raise ValueError("target_names must be non-empty")
    for p in root.parameters():
        p.requires_grad_(False)

    adapters: Dict[str, LoRALinear] = {}

    def _visit(parent: nn.Module, prefix: str) -> None:
        for name, child in list(parent.named_children()):
            full = f"{prefix}.{name}" if prefix else name
            if isinstance(child, LoRALinear):
                raise ValueError(f"LoRA already injected at {full}")
            if isinstance(child, nn.Linear):
                leaf = name
                if leaf in targets and (include_output_proj or leaf != "output_proj"):
                    lora = LoRALinear(child, rank=rank, alpha=alpha, dropout=dropout)
                    setattr(parent, name, lora)
                    adapters[full] = lora
            else:
                _visit(child, full)

    _visit(root, "")
    if not adapters:
        raise RuntimeError(f"no nn.Linear modules matched targets={sorted(targets)}")
    for adapter in adapters.values():
        for p in adapter.parameters():
            if p is adapter.lora_A or p is adapter.lora_B:
                p.requires_grad_(True)
    return adapters


def lora_parameters(adapters: Dict[str, LoRALinear]) -> List[nn.Parameter]:
    params: List[nn.Parameter] = []
    for adapter in adapters.values():
        params.extend([adapter.lora_A, adapter.lora_B])
    return params


def lora_param_count(adapters: Dict[str, LoRALinear]) -> int:
    return sum(p.numel() for p in lora_parameters(adapters))


@contextlib.contextmanager
def lora_disabled(adapters: Dict[str, LoRALinear]):
    """Temporarily disable the low-rank terms while keeping base weights active."""
    previous = {}
    try:
        for name, adapter in adapters.items():
            previous[name] = adapter._lora_enabled
            adapter._lora_enabled = False
        yield
    finally:
        for name, adapter in adapters.items():
            adapter._lora_enabled = previous[name]


def lora_state_dict(adapters: Dict[str, LoRALinear]) -> Dict[str, torch.Tensor]:
    state: Dict[str, torch.Tensor] = {}
    for name, adapter in adapters.items():
        state[f"{name}.lora_A"] = adapter.lora_A.detach().cpu()
        state[f"{name}.lora_B"] = adapter.lora_B.detach().cpu()
    return state


def save_lora(path: str | Path, adapters: Dict[str, LoRALinear], metadata: dict | None = None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": "g05-rl-lora-v1",
        "lora_state_dict": lora_state_dict(adapters),
        "metadata": metadata or {},
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)
    return path


def load_lora(path: str | Path, adapters: Dict[str, LoRALinear], *, strict: bool = True) -> dict:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    state = payload.get("lora_state_dict", payload)
    missing = []
    unexpected = []
    for name, adapter in adapters.items():
        for suffix, param in (("lora_A", adapter.lora_A), ("lora_B", adapter.lora_B)):
            key = f"{name}.{suffix}"
            if key not in state:
                missing.append(key)
                continue
            src = state[key].to(device=param.device, dtype=param.dtype)
            if src.shape != param.shape:
                raise ValueError(f"shape mismatch for {key}: {tuple(src.shape)} vs {tuple(param.shape)}")
            with torch.no_grad():
                param.copy_(src)
    expected = {f"{n}.{s}" for n in adapters for s in ("lora_A", "lora_B")}
    unexpected = sorted(set(state.keys()) - expected)
    if strict and (missing or unexpected):
        raise RuntimeError(f"LoRA state mismatch: missing={missing[:4]} unexpected={unexpected[:4]}")
    return {"missing": missing, "unexpected": unexpected, "metadata": payload.get("metadata", {})}
