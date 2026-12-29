"""CPU unit tests for G05 AR LoRA-GRPO core (no GPU / pretrained weights)."""
from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from g05.rl.grpo import (
    gather_token_logprobs,
    grpo_token_loss,
    group_relative_advantages,
)
from g05.rl.lora import (
    LoRALinear,
    inject_lora,
    lora_disabled,
    lora_param_count,
    lora_parameters,
    load_lora,
    save_lora,
)


# ---------------------------------------------------------------------------
# GRPO core
# ---------------------------------------------------------------------------
def test_group_relative_advantages_standardize():
    rewards = torch.tensor([[0.0, 1.0, 2.0, 3.0], [1.0, 1.0, 1.0, 1.0]])
    out = group_relative_advantages(rewards, 4, eps=1e-8, min_group_std=1e-6)
    adv, valid = out["advantages"], out["valid"]
    assert valid.tolist() == [True, False]
    assert torch.allclose(adv[0].mean(), torch.tensor(0.0), atol=1e-6)
    assert torch.allclose(adv[0].std(unbiased=False), torch.tensor(1.0), atol=1e-5)
    assert torch.allclose(adv[1], torch.zeros(4))
    assert torch.isfinite(adv).all()


def test_group_relative_advantages_flat_filter_and_non_normalize():
    rewards = torch.tensor([0.1, 0.2, 0.3, 1.0, 1.001, 1.002])
    out = group_relative_advantages(rewards, 3, eps=1e-6, min_group_std=0.01, normalize=False)
    assert out["valid"].tolist() == [True, False]
    assert torch.allclose(out["advantages"][0], rewards[:3] - rewards[:3].mean(), atol=1e-6)
    assert torch.allclose(out["advantages"][1], torch.zeros(3))


def test_gather_token_logprobs():
    logits = torch.tensor([[[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]]])
    ids = torch.tensor([[2, 1]])
    lp = gather_token_logprobs(logits, ids)
    assert lp.shape == (1, 2)
    assert torch.allclose(lp[0, 1], torch.log(torch.tensor(1.0 / 3.0)), atol=1e-6)
    assert torch.allclose(lp[0, 0].exp(), torch.softmax(logits[0, 0], dim=-1)[2], atol=1e-6)


def test_grpo_loss_ratio_one_and_clip_and_kl():
    old = torch.log_softmax(torch.randn(2, 3), dim=-1)
    logp = old.clone().requires_grad_(True)
    ref = (old - 0.1).detach()
    adv = torch.tensor([1.0, -1.0])
    mask = torch.tensor([[1, 1, 0], [1, 1, 1]], dtype=torch.bool)
    loss, stats = grpo_token_loss(logp, old, ref, adv, mask, clip_ratio=0.2, kl_beta=0.1, kl_type="k3")
    expected_policy = -(adv[0] * (2 / 5) + adv[1] * (3 / 5))  # ratio = 1
    assert math.isclose(stats["ratio_mean"], 1.0, rel_tol=1e-6)
    assert stats["clip_frac"] == 0.0
    assert math.isclose(stats["policy_loss"], expected_policy, rel_tol=1e-5)
    assert math.isclose(stats["kl_loss"], float((torch.exp(torch.tensor(-0.1)) + 0.1 - 1.0)), rel_tol=1e-4)
    assert torch.isfinite(loss)
    loss.backward()
    assert logp.grad is not None and torch.isfinite(logp.grad).all()


def test_grpo_loss_clipping_and_mask_isolation():
    old = torch.zeros(1, 4)
    logp = torch.tensor([[1.0, -1.0, 0.0, 0.0]], requires_grad=True)
    adv = torch.tensor([2.0])
    mask = torch.tensor([[1, 1, 0, 0]], dtype=torch.bool)
    loss, stats = grpo_token_loss(logp, old, None, adv, mask, clip_ratio=0.2, kl_beta=0.0)
    # masked tokens must not affect loss/grad
    assert stats["clip_frac"] > 0
    loss.backward()
    assert logp.grad is not None
    assert logp.grad[0, 2].item() == 0.0 and logp.grad[0, 3].item() == 0.0
    assert math.isfinite(loss.item())


def test_grpo_loss_all_masked_returns_zero():
    logp = torch.randn(2, 3, requires_grad=True)
    old = logp.detach().clone()
    ref = old.clone()
    mask = torch.zeros(2, 3, dtype=torch.bool)
    loss, stats = grpo_token_loss(logp, old, ref, torch.tensor([1.0, -1.0]), mask, kl_beta=0.1)
    assert loss.item() == 0.0 and stats["valid_tokens"] == 0.0
    loss.backward()
    assert logp.grad is not None and torch.all(logp.grad == 0)


def test_grpo_loss_kl_type_k1_and_sequence_agg():
    old = torch.log_softmax(torch.randn(2, 2), dim=-1)
    logp = (old + 0.05).requires_grad_(True)
    ref = (old - 0.02).detach()
    mask = torch.ones(2, 2)
    loss, stats = grpo_token_loss(
        logp, old, ref, torch.tensor([0.5, -0.5]), mask,
        clip_ratio=0.2, kl_beta=0.2, kl_type="k3", loss_agg="sequence_mean",
    )
    assert torch.isfinite(loss) and stats["valid_tokens"] == 4.0
    loss2, stats2 = grpo_token_loss(
        logp, old, ref, torch.tensor([0.5, -0.5]), mask,
        clip_ratio=0.2, kl_beta=0.2, kl_type="k1", loss_agg="token_mean",
    )
    assert torch.isfinite(loss2)
    assert stats2["kl_loss"] != stats["kl_loss"]


# ---------------------------------------------------------------------------
# LoRA
# ---------------------------------------------------------------------------
class ToyBlock(nn.Module):
    def __init__(self, dim=4):
        super().__init__()
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.output_proj = nn.Linear(dim, dim)
        self.other = nn.Linear(dim, 2)

    def forward(self, x):
        y = self.q_proj(x) + self.k_proj(x)
        return self.output_proj(y), self.other(y)


def test_lora_zero_init_freeze_disable_and_state_roundtrip(tmp_path: Path):
    torch.manual_seed(0)
    base = ToyBlock()
    x = torch.randn(3, 4)
    with torch.no_grad():
        y0, z0 = base(x)
    adapters = inject_lora(base, ["q_proj", "k_proj"], rank=2, alpha=4.0, include_output_proj=False)
    assert set(adapters.keys()) == {"q_proj", "k_proj"}
    assert all(not p.requires_grad for p in base.other.parameters())
    trainable = [p for p in base.parameters() if p.requires_grad]
    assert len(trainable) == len(lora_parameters(adapters))
    assert lora_param_count(adapters) == sum(p.numel() for p in trainable)
    assert set(map(id, trainable)) == set(map(id, lora_parameters(adapters)))
    y1, z1 = base(x)
    assert torch.allclose(y1, y0) and torch.allclose(z1, z0)
    # disable returns exact base
    with lora_disabled(adapters):
        y2, z2 = base(x)
    assert torch.allclose(y2, y0) and torch.allclose(z2, z0)
    # non-zero adapter changes output and receives grad
    with torch.no_grad():
        for a in adapters.values():
            a.lora_B.fill_(0.1)
    y3, _ = base(x)
    assert not torch.allclose(y3, y0)
    y3.sum().backward()
    assert all(a.lora_A.grad is not None and a.lora_A.grad.abs().sum() > 0 for a in adapters.values())
    # save/load
    path = save_lora(tmp_path / "adapter.pt", adapters, {"step": 3})
    with torch.no_grad():
        for a in adapters.values():
            a.lora_B.zero_()
    info = load_lora(path, adapters)
    assert info["missing"] == [] and info["unexpected"] == []
    y4, _ = base(x)
    assert torch.allclose(y4, y3)
    # reset back to zero-equivalent and disabled equivalence
    with torch.no_grad():
        for a in adapters.values():
            a.lora_B.zero_()
    y5, _ = base(x)
    assert torch.allclose(y5, y0)


def test_lora_include_output_proj():
    base = ToyBlock()
    adapters = inject_lora(base, ["q_proj", "output_proj"], rank=2, alpha=2.0, include_output_proj=True)
    assert "output_proj" in adapters and "q_proj" in adapters
    assert isinstance(base.output_proj, LoRALinear)
    assert all(a.lora_A.shape[0] == 2 and a.lora_B.shape[1] == 2 for a in adapters.values())


def test_build_action_grammar_layout_for_right_control():
    from types import SimpleNamespace
    from g05.rl.ar_policy import build_action_grammar

    mapping = {f"<action{i:04d}>": 1000 + i for i in range(4096)}
    mapping.update({"<left_control_0>": 6000, "<right_control_0>": 6001,
                    "<left_control_1>": 6002, "<right_control_1>": 6003})
    class RawTok:
        def token_to_id(self, s):
            return mapping.get(s)
    class Tok:
        _tokenizer = RawTok()
        def encode(self, s, add_special_tokens=False):
            assert s == "|"
            return [91]
    serializer = SimpleNamespace(nn_key_names=["left_control", "right_control"],
                                code_len=8, num_residuals=2, max_residuals=2)
    action_tok = SimpleNamespace(serializer=serializer, _codebook_size=4096,
                                 config={"num_residuals": 2})
    policy = SimpleNamespace(
        processor=SimpleNamespace(action_tokenizer=action_tok, tokenizer=Tok()),
        _get_action_stop_token_ids=lambda: [248044, 91],
    )
    g = build_action_grammar(policy, active_nn_keys=["right_control"])
    assert len(g["slots"]) == 18
    assert g["marker_positions"] == [0, 9]
    assert len(g["code_positions"]) == 16
    assert [g["slots"][i][1] for i in g["marker_positions"]] == [6001, 6003]
    assert g["code_ids"][0] == 1000 and g["code_ids"][-1] == 5095
    assert g["stop_token_id"] == 91
    assert int(g["token_to_code"][1000]) == 0
    assert int(g["token_to_code"][5095]) == 4095
