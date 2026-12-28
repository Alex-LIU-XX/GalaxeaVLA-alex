"""G05 AR sampling / teacher-forced logprob / action decode helpers for GRPO.

All functions compose existing G05Policy / InputPreprocessor / DataProcessor APIs;
they do not change the default inference or training paths of the package.
"""
from __future__ import annotations

import contextlib
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from g05.models.g05.inferencer import PolicyInferencer, resolve_processor
from g05.models.g05.model.utils import kv_cache_seq_len
from g05.utils.common.pytorch_utils import dict_apply


@contextlib.contextmanager
def autocast_bf16():
    with torch.autocast("cuda", dtype=torch.bfloat16):
        yield


def load_policy_and_processor(checkpoint: str, task_config: str = "", device: str = "cuda"):
    """Load a G05 AR policy + data processor via the same config/setup path as serving."""
    from g05.utils.checkpoint.ckpt_utils import (
        find_run_dir,
        load_config_from_run_dir,
        load_config_from_task_yaml,
    )
    from scripts.serve_policy import setup

    if task_config:
        cfg = load_config_from_task_yaml(task_config, checkpoint, [])
    else:
        run_dir = find_run_dir(checkpoint)
        cfg = load_config_from_run_dir(run_dir, checkpoint, [])
    policy, processor = setup(cfg, device=device)
    if not getattr(policy, "discrete_action", False):
        raise RuntimeError("G05 AR GRPO requires discrete_action=True")
    if getattr(policy, "continuous_action", False):
        raise RuntimeError("G05 AR GRPO requires continuous_action=False (AR-only)")
    return policy, processor, cfg


def build_prompt_batch(processor, raw_obs: Dict[str, Any]) -> Dict[str, Any]:
    """Client raw_obs -> CPU collated preprocess batch (identical to serving preprocess)."""
    from scripts.serve_policy import build_obs_dict

    obs_dict = build_obs_dict(raw_obs, processor)
    inferencer = PolicyInferencer(policy=None, processor=processor, device="cpu")
    prepared = inferencer._prepare(obs_dict)
    batch = inferencer._collate([prepared.sample], padding_input_id=prepared.sub_processor.pad_token_id)
    return batch, prepared.sub_processor


def replicate_batch_for_group(batch: Dict[str, Any], group_size: int, device: str) -> Dict[str, Any]:
    """Repeat a single-prompt collated batch group_size times along the batch dim."""
    out: Dict[str, Any] = {}
    for key, value in batch.items():
        if isinstance(value, torch.Tensor):
            v = value.to(device)
            if v.ndim >= 1 and v.shape[0] == 1:
                out[key] = v.repeat_interleave(group_size, dim=0)
            else:
                out[key] = v
        elif isinstance(value, dict):
            sub = {}
            for k2, v2 in value.items():
                if isinstance(v2, torch.Tensor):
                    vv = v2.to(device)
                    sub[k2] = vv.repeat_interleave(group_size, dim=0) if vv.ndim >= 1 and vv.shape[0] == 1 else vv
                else:
                    sub[k2] = v2
            out[key] = sub
        elif isinstance(value, list):
            out[key] = list(value) * group_size
        else:
            out[key] = value
    return out


def replicate_pixel_values(pixel_values: Dict[str, torch.Tensor], group_size: int, device: str) -> Dict[str, torch.Tensor]:
    return {
        key: value.to(device).repeat_interleave(group_size, dim=0)
        for key, value in pixel_values.items()
    }


def prefill_group(policy, batch_cpu: Dict[str, Any], group_size: int, device: str = "cuda"):
    """Prefill one prompt replicated G times; returns InferenceState + replicated inputs."""
    batch_gpu = replicate_batch_for_group(batch_cpu, group_size, device)
    pixel_values = replicate_pixel_values(batch_cpu["pixel_values"], group_size, device)
    # batch['samples'] already repeated by replicate_batch_for_group
    samples = batch_gpu["samples"]
    was_training = policy.training
    policy.eval()
    try:
        with torch.no_grad(), autocast_bf16():
            state = policy.prefill(samples, pixel_values)
    finally:
        policy.train(was_training)
    return state, batch_gpu, samples, pixel_values


def sample_logits(logits: torch.Tensor, temperature: float, top_k: int, top_p: float):
    """Exact logprob sampling from logits with temperature/top-k/top-p filtering."""
    logits = logits.float()
    if temperature <= 0:
        token = logits.argmax(dim=-1)
        logp = F.log_softmax(logits, dim=-1).gather(-1, token.unsqueeze(-1)).squeeze(-1)
        return token, logp
    scaled = logits / float(temperature)
    if top_k and top_k > 0:
        k = min(int(top_k), scaled.size(-1))
        thresh = torch.topk(scaled, k=k, dim=-1).values[:, -1:]
        scaled = scaled.masked_fill(scaled < thresh, float("-inf"))
    if top_p and top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(scaled, descending=True, dim=-1)
        probs = torch.softmax(sorted_logits, dim=-1)
        cum = torch.cumsum(probs, dim=-1)
        drop = cum > float(top_p)
        drop[..., 1:] = drop[..., :-1].clone()
        drop[..., 0] = False
        sorted_logits = sorted_logits.masked_fill(drop, float("-inf"))
        scaled = torch.full_like(scaled, float("-inf")).scatter(-1, sorted_idx, sorted_logits)
    logp_all = torch.log_softmax(scaled, dim=-1)
    probs = logp_all.exp()
    token = torch.multinomial(probs, num_samples=1).squeeze(-1)
    logp = logp_all.gather(-1, token.unsqueeze(-1)).squeeze(-1)
    return token, logp


@torch.no_grad()
def sample_action_tokens(
    policy,
    state,
    *,
    stop_token_ids: Optional[Sequence[int]],
    max_new_tokens: int = 64,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 1.0,
) -> Dict[str, Any]:
    """Sample action tokens from a prefilled InferenceState (non-BAR AR).

    Mirrors ARHelper._infer_batched KV-cache decode but records sampled tokens and
    their sampling log-probabilities. Returns action-only tokens (stop delimiter
    excluded) plus full generated IDs including the stop token for decode_ar.
    """
    model = policy.model
    ar = model.ar_helper
    if ar.block_wise_autoregressive:
        raise NotImplementedError("GRPO sampler currently supports non-BAR AR only")
    state.check_invariants(where="grpo sample entry")
    first_image = next(iter(state.pixel_values.values()))
    dtype, device = first_image.dtype, first_image.device
    bsz = state.last_hidden.size(0)
    eos_id = getattr(model.cfg, "eos_token_id", None)
    stop_list = [int(x) for x in (stop_token_ids or [])]
    if eos_id is not None and int(eos_id) not in stop_list:
        stop_list.append(int(eos_id))
    stop_tensor = torch.tensor(stop_list, dtype=torch.long, device=device)
    fill_id = int(stop_list[-1] if stop_list else (eos_id if eos_id is not None else 0))

    was_training = policy.training
    policy.eval()
    try:
        with autocast_bf16():
            vlm_kv = state.kv_cache
            kv_len = kv_cache_seq_len(vlm_kv)
            attention_mask = state.attention_mask.clone()
            cur_hidden = state.last_hidden
            finished = torch.zeros(bsz, dtype=torch.bool, device=device)
            tokens_per_step: List[torch.Tensor] = []
            logps_per_step: List[torch.Tensor] = []
            masks_per_step: List[torch.Tensor] = []
            step_masks_for_attention: List[torch.Tensor] = []
            for step in range(int(max_new_tokens)):
                hidden_3d = cur_hidden.unsqueeze(1) if cur_hidden.dim() == 2 else cur_hidden[:, -1:, :]
                logits = model.vlm.decode(hidden_3d)[:, -1, :]
                sampled, logp = sample_logits(logits, temperature, top_k, top_p)
                next_token = torch.where(
                    finished,
                    torch.full_like(sampled, fill_id),
                    sampled,
                )
                active = ~finished
                is_stop = active & torch.isin(next_token, stop_tensor)
                valid_action = active & (~is_stop)
                tokens_per_step.append(next_token.detach())
                logps_per_step.append(torch.where(active, logp.detach(), torch.zeros_like(logp)))
                masks_per_step.append(valid_action.detach())
                step_masks_for_attention.append(next_token.detach())
                finished = finished | active & is_stop
                if bool(finished.all()):
                    break
                # grow attention mask + forward current token through VLM KV cache
                tok_idx = ar._assign_token_index(next_token).unsqueeze(1)
                tok_idx = tok_idx.masked_fill(finished.unsqueeze(1), 0)
                attention_mask = torch.cat(
                    [attention_mask, tok_idx.to(dtype=attention_mask.dtype)], dim=1
                )
                token_embeds = model.vlm.embed(next_token.unsqueeze(1))
                step_mask, step_pos = model.build_causal_mask_and_position_ids(
                    next_token.unsqueeze(1),
                    attention_mask,
                    kv_len=kv_len,
                    dtype=dtype,
                )
                _cache_kwargs = (
                    {"kv_cache": vlm_kv}
                    if vlm_kv.__class__.__name__ == "SparseKVCache"
                    else {"past_key_values": vlm_kv}
                )
                snapshot = ar._snapshot_sparse_states(vlm_kv, finished)
                prev_hidden = cur_hidden
                new_hidden, vlm_kv = model.vlm(
                    inputs_embeds=token_embeds,
                    attention_mask=step_mask,
                    position_ids=step_pos,
                    return_kv_cache=True,
                    attn_implementation=model.attn_implementation,
                    mixture_name="vlm",
                    **_cache_kwargs,
                )
                ar._restore_sparse_states(vlm_kv, snapshot)
                kv_len += 1
                cur_hidden = torch.where(
                    finished.unsqueeze(1),
                    prev_hidden,
                    new_hidden[:, -1, :],
                )
    finally:
        policy.train(was_training)

    gen_tokens = torch.stack(tokens_per_step, dim=1)       # [B, T_steps]
    gen_logp = torch.stack(logps_per_step, dim=1)          # [B, T_steps]
    valid_steps = torch.stack(masks_per_step, dim=1)       # [B, T_steps]
    T_steps = gen_tokens.shape[1]

    # Determine each row's first stop token position (if any) and build action-only pads.
    stop_positions: List[int] = []
    action_lengths: List[int] = []
    for i in range(bsz):
        pos = T_steps
        for t in range(T_steps):
            if int(gen_tokens[i, t].item()) in stop_list:
                pos = t
                break
        stop_positions.append(pos)
        action_lengths.append(pos)
    max_len = max(action_lengths) if action_lengths else 0
    pad_id = int(getattr(model.cfg, "pad_token_id", 0) or 0)
    action_tokens = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=device)
    action_mask = torch.zeros((bsz, max_len), dtype=torch.bool, device=device)
    sampled_logp = torch.zeros((bsz, max_len), dtype=torch.float32, device=device)
    full_ids_list: List[torch.Tensor] = []
    for i in range(bsz):
        n = action_lengths[i]
        if n > 0:
            action_tokens[i, :n] = gen_tokens[i, :n]
            action_mask[i, :n] = True
            sampled_logp[i, :n] = gen_logp[i, :n]
        # decode_ar expects full prompt + generated tokens (including stop token)
        stop_pos = stop_positions[i]
        if stop_pos < T_steps:
            gen_i = gen_tokens[i, : stop_pos + 1]
        else:
            gen_i = gen_tokens[i, :T_steps]
        full_ids_list.append(torch.cat([state.input_ids[i].detach(), gen_i.detach()], dim=0))

    return {
        "action_tokens": action_tokens.detach(),
        "action_mask": action_mask.detach(),
        "sampled_logp": sampled_logp.detach(),
        "gen_tokens": gen_tokens.detach(),
        "valid_steps": valid_steps.detach(),
        "stop_positions": stop_positions,
        "action_lengths": action_lengths,
        "full_ids_list": full_ids_list,
        "prompt_input_ids": state.input_ids.detach(),
        "prompt_attention_mask": state.attention_mask.detach(),
        "prompt_pixel_values": state.pixel_values,
    }


def teacher_forced_logprobs(
    policy,
    *,
    prompt_input_ids: torch.Tensor,
    prompt_attention_mask: torch.Tensor,
    pixel_values: Dict[str, torch.Tensor],
    samples: List[Dict[str, Any]],
    action_tokens: torch.Tensor,
    action_mask: torch.Tensor,
    proprio: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute per-token log-probs of action tokens with a single teacher-forced pass.

    Gradient flow is preserved when called with grad enabled; the caller controls
    autocast and lora enabled/disabled context.
    """
    B, T = action_tokens.shape
    if T == 0:
        return torch.zeros((B, 0), dtype=torch.float32, device=prompt_input_ids.device)
    P = prompt_input_ids.shape[1]
    model = policy.model
    ar = model.ar_helper
    device = prompt_input_ids.device
    prev_tokens = action_tokens[:, :-1]
    prev_mask = action_mask[:, :-1]
    full_ids = torch.cat([prompt_input_ids, prev_tokens], dim=1)
    tok_idx = ar._assign_token_index(prev_tokens)
    tok_idx = torch.where(prev_mask, tok_idx, torch.zeros_like(tok_idx))
    full_mask = torch.cat(
        [prompt_attention_mask, tok_idx.to(dtype=prompt_attention_mask.dtype)], dim=1
    )
    if proprio is None and model.proprio_embedder is not None:
        from g05.models.g05.helpers.proprio_helper import build_proprio_batch

        proprio = build_proprio_batch(
            samples,
            device=device,
            dtype=torch.float32,
            zero_values=(model.proprio_encoder == "zeros"),
        )
    dtype = next(iter(pixel_values.values())).dtype
    hidden, _, _ = model.vlm_prefill(full_ids, full_mask, pixel_values, dtype=dtype, proprio=proprio)
    sel_hidden = hidden[:, P - 1 : P - 1 + T, :]
    logits = model.vlm.decode(sel_hidden).float()
    logp = F.log_softmax(logits, dim=-1).gather(-1, action_tokens.unsqueeze(-1)).squeeze(-1)
    return logp


def decode_prompt_candidates(
    policy,
    processor,
    batch_prompt_cpu: Dict[str, Any],
    full_ids_list: List[torch.Tensor],
    group_size: int,
    action_len: int = 10,
    gripper_hold_cmd: float = -1.0,
):
    """Decode generated token ids -> postprocessed action dict -> [G, action_len, 7] LIBERO actions."""
    from experiments.libero.libero_eval_utils import gripper_to_libero_command

    sub_processor = resolve_processor(processor, {"embodiment": "libero"})
    device = full_ids_list[0].device
    da, dt, _, absent = policy.processor.decode_ar(
        full_ids_list,
        horizon_steps=policy.model_config.horizon_steps,
        action_dim=policy.model_config.action_dim,
        device=device,
        input_parts_meta_list=[sub_processor.action_state_merger.max_action_shape_meta] * group_size,
    )
    # postprocess on CPU (normalizer lives on CPU)
    item = {"action": torch.stack([a.detach().cpu() for a in da], dim=0)}
    for key in ("proprio", "action_dim_is_pad", "proprio_dim_is_pad", "action_op_mask"):
        if key in batch_prompt_cpu:
            v = batch_prompt_cpu[key]
            if isinstance(v, torch.Tensor):
                v = v.detach().cpu()
                if v.shape[0] == 1:
                    v = v.repeat_interleave(group_size, dim=0)
                item[key] = v
    with torch.no_grad():
        out = sub_processor.postprocess(item)["action"]
    pose = out["right_ee_pose"].detach().cpu().float().numpy()  # [G, H, 6]
    grip = out.get("right_gripper")
    if grip is not None:
        grip = grip.detach().cpu().float().numpy()  # [G, H, 1]
    raw_actions = np.zeros((group_size, int(action_len), 7), dtype=np.float32)
    raw_actions[:, :, :6] = pose[:, : int(action_len), :]
    for i in range(group_size):
        if "right_gripper" in absent[i] or grip is None:
            raw_actions[i, :, 6] = float(gripper_hold_cmd)
        else:
            vals = grip[i, : int(action_len), 0]
            raw_actions[i, :, 6] = [gripper_to_libero_command(v) for v in vals]
    return {
        "raw_actions": raw_actions,
        "action_dict": {k: v.detach().cpu() for k, v in out.items()},
        "absent_keys": absent,
        "decoded_tokens": [t.detach().cpu() for t in dt],
    }
