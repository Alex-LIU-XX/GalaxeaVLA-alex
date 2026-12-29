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
    grammar: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Sample action tokens from a prefilled InferenceState (non-BAR AR).

    Mirrors ARHelper._infer_batched KV-cache decode but records sampled tokens and
    their sampling log-probabilities. Returns action-only tokens (stop delimiter
    excluded) plus full generated IDs including the stop token for decode_ar.
    """
    if grammar is not None:
        return _sample_action_tokens_grammar(
            policy, state, grammar, temperature=temperature, top_k=top_k, top_p=top_p
        )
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
        "loss_mask": action_mask.detach().clone(),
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
    if grammar is None:
        logits = model.vlm.decode(sel_hidden).float()
        logp = F.log_softmax(logits, dim=-1).gather(-1, action_tokens.unsqueeze(-1)).squeeze(-1)
        return logp
    # Constrained action-space: logprobs only over the active codebook tokens at
    # code positions; fixed marker positions have logprob 0 and are masked out by
    # loss_mask in the GRPO loss.
    if loss_mask is None:
        code_pos = torch.tensor(grammar["code_positions"], dtype=torch.long, device=device)
    else:
        code_pos = loss_mask[0].nonzero(as_tuple=False).flatten().to(device)
    code_ids = torch.tensor(grammar["code_ids"], dtype=torch.long, device=device)
    target_tokens = action_tokens[:, code_pos]
    lookup = grammar["token_to_code"].to(device)
    target_code = lookup[target_tokens]
    if (target_code < 0).any():
        raise RuntimeError("action token outside grammar codebook")
    sel_code = sel_hidden[:, code_pos, :]
    logits_full = model.vlm.decode(sel_code).float()
    logits_code = logits_full.index_select(-1, code_ids)
    logp_code = F.log_softmax(logits_code, dim=-1).gather(-1, target_code.unsqueeze(-1)).squeeze(-1)
    logp = torch.zeros((B, T), dtype=torch.float32, device=device)
    if code_pos.numel() == T:
        return logp_code
    idx = code_pos.unsqueeze(0).expand(B, -1)
    logp = logp.scatter(1, idx, logp_code)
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

# ---------------------------------------------------------------------------
# Constrained action-space grammar (e.g. LIBERO right_control only)
# ---------------------------------------------------------------------------
def build_action_grammar(
    policy,
    active_nn_keys: Sequence[str] = ("right_control",),
) -> Dict[str, Any]:
    """Build a fixed group-marker/code grammar for an embodiment's active NN parts.

    G05 base pretrained AR format emits all NN groups (e.g. left_control +
    right_control = 36 tokens for LIBERO layout), while LIBERO only uses
    right_control (right_ee_pose).  This grammar forces the group markers and
    restricts sampling/teacher-forced logprobs to action-codebook tokens for
    the active keys only, halving decode length and avoiding wasted logits on
    unused groups.  Rule-based gripper/lower-body parts are intentionally not
    emitted (matching AR20k fine-tuned behaviour where gripper uses hold).
    """
    at = getattr(policy.processor, "action_tokenizer", None)
    tok = getattr(policy.processor, "tokenizer", None)
    if at is None:
        raise RuntimeError("processor.action_tokenizer missing; cannot build action grammar")
    if tok is None:
        raise RuntimeError("processor.tokenizer missing; cannot build action grammar")
    raw_tok = getattr(tok, "_tokenizer", tok)
    ser = getattr(at, "serializer", None)
    if ser is None or not hasattr(ser, "nn_key_names"):
        raise RuntimeError("action tokenizer has no GroupedFlatSerializer; grammar unsupported")
    nn_keys = list(ser.nn_key_names)
    active = [k for k in active_nn_keys if k in nn_keys]
    if not active:
        raise ValueError(f"none of active_nn_keys={active_nn_keys} in serializer nn_keys={nn_keys}")
    code_len = int(getattr(ser, "code_len", 0) or 0)
    if code_len <= 0:
        raise ValueError(f"invalid serializer code_len={code_len}")
    num_residuals = int(getattr(at, "config", {}).get("num_residuals", 0) or 0) if isinstance(getattr(at, "config", None), dict) else 0
    if num_residuals <= 0:
        num_residuals = int(getattr(ser, "num_residuals", 2))
    max_residuals = int(getattr(ser, "max_residuals", num_residuals))
    # codebook token ids
    codebook_size = int(getattr(at, "_codebook_size", 4096))
    code_ids = []
    for i in range(codebook_size):
        tid = raw_tok.token_to_id(f"<action{i:04d}>")
        if tid is None:
            raise RuntimeError(f"tokenizer missing action code token <action{i:04d}>")
        code_ids.append(int(tid))
    # marker token ids + slot layout (level-major, same as GroupedFlatSerializer)
    slots = []
    marker_ids = []
    for level in range(num_residuals):
        for key in active:
            mstr = f"<{key}_{level}>" if max_residuals > 1 else f"<{key}>"
            mid = raw_tok.token_to_id(mstr)
            if mid is None:
                raise RuntimeError(f"tokenizer missing group marker {mstr}")
            slots.append(("marker", int(mid)))
            marker_ids.append(int(mid))
            for _ in range(code_len):
                slots.append(("code", None))
    # token id -> codebook index lookup (used for teacher-forced targets)
    max_tid = max(code_ids) + 1
    token_to_code = torch.full((max_tid,), -1, dtype=torch.long)
    token_to_code[torch.tensor(code_ids, dtype=torch.long)] = torch.arange(codebook_size, dtype=torch.long)
    # delimiter token '|' (id may vary by tokenizer config)
    stop_ids = [int(x) for x in policy._get_action_stop_token_ids()]
    stop_id = int(stop_ids[-1] if stop_ids else 0)
    try:
        ids_bar = tok.encode("|", add_special_tokens=False)
        if ids_bar:
            stop_id = int(ids_bar[-1])
    except Exception:
        pass
    return {
        "slots": slots,
        "marker_ids": marker_ids,
        "marker_positions": [i for i, (k, _) in enumerate(slots) if k == "marker"],
        "code_positions": [i for i, (k, _) in enumerate(slots) if k == "code"],
        "code_ids": code_ids,
        "codebook_size": codebook_size,
        "code_len": code_len,
        "num_residuals": num_residuals,
        "active_nn_keys": active,
        "stop_token_id": stop_id,
        "token_to_code": token_to_code,
    }


@torch.no_grad()
def _sample_action_tokens_grammar(
    policy,
    state,
    grammar: Dict[str, Any],
    *,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 1.0,
) -> Dict[str, Any]:
    """Constrained AR decode over fixed marker/code slots (no early stop needed)."""
    model = policy.model
    ar = model.ar_helper
    if ar.block_wise_autoregressive:
        raise NotImplementedError("grammar sampler supports non-BAR AR only")
    state.check_invariants(where="grpo grammar sample entry")
    first_image = next(iter(state.pixel_values.values()))
    dtype, device = first_image.dtype, first_image.device
    bsz = state.last_hidden.size(0)
    slots = grammar["slots"]
    T = len(slots)
    code_ids = torch.tensor(grammar["code_ids"], dtype=torch.long, device=device)
    kv = state.kv_cache
    kv_len = kv_cache_seq_len(kv)
    attention_mask = state.attention_mask.clone()
    cur_hidden = state.last_hidden
    was_training = policy.training
    policy.eval()
    tokens_list, logps_list, loss_mask_list = [], [], []
    try:
        with autocast_bf16():
            for si, (kind, marker_id) in enumerate(slots):
                if kind == "marker":
                    next_token = torch.full((bsz,), int(marker_id), dtype=torch.long, device=device)
                    logp = torch.zeros((bsz,), dtype=torch.float32, device=device)
                    is_loss = False
                else:
                    hidden_3d = cur_hidden.unsqueeze(1) if cur_hidden.dim() == 2 else cur_hidden[:, -1:, :]
                    logits_full = model.vlm.decode(hidden_3d)[:, -1, :].float()
                    logits_code = logits_full[:, code_ids]
                    idx, logp = sample_logits(logits_code, temperature, top_k, top_p)
                    next_token = code_ids[idx]
                    is_loss = True
                tokens_list.append(next_token.detach())
                logps_list.append(logp.detach())
                loss_mask_list.append(is_loss)
                if si == T - 1:
                    break
                # Forward current token through VLM KV cache to get next-token hidden.
                tok_idx = ar._assign_token_index(next_token).unsqueeze(1)
                attention_mask = torch.cat(
                    [attention_mask, tok_idx.to(dtype=attention_mask.dtype)], dim=1
                )
                token_embeds = model.vlm.embed(next_token.unsqueeze(1))
                step_mask, step_pos = model.build_causal_mask_and_position_ids(
                    next_token.unsqueeze(1), attention_mask, kv_len=kv_len, dtype=dtype
                )
                _cache_kwargs = (
                    {"kv_cache": kv}
                    if kv.__class__.__name__ == "SparseKVCache"
                    else {"past_key_values": kv}
                )
                new_hidden, kv = model.vlm(
                    inputs_embeds=token_embeds,
                    attention_mask=step_mask,
                    position_ids=step_pos,
                    return_kv_cache=True,
                    attn_implementation=model.attn_implementation,
                    mixture_name="vlm",
                    **_cache_kwargs,
                )
                kv_len += 1
                cur_hidden = new_hidden[:, -1, :]
    finally:
        policy.train(was_training)

    action_tokens = torch.stack(tokens_list, dim=1)            # [B, T]
    sampled_logp = torch.stack(logps_list, dim=1)              # [B, T]
    action_mask = torch.ones((bsz, T), dtype=torch.bool, device=device)
    loss_mask = torch.tensor(loss_mask_list, dtype=torch.bool, device=device).unsqueeze(0).repeat(bsz, 1)
    stop_id = int(grammar["stop_token_id"])
    full_ids_list = []
    prompt_ids = state.input_ids.detach()
    for i in range(bsz):
        stop_t = torch.tensor([stop_id], dtype=torch.long, device=device)
        full_ids_list.append(torch.cat([prompt_ids[i], action_tokens[i].detach(), stop_t], dim=0))
    return {
        "action_tokens": action_tokens.detach(),
        "action_mask": action_mask.detach(),
        "loss_mask": loss_mask.detach(),
        "sampled_logp": sampled_logp.detach(),
        "gen_tokens": action_tokens.detach(),
        "valid_steps": action_mask.detach(),
        "stop_positions": [T] * bsz,
        "action_lengths": [T] * bsz,
        "full_ids_list": full_ids_list,
        "prompt_input_ids": state.input_ids.detach(),
        "prompt_attention_mask": state.attention_mask.detach(),
        "prompt_pixel_values": state.pixel_values,
        "final_attention_mask": attention_mask.detach(),
        "final_last_hidden": cur_hidden.detach(),
    }


# ---------------------------------------------------------------------------
# Cached-prompt fast path (frozen vision/text/proprio embeddings + KV reuse)
# ---------------------------------------------------------------------------
def build_prompt_cache(policy, batch_cpu: Dict[str, Any], device: str = "cuda") -> Dict[str, Any]:
    """Precompute frozen prompt token embeddings once for a single prompt.

    Only VLM layers contain trainable LoRA adapters; vision tower, token embed,
    proprio embedder and input scatter are frozen.  Caching their output avoids
    re-encoding the two camera images for every candidate and every forward pass.
    The cache is valid for the entire RL run, including after LoRA updates.
    """
    from g05.models.g05.helpers.proprio_helper import build_proprio_batch

    was_training = policy.training
    policy.eval()
    try:
        with torch.no_grad(), autocast_bf16():
            samples = list(batch_cpu["samples"])[:1]
            pixel_values = {
                k: (v.to(device) if isinstance(v, torch.Tensor) else v)
                for k, v in batch_cpu["pixel_values"].items()
            }
            first = next(iter(pixel_values.values()))
            device_obj = first.device
            input_ids, attention_mask = policy.processor.encode_inference(
                samples,
                device=device_obj,
                mode="ar",
                training=False,
            )
            proprio = (
                build_proprio_batch(
                    samples,
                    device=device_obj,
                    dtype=torch.float32,
                    zero_values=(policy.model.proprio_encoder == "zeros"),
                )
                if policy.model.proprio_embedder is not None
                else None
            )
            embeds = policy.model._forward_embed(
                input_ids, attention_mask, pixel_values, proprio=proprio
            )
            grid = getattr(policy.model, "_cached_image_grid_thw", None)
            return {
                "input_ids": input_ids.detach(),
                "attention_mask": attention_mask.detach(),
                "embeds": embeds.detach(),
                "image_grid_thw": grid.detach().clone() if grid is not None else None,
                "pixel_values": pixel_values,
                "dtype": embeds.dtype,
                "seq_len": int(input_ids.shape[1]),
            }
    finally:
        policy.train(was_training)


def _vlm_prefill_from_embeds(
    model,
    embeds: torch.Tensor,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    image_grid_thw: Optional[torch.Tensor],
    dtype: torch.dtype,
):
    old_grid = getattr(model, "_cached_image_grid_thw", None)
    old_drop = getattr(model, "_mem_drop_history", False)
    try:
        model._cached_image_grid_thw = image_grid_thw
        model._mem_drop_history = False
        causal_mask, position_ids = model.build_causal_mask_and_position_ids(
            input_ids, attention_mask, dtype=dtype
        )
        vlm_cache = model._build_vlm_sparse_cache()
        padding_mask = (attention_mask != 0).to(embeds.dtype)
        hidden, new_cache = model.vlm(
            inputs_embeds=embeds,
            attention_mask=causal_mask,
            position_ids=position_ids,
            kv_cache=vlm_cache,
            return_kv_cache=True,
            attn_implementation=model.attn_implementation,
            mixture_name="vlm",
            padding_mask=padding_mask,
        )
        return hidden, new_cache, position_ids
    finally:
        model._cached_image_grid_thw = old_grid
        model._mem_drop_history = old_drop


def prefill_group_cached(policy, prompt_cache: Dict[str, Any], group_size: int, device: str = "cuda"):
    """Prefill G identical prompts using cached frozen embeddings (no vision re-encode).

    All G rows use the same correct prompt embeddings.  Running the VLM prompt
    pass at batch G is cheap (~tens of ms) and matches the batched sampling path
    exactly; unlike re-running vision on a replicated batch it never triggers the
    vision camera-order issue for batch>1.
    """
    from g05.models.g05.g05_policy import InferenceState

    G = int(group_size)
    was_training = policy.training
    policy.eval()
    try:
        with torch.no_grad(), autocast_bf16():
            model = policy.model
            embeds = prompt_cache["embeds"].repeat(G, 1, 1) if G > 1 else prompt_cache["embeds"]
            ids = prompt_cache["input_ids"].repeat(G, 1) if G > 1 else prompt_cache["input_ids"]
            mask = prompt_cache["attention_mask"].repeat(G, 1) if G > 1 else prompt_cache["attention_mask"]
            hidden, kv, position_ids = _vlm_prefill_from_embeds(
                model,
                embeds,
                ids,
                mask,
                prompt_cache["image_grid_thw"],
                prompt_cache["dtype"],
            )
            pv = replicate_pixel_values(prompt_cache["pixel_values"], G, device) if G > 1 else prompt_cache["pixel_values"]
            state = InferenceState(
                kv_cache=kv,
                attention_mask=mask,
                position_ids=position_ids,
                last_hidden=hidden[:, -1, :],
                pixel_values=pv,
                input_ids=ids,
                device=torch.device(device) if isinstance(device, str) else device,
            )
            state.check_invariants(where="prefill_group_cached")
            return state
    finally:
        policy.train(was_training)


def teacher_forced_logprobs_cached(
    policy,
    *,
    prompt_cache: Dict[str, Any],
    action_tokens: torch.Tensor,
    action_mask: torch.Tensor,
    grammar: Optional[Dict[str, Any]] = None,
    loss_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Teacher-forced action-token logprobs using cached frozen prompt embeddings.

    Only the action-token embeddings are concatenated to the cached prompt
    embeddings; gradients still flow through all VLM LoRA layers (prompt and
    action positions), matching the original teacher-forced path.
    """
    B, T = action_tokens.shape
    if T == 0:
        return torch.zeros((B, 0), dtype=torch.float32, device=action_tokens.device)
    prompt_ids = prompt_cache["input_ids"]
    prompt_mask = prompt_cache["attention_mask"]
    P = int(prompt_ids.shape[1])
    model = policy.model
    ar = model.ar_helper
    device = action_tokens.device
    prev_tokens = action_tokens[:, :-1]
    prev_mask = action_mask[:, :-1]
    ids_g = prompt_ids.repeat_interleave(B, dim=0) if B > 1 else prompt_ids
    mask_g = prompt_mask.repeat_interleave(B, dim=0) if B > 1 else prompt_mask
    full_ids = torch.cat([ids_g, prev_tokens], dim=1)
    tok_idx = ar._assign_token_index(prev_tokens)
    tok_idx = torch.where(prev_mask, tok_idx, torch.zeros_like(tok_idx))
    full_mask = torch.cat(
        [mask_g, tok_idx.to(dtype=mask_g.dtype)], dim=1
    )
    prompt_embeds = prompt_cache["embeds"]
    if B > 1:
        prompt_embeds = prompt_embeds.expand(B, -1, -1)
    action_embeds = model.vlm.embed(prev_tokens).to(dtype=prompt_embeds.dtype)
    embeds = torch.cat([prompt_embeds, action_embeds], dim=1)
    hidden, _, _ = _vlm_prefill_from_embeds(
        model,
        embeds,
        full_ids,
        full_mask,
        prompt_cache["image_grid_thw"],
        prompt_cache["dtype"],
    )
    sel_hidden = hidden[:, P - 1 : P - 1 + T, :]
    if grammar is None:
        logits = model.vlm.decode(sel_hidden).float()
        logp = F.log_softmax(logits, dim=-1).gather(-1, action_tokens.unsqueeze(-1)).squeeze(-1)
        return logp
    # Constrained action-space: logprobs only over the active codebook tokens at
    # code positions; fixed marker positions have logprob 0 and are masked out by
    # loss_mask in the GRPO loss.
    if loss_mask is None:
        code_pos = torch.tensor(grammar["code_positions"], dtype=torch.long, device=device)
    else:
        code_pos = loss_mask[0].nonzero(as_tuple=False).flatten().to(device)
    code_ids = torch.tensor(grammar["code_ids"], dtype=torch.long, device=device)
    target_tokens = action_tokens[:, code_pos]
    lookup = grammar["token_to_code"].to(device)
    target_code = lookup[target_tokens]
    if (target_code < 0).any():
        raise RuntimeError("action token outside grammar codebook")
    sel_code = sel_hidden[:, code_pos, :]
    logits_full = model.vlm.decode(sel_code).float()
    logits_code = logits_full.index_select(-1, code_ids)
    logp_code = F.log_softmax(logits_code, dim=-1).gather(-1, target_code.unsqueeze(-1)).squeeze(-1)
    logp = torch.zeros((B, T), dtype=torch.float32, device=device)
    if code_pos.numel() == T:
        return logp_code
    idx = code_pos.unsqueeze(0).expand(B, -1)
    logp = logp.scatter(1, idx, logp_code)
    return logp
