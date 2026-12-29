#!/usr/bin/env python3
"""Sample G0.5 AR trajectories (G=8, 32-action chunk) and score with task9 v3.3 WM
using full 32-action action chunks; also compute prefix scores R_k for k=1..32
(including training reward R10) for comparison and visualization.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path("/root/workspace/GalaxeaVLA")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from g05.rl.ar_policy import (  # noqa: E402
    build_action_grammar,
    build_prompt_batch,
    build_prompt_cache,
    decode_prompt_candidates,
    load_policy_and_processor,
    prefill_group_cached,
    _sample_action_tokens_grammar,
)
from g05.rl.lora import inject_lora, load_lora  # noqa: E402
from g05.rl.wm_reward import Task9WorldModelReward  # noqa: E402

RUN = Path("/mnt/shared/smoke/GalaxeaVLA__g05_ar_grpo__g05_base_ar_lora_grpo_task9_10k_20261229")
CKPT = Path("/mnt/shared/models/G05/g05-base/checkpoints/model_state_dict.pt")
TASK_CFG = "configs/task/libero_g05_base_ar_rl_bf16.yaml"
ADAPTER = RUN / "lora_adapter.pt"
OUT = ROOT / "results/g05_traj_score"
G = 8
ACTION_LEN = 32
PREFIX_LENGTHS = list(range(1, 33))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--adapter", default=str(ADAPTER))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed-base", type=int, default=20261229)
    args = ap.parse_args()
    out = Path(args.out)
    (out / "images/prompts").mkdir(parents=True, exist_ok=True)

    t_all = time.time()
    prompts = torch.load(RUN / "prompts.pt", weights_only=False)
    eval_prompts = torch.load(RUN / "eval_prompts.pt", weights_only=False)
    plist = []
    for split, items in [("train", prompts), ("eval", eval_prompts)]:
        for i, p in enumerate(items):
            rel = f"images/prompts/{split}_{i}.jpg"
            Image.fromarray(np.asarray(p["frame_exterior"]).astype(np.uint8), mode="RGB").save(out / rel, quality=88)
            plist.append({
                "id": f"{split}_{i}",
                "split": split,
                "index": i,
                "prompt_id": int(p.get("prompt_id", i)),
                "init_state_index": int(p.get("init_state_index", 0 if split == "train" else 4)),
                "step": int(p.get("step", 0)),
                "demo_key": str(p.get("demo_key", "")),
                "task": str(p.get("task", "turn on the stove")),
                "state7": [round(float(x), 5) for x in np.asarray(p["state7"]).reshape(-1)],
                "gripper_hold_cmd": round(float(p.get("gripper_hold_cmd", -1.0)), 4),
                "image": rel,
                "_raw": p,
            })
    print(f"[gen] {len(plist)} prompts; loading G0.5 base...", flush=True)
    policy, processor, cfg = load_policy_and_processor(str(CKPT), task_config=TASK_CFG, device=args.device)
    policy.eval()
    grammar = build_action_grammar(policy, ["right_control"])
    code_pos = grammar["code_positions"]
    token_to_code = grammar["token_to_code"]

    # Build prompt batches/caches once (frozen embeddings unaffected by LoRA).
    caches = []
    batch_cpu_map = {}
    t0 = time.perf_counter()
    for p in plist:
        batch_cpu, _ = build_prompt_batch(processor, copy.deepcopy(p["_raw"]["raw_obs"]))
        batch_cpu_map[p["id"]] = batch_cpu
        caches.append(build_prompt_cache(policy, batch_cpu, args.device))
    print(f"[gen] prompt caches built in {time.perf_counter()-t0:.1f}s", flush=True)

    def sample_trajectories(seed_offset: int, tag: str):
        actions_by_id = {}
        codes_by_id = {}
        t_s = time.perf_counter()
        for idx, (p, cache) in enumerate(zip(plist, caches)):
            seed = int(args.seed_base) + idx * 1000 + int(seed_offset)
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            state = prefill_group_cached(policy, cache, G, args.device)
            sampled = _sample_action_tokens_grammar(
                policy, state, grammar, temperature=1.0, top_k=0, top_p=1.0
            )
            cand = decode_prompt_candidates(
                policy, processor, batch_cpu_map[p["id"]],
                sampled["full_ids_list"], group_size=G,
                action_len=ACTION_LEN,
                gripper_hold_cmd=float(p["gripper_hold_cmd"]),
            )
            raw = np.asarray(cand["raw_actions"], dtype=np.float32)
            assert raw.shape == (G, ACTION_LEN, 7), raw.shape
            actions_by_id[p["id"]] = np.round(raw, 4)
            tok = sampled["action_tokens"].detach().cpu()
            codes = token_to_code[tok[:, code_pos]].tolist()
            codes_by_id[p["id"]] = codes
            if (idx + 1) % 5 == 0 or idx + 1 == len(plist):
                print(f"[gen] {tag} sampled {idx+1}/{len(plist)} prompts ({time.perf_counter()-t_s:.1f}s)", flush=True)
        return actions_by_id, codes_by_id

    base_actions, base_codes = sample_trajectories(0, "base")

    # Inject RL final LoRA adapter on same policy instance and sample with same seeds.
    print(f"[gen] loading adapter {args.adapter}...", flush=True)
    payload = torch.load(args.adapter, map_location="cpu", weights_only=False)
    meta = payload.get("metadata", {}) or {}
    state = payload.get("lora_state_dict", {})
    targets = list(meta.get("targets") or [
        "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
        "out_proj", "in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "output_proj",
    ])
    rank = int(meta.get("rank", 16))
    if "rank" not in meta:
        rank = next(int(v.shape[0]) for k, v in state.items() if k.endswith(".lora_A"))
    alpha = float(meta.get("alpha", float(2 * rank)))
    adapters = inject_lora(policy.model.vlm, targets, rank=rank, alpha=alpha, dropout=0.0,
                           include_output_proj="output_proj" in targets)
    info = load_lora(args.adapter, adapters, strict=True)
    policy.eval()
    print(f"[gen] adapter loaded: modules={len(adapters)} rank={rank} alpha={alpha}", flush=True)
    rl_actions, rl_codes = sample_trajectories(17, "rl_final")

    # WM scoring: one encoder/model load, p0 once per prompt, prefix transitions k=1..32.
    print("[gen] loading task9 v3.3 WM (action_len=32)...", flush=True)
    wm = Task9WorldModelReward(action_len=ACTION_LEN, device=args.device)
    dev = torch.device(args.device)
    action_labels = ["a0 (right_ee_pose[0])", "a1 (right_ee_pose[1])", "a2 (right_ee_pose[2])",
                     "a3 (right_ee_pose[3])", "a4 (right_ee_pose[4])", "a5 (right_ee_pose[5])",
                     "a6 (gripper hold)"]
    sem = torch.tensor([0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1], dtype=torch.float32)
    model_outputs = {"base": {}, "rl_final": {}}
    prompt_p0 = {}
    t_score = time.perf_counter()
    for idx, (p, cache) in enumerate(zip(plist, caches)):
        pid = p["id"]
        feature = wm.feature(p["_raw"]["frame_exterior"])
        v = feature.to(dev).float().unsqueeze(0).repeat(G, 1, 1)
        s = torch.from_numpy(np.asarray(p["_raw"]["state7"], dtype=np.float32)).to(dev)[None].repeat(G, 1)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            z0 = wm.model.encode(v, s)
            p0 = wm.model.process(z0).view(-1).float().cpu().numpy()
        prompt_p0[pid] = round(float(np.mean(p0)), 5)
        for model_key, actions_map, codes_map in [
            ("base", base_actions, base_codes),
            ("rl_final", rl_actions, rl_codes),
        ]:
            raw = actions_map[pid]
            norm = ((raw - wm.action_mean[None, None, :]) / wm.action_std[None, None, :]).astype(np.float32)
            p_curve = np.zeros((G, ACTION_LEN + 1), dtype=np.float32)
            p_curve[:, 0] = np.mean(p0)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                for k in PREFIX_LENGTHS:
                    raw_k = torch.from_numpy(raw[:, :k, :]).to(dev)
                    norm_k = torch.from_numpy(norm[:, :k, :]).to(dev)
                    lengths = torch.full((G,), k, dtype=torch.long, device=dev)
                    zk = wm.model.transition(z0, raw_k, norm_k, lengths)
                    pk = wm.model.process(zk).view(-1).float().cpu().numpy()
                    p_curve[:, k] = pk
            r10 = p_curve[:, 10] - p_curve[:, 0]
            r32 = p_curve[:, 32] - p_curve[:, 0]
            # action summary per candidate
            disp = raw[:, :, :3]
            path_len = np.linalg.norm(np.diff(disp, axis=1), axis=2).sum(axis=1)
            model_outputs[model_key][pid] = {
                "raw_actions": raw.tolist(),
                "p_curve": np.round(p_curve, 5).tolist(),
                "R10": np.round(r10, 5).tolist(),
                "R32": np.round(r32, 5).tolist(),
                "code_ids": codes_map[pid],
                "action_stats": {
                    "path_len_xyz": np.round(path_len, 4).tolist(),
                    "abs_sum_xyz": np.round(np.abs(disp).sum(axis=(1, 2)), 4).tolist(),
                    "mean_abs_action": np.round(np.abs(raw).mean(axis=(1, 2)), 5).tolist(),
                    "grip_range": np.round((raw[:, :, 6].max(axis=1) - raw[:, :, 6].min(axis=1)), 4).tolist(),
                },
            }
        if (idx + 1) % 4 == 0 or idx + 1 == len(plist):
            print(f"[gen] scored {idx+1}/{len(plist)} prompts ({time.perf_counter()-t_score:.1f}s)", flush=True)

    # summary stats (also print for sanity)
    def stats(arr):
        arr = np.asarray(arr, dtype=np.float64)
        return {"mean": round(float(arr.mean()), 5), "std": round(float(arr.std()), 5),
                "min": round(float(arr.min()), 5), "max": round(float(arr.max()), 5),
                "median": round(float(np.median(arr)), 5), "positive_frac": round(float((arr > 0).mean()), 4)}

    def corr(a, b):
        from scipy.stats import pearsonr, spearmanr
        a = np.asarray(a, dtype=np.float64); b = np.asarray(b, dtype=np.float64)
        pr = float(pearsonr(a, b)[0]) if a.std() > 1e-9 and b.std() > 1e-9 else None
        sr = float(spearmanr(a, b)[0]) if a.std() > 1e-9 and b.std() > 1e-9 else None
        return (round(pr, 4) if pr is not None else None, round(sr, 4) if sr is not None else None)

    summaries = {}
    for model_key, mlabel in [("base", "G0.5 base（未微调）"), ("rl_final", "RL final（step 10000）")]:
        r10_all, r32_all, top1 = [], [], []
        for p in plist:
            d = model_outputs[model_key][p["id"]]
            r10_all.extend(d["R10"]); r32_all.extend(d["R32"])
            top1.append(int(np.argmax(d["R10"]) == np.argmax(d["R32"])))
        pr, sr = corr(r10_all, r32_all)
        summaries[model_key] = {
            "label": mlabel,
            "n_trajectories": len(r32_all),
            "R10": stats(r10_all), "R32": stats(r32_all),
            "pearson_R10_R32": pr, "spearman_R10_R32": sr,
            "top1_agree_groups": int(sum(top1)), "n_groups": len(top1),
        }
        print(f"[gen] {model_key}: R10={summaries[model_key]['R10']} R32={summaries[model_key]['R32']} corr={pr}/{sr} top1={sum(top1)}/{len(top1)}", flush=True)

    for p in plist:
        p.pop("_raw", None)
    data = {
        "meta": {
            "run_id": RUN.name,
            "base_checkpoint": str(CKPT),
            "adapter": str(args.adapter),
            "task_config": TASK_CFG,
            "wm_checkpoint": str(RUN / "summary.json"),
            "action_horizon": ACTION_LEN,
            "group_size": G,
            "sampling": {"temperature": 1.0, "top_k": 0, "top_p": 1.0, "grammar": "right_control: <right_control_0>+8 code+<right_control_1>+8 code = 18 tokens", "seed_base": args.seed_base},
            "scoring": {
                "train_L": 10,
                "full_L": 32,
                "formula": "R_k = p_WM(z_k) - p_WM(z_0); z_k = transition(z_0, a_{1:k}); reported score uses k=32 (full 32-action chunk), compared with training reward k=10",
                "prefix_lengths": [0] + PREFIX_LENGTHS,
                "wm_version": "task9 v3.3 best@23k (seed0_best) + VJEPA 2-AC ViT-g",
                "wm_action_stats": "/mnt/data/wm_robust_vla_data/jepa_ac/task9_v33_scale/meta_raw_action.json",
            },
            "action_labels": action_labels,
            "action_note": "G0.5 AR chunk decoded via processor.decode_ar + postprocess; each trajectory = 32 x 7D LIBERO OSC action (right_ee_pose 6D + gripper hold). WM receives raw actions normalized by its own action stats.",
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "generation_sec": round(time.time() - t_all, 1),
            "lora": {"rank": rank, "alpha": alpha, "modules": len(adapters),
                     "state_keys": len(state), "metadata": {k: meta.get(k) for k in ["step", "steps", "run_id", "config"]}},
        },
        "prompts": plist,
        "prompt_p0": prompt_p0,
        "models": {
            "base": {"label": "G0.5 base（未微调）", "short": "Base G0.5", "trajectories": model_outputs["base"], "summary": summaries["base"]},
            "rl_final": {"label": "RL final（step 10000）", "short": "RL final", "trajectories": model_outputs["rl_final"], "summary": summaries["rl_final"]},
        },
        "model_order": ["base", "rl_final"],
    }
    (out / "score_data.json").write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")))
    print(f"[gen] wrote {out/'score_data.json'} {round((out/'score_data.json').stat().st_size/1024/1024,2)} MB in {time.time()-t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
