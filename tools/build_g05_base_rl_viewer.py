#!/usr/bin/env python3
"""Build static web viewer for G0.5 base × task9 world-model LoRA-GRPO training + GPU opt + closed-loop."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path("/root/workspace/GalaxeaVLA")
RUN = Path("/mnt/shared/smoke/GalaxeaVLA__g05_ar_grpo__g05_base_ar_lora_grpo_task9_10k_20261229")
RUN_AR20K = Path("/mnt/shared/smoke/GalaxeaVLA__g05_ar_grpo__g05_ar_lora_grpo_task9_10k_20261229")
PERF_BASE = Path("/mnt/shared/smoke/GalaxeaVLA__g05_base_ar_grpo_perf_base")
PERF_OPT = Path("/mnt/shared/smoke/GalaxeaVLA__g05_base_ar_grpo_perf_opt")
CL = ROOT / "results/task9_base_rl_closed_loop"
OUT = ROOT / "results/g05_base_rl_viewer"
TEMPLATE = ROOT / "tools/g05_base_rl_viewer_template"
PLOTLY = Path("/root/workspace/vla-wm/results/task9_value_v31_dashboard/assets/plotly.min.js")


def r(v, nd=5):
    try:
        f = float(v)
        if not np.isfinite(f):
            return None
        return round(f, nd)
    except Exception:
        return v


def mean_of(rows, key):
    vals = [float(x.get(key, 0.0) or 0.0) for x in rows if x.get(key) is not None]
    return round(float(np.mean(vals)), 5) if vals else None


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "assets").mkdir(exist_ok=True)
    (OUT / "images/prompts").mkdir(parents=True, exist_ok=True)
    (OUT / "reports").mkdir(exist_ok=True)

    # ---------------- prompts + images ----------------
    prompts = torch.load(RUN / "prompts.pt", weights_only=False)
    eval_prompts = torch.load(RUN / "eval_prompts.pt", weights_only=False)
    prompt_meta = []
    for split, plist, prefix in [("train", prompts, "train"), ("eval", eval_prompts, "eval")]:
        for i, p in enumerate(plist):
            frame = np.asarray(p["frame_exterior"])
            rel = f"images/prompts/{prefix}_{i}.jpg"
            Image.fromarray(frame.astype(np.uint8), mode="RGB").save(OUT / rel, quality=88)
            prompt_meta.append(
                {
                    "prompt_id": int(p.get("prompt_id", i)),
                    "split": split,
                    "index": i,
                    "init_state_index": int(p.get("init_state_index", 0 if split == "train" else 4)),
                    "step": int(p.get("step", 0)),
                    "demo_key": str(p.get("demo_key", "")),
                    "image": rel,
                    "task": str(p.get("task", "turn on the stove")),
                    "gripper_hold_cmd": r(p.get("gripper_hold_cmd", -1.0), 3),
                }
            )

    # ---------------- training steps ----------------
    scalar_keys = [
        "reward_mean", "reward_std", "kl_mean", "approx_kl_mean", "loss_mean",
        "policy_loss_mean", "grad_norm", "lr", "kl_beta", "step_sec",
        "gpu_peak_allocated_gb", "t_prefill_sum", "t_sample_sum", "t_decode_sum",
        "t_wm_sum", "t_tf_current_sum", "t_tf_ref_sum", "t_backward_sum", "t_opt",
    ]
    arrs = {k: [] for k in scalar_keys}
    meta_arrs = {k: [] for k in ["prompt_id", "prompt_step", "p0_mean", "p1_mean", "rewards", "advantages", "action_lengths"]}
    rows_raw = []
    with open(RUN / "train.jsonl") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            rows_raw.append(row)
            for k in scalar_keys:
                nd = 8 if k == "lr" else (6 if "kl" in k or k == "loss_mean" else 4)
                arrs[k].append(r(row.get(k, 0.0), nd))
            g = row["groups_detail"][0]
            meta_arrs["prompt_id"].append(int(g.get("prompt_id", 0)))
            meta_arrs["prompt_step"].append(int(g.get("prompt_step", 0)))
            meta_arrs["p0_mean"].append(r(g.get("p0_mean", 0.0), 4))
            meta_arrs["p1_mean"].append(r(g.get("p1_mean", 0.0), 4))
            meta_arrs["rewards"].append([r(x, 5) for x in g.get("rewards", [])])
            meta_arrs["advantages"].append([r(x, 4) for x in g.get("advantages", [])])
            meta_arrs["action_lengths"].append(list(g.get("action_lengths", [])))

    # validation history
    ev_json = json.loads((RUN / "eval_fixed_prompts.json").read_text())
    summary = json.loads((RUN / "summary.json").read_text())
    eval_points = [{"step": 0, "mean_reward": r(ev_json["before"]["mean_reward"], 6),
                    "mean_group_std": r(ev_json["before"].get("mean_group_std", 0), 6)}]
    for h in ev_json.get("history", []):
        eval_points.append({"step": int(h["step"]), "mean_reward": r(h["mean_reward"], 6),
                            "mean_group_std": r(h.get("mean_group_std", 0), 6)})
    if ev_json.get("after") and (not eval_points or eval_points[-1]["step"] != int(summary["max_steps"])):
        eval_points.append({"step": int(summary["max_steps"]), "mean_reward": r(ev_json["after"]["mean_reward"], 6),
                            "mean_group_std": r(ev_json["after"].get("mean_group_std", 0), 6)})

    # ---------------- perf runs ----------------
    def load_perf(run_dir):
        rows = [json.loads(l) for l in (run_dir / "train.jsonl").read_text().splitlines() if l.strip()]
        steady = rows[1:] if len(rows) > 1 else rows
        keys = ["step_sec", "t_prefill_sum", "t_sample_sum", "t_decode_sum", "t_wm_sum",
                "t_tf_current_sum", "t_tf_ref_sum", "t_backward_sum", "t_opt", "gpu_peak_allocated_gb"]
        return {
            "n_steps": len(rows),
            "mean": {k: mean_of(steady, k) for k in keys},
            "peak_gpu": round(max(float(x["gpu_peak_allocated_gb"]) for x in rows), 3),
        }

    perf_base = load_perf(PERF_BASE)
    perf_opt = load_perf(PERF_OPT)
    # Experimental GPU sampling results (exact steady windows, 0.2s nvidia-smi):
    perf_summary = {
        "configs": [
            {"id": "A", "name": "A. fp32 + 无约束 36–39 tok", "step_sec": 1.88, "sample_sec": 1.45,
             "gpu_util_mean": None, "gpu_util_p90": None, "power_w": None, "peak_gb": 26.10},
            {"id": "B", "name": "B. bf16 + 无约束 36–39 tok", "step_sec": 1.525, "sample_sec": 1.141,
             "gpu_util_mean": 51.2, "gpu_util_p90": 70.8, "power_w": 203.4, "peak_gb": 16.24},
            {"id": "C", "name": "C. bf16 + 约束 18 tok + gc", "step_sec": 0.82, "sample_sec": 0.463,
             "gpu_util_mean": 53.8, "gpu_util_p90": 80.6, "power_w": 223.4, "peak_gb": 15.01},
        ],
        "perf_base": perf_base,
        "perf_opt": perf_opt,
        "notes": {
            "fp32_baseline_source": "profile7 step2-3 steady stage timers",
            "gpu_sampling": "nvidia-smi 0.2s; steady window excludes step1 warmup and 0.5s edges",
            "negative": [
                "SparseKVCache.repeat_batch(G) 复用 prompt KV：greedy 与 batch1 不一致，已放弃；改用缓存 embedding 后一次 batch=G prefill",
                "lr=5e-5 + 固定 beta=0.02（无 adaptive KL）约 75 步 KL>2 中止；改 adaptive KL + lr=1e-5（AR20k 10k）稳定",
                "跨 prompt batch16 probe：采样 0.459→0.565s（候选×2，轨迹吞吐1.63×），但改变 optimizer-step 语义，未启用",
                "torch.compile / CUDA Graphs / SDPA 切换未采用（自定义 Qwen3.5 hybrid + SparseKVCache 风险高，未验证）",
            ],
        },
    }

    # ---------------- closed loop ----------------
    def load_cl(name, label, color):
        d = json.loads((CL / name / "closed_loop_summary.json").read_text())
        return {
            "id": label, "label": label, "color": color,
            "successes": int(d["successes"]), "episodes": int(d["episodes"]),
            "success_rate": r(d["success_rate"], 4),
            "mean_steps_success": d.get("mean_steps_success"),
            "mean_steps_all": d.get("mean_steps_all"),
            "infer_calls": d.get("infer_calls"),
            "trials": d.get("trials", []),
        }

    closed_loop = [
        load_cl("base_init20_20t", "Base G0.5（未微调）", "#64748b"),
        load_cl("test_zero_20t", "Zero-init LoRA 对照", "#0d9488"),
        load_cl("rl_final_init20_20t", "RL final（step 10000）", "#2563eb"),
        load_cl("rl_best_init20_20t", "RL best（WM best@1000）", "#dc2626"),
    ]
    # previous AR20k closed-loop for context
    prior = {}
    for key, fname in [("base", "base_init20_20t"), ("rl_final", "rl_final_init20_20t")]:
        p = ROOT / "results/task9_rl_closed_loop" / fname / "closed_loop_summary.json"
        if p.is_file():
            d = json.loads(p.read_text())
            prior[key] = {"successes": d["successes"], "episodes": d["episodes"],
                          "success_rate": r(d["success_rate"], 4),
                          "mean_steps_success": d.get("mean_steps_success")}

    # ---------------- model / config meta ----------------
    eff = json.loads((RUN / "effective_config.json").read_text())["config"]
    meta = {
        "run_id": summary["run_id"],
        "run_dir": str(RUN),
        "checkpoint": summary["policy_meta"]["checkpoint"],
        "policy_class": summary["policy_meta"]["policy_class"],
        "param_count": summary["policy_meta"]["param_count"],
        "adapter": summary["adapter"],
        "best_adapter": summary.get("best_adapter"),
        "steps": summary["steps"],
        "max_steps": summary["max_steps"],
        "elapsed_sec": summary["elapsed_sec"],
        "peak_gpu": max(arrs["gpu_peak_allocated_gb"]),
        "avg_step_sec": round(float(np.mean(arrs["step_sec"][1:])), 3),
        "eval_before": summary["eval_before"],
        "eval_after": summary["eval_after"],
        "best_eval_reward": summary["best_eval_reward"],
        "best_eval_step": summary["best_eval_step"],
        "lora": summary["lora_meta"],
        "lora_rank": int(eff["lora"]["rank"]),
        "lora_alpha": float(eff["lora"]["alpha"]),
        "prompt_meta": summary.get("prompt_meta", {}),
        "optimizer": eff["optimizer"],
        "run": eff.get("run", {}),
        "grpo": eff["grpo"],
        "sampling": eff["sampling"],
        "optimization": eff.get("optimization", {}),
        "task_config": eff["policy"].get("task_config", ""),
        "reward": {k: eff["reward"].get(k) for k in [
            "task_index", "prompt_init_state_indices", "prompt_demo_keys", "prompt_steps",
            "eval_init_state_indices", "eval_demo_keys", "eval_prompt_steps", "action_len",
            "vjepa_checkpoint", "world_model_checkpoint", "action_stats_json",
        ]},
        "wm_load_info": summary.get("wm_load_info"),
        "lora_state_keys": summary["lora_meta"].get("adapter_state_keys"),
        "adapter_verified": summary["lora_meta"].get("adapter_verified"),
    }

    data = {
        "meta": meta,
        "prompts": prompt_meta,
        "train": {**arrs, **meta_arrs},
        "eval_points": eval_points,
        "perf": perf_summary,
        "closed_loop": closed_loop,
        "prior_ar20k": prior,
        "reports": {
            "训练与闭环综合报告": "reports/base-training-report.md",
            "GPU 优化报告": "reports/gpu-optimization-report.md",
            "GRPO 配置 YAML": "reports/config_grpo.yaml",
            "Base AR-only 任务配置 YAML": "reports/config_task.yaml",
            "运行 summary.json": "reports/summary.json",
        },
    }
    for fn in ["index.html", "style.css", "app.js", "README.md"]:
        src = TEMPLATE / fn
        if not src.is_file():
            raise SystemExit(f"missing template {src}")
        shutil.copyfile(src, OUT / fn)
        (OUT / fn).chmod(0o644)
    shutil.copyfile(PLOTLY, OUT / "assets/plotly.min.js")
    (OUT / "data.js").write_text(
        "window.G05_BASE_RL = " + json.dumps(data, ensure_ascii=False, separators=(",", ":")) + ";\n"
    )
    # reports & configs
    shutil.copyfile(ROOT / "docs/reports/g05-base-ar-lora-grpo-task9-10k_2026-12-29.md", OUT / "reports/base-training-report.md")
    shutil.copyfile(ROOT / "docs/reports/g05-base-grpo-gpu-optimization_2026-12-29.md", OUT / "reports/gpu-optimization-report.md")
    shutil.copyfile(ROOT / "configs/grpo/libero_g05_base_ar_lora_grpo_task9_10k_4090.yaml", OUT / "reports/config_grpo.yaml")
    shutil.copyfile(ROOT / "configs/task/libero_g05_base_ar_rl_bf16.yaml", OUT / "reports/config_task.yaml")
    shutil.copyfile(RUN / "summary.json", OUT / "reports/summary.json")
    print("wrote", OUT, "data.js", round((OUT / "data.js").stat().st_size / 1024 / 1024, 2), "MB; images", len(prompt_meta))


if __name__ == "__main__":
    main()
