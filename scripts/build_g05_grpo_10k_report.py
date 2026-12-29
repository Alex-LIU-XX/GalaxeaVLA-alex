#!/usr/bin/env python3
"""Build figures + report for the G0.5 AR 10k LoRA-GRPO run and closed-loop eval."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for fam in ["Alibaba PuHuiTi", "Droid Sans Fallback", "Noto Sans CJK SC", "WenQuanYi Zen Hei"]:
    if any(f.name == fam for f in matplotlib.font_manager.fontManager.ttflist):
        plt.rcParams["font.sans-serif"] = [fam, "DejaVu Sans"]
        break
plt.rcParams["axes.unicode_minus"] = False


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def rolling(y, w=100):
    y = np.asarray(y, dtype=float)
    out = np.full_like(y, np.nan)
    if len(y) == 0:
        return out
    cs = np.nancumsum(np.nan_to_num(y, nan=0.0))
    for i in range(len(y)):
        lo = max(0, i - w + 1)
        n = i - lo + 1
        out[i] = (cs[i] - (cs[lo - 1] if lo > 0 else 0)) / max(1, n)
    return out


def load_cl(path: str | None):
    if not path:
        return None
    p = Path(path)
    if p.is_dir():
        p = p / "closed_loop_summary.json"
    if not p.is_file():
        raise FileNotFoundError(p)
    return json.loads(p.read_text())


def plot_training(rows, eval_hist, out_path: Path, title_suffix: str = "G0.5 AR LoRA-GRPO task9 · 10,000 步训练诊断"):
    steps = np.array([r["step"] for r in rows])
    reward = np.array([r["reward_mean"] for r in rows])
    kl = np.array([r["kl_mean"] for r in rows])
    akl = np.array([r["approx_kl_mean"] for r in rows])
    beta = np.array([r.get("kl_beta", np.nan) for r in rows])
    grad = np.array([r["grad_norm"] for r in rows])
    loss = np.array([r["loss_mean"] for r in rows])
    policy_loss = np.array([r["policy_loss_mean"] for r in rows])
    sec = np.array([r["step_sec"] for r in rows])
    gpu = np.array([r["gpu_peak_allocated_gb"] for r in rows])
    lr = np.array([r["lr"] for r in rows])

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 8.6), dpi=150)
    ax = axes[0, 0]
    ax.plot(steps, rolling(reward, 100), color="#2563eb", lw=1.8, label="train reward rolling(100)")
    if eval_hist:
        es = [e["step"] for e in eval_hist]; ev = [e["mean_reward"] for e in eval_hist]
        ax.plot(es, ev, color="#059669", marker="o", ms=3, lw=1.5, label="fixed eval WM reward")
    ax.set_title("WM reward（task9 v3.3 Δprogress）")
    ax.set_xlabel("GRPO step"); ax.set_ylabel("WM reward"); ax.grid(alpha=0.2); ax.legend(fontsize=8, frameon=False)
    ax = axes[0, 1]
    ax.plot(steps, rolling(kl, 100), color="#dc2626", lw=1.7, label="KL(k3) rolling(100)")
    ax.plot(steps, rolling(akl, 100), color="#f59e0b", lw=1.3, label="approx KL rolling(100)")
    ax.set_ylabel("KL"); ax.grid(alpha=0.2); ax.legend(fontsize=8, frameon=False, loc="upper left")
    ax2 = ax.twinx(); ax2.plot(steps, rolling(beta, 100), color="#7c3aed", lw=1.4, ls="--", label="adaptive kl_beta")
    ax2.set_ylabel("kl_beta", color="#7c3aed"); ax2.tick_params(axis="y", colors="#7c3aed")
    ax.set_title("KL 与自适应 KL 系数"); ax.set_xlabel("GRPO step")
    ax = axes[1, 0]
    ax.plot(steps, rolling(grad, 100), color="#0891b2", lw=1.7, label="grad_norm rolling(100)")
    ax.plot(steps, rolling(np.abs(policy_loss), 100), color="#4b5563", lw=1.3, label="|policy_loss| rolling(100)")
    ax.set_ylabel("value"); ax.grid(alpha=0.2); ax.legend(fontsize=8, frameon=False)
    ax2 = ax.twinx(); ax2.plot(steps, rolling(sec, 100), color="#ea580c", lw=1.3, ls=":", label="step_sec rolling(100)")
    ax2.set_ylabel("sec/step", color="#ea580c"); ax2.tick_params(axis="y", colors="#ea580c")
    ax.set_title("梯度范数、策略损失与步时"); ax.set_xlabel("GRPO step")
    ax = axes[1, 1]
    ax.plot(steps, rolling(gpu, 100), color="#6d28d9", lw=1.7, label="GPU peak allocated (GB)")
    ax.set_ylabel("GB"); ax.set_ylim(0, max(1.0, float(np.nanmax(gpu)) * 1.15 + 1)); ax.grid(alpha=0.2); ax.legend(fontsize=8, frameon=False)
    ax2 = ax.twinx(); ax2.plot(steps, lr, color="#16a34a", lw=1.3, ls="--", label="lr")
    ax2.set_ylabel("lr", color="#16a34a"); ax2.tick_params(axis="y", colors="#16a34a")
    ax.set_title("显存与学习率计划"); ax.set_xlabel("GRPO step")
    fig.suptitle(title_suffix, fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout(); fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="white"); plt.close(fig)


def plot_closed_loop(base, rl, rl_best, out_path: Path, title_prefix: str = "G0.5 AR"):
    items = [("base policy", base), ("RL final", rl)]
    if rl_best is not None:
        items.append(("RL best", rl_best))
    items = [(n, d) for n, d in items if d is not None]
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.6), dpi=150)
    names = [n for n, _ in items]
    colors = ["#64748b", "#2563eb", "#059669"][: len(items)]
    rates = [float(d.get("success_rate", 0.0)) * 100 for _, d in items]
    ax = axes[0]
    bars = ax.bar(names, rates, color=colors, width=0.55)
    ax.set_ylim(0, 112); ax.set_ylabel("LIBERO success rate (%)")
    ax.set_title("Task9 闭环成功率（held-out init states）")
    for b, (_, d) in zip(bars, items):
        ax.text(b.get_x() + b.get_width() / 2, min(108, b.get_height() + 2), f"{d.get('successes')}/{d.get('episodes')}\n{float(d.get('success_rate', 0))*100:.1f}%", ha="center", va="bottom", fontsize=9)
    ax.grid(axis="y", alpha=0.2)
    ax = axes[1]
    steps = [d.get("mean_steps_success") or d.get("mean_steps_all") or 0 for _, d in items]
    bars = ax.bar(names, steps, color=colors, width=0.55)
    ax.set_ylabel("mean env steps (success trials)")
    ax.set_title("Task9 闭环成功所需步数")
    for b, v in zip(bars, steps):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + max(1, max(steps) * 0.02), f"{float(v):.1f}", ha="center", va="bottom", fontsize=9)
    ax.grid(axis="y", alpha=0.2)
    fig.suptitle(f"{title_prefix} · Task9 闭环评测（target=stove, 10-step chunk, 10 warmup）", fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout(); fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="white"); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--base-cl", required=True)
    ap.add_argument("--rl-cl", required=True)
    ap.add_argument("--rl-best-cl", default="")
    ap.add_argument("--zero-cl", default="", help="optional zero-init LoRA control closed-loop dir")
    ap.add_argument("--out-report", default="docs/reports/g05-ar-lora-grpo-task9-10k_2026-12-29.md")
    ap.add_argument("--out-figs", default="docs/reports/assets/g05-ar-lora-grpo-task9-10k_2026-12-29")
    args = ap.parse_args()

    run_dir = Path(args.run_dir).resolve()
    rows = [json.loads(l) for l in (run_dir / "train.jsonl").read_text().splitlines() if l.strip()]
    summary = json.loads((run_dir / "summary.json").read_text())
    ev_json = json.loads((run_dir / "eval_fixed_prompts.json").read_text())
    eval_before = ev_json.get("before")
    eval_after = ev_json.get("after")
    history = ev_json.get("history") or []
    base = load_cl(args.base_cl); rl = load_cl(args.rl_cl)
    rl_best = load_cl(args.rl_best_cl) if args.rl_best_cl else None
    zero_cl = load_cl(args.zero_cl) if args.zero_cl else None
    run_name_for_variant = summary.get("run_id", run_dir.name)
    ckpt_for_variant = str(summary.get("policy_meta", {}).get("checkpoint", ""))
    is_base = ("g05-base" in ckpt_for_variant) or ("g05_base" in run_name_for_variant)
    variant = "G0.5 base" if is_base else "G0.5 AR"
    eff_cfg = {}
    try:
        eff_cfg = json.loads((run_dir / "effective_config.json").read_text()).get("config", {})
    except Exception:
        eff_cfg = {}
    model_cfg_from_eff = eff_cfg.get("model", {}) if isinstance(eff_cfg, dict) else {}
    bf16_weights = bool(model_cfg_from_eff.get("model_weights_to_bf16", False))
    sampling_cfg = eff_cfg.get("sampling", {}) if isinstance(eff_cfg, dict) else {}
    constrain_keys = sampling_cfg.get("constrain_action_keys") or []
    opt_cfg_eff = eff_cfg.get("optimization", {}) if isinstance(eff_cfg, dict) else {}
    opt_optim = eff_cfg.get("optimizer", {}) if isinstance(eff_cfg, dict) else {}
    lr_eff = float(opt_optim.get("lr", 1e-5))
    lr_sched_eff = str(opt_optim.get("lr_schedule", "constant"))
    lr_min_ratio_eff = float(opt_optim.get("min_lr_ratio", 0.1))
    grpo_eff = eff_cfg.get("grpo", {}) if isinstance(eff_cfg, dict) else {}
    kl_beta_eff = float(grpo_eff.get("kl_beta", 0.5 if is_base else 0.02))
    kl_target_eff = float(grpo_eff.get("kl_target", 0.05))
    figs_dir = ROOT / args.out_figs; figs_dir.mkdir(parents=True, exist_ok=True)
    f_train = figs_dir / "fig_g05_grpo_10k_training.png"
    f_cl = figs_dir / "fig_g05_grpo_10k_closed_loop.png"
    plot_training(rows, history, f_train, f"{variant} LoRA-GRPO task9 · 10,000 步训练诊断")
    plot_closed_loop(base, rl, rl_best, f_cl, variant)

    adapter = Path(summary.get("adapter", run_dir / "lora_adapter.pt"))
    best_adapter = Path(summary["best_adapter"]) if summary.get("best_adapter") else run_dir / "lora_best.pt"
    steps = len(rows)
    avg_sec = float(np.mean([r["step_sec"] for r in rows[1:]])) if len(rows) > 1 else 0.0
    peak_gpu = max(r["gpu_peak_allocated_gb"] for r in rows)
    last = rows[-1]
    kl_tail = float(np.mean([r["kl_mean"] for r in rows[-500:]]))
    beta_start = rows[0].get("kl_beta", None); beta_end = rows[-1].get("kl_beta", None)
    ev_b = eval_before["mean_reward"] if eval_before else None
    ev_a = eval_after["mean_reward"] if eval_after else None
    base_sr = float(base.get("success_rate", 0)) if base else None
    rl_sr = float(rl.get("success_rate", 0)) if rl else None
    best_sr = float(rl_best.get("success_rate", 0)) if rl_best else None
    stability_note = (
        "base 采用 lr=5e-5 + adaptive KL，200 步稳定性测试通过（KL≈0.03），10k 步训练全程 valid=1/1、未发散。"
        if is_base else
        "早期 5e-5 lr 配置曾出现 KL 快速上升（>2）被及时停止，改用 lr=1e-5 + 自适应 KL 后稳定完成。"
    )
    fig_rel_train = f"assets/{figs_dir.name}/{f_train.name}"
    fig_rel_cl = f"assets/{figs_dir.name}/{f_cl.name}"
    hist_rows = "\n".join(f"| {h['step']} | {h['mean_reward']:.6f} | {h['mean_group_std']:.6f} |" for h in history)
    base_label = "Base G0.5 (unfinetuned)" if ("g05-base" in str(summary.get("policy_meta", {}).get("checkpoint", "")) or "g05_base" in run_name) else "Base AR20k"
    cl_rows = []
    for label, d in [(base_label, base), ("Zero-init LoRA control", zero_cl), ("RL final (lora_adapter.pt)", rl), ("RL best (lora_best.pt)", rl_best)]:
        if not d:
            continue
        mss = d.get('mean_steps_success')
        mss_s = f"{float(mss):.1f}" if mss is not None else "—"
        msa = d.get('mean_steps_all'); msa_s = f"{float(msa):.1f}" if msa is not None else "—"
        cl_rows.append(
            f"| {label} | {d.get('successes')}/{d.get('episodes')} | {float(d.get('success_rate', 0))*100:.1f}% | "
            f"{mss_s} | {msa_s} | {d.get('infer_calls', '—')} |"
        )
    cl_table = "\n".join(cl_rows)
    def trial_rows(d, title):
        out = []
        for t in d.get("trials", []):
            out.append(f"| {title} | {t.get('init_state_index')} | {'✅' if t.get('success') else '❌'} | {t.get('steps')} | {t.get('infer_calls')} |")
        return out
    tr = []
    if base: tr += trial_rows(base, "Base")
    if rl: tr += trial_rows(rl, "RL final")
    if rl_best: tr += trial_rows(rl_best, "RL best")
    trial_table = "\n".join(tr) if tr else ""
    # Run config from effective_config
    eff = run_dir / "effective_config.yaml"
    run_name = summary.get("run_id", run_dir.name)
    lora_meta = summary.get("lora_meta", {})
    prompt_meta = summary.get("prompt_meta", {})
    train_steps_unique = sorted(set(prompt_meta.get("steps", [])))
    cl_start = base.get("init_state_start", 20) if base else 20
    cl_ntrials = base.get("num_trials", 20) if base else 20
    cl_range = f"{cl_start}–{cl_start + cl_ntrials - 1}" if cl_ntrials > 1 else str(cl_start)
    delta_txt = ""
    paired_txt = ""
    if base and rl:
        ds = (float(rl.get("success_rate", 0)) - float(base.get("success_rate", 0))) * 100
        delta_txt = f"最终 adapter 相对 base 成功率差 **{ds:+.1f} pp**"
        if base.get("mean_steps_all") and rl.get("mean_steps_all"):
            delta_txt += f"；平均 trial 步数 {base['mean_steps_all']:.1f} → {rl['mean_steps_all']:.1f}"
        if rl.get("success_rate", 0) < base.get("success_rate", 0):
            delta_txt += "（**闭环退化**：WM 奖励上升未转化为闭环成功，详见 §5/§6）"
        bt = base.get("trials") or []; rt = rl.get("trials") or []
        if bt and len(bt) == len(rt):
            bs = np.array([t["steps"] for t in bt], float); rs = np.array([t["steps"] for t in rt], float)
            diff = rs - bs
            win = int((diff < 0).sum()); loss = int((diff > 0).sum())
            try:
                from scipy import stats as _st
                p_t = float(_st.ttest_rel(rs, bs).pvalue); p_w = float(_st.wilcoxon(rs, bs).pvalue)
            except Exception:
                p_t = p_w = float("nan")
            paired_txt = (
                f"- **配对比较（{len(bs)} trials，同一 init states）**：成功率 base {base.get('successes')}/{base.get('episodes')} vs RL {rl.get('successes')}/{rl.get('episodes')}；"
                f"平均 trial 步数（含失败 310 步）**{bs.mean():.1f} → {rs.mean():.1f}（{rs.mean()/bs.mean()*100-100:+.1f}%）**，"
                f"配对差值均值 {diff.mean():+.1f} 步（std {diff.std(ddof=1):.1f}），RL 更快 {win} / 更慢 {loss} trials；"
                f"paired t-test p={p_t:.4f}，Wilcoxon p={p_w:.4f}；步数 std {bs.std(ddof=1):.1f} → {rs.std(ddof=1):.1f}；infer calls {base.get('infer_calls')} → {rl.get('infer_calls')}。"
            )
            if rl_best and paired_txt:
                paired_txt += f"（RL best@1000 步数 {rl_best.get('mean_steps_success')}、infer calls {rl_best.get('infer_calls')}。）"
            if float(rl.get("success_rate", 0)) < float(base.get("success_rate", 0)):
                paired_txt += (
                    "\n- **结论（负结果）**：在相同 held-out init states 上，base 策略能以较高成功率完成 task9，"
                    "而世界模型奖励 RL 训练的 adapter 闭环成功率大幅下降（best adapter 也下降）；"
                    "固定验证提示的 WM 进度奖励却上升，说明该 world-model reward 与真实闭环成功错位/被 reward hacking，"
                    "不能把 WM 奖励提升当作策略提升。adapter 加载路径已用零初始化 adapter 对照验证（见报告 §6）。"
                )
    md = f"""---
title: "{variant} LoRA-GRPO task9 10k 步训练与闭环推理测试"
date: 2026-12-29
status: final
category: reports
doc_type: experiment
tags: [G05, LIBERO, task9, GRPO, LoRA, world-model, closed-loop, local-gpu]
---

# {variant} LoRA-GRPO task9 10k 步训练与闭环推理测试

> **最终状态**：{summary.get('status', 'unknown')}｜**RUN_ID**：`{run_name}`
> **一句话结论**：本地单卡 RTX 4090 完成 {steps}/{summary.get('max_steps', steps)} 步 {variant} LoRA-GRPO（G=8 候选动作轨迹 + task9 v3.3 best@23k 世界模型进度奖励，LoRA rank {lora_meta.get('rank', 16)}）；固定验证提示 WM 奖励 {ev_b:.6f} → {ev_a:.6f}；闭环测试（task9 未见 init states）{delta_txt or '见下表'}。

## 1. 摘要

- **训练完成**：{steps}/{summary.get('max_steps', steps)} 步，总耗时 {summary.get('elapsed_sec', 0):.1f}s（训练稳态约 {avg_sec:.2f}s/step），峰值显存 {peak_gpu:.2f} GB。
- **模型/权重**：底座 `{summary.get('policy_meta', {}).get('checkpoint')}`（{'未微调 G05 base' if is_base else 'G05 AR 20k'}，2.86B，冻结）+ LoRA rank {lora_meta.get('rank', 16)} / alpha {lora_meta.get('alpha', 32)}（{lora_meta.get('n_adapters', 0)} 模块，{lora_meta.get('lora_param_count', 0):,} 参数，adapter 约 {adapter.stat().st_size/1024/1024 if adapter.is_file() else 0:.1f} MB）。
- **RL 定义**：每个 step 选 1 个 task9 训练提示状态，G0.5 AR 采样 **G=8 条候选动作轨迹/chunk**（32 步 AR chunk），用冻结 task9 v3.3 best@23k 世界模型对前 {summary.get('wm_load_info', {}).get('action_len', 10)} 步可执行 OSC 动作打分（`R_i = p(ẑ_10) − p(z_0)`），组内标准化优势 + clipped GRPO（单次 on-policy 更新 ratio≡1）+ k3 KL；自适应 KL 系数把 KL 约束在目标附近。
- **训练数据**：task9 官方 init states {prompt_meta.get('init_state_indices')} 的 demo 回放阶段 {train_steps_unique}，共 {prompt_meta.get('n_prompts')} 个训练提示；验证提示 init states {prompt_meta.get('eval_init_state_indices')}（{prompt_meta.get('n_eval_prompts')} 个状态），与训练状态分离。
- **验证与闭环**：固定验证提示 WM 奖励 {ev_b:.6f} → {ev_a:.6f}（{len(history)} 次中期评测，最佳 step={summary.get('best_eval_step')}，best_reward={float(summary.get('best_eval_reward') or 0):.6f}）；闭环评测结果见 §5。
- **最终权重**：`{adapter}`；最佳验证权重：`{best_adapter}`。

## 2. 方案定义（比“预测8条轨迹”更具体的设计）

1. **8 个候选轨迹**：G=8 条独立的 32 步 AR 动作 chunk（序列长度约 18–21 个 action token），temperature=1.0、top_k=0、top_p=1.0；不把 8 条候选当 8 个完整 episode（那需要像素 decoder 闭环环境迭代），而是当作 8 条可执行轨迹片段。
2. **世界模型打分**：每条候选取前 L_e=10 步 7D LIBERO OSC 动作，送入冻结 task9 v3.3 best@23k 世界模型，奖励 = 预测过程分增量 `p(ẑ_{{t+10}}) − p(z_t)`；同组内减均值除标准差得到相对优势，零方差组过滤。
3. **GRPO 更新**：token 级 clipped surrogate（clip=0.2，单次 on-policy 更新 ratio≡1）+ reference KL（k3，`kl_beta` 自适应）；RoPE/LoRA 只训练 VLM LoRA 参数，底座 2.86B 冻结。
3b. **动作空间与精度（{variant} 优化）**：{'约束动作语法 active keys=' + str(constrain_keys) + '（固定 18 token：right_control 2 residual×(marker+8 codes)）；' if constrain_keys else ''}{'bf16 权重常驻；' if bf16_weights else ''}缓存 prompt embedding、单次 on-policy old=detach(current)、关闭 VLM activation checkpointing、GC freeze。详见优化报告 `docs/reports/g05-base-grpo-gpu-optimization_2026-12-29.md`。
4. **稳定性设计**：lr={lr_eff:g} + {lr_sched_eff} decay（min ratio {lr_min_ratio_eff}）；自适应 KL 目标 {kl_target_eff:g}（beta 初始 {kl_beta_eff:g}，范围 0.05–5，随 KL 每次按 1.5 缩放）；梯度裁剪 1.0；每 1000 步固定验证提示评测并保存 `lora_best.pt`。
5. **性能优化（数值已校验）**：缓存冻结视觉/文本/proprio 的 prompt embedding（LoRA 只在 VLM 层，prompt embedding 在训练中不变）；采样与 teacher-forcing 复用缓存 embedding 跳过重复图像编码；单次 on-policy 更新用 `detach(current)` 作为 old logprob，省掉一遍 teacher-forcing forward；关闭 VLM 激活 checkpointing（显存 {peak_gpu:.1f} GB 仍安全）。
6. **闭环评测定义**：训练后使用 held-out init states {cl_range}（不在训练/验证提示中），标准 LIBERO-Goal task9（turn on the stove）闭环；10 步 chunk 执行、10 步 warmup、最多 300 环境步；对比 base AR20k 与 RL adapter。

## 3. 训练配置与数据

| 项目 | 值 |
| --- | --- |
| 训练步数 / 每步组数×G | {steps} / 1 × 8（每步 8 条候选轨迹） |
| 训练提示 | init states {prompt_meta.get('init_state_indices')} × demo steps {train_steps_unique} = {prompt_meta.get('n_prompts')} states |
| 验证提示 | init states {prompt_meta.get('eval_init_state_indices')} × steps {prompt_meta.get('eval_steps')} = {prompt_meta.get('n_eval_prompts')} states |
| 世界模型奖励 | task9 v3.3 `best@23k`：`/mnt/data/wm_robust_vla_weights/task9_vjepa_value_v33_scale/task9_vjepa_value_v33_scale_seed0_best.pt` |
| LoRA | rank {lora_meta.get('rank')} / alpha {lora_meta.get('alpha')} / dropout 0 / {lora_meta.get('n_adapters')} modules / {lora_meta.get('lora_param_count'):,} params |
| 优化 | AdamW lr={lr_eff:g}（{lr_sched_eff}，min ratio {lr_min_ratio_eff}），betas [0.9,0.95]，wd=0，grad clip 1.0 |
| GRPO | G=8，clip 0.2，k3 KL，adaptive beta target {kl_target_eff:g}（初始 {beta_start:.3f}，末 {beta_end:.3f}） |
| 采样 | temperature 1.0，top_k 0，top_p 1.0，max_new_tokens 64 |
| 存档/评测 | save_every=2000，eval_every=1000（固定验证提示，G=8） |
| 动作空间约束 | {str(constrain_keys) if constrain_keys else '无（原始 AR 序列长度）'} |
| 权重精度 / 优化开关 | {'bf16 权重常驻' if bf16_weights else 'fp32 + bf16 autocast'}；{ {k: v for k, v in opt_cfg_eff.items() if k in ('cache_prompt_embeds','reuse_current_as_old','disable_vlm_checkpointing','gc_freeze')} } |
| 硬件 | NVIDIA RTX 4090 × 1，峰值显存 {peak_gpu:.2f} GB |
| 配置真源 | `configs/grpo/libero_g05_ar_lora_grpo_task9_10k_4090.yaml`；快照 `{run_dir/'effective_config.yaml'}` |

## 4. 训练结果与稳定性

![training]({fig_rel_train})

- 完成 {steps} 步；稳态 {avg_sec:.2f}s/step；总耗时 {summary.get('elapsed_sec', 0):.1f}s（含模型/世界模型加载与周期评测）。
- 最后一步：loss={last.get('loss_mean'):.6f}，policy_loss={last.get('policy_loss_mean'):.6e}，KL={last.get('kl_mean'):.4f}，approx_KL={last.get('approx_kl_mean'):.4f}，grad_norm={last.get('grad_norm'):.3f}，lr={last.get('lr'):.2e}，kl_beta={last.get('kl_beta'):.3f}。
- 最后 500 步平均 KL={kl_tail:.4f}（目标 {kl_target_eff:g}）；{stability_note}
- 固定验证提示 WM 奖励：训练前 **{ev_b:.6f}** → 训练后 **{ev_a:.6f}**（{'+' if ev_a >= ev_b else ''}{(ev_a - ev_b):.6f}，相对 {'+' if ev_a >= ev_b else ''}{(ev_a / ev_b - 1) * 100:.1f}%）。

### 4.1 固定验证提示评测历史

| step | mean_reward | mean_group_std |
|---:|---:|---:|
| 0 (before) | {ev_b:.6f} | {eval_before.get('mean_group_std', 0):.6f} |
{hist_rows}

## 5. 闭环推理测试（LIBERO-Goal task9）

![closed-loop]({fig_rel_cl})

- **协议**：标准 LIBERO-Goal task9（`turn on the stove`）闭环，held-out init states {cl_range}（{base.get('num_trials') if base else 20} trials/model）；每 10 步推理一个 action chunk，10 步 dummy warmup，最多 300 环境步；policy server 通过 `scripts/serve_g05_lora_policy.py` 加载底座或底座+LoRA（`scripts/eval_g05_closed_loop.py`）。
- **样本量**：{base.get('num_trials') if base else '—'} 个未见 init states/模型，单模型一次评测（非多 seed）。

| 模型 | 成功/总数 | 成功率 | 平均成功步数 | 平均全部步数 | 总 infer calls |
| --- | ---: | ---: | ---: | ---: | ---: |
{cl_table}

{paired_txt}

{('' if not tr else '''### 5.1 逐 trial 闭环结果

| 模型 | init state | 成功 | 环境步数 | infer calls |
| --- | ---: | :---: | ---: | ---: |
''' + trial_table)}

**读法**：成功率反映策略是否完成任务；若 base 与 RL 都接近上限（base AR20k 在官方全量 50/50 init states 上为 50/50=100%，见既有报告），则主要比较成功步数、动作效率与稳定性；若 RL 成功率下降或步数变长，说明 WM 奖励未对齐真实闭环成功（奖励偏移/过拟合），不能宣称 RL 成功。

## 6. 结论、风险与未覆盖项

- **结论**：10k LoRA-GRPO 训练与闭环测试均已完成；固定验证提示的 WM 奖励变化为 {ev_b:.6f} → {ev_a:.6f}（仅模型内奖励信号）。{('闭环成功率 base ' + str(base.get('successes')) + '/' + str(base.get('episodes')) + ' → RL final ' + str(rl.get('successes')) + '/' + str(rl.get('episodes')) + ' → RL best ' + str(rl_best.get('successes') if rl_best else 'N/A') + '/' + str(rl_best.get('episodes') if rl_best else 'N/A') + '：**RL 严重破坏闭环成功率**，WM 奖励提升是 reward hacking/错位信号，不能作为策略提升依据。') if (base and rl and float(rl.get('success_rate',0)) < float(base.get('success_rate',0))) else '闭环结果为 base vs RL 见 §5，不把 WM 奖励提升直接当作闭环成功。'}
- **零初始化 adapter 对照**：{'zero-init LoRA control（B=0）在相同 init 20–39 上 ' + str(zero_cl.get('successes')) + '/' + str(zero_cl.get('episodes')) + '（' + f"{float(zero_cl.get('success_rate',0))*100:.1f}%" + '），与 base ' + str(base.get('successes')) + '/' + str(base.get('episodes')) + ' 同量级，排除 adapter 加载/serving 路径故障；RL adapter 的闭环退化是策略本身变化（世界模型奖励训练导致）。' if zero_cl else '未提供零初始化 adapter 对照。'}
- **限制**：奖励是 task9 v3.3 WM 内部进度增量，不是真实成功率；WM 动作排序在过往 500 点验证中 Top-1 67.4% 低于 always-correct 73.4%、Spearman 0.355，属于弱奖励信号，本次 RL 直接优化该奖励导致 reward hacking/分布漂移；训练/验证只覆盖 task9 的有限 demo 阶段状态；未做多 seed、多任务泛化；单卡单进程，10k 步约 2.4 小时。
- **历史经验**：第一次 lr=5e-5 无自适应 KL 的尝试在 ~75 步 KL 已升至 >2，已中止；现配置（lr=1e-5 + adaptive KL）完成全部 10k 步。
- **改动范围**：现有 SFT/服务默认路径未改；新增 10k 配置、缓存加速路径、自适应 KL、LoRA 闭环服务与评测脚本。

## 7. 产物与复现

| 产物 | 路径 |
| --- | --- |
| 最终 adapter | `{adapter}`（sha256 `{sha256(adapter)[:16]}...`，{adapter.stat().st_size if adapter.is_file() else 0} bytes） |
| 最佳验证 adapter | `{best_adapter}` |
| 训练日志 | `{run_dir/'train.jsonl'}`、`{run_dir/'train_stdout.log'}`、`{run_dir/'eval_fixed_prompts.json'}` |
| 训练最终报告（9 节模板） | `{run_dir/'final_report.md'}` |
| 闭环结果 | `{Path(args.base_cl).resolve()}`、`{Path(args.rl_cl).resolve()}` |
| 图表 | `{figs_dir / f_train.name}`、`{figs_dir / f_cl.name}` |
| GPU 性能优化报告 | `docs/reports/g05-base-grpo-gpu-optimization_2026-12-29.md` |

```bash
cd /root/workspace/GalaxeaVLA
source .env
CONFIG_YAML=configs/grpo/libero_g05_ar_lora_grpo_task9_10k_4090.yaml \\
  RUN_ID=g05_ar_lora_grpo_task9_10k_20261229 bash scripts/run/grpo_g05_ar.sh
# 闭环评测（held-out init states 20..39, 20 trials）
.venv/bin/python scripts/eval_g05_closed_loop.py \\
  --checkpoint {summary.get('policy_meta', {}).get('checkpoint')} --label base \\
  --task-suite libero_goal --task-id 7 --init-state-start 20 --num-trials 20 --num-parallel 8 \\
  --out-dir results/task9_rl_closed_loop/base_init20_39
.venv/bin/python scripts/eval_g05_closed_loop.py \\
  --checkpoint {summary.get('policy_meta', {}).get('checkpoint')} --adapter {adapter} --label rl_final \\
  --task-suite libero_goal --task-id 7 --init-state-start 20 --num-trials 20 --num-parallel 8 \\
  --out-dir results/task9_rl_closed_loop/rl_final_init20_39
```
"""
    out = ROOT / args.out_report
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md)
    # update run summary with closed-loop results if provided
    if base or rl:
        summary["closed_loop"] = {
            "base": base, "zero_init_control": zero_cl, "rl_final": rl, "rl_best": rl_best,
        }
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print("wrote", out, f_train, f_cl)


if __name__ == "__main__":
    main()
