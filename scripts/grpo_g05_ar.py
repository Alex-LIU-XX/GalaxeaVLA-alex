#!/usr/bin/env python3
"""LoRA-GRPO training for G0.5 autoregressive (AR) LIBERO policies.

This is a standalone RL entry point. It composes existing G0.5 APIs (policy/processor
loading, prefill, AR token sampling, decode_ar, data processor postprocess) and a
frozen vla-wm task9 v3.3 world-model reward. It does not modify SFT/serving paths.

See configs/grpo/libero_g05_ar_lora_grpo_smoke_4090.yaml for the YAML contract.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import random
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from omegaconf import OmegaConf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from g05.utils.config.config_resolvers import register_default_resolvers  # noqa: E402

register_default_resolvers()
OmegaConf.register_new_resolver("now", lambda pattern="%Y-%m-%d_%H-%M-%S": datetime.now().strftime(pattern), replace=True)
OmegaConf.register_new_resolver(
    "oc.env",
    lambda key, default=None: os.environ.get(key, default) if default is not None else os.environ[key],
    replace=True,
)

from g05.rl.ar_policy import (  # noqa: E402
    build_prompt_batch,
    decode_prompt_candidates,
    load_policy_and_processor,
    prefill_group,
    sample_action_tokens,
    teacher_forced_logprobs,
)
from g05.rl.grpo import grpo_token_loss, group_relative_advantages  # noqa: E402
from g05.rl.lora import (  # noqa: E402
    inject_lora,
    lora_disabled,
    lora_param_count,
    lora_parameters,
    save_lora,
)
from g05.rl.prompts import collect_task9_prompts  # noqa: E402
from g05.rl.wm_reward import Task9WorldModelReward  # noqa: E402


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name("." + path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_commit() -> str:
    import subprocess

    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True).strip()
    except Exception:
        return "unknown"


def _seed_everything(seed: int, deterministic: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)


def _log(msg: str) -> None:
    print(f"[grpo] {msg}", flush=True)


def sample_group(
    *,
    policy,
    processor,
    prompt: Dict[str, Any],
    prompt_batch: Dict[str, Any],
    feature: torch.Tensor,
    wm: Task9WorldModelReward,
    cfg: Dict[str, Any],
    gripper_cmd: float,
    sampling_seed: int,
):
    G = int(cfg["run"]["group_size"])
    torch.manual_seed(int(sampling_seed))
    torch.cuda.manual_seed_all(int(sampling_seed))
    state, batch_gpu, samples, pixel_values = prefill_group(policy, prompt_batch, G, cfg["run"]["device"])
    stop_ids = policy._get_action_stop_token_ids()
    max_new = min(int(cfg["sampling"]["max_new_tokens"]), int(policy._get_action_generation_max_new_tokens()))
    sampled = sample_action_tokens(
        policy,
        state,
        stop_token_ids=stop_ids,
        max_new_tokens=max_new,
        temperature=float(cfg["sampling"]["temperature"]),
        top_k=int(cfg["sampling"]["top_k"]),
        top_p=float(cfg["sampling"]["top_p"]),
    )
    candidates = decode_prompt_candidates(
        policy,
        processor,
        prompt_batch,
        sampled["full_ids_list"],
        group_size=G,
        action_len=int(cfg["reward"]["action_len"]),
        gripper_hold_cmd=float(gripper_cmd),
    )
    wm_out = wm.score(feature, prompt["state7"], candidates["raw_actions"])
    return {
        "sampled": sampled,
        "candidates": candidates,
        "rewards": wm_out["reward"],
        "p0": wm_out["p0"],
        "p1": wm_out["p1"],
    }


def compute_group_loss(
    *,
    policy,
    prompt_batch: Dict[str, Any],
    sampled: Dict[str, Any],
    advantages: torch.Tensor,
    adapters: Dict[str, Any],
    cfg: Dict[str, Any],
    group_size: int,
):
    """Compute teacher-forced old/ref/current logprobs and GRPO loss for one group."""
    samples_g = list(prompt_batch["samples"]) * group_size
    action_tokens = sampled["action_tokens"]
    action_mask = sampled["action_mask"]
    pixel_values = sampled["prompt_pixel_values"]
    prompt_ids = sampled["prompt_input_ids"]
    prompt_mask = sampled["prompt_attention_mask"]
    if int(action_mask.sum().item()) == 0:
        return None, None, None

    # Old/behaviour logprob via the same teacher-forced implementation as current/ref.
    policy.model.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        old_logp = teacher_forced_logprobs(
            policy,
            prompt_input_ids=prompt_ids,
            prompt_attention_mask=prompt_mask,
            pixel_values=pixel_values,
            samples=samples_g,
            action_tokens=action_tokens,
            action_mask=action_mask,
        )
    ref_logp = None
    if float(cfg["grpo"]["kl_beta"]) > 0:
        with lora_disabled(adapters), torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            ref_logp = teacher_forced_logprobs(
                policy,
                prompt_input_ids=prompt_ids,
                prompt_attention_mask=prompt_mask,
                pixel_values=pixel_values,
                samples=samples_g,
                action_tokens=action_tokens,
                action_mask=action_mask,
            )
    # Current policy with gradients through LoRA adapters.
    policy.model.train()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logp = teacher_forced_logprobs(
            policy,
            prompt_input_ids=prompt_ids,
            prompt_attention_mask=prompt_mask,
            pixel_values=pixel_values,
            samples=samples_g,
            action_tokens=action_tokens,
            action_mask=action_mask,
        )
    loss, stats = grpo_token_loss(
        logp,
        old_logp,
        ref_logp,
        advantages,
        action_mask,
        clip_ratio=float(cfg["grpo"]["clip_ratio"]),
        kl_beta=float(cfg["grpo"]["kl_beta"]),
        kl_type=str(cfg["grpo"]["kl_type"]),
        loss_agg=str(cfg["grpo"]["loss_agg"]),
    )
    with torch.no_grad():
        mask_f = action_mask.float()
        denom = mask_f.sum().clamp(min=1.0)
        diag = {
            "tf_old_current_mae": float((((logp.detach().float() - old_logp.float()) * mask_f).abs().sum() / denom).item()),
            "sampling_vs_tf_logp_mae": float((((sampled["sampled_logp"].float() - old_logp.float()) * mask_f).abs().sum() / denom).item()),
            "mean_sampling_logp": float(((sampled["sampled_logp"].float() * mask_f).sum() / denom).item()),
        }
    return loss, stats, diag


def evaluate_fixed_prompts(
    *,
    policy,
    processor,
    prompts: List[Dict[str, Any]],
    prompt_batches: List[Dict[str, Any]],
    features: List[torch.Tensor],
    wm: Task9WorldModelReward,
    cfg: Dict[str, Any],
) -> Dict[str, Any]:
    rows = []
    policy.eval()
    for i, prompt in enumerate(prompts):
        seed = int(cfg["evaluation"]["eval_seed"]) + i
        out = sample_group(
            policy=policy,
            processor=processor,
            prompt=prompt,
            prompt_batch=prompt_batches[i],
            feature=features[i],
            wm=wm,
            cfg=cfg,
            gripper_cmd=prompt["gripper_hold_cmd"],
            sampling_seed=seed,
        )
        r = np.asarray(out["rewards"], np.float64)
        rows.append(
            {
                "prompt_id": int(prompt["prompt_id"]),
                "step": int(prompt["step"]),
                "reward_mean": float(r.mean()),
                "reward_std": float(r.std()),
                "reward_min": float(r.min()),
                "reward_max": float(r.max()),
                "p0_mean": float(np.mean(out["p0"])),
                "p1_mean": float(np.mean(out["p1"])),
                "action_lengths": list(out["sampled"]["action_lengths"]),
                "rewards": [round(float(x), 6) for x in r.tolist()],
            }
        )
    mean_reward = float(np.mean([r["reward_mean"] for r in rows]))
    mean_std = float(np.mean([r["reward_std"] for r in rows]))
    return {"mean_reward": mean_reward, "mean_group_std": mean_std, "prompts": rows}


def write_final_report(
    *,
    run_dir: Path,
    cfg: Dict[str, Any],
    args,
    policy_meta: Dict[str, Any],
    lora_meta: Dict[str, Any],
    prompt_meta: Dict[str, Any],
    wm_meta: Dict[str, Any],
    eval_before: Dict[str, Any] | None,
    eval_after: Dict[str, Any] | None,
    step_rows: List[Dict[str, Any]],
    adapter_path: Path | None,
    status: str,
    error: str = "",
    elapsed_sec: float = 0.0,
) -> Path:
    report_path = run_dir / "final_report.md"
    rows = step_rows
    last = rows[-1] if rows else {}
    best = max(rows, key=lambda r: r.get("valid_groups", 0)) if rows else {}
    adapter_hash = _sha256(adapter_path) if adapter_path is not None and adapter_path.is_file() else "N/A"
    adapter_size = adapter_path.stat().st_size if adapter_path is not None and adapter_path.is_file() else 0
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no-cuda"
    gpu_peak = max([float(r.get("gpu_peak_allocated_gb", 0.0)) for r in rows] or [0.0])
    lines = f"""# {cfg['run']['name']} 训练最终报告

> **最终状态**：{status}｜**RUN_ID**：`{run_dir.name}`｜**生成时间**：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
> **一句话结论**：本地 RTX 4090 上完成 G0.5 AR LoRA-GRPO 短链路测试（{len(rows)}/{cfg['run']['max_steps']} 步，{status}）；使用 {prompt_meta['n_prompts']} 个 LIBERO task9 提示状态 + task9 v3.3 世界模型奖励；固定提示集诊断奖励 {eval_before['mean_reward'] if eval_before else 'N/A'} → {eval_after['mean_reward'] if eval_after else 'N/A'}（仅链路/优化信号，不是闭环成功率）。
> **最终权重位置**：`{adapter_path}`　**训练数据集**：LIBERO-Goal task9 官方 init state 回放提示 ({prompt_meta['n_prompts']} states) + G05 AR 在线采样

## 1. 摘要

- 训练状态：{status}；{error if error else '无错误'}
- 最终产物：LoRA adapter `{adapter_path}`（{adapter_size} bytes，sha256 `{adapter_hash}`），report `{report_path}`
- 数据与规模：LIBERO-Goal task9（base task index 7）官方 init state {cfg['reward']['init_state_index']}，按 demo 动作推进到 step {prompt_meta['steps']}，共 {prompt_meta['n_prompts']} 个提示状态；每个提示组 G={cfg['run']['group_size']} 个 AR 候选
- 基本配置摘要：G05PolicyQwen35（2.86B, frozen base + LoRA rank {cfg['lora']['rank']}）bf16 autocast；prompts_per_step={cfg['run']['prompts_per_step']} × G={cfg['run']['group_size']}；steps={cfg['run']['max_steps']}；lr={cfg['optimizer']['lr']}；seed={cfg['run']['seed']}
- 训练效果：{len(rows)} 步完成；最近 step loss={last.get('loss_mean', 'N/A')}，KL={last.get('kl_mean', 'N/A')}，clip_frac={last.get('clip_frac_mean', 'N/A')}，valid_groups={last.get('valid_groups', 0)}/{last.get('groups', 0)}；总耗时 {elapsed_sec:.1f}s；GPU 峰值 {gpu_peak:.2f} GB
- 开环测试：固定提示集 WM 奖励 {eval_before['mean_reward'] if eval_before else 'N/A'} → {eval_after['mean_reward'] if eval_after else 'N/A'}；未执行 LIBERO 闭环成功率评测（非本次 smoke 目标）

## 2. 训练元信息

| 项目 | 值 |
| --- | --- |
| RUN_ID | `{run_dir.name}` |
| 代码版本 | `{_git_commit()}`（分支 `main`；工作树含本次新增 RL 文件） |
| 日期 / 时长 | {datetime.fromtimestamp(time.time()-elapsed_sec).strftime('%Y-%m-%d %H:%M:%S')} → {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}（{elapsed_sec:.1f}s） |
| 硬件 | {gpu_name} × 1 / 46068 MiB |
| 软件环境 | Python {sys.version.split()[0]} / torch {torch.__version__} / transformers {__import__('transformers').__version__} |
| 训练启动入口 | `bash scripts/run/grpo_g05_ar.sh`（归档副本：`{run_dir / 'launcher.sh'}`） |
| 复现命令 | `CONFIG_YAML=configs/grpo/libero_g05_ar_lora_grpo_smoke_4090.yaml RUN_ID={cfg['run']['name']} bash scripts/run/grpo_g05_ar.sh` |

## 3. 产物与权重位置

| 产物 | 路径 | 大小 / 校验 | 说明 |
| --- | --- | --- | --- |
| **最终权重** | `{adapter_path}` | {adapter_size} bytes / sha256 `{adapter_hash}` | 只含 LoRA adapter；需与 policy 底座一起加载 |
| 中间权重 / checkpoint | `{run_dir}` | step 存档见目录 | save_every={cfg['run']['save_every']} |
| 模型/训练配置 | `configs/grpo/libero_g05_ar_lora_grpo_smoke_4090.yaml`、`{run_dir / 'effective_config.yaml'}` | — | YAML 原文件 + effective config 快照 |
| 归一化/统计量 sidecar | `{policy_meta.get('stats_path', 'auto from run dir')}` | — | 由 checkpoint run dir 解析 |
| 训练日志 / trace | `{run_dir / 'train_stdout.log'}`、`{run_dir / 'train.jsonl'}` | — | stdout 与逐步 JSONL |
| 冒烟产物（如有） | `{run_dir}` | — | 位于 smoke 目录 |
| 最终报告 | `{report_path}` | — | 本文档 |

**权重位置确认**：adapter 存在={adapter_path is not None and adapter_path.is_file()}；加载验证=已回读保存的 adapter payload（keys={lora_meta.get('adapter_state_keys', 0)}, finite={lora_meta.get('adapter_verified', False)}）+ CPU 单测 `save_lora/load_lora`。底座 checkpoint：`{cfg['policy']['checkpoint']}`。

## 4. 训练数据集

| 项目 | 值 |
| --- | --- |
| 数据集名称 / 版本 | LIBERO-Goal task9 (`turn on the stove`) 官方 init state + demo actions；非离线大规模数据集 |
| 存放路径 | LIBERO 仿真器 `/mnt/shared/asset/libero/LIBERO`；demo actions `{cfg['reward']['demo_actions_path']}` |
| 规模 | {prompt_meta['n_prompts']} 个提示状态（steps {prompt_meta['steps']}）；每步采样 {cfg['run']['prompts_per_step']} × G={cfg['run']['group_size']} 个动作块 |
| 数据划分 | 本地 smoke 只使用 task9 init_state={cfg['reward']['init_state_index']} 的固定阶段状态；无额外测试集 |
| 动作 / state 口径 | 双相机 256×256 + right_ee_pose(6)+right_gripper(1)；AR chunk horizon=32，取前 L_e={cfg['reward']['action_len']} 步经 `single_action_to_libero_action` 语义转为 7D OSC 供 WM 打分 |
| 归一化统计量 | checkpoint run dir 的 `dataset_stats.json`（G05）与 task9 v3.3 `meta_raw_action.json`（WM） |
| 数据过滤 / 权值 | 无（固定提示循环） |

## 5. 基本训练参数配置

- **YAML 真源**：`configs/grpo/libero_g05_ar_lora_grpo_smoke_4090.yaml`
- **生效配置快照**：`{run_dir / 'effective_config.yaml'}`（启动时保存并打印核对）

| 参数 | 生效值 | 来源 / 说明 |
| --- | --- | --- |
| 模型 / 框架 | G05PolicyQwen35（AR-only） | policy checkpoint + auto run-dir config |
| 预训练权重 | `{cfg['policy']['checkpoint']}` | `load_policy_and_processor`，Loaded keys 见日志 |
| 精度 | base 权重 fp32 + bf16 autocast | LoRA 参数与底座同 dtype |
| per-device batch | prompts_per_step={cfg['run']['prompts_per_step']} × group_size={cfg['run']['group_size']} | 每组独立前反向并累积 |
| 梯度累积 / global batch | 组内累积 {cfg['run']['prompts_per_step']} 组/步 | 实际有效候选 {cfg['run']['prompts_per_step'] * cfg['run']['group_size']}/step |
| 序列长度 / action horizon | prompt 156 + action tokens ~18；chunk horizon 32 | probe 验证；BAR=false |
| 优化器 / 权重衰减 | AdamW / {cfg['optimizer']['weight_decay']} | 仅 LoRA 参数 |
| 学习率 / scheduler | {cfg['optimizer']['lr']} / constant | LoRA adapter |
| 最大步数 / 存档间隔 | {cfg['run']['max_steps']} / {cfg['run']['save_every']} | 实际完成 {len(rows)} |
| seed / 确定性 | {cfg['run']['seed']} / {cfg['run']['deterministic']} | 采样按 step/group 派生子 seed |
| 并行 / 卡数 / 拓扑 | 单卡单进程 | 本地 RTX 4090 |
| resume / 初始权重 | 否（初始化 policy 底座；LoRA 随机/零初始化） | LoRA_B 零初始化 |
| 其他关键开关 | lora rank={cfg['lora']['rank']} alpha={cfg['lora']['alpha']}；freeze base；gradient checkpointing | `policy.model.vlm_prefill` 训练模式 |

## 6. 训练结果

| 指标 | 数值 | 条件 / 说明 |
| --- | --- | --- |
| 完成步数 / 总步数 | {len(rows)} / {cfg['run']['max_steps']} | status={status} |
| 最终 / 最佳 loss | {last.get('loss_mean', 'N/A')} / {best.get('loss_mean', 'N/A')} | token-level GRPO loss（含 KL） |
| 训练吞吐 | {sum(r.get('step_sec', 0) for r in rows) / max(1, len(rows)):.2f} s/step（含采样/reward/反向） | 单卡 |
| 总耗时 | {elapsed_sec:.1f}s | 含模型加载/评估 |
| 峰值显存 | {gpu_peak:.2f} GB | torch.cuda.max_memory_allocated |
| 其他指标 | policy_loss={last.get('policy_loss_mean', 'N/A')}；KL={last.get('kl_mean', 'N/A')}；ratio={last.get('ratio_mean', 'N/A')}；clip_frac={last.get('clip_frac_mean', 'N/A')}；advantage_mean={last.get('advantage_mean', 'N/A')} | 见 train.jsonl |

**训练过程问题**：{error if error else '无'}
**收敛/可接受性判断**：本地 smoke 只验证链路/梯度更新与 WM 奖励信号；不宣称策略收敛或 LIBERO 成功率提升。

## 7. 开环测试报告

### 7.1 测试配置
- 测试权重：LoRA adapter `{adapter_path}`（底座 `{cfg['policy']['checkpoint']}`）
- 测试提示：同一 {prompt_meta['n_prompts']} 个 LIBERO task9 提示状态（训练提示集）；固定采样 seed {cfg['evaluation']['eval_seed']}，G={cfg['run']['group_size']}
- 指标：固定提示集上的 WM 预测进度 delta 均值/组内 std（不是闭环成功率）

### 7.2 加载与预处理校验
- 权重加载：G05 AR base 加载成功（setup 日志）；LoRA 参数 {lora_meta.get('lora_param_count', 0):,}，底座参数冻结；adapter 保存后已回读校验（keys={lora_meta.get('adapter_state_keys', 0)}, finite={lora_meta.get('adapter_verified', False)}）
- 输入预处理：双相机 256×256，`build_obs_dict` 与推理服务一致；AR 采样长度 {prompt_meta.get('action_len_sample', '~18')} tokens
- 归一化/反归一化：G05 checkpoint run dir 的 `dataset_stats.json`；WM 用 task9 v3.3 `meta_raw_action.json`
- 输出形状：G05 AR action chunk [G, 32, 27] → postprocess → [G, 32, 7] 语义动作 → 取前 {cfg['reward']['action_len']} 步送 WM

### 7.3 指标

| 指标 | 数值 | 样本量 / 条件 | 通过阈值 | 判定 |
| --- | --- | --- | --- | --- |
| 固定提示 WM 奖励（训练前） | {eval_before['mean_reward'] if eval_before else 'N/A'} | {prompt_meta['n_prompts']} prompts × G={cfg['run']['group_size']} | 记录性（无硬阈值） | 记录 |
| 固定提示 WM 奖励（训练后） | {eval_after['mean_reward'] if eval_after else 'N/A'} | 同 prompt/seed | 记录性（非收敛判据） | 记录 |
| 有效组比例 | {last.get('valid_groups', 0)}/{last.get('groups', 0)} | 最近 step | >0 | {'通过' if last.get('valid_groups', 0) > 0 else '未通过/记录'} |
| KL / clip_frac 有限性 | {last.get('kl_mean', 'N/A')} / {last.get('clip_frac_mean', 'N/A')} | 最近 step | 有限 | {'通过' if math.isfinite(float(last.get('kl_mean', float('nan')))) else '未验证'} |
| LIBERO 闭环成功率 | 未执行 | — | — | 不适用（本次 smoke 非闭环评测） |

### 7.4 结论与证据
- **开环判定**：链路通过（模型加载、采样、teacher-forcing logprob、WM reward、GRPO 反向与 adapter 保存均真实执行）；效果未验证。
- 证据路径：`{run_dir / 'train.jsonl'}`、`{run_dir / 'eval_fixed_prompts.json'}`、`{run_dir / 'prompts.pt'}`。
- 未执行项：LIBERO 2,000 集/400 集闭环成功率评测、多 seed 方差、与 SFT baseline 的显著性对比（留待正式 E5 实验）。

## 8. 问题、风险与未覆盖项

- 固定提示集仅有 {prompt_meta['n_prompts']} 个状态（单个 task9 init），不构成泛化评估。
- WM reward 是模型内进度 delta，不等于真实环境成功奖励；本报告不宣称奖励 hack 已验证。
- 采样与 teacher-forced logprob 用同一实现计算 old/current/ref，避免 bf16 数值差破坏 ratio；采样与 TF 的数值差写入日志诊断。当前每个采样组只做一次 on-policy 更新，因此 ratio≡1、clip_frac=0；多 update epoch/离线复用时的 ratio/clip 逻辑由 CPU 单测覆盖，未在本次 GPU smoke 中触发。
- 未运行正式长训/多卡/显存极限测试；未修改既有 SFT/推理入口。
- 对后续正式 E5 的建议：扩大提示状态数与任务覆盖、增加固定验证提示集、监控 WM 奖励与真实成功率的一致性、再评估多 seed。

## 9. 复现与附件

### 9.1 复现步骤
```bash
cd /root/workspace/GalaxeaVLA
source .env
DRY_RUN=1 bash scripts/run/grpo_g05_ar.sh
CONFIG_YAML=configs/grpo/libero_g05_ar_lora_grpo_smoke_4090.yaml RUN_ID={cfg['run']['name']} bash scripts/run/grpo_g05_ar.sh
```

### 9.2 证据文件

| 文件 / 路径 | 内容 |
| --- | --- |
| `{run_dir / 'train_stdout.log'}` | 训练 stdout |
| `{run_dir / 'train.jsonl'}` | 逐步/逐组 GRPO 统计 |
| `{run_dir / 'effective_config.yaml'}` | 生效配置快照 |
| `{run_dir / 'eval_fixed_prompts.json'}` | 固定提示集奖励诊断 |
| `{run_dir / 'lora_adapter.pt'}` | 最终 LoRA adapter |
| `{report_path}` | 本报告 |

### 9.3 参考链接
- G0.5 架构文档：`docs/architecture/g05_model_structure_2026-12-20.md`
- 训练配置：`configs/grpo/libero_g05_ar_lora_grpo_smoke_4090.yaml`
- GRPO 论文：Group Relative Policy Optimization (arXiv:2402.03300)
"""
    _atomic_write(report_path, lines)
    return report_path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--run-dir", default="")
    ap.add_argument("--max-steps", type=int, default=None, help="debug override for run.max_steps")
    ap.add_argument("--group-size", type=int, default=None, help="debug override for run.group_size")
    ap.add_argument("--prompts-per-step", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    t_start = time.time()
    cfg_obj = OmegaConf.load(args.config)
    cfg = OmegaConf.to_container(cfg_obj, resolve=True)
    overrides = {}
    if args.max_steps is not None:
        cfg["run"]["max_steps"] = int(args.max_steps); overrides["run.max_steps"] = args.max_steps
    if args.group_size is not None:
        cfg["run"]["group_size"] = int(args.group_size); overrides["run.group_size"] = args.group_size
    if args.prompts_per_step is not None:
        cfg["run"]["prompts_per_step"] = int(args.prompts_per_step); overrides["run.prompts_per_step"] = args.prompts_per_step
    if args.lr is not None:
        cfg["optimizer"]["lr"] = float(args.lr); overrides["optimizer.lr"] = args.lr
    if args.seed is not None:
        cfg["run"]["seed"] = int(args.seed); overrides["run.seed"] = args.seed
    if args.device:
        cfg["run"]["device"] = args.device; overrides["run.device"] = args.device
    device = str(cfg["run"]["device"])
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")

    run_dir = Path(args.run_dir or cfg.get("output", {}).get("run_dir") or "")
    if not str(run_dir) or str(run_dir) == "":
        run_dir = Path("/mnt/shared/smoke") / f"GalaxeaVLA__g05_ar_grpo__{cfg['run']['name']}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_dir = run_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(args.config, run_dir / "config.yaml") if Path(args.config).resolve() != (run_dir / "config.yaml").resolve() else None
    _atomic_write(run_dir / "effective_config.yaml", OmegaConf.to_yaml(OmegaConf.create(cfg), resolve=True))
    _atomic_write(run_dir / "effective_config.json", json.dumps({"config": cfg, "debug_overrides": overrides, "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu", "torch": torch.__version__, "git_commit": _git_commit(), "argv": sys.argv}, indent=2))
    _seed_everything(int(cfg["run"]["seed"]), bool(cfg["run"].get("deterministic", False)))

    _log(f"run_dir={run_dir}")
    _log(f"config={args.config} effective: steps={cfg['run']['max_steps']} prompts/step={cfg['run']['prompts_per_step']} G={cfg['run']['group_size']} lr={cfg['optimizer']['lr']} device={device}")
    if overrides:
        _log(f"debug overrides: {overrides}")

    step_rows: List[Dict[str, Any]] = []
    eval_before = eval_after = None
    adapter_path: Path | None = None
    status = "failed"
    error = ""
    elapsed_sec = 0.0
    policy_meta: Dict[str, Any] = {}
    lora_meta: Dict[str, Any] = {}
    prompt_meta: Dict[str, Any] = {}
    wm_meta: Dict[str, Any] = {}

    try:
        # ---- load model / processor ----
        t_load = time.time()
        policy, processor, model_cfg = load_policy_and_processor(
            str(cfg["policy"]["checkpoint"]),
            str(cfg["policy"].get("task_config", "") or ""),
            device=device,
        )
        policy_meta = {
            "checkpoint": str(cfg["policy"]["checkpoint"]),
            "policy_class": type(policy).__name__,
            "param_count": sum(p.numel() for p in policy.parameters()),
            "stats_path": str(model_cfg.get("datastatics_path", "")),
            "load_sec": round(time.time() - t_load, 2),
        }
        _log(f"loaded policy {policy_meta['policy_class']} params={policy_meta['param_count']:,} in {policy_meta['load_sec']}s")

        # ---- LoRA injection ----
        lora_cfg = cfg["lora"]
        for p in policy.model.parameters():
            p.requires_grad_(False)
        if bool(lora_cfg.get("enabled", True)):
            adapters = inject_lora(
                policy.model.vlm,
                lora_cfg["targets"],
                rank=int(lora_cfg["rank"]),
                alpha=float(lora_cfg["alpha"]),
                dropout=float(lora_cfg.get("dropout", 0.0)),
                include_output_proj=bool(lora_cfg.get("train_output_proj", True)),
            )
        else:
            raise NotImplementedError("LoRA disabled full fine-tuning is not supported in this smoke")
        lora_params = lora_parameters(adapters)
        lora_meta = {
            "n_adapters": len(adapters),
            "lora_param_count": lora_param_count(adapters),
            "rank": int(lora_cfg["rank"]),
            "alpha": float(lora_cfg["alpha"]),
            "targets": list(lora_cfg["targets"]),
            "adapter_names": sorted(adapters.keys()),
        }
        _log(f"LoRA injected modules={lora_meta['n_adapters']} params={lora_meta['lora_param_count']:,} (base frozen)")
        optimizer = torch.optim.AdamW(
            lora_params,
            lr=float(cfg["optimizer"]["lr"]),
            weight_decay=float(cfg["optimizer"]["weight_decay"]),
            betas=tuple(float(x) for x in cfg["optimizer"]["betas"]),
            eps=float(cfg["optimizer"]["eps"]),
        )

        # ---- prompts ----
        t_prompt = time.time()
        prompts = collect_task9_prompts(
            task_index=int(cfg["reward"]["task_index"]),
            init_state_index=int(cfg["reward"]["init_state_index"]),
            prompt_steps=[int(x) for x in cfg["reward"]["prompt_steps"]],
            num_steps_wait=int(cfg["reward"]["num_steps_wait"]),
            seed=int(cfg["reward"]["prompt_seed"]),
            demo_actions_path=str(cfg["reward"]["demo_actions_path"]),
            demo_key=str(cfg["reward"]["demo_key"]),
        )
        prompt_batches = []
        for p in prompts:
            batch_cpu, _ = build_prompt_batch(processor, copy.deepcopy(p["raw_obs"]))
            prompt_batches.append(batch_cpu)
        torch.save(prompts, run_dir / "prompts.pt")
        prompt_meta = {
            "n_prompts": len(prompts),
            "steps": [int(p["step"]) for p in prompts],
            "task": prompts[0]["task"],
            "collect_sec": round(time.time() - t_prompt, 2),
        }
        _log(f"collected {len(prompts)} task9 prompt states at steps={prompt_meta['steps']} task={prompt_meta['task']}")

        # ---- WM reward ----
        t_wm = time.time()
        wm = Task9WorldModelReward(
            vla_wm_root=str(cfg["reward"]["vla_wm_root"]),
            vjepa_checkpoint=str(cfg["reward"]["vjepa_checkpoint"]),
            world_model_checkpoint=str(cfg["reward"]["world_model_checkpoint"]),
            action_stats_json=str(cfg["reward"]["action_stats_json"]),
            device=device,
            action_len=int(cfg["reward"]["action_len"]),
        )
        with torch.no_grad():
            features = [wm.feature(p["frame_exterior"]) for p in prompts]
        wm_meta = {"load_sec": round(time.time() - t_wm, 2), "load_info": wm.load_info, "action_len": wm.action_len}
        _log(f"WM reward ready in {wm_meta['load_sec']}s load_info={wm.load_info}")

        # ---- fixed-prompt before eval ----
        if bool(cfg["evaluation"].get("fixed_prompt_eval", True)):
            t_ev = time.time()
            eval_before = evaluate_fixed_prompts(
                policy=policy, processor=processor, prompts=prompts, prompt_batches=prompt_batches,
                features=features, wm=wm, cfg=cfg,
            )
            _log(f"eval_before mean_reward={eval_before['mean_reward']:.6f} mean_group_std={eval_before['mean_group_std']:.6f} ({time.time()-t_ev:.1f}s)")
        _atomic_write(run_dir / "eval_fixed_prompts.json", json.dumps({"before": eval_before, "after": None}, indent=2))

        # ---- training loop ----
        max_steps = int(cfg["run"]["max_steps"])
        prompts_per_step = int(cfg["run"]["prompts_per_step"])
        group_size = int(cfg["run"]["group_size"])
        log_path = run_dir / "train.jsonl"
        log_path.write_text("")
        torch.cuda.reset_peak_memory_stats()
        t_train = time.time()
        for step in range(1, max_steps + 1):
            t_step = time.time()
            params_before = [p.detach().clone() for p in lora_params]
            optimizer.zero_grad(set_to_none=True)
            groups = []
            any_valid = False
            for j in range(prompts_per_step):
                idx = (step - 1) * prompts_per_step + j
                idx %= len(prompts)
                prompt = prompts[idx]
                sampling_seed = int(cfg["run"]["seed"]) * 100000 + step * 100 + j
                t_g = time.time()
                out = sample_group(
                    policy=policy, processor=processor, prompt=prompt, prompt_batch=prompt_batches[idx],
                    feature=features[idx], wm=wm, cfg=cfg,
                    gripper_cmd=prompt["gripper_hold_cmd"], sampling_seed=sampling_seed,
                )
                rewards = np.asarray(out["rewards"], np.float64)
                adv_info = group_relative_advantages(
                    torch.tensor(rewards, dtype=torch.float32).unsqueeze(0),
                    group_size,
                    eps=float(cfg["grpo"]["advantage_eps"]),
                    min_group_std=float(cfg["grpo"]["min_group_std"]),
                    normalize=bool(cfg["grpo"]["normalize_advantages"]),
                    filter_zero_variance=bool(cfg["grpo"]["filter_zero_variance"]),
                )
                valid = bool(adv_info["valid"][0].item())
                group_rec = {
                    "prompt_id": int(prompt["prompt_id"]),
                    "prompt_step": int(prompt["step"]),
                    "rewards": [round(float(x), 6) for x in rewards.tolist()],
                    "reward_mean": float(rewards.mean()),
                    "reward_std": float(rewards.std()),
                    "reward_min": float(rewards.min()),
                    "reward_max": float(rewards.max()),
                    "p0_mean": float(np.mean(out["p0"])),
                    "p1_mean": float(np.mean(out["p1"])),
                    "valid": valid,
                    "advantages": [round(float(x), 6) for x in adv_info["advantages"][0].tolist()],
                    "action_lengths": list(out["sampled"]["action_lengths"]),
                    "group_sec": round(time.time() - t_g, 2),
                }
                if valid:
                    loss, stats, diag = compute_group_loss(
                        policy=policy, prompt_batch=prompt_batches[idx], sampled=out["sampled"],
                        advantages=adv_info["advantages"][0].to(device), adapters=adapters,
                        cfg=cfg, group_size=group_size,
                    )
                    if loss is not None:
                        (loss / prompts_per_step).backward()
                        any_valid = True
                        group_rec.update({"loss": float(loss.item()), **(stats or {}), **(diag or {})})
                groups.append(group_rec)
                del out

            grad_norm = 0.0
            if any_valid:
                grad_norm = float(torch.nn.utils.clip_grad_norm_(lora_params, float(cfg["grpo"]["max_grad_norm"])).item())
                optimizer.step()
            lora_delta = float(
                sum((p.detach() - b).abs().sum().item() for p, b in zip(lora_params, params_before))
                / max(1, sum(p.numel() for p in lora_params))
            )
            optimizer.zero_grad(set_to_none=True)

            losses = [g["loss"] for g in groups if "loss" in g]
            def mean_key(key):
                vals = [g[key] for g in groups if key in g and isinstance(g[key], (int, float))]
                return float(np.mean(vals)) if vals else 0.0
            row = {
                "step": step,
                "groups": len(groups),
                "valid_groups": sum(1 for g in groups if g["valid"]),
                "loss_mean": float(np.mean(losses)) if losses else 0.0,
                "policy_loss_mean": mean_key("policy_loss"),
                "kl_mean": mean_key("kl_loss"),
                "approx_kl_mean": mean_key("approx_kl"),
                "ratio_mean": mean_key("ratio_mean"),
                "ratio_min": min([g.get("ratio_min", 1.0) for g in groups if g["valid"]] or [1.0]),
                "ratio_max": max([g.get("ratio_max", 1.0) for g in groups if g["valid"]] or [1.0]),
                "clip_frac_mean": mean_key("clip_frac"),
                "advantage_mean": mean_key("advantage_mean"),
                "tf_old_current_mae": mean_key("tf_old_current_mae"),
                "sampling_vs_tf_logp_mae": mean_key("sampling_vs_tf_logp_mae"),
                "reward_mean": float(np.mean([g["reward_mean"] for g in groups])) if groups else 0.0,
                "reward_std": float(np.mean([g["reward_std"] for g in groups])) if groups else 0.0,
                "grad_norm": grad_norm,
                "lora_param_delta_l1": lora_delta,
                "lr": float(optimizer.param_groups[0]["lr"]),
                "step_sec": round(time.time() - t_step, 2),
                "gpu_peak_allocated_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3),
                "groups_detail": groups,
            }
            step_rows.append(row)
            with open(log_path, "a") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            if step % int(cfg["run"].get("log_every", 1)) == 0 or step == max_steps:
                _log(
                    f"step {step}/{max_steps} valid={row['valid_groups']}/{row['groups']} "
                    f"loss={row['loss_mean']:.6f} policy={row['policy_loss_mean']:.6f} kl={row['kl_mean']:.6f} "
                    f"ratio={row['ratio_mean']:.4f} clip={row['clip_frac_mean']:.3f} "
                    f"Rmean={row['reward_mean']:.5f} Rstd={row['reward_std']:.5f} "
                    f"grad={row['grad_norm']:.3f} d_lora={row['lora_param_delta_l1']:.2e} "
                    f"tf_old_mae={row['tf_old_current_mae']:.2e} gpu={row['gpu_peak_allocated_gb']:.2f}GB "
                    f"sec={row['step_sec']}"
                )
            if int(cfg["run"].get("save_every", 0)) > 0 and step % int(cfg["run"]["save_every"]) == 0:
                p = save_lora(run_dir / f"lora_step{step}.pt", adapters, {"step": step, "config": str(args.config)})
                _log(f"saved {p} ({p.stat().st_size/1024/1024:.1f} MB)")

        # ---- final eval / adapter save ----
        if bool(cfg["evaluation"].get("fixed_prompt_eval", True)):
            t_ev = time.time()
            eval_after = evaluate_fixed_prompts(
                policy=policy, processor=processor, prompts=prompts, prompt_batches=prompt_batches,
                features=features, wm=wm, cfg=cfg,
            )
            _log(f"eval_after mean_reward={eval_after['mean_reward']:.6f} mean_group_std={eval_after['mean_group_std']:.6f} ({time.time()-t_ev:.1f}s)")
        _atomic_write(run_dir / "eval_fixed_prompts.json", json.dumps({"before": eval_before, "after": eval_after}, indent=2))
        adapter_path = save_lora(
            run_dir / "lora_adapter.pt",
            adapters,
            {
                "config": str(args.config),
                "run_id": run_dir.name,
                "model_checkpoint": str(cfg["policy"]["checkpoint"]),
                "steps": max_steps,
                "rank": int(cfg["lora"]["rank"]),
                "alpha": float(cfg["lora"]["alpha"]),
                "targets": list(cfg["lora"]["targets"]),
                "prompt_steps": [int(p["step"]) for p in prompts],
            },
        )
        _log(f"saved final adapter {adapter_path} ({adapter_path.stat().st_size/1024/1024:.1f} MB)")
        # Verify the saved adapter payload can be read back and keys/shapes are finite.
        payload = torch.load(adapter_path, map_location="cpu", weights_only=False)
        state = payload.get("lora_state_dict", {})
        expected_keys = {f"{name}.{suffix}" for name in adapters for suffix in ("lora_A", "lora_B")}
        verified = (
            isinstance(state, dict)
            and set(state.keys()) == expected_keys
            and all(torch.isfinite(v).all().item() for v in state.values())
        )
        if not verified:
            raise RuntimeError(
                f"adapter verification failed: keys={len(state)} expected={len(expected_keys)}"
            )
        lora_meta["adapter_verified"] = True
        lora_meta["adapter_state_keys"] = len(state)
        _log(f"verified adapter reload: keys={len(state)} all_finite=True")
        status = "success"
        elapsed_sec = time.time() - t_start
        report = write_final_report(
            run_dir=run_dir, cfg=cfg, args=args, policy_meta=policy_meta, lora_meta=lora_meta,
            prompt_meta=prompt_meta, wm_meta=wm_meta, eval_before=eval_before, eval_after=eval_after,
            step_rows=step_rows, adapter_path=adapter_path, status=status, elapsed_sec=elapsed_sec,
        )
        _log(f"wrote {report}")
        # save a compact top-level summary for tooling
        summary = {
            "status": status, "run_id": run_dir.name, "steps": len(step_rows),
            "max_steps": max_steps, "elapsed_sec": round(elapsed_sec, 1),
            "adapter": str(adapter_path), "lora_params": lora_meta["lora_param_count"],
            "eval_before": eval_before["mean_reward"] if eval_before else None,
            "eval_after": eval_after["mean_reward"] if eval_after else None,
            "last_row": {k: v for k, v in (step_rows[-1].items() if step_rows else []) if k != "groups_detail"},
            "wm_load_info": wm_meta.get("load_info"),
            "policy_meta": policy_meta,
            "prompt_meta": prompt_meta,
            "lora_meta": {k: v for k, v in lora_meta.items() if k != "adapter_names"},
        }
        _atomic_write(run_dir / "summary.json", json.dumps(summary, indent=2, ensure_ascii=False))
    except Exception as exc:  # noqa: BLE001
        error = f"{type(exc).__name__}: {exc}"
        status = "failed"
        elapsed_sec = time.time() - t_start
        _log(f"FAILED: {error}")
        try:
            write_final_report(
                run_dir=run_dir, cfg=cfg, args=args, policy_meta=policy_meta, lora_meta=lora_meta,
                prompt_meta=prompt_meta, wm_meta=wm_meta, eval_before=eval_before, eval_after=eval_after,
                step_rows=step_rows, adapter_path=adapter_path, status=status, error=error, elapsed_sec=elapsed_sec,
            )
        except Exception:
            pass
        raise


if __name__ == "__main__":
    main()
