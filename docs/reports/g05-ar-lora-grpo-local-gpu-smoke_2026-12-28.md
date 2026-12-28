---
title: "G0.5 AR LoRA-GRPO 本地 GPU Smoke 实验报告"
date: 2026-12-28
status: final
category: reports
doc_type: smoke
tags: [G05, LIBERO, autoregressive, GRPO, LoRA, rulearn, local-gpu]
---

# G0.5 AR LoRA-GRPO 本地 GPU Smoke 实验报告

> **最终状态**：成功｜**RUN_ID**：`GalaxeaVLA__g05_ar_grpo__g05_ar_lora_grpo_smoke_8step_20261228`｜**生成时间**：2026-12-28
> **一句话结论**：在本地单卡 RTX 4090 上完成 G0.5 AR（Qwen3.5-2B，DLC AR 20k 检查点）的 LoRA-GRPO 短链路测试：8 步训练全部有效组（valid=2/2）、loss/KL/ratio/grad 有限，LoRA 只更新 10,443,496 个参数（底座 2.86B 冻结），固定 4 个 LIBERO task9 提示状态的 WM 奖励诊断均值从 0.147400 变为 0.160583（+8.9%，仅链路/优化信号，不是闭环成功率）。
> **最终权重位置**：`/mnt/shared/smoke/GalaxeaVLA__g05_ar_grpo__g05_ar_lora_grpo_smoke_8step_20261228/lora_adapter.pt`　**训练数据集**：LIBERO-Goal task9 官方 init state 0 的 4 个阶段提示 + G05 AR 在线采样（每步 2 组 × G=4）

## 1. 摘要

- 交付目标：新增默认关闭的 G0.5 AR 强化学习入口（LoRA-GRPO），复用既有 G05Policy/InputPreprocessor/DataProcessor，不修改既有 SFT/推理默认路径。
- 训练状态：成功完成 8/8 步（总耗时 114.1s，峰值显存 20.50 GB）。
- 数据与规模：LIBERO-Goal task9（`turn on the stove`）官方 init state 0，按官方 demo 动作回放到 step 10/25/40/55 四个提示状态；每步 2 个提示 × G=4 候选，共 8 个优化器步。
- 模型与精度：`G05PolicyQwen35`（2,860,032,859 参数，AR-only，continuous_action=False），底座冻结 + LoRA rank=8/alpha=16（13 类 Linear，187 个模块，10,443,496 可训练参数），bf16 autocast。
- 奖励：固定 task9 v3.3 潜空间世界模型（V-JEPA 2-AC encoder + ACValuePredictorV31，加载 missing=0/unexpected=0）；候选 chunk 取前 L_e=10 步 LIBERO 7D OSC 动作，`R = p(ẑ_{t+L}) − p(z_t)`。
- 开环测试：固定提示集 WM 奖励 0.147400 → 0.160583；**未执行** LIBERO 闭环成功率评测（本次为链路 smoke，不是完整 E5）。

## 2. 训练元信息

| 项目 | 值 |
| --- | --- |
| RUN_ID | `GalaxeaVLA__g05_ar_grpo__g05_ar_lora_grpo_smoke_8step_20261228` |
| 代码版本 | `1b80d53` + 本次新增 RL 文件（未提交） |
| 日期 / 时长 | 2026-12-28 21:34:05 → 21:36:00（114.1s） |
| 硬件 | NVIDIA GeForce RTX 4090 × 1 / 46068 MiB |
| 软件环境 | Python 3.10.16 / torch 2.7.1+cu128 / transformers 4.57.1 / flash-attn 2.8.0.post2 |
| 训练启动入口 | `scripts/run/grpo_g05_ar.sh`（tmux 会话 `g05_grpo_smoke`） |
| 复现命令 | `CONFIG_YAML=configs/grpo/libero_g05_ar_lora_grpo_smoke_4090.yaml RUN_ID=g05_ar_lora_grpo_smoke_8step_20261228 bash scripts/run/grpo_g05_ar.sh` |

## 3. 产物与权重位置

| 产物 | 路径 | 大小 / 校验 | 说明 |
| --- | --- | --- | --- |
| **最终权重（LoRA adapter）** | `/mnt/shared/smoke/GalaxeaVLA__g05_ar_grpo__g05_ar_lora_grpo_smoke_8step_20261228/lora_adapter.pt` | 41894835 bytes / sha256 `34996ca0534b02f0...` | 仅 adapter；底座 checkpoint 见配置 |
| 中间 adapter | `/mnt/shared/smoke/GalaxeaVLA__g05_ar_grpo__g05_ar_lora_grpo_smoke_8step_20261228/lora_step4.pt`、`/mnt/shared/smoke/GalaxeaVLA__g05_ar_grpo__g05_ar_lora_grpo_smoke_8step_20261228/lora_step8.pt` | 各 40 MB | save_every=4 |
| 训练配置 | `configs/grpo/libero_g05_ar_lora_grpo_smoke_4090.yaml`；`/mnt/shared/smoke/GalaxeaVLA__g05_ar_grpo__g05_ar_lora_grpo_smoke_8step_20261228/effective_config.yaml` | — | YAML 真源 + 生效快照 |
| 底座 / sidecar | `/mnt/data/GraspVLA-playground/smoke/GalaxeaVLA__dlc_ar_8xh200/libero_g05_ar_20k_dlc_8xh200_bs32/libero_g05_ar_20k_bs32_20261221/last.pt`；`/mnt/shared/datasets/G05-LIBERO-Dataset/libero_stats.json` | — | G05 AR 20k + LIBERO stats |
| 世界模型奖励 | `/mnt/data/wm_robust_vla_weights/task9_vjepa_value_v33_scale/task9_vjepa_value_v33_scale_seed0_best.pt`；`/mnt/data/wm_robust_vla_weights/vjepa2_ac/vjepa2-ac-vitg.pt` | — | fixed reward, no grad |
| 日志 / 轨迹 | `/mnt/shared/smoke/GalaxeaVLA__g05_ar_grpo__g05_ar_lora_grpo_smoke_8step_20261228/train.jsonl`、`/mnt/shared/smoke/GalaxeaVLA__g05_ar_grpo__g05_ar_lora_grpo_smoke_8step_20261228/train_stdout.log` | — | 逐步 + 逐组明细 |
| 最终报告（运行目录） | `/mnt/shared/smoke/GalaxeaVLA__g05_ar_grpo__g05_ar_lora_grpo_smoke_8step_20261228/final_report.md` | — | 模板 9 节，已通过 train-infra `check_final_report.sh` |
| 提示快照 | `/mnt/shared/smoke/GalaxeaVLA__g05_ar_grpo__g05_ar_lora_grpo_smoke_8step_20261228/prompts.pt` | 3.3 MB | 4 个 raw_obs/state7/gripper 状态 |

**权重位置确认**：adapter 存在；已回读 payload（374 keys 全 finite，adapter_verified=true）；CPU 单测覆盖 `load_lora` 往返；实际底座+adapter 联合加载可复用 `load_policy_and_processor` + `inject_lora` + `load_lora`。

## 4. 训练数据集 / 提示状态

| 项目 | 值 |
| --- | --- |
| 任务与来源 | LIBERO-Goal base benchmark task_index=7 `turn on the stove`；官方 init state 0；`/root/workspace/vla-wm/data/task9_demo_actions.npz` `ep383_a` 回放 |
| 提示规模 | 4 个状态（demo step 10/25/40/55），双相机 256×256 + right_ee_pose(6)+right_gripper(1) |
| 采样 | 每步 2 个提示（循环）+ 每提示 G=4 条 AR 动作 token 序列，temperature=1.0、top_k=0、top_p=1.0 |
| 动作口径 | AR chunk horizon=32 → `decode_ar` → postprocess 语义动作 [G,32,7] → 取前 L_e=10 步 7D OSC 给 WM |
| 归一化 | G05 用 checkpoint run dir 的 `dataset_stats.json`；WM 用 task9 v3.3 `meta_raw_action.json` |
| 限制 | 固定提示集仅 4 个状态、单 init state；不是完整 LIBERO 数据/泛化评估 |

## 5. 基本训练参数配置

| 参数 | 生效值 | 来源 |
| --- | --- | --- |
| 模型 | G05PolicyQwen35 AR-only（冻结底座） | checkpoint + auto run-dir config |
| LoRA | rank 8 / alpha 16 / dropout 0 / 13 类 Linear 共 187 模块 10,443,496 参数 | YAML `lora` |
| 优化器 | AdamW，lr 1e-4，wd 0，betas [0.9,0.95]，eps 1e-8 | YAML `optimizer` |
| GRPO | clip 0.2，kl_beta 0.01（k3），组内标准化，min_group_std 1e-4，零方差过滤，token_mean | YAML `grpo` |
| 采样 | temperature 1.0，top_k 0，top_p 1.0，max_new_tokens 64（实际 ~18–21 token + stop） | YAML `sampling` |
| batch | prompts_per_step 2 × G=4，梯度累积 2 组/步 | YAML `run` |
| steps / save | 8 步 / 每 4 步 | YAML `run` |
| seed | 7；固定评估 seed 1234 | YAML |
| 精度 / 显存 | fp32 底座权重 + bf16 autocast；梯度检查点；峰值 20.50 GB | 实测 |

## 6. 训练结果

| step | valid/total | loss | KL(k3) | ratio | clip_frac | reward mean±std | grad_norm | LoRA Δ L1 | 秒 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2/2 | 0.000000 | 0.000000 | 1.0000 | 0.000 | 0.15479 ± 0.00724 | 6.881 | 4.38e-05 | 10.32 |
| 2 | 2/2 | 0.000266 | 0.026616 | 1.0000 | 0.000 | 0.12695 ± 0.01190 | 6.534 | 5.43e-05 | 2.52 |
| 3 | 2/2 | 0.000640 | 0.064013 | 1.0000 | 0.000 | 0.15576 ± 0.00243 | 5.117 | 4.16e-05 | 2.55 |
| 4 | 2/2 | 0.000334 | 0.033426 | 1.0000 | 0.000 | 0.13672 ± 0.01412 | 4.985 | 3.57e-05 | 2.60 |
| 5 | 2/2 | 0.001236 | 0.123629 | 1.0000 | 0.000 | 0.16187 ± 0.00550 | 7.122 | 3.20e-05 | 2.50 |
| 6 | 2/2 | 0.001293 | 0.129344 | 1.0000 | 0.000 | 0.14795 ± 0.00807 | 5.229 | 2.92e-05 | 2.52 |
| 7 | 2/2 | 0.002538 | 0.253833 | 1.0000 | 0.000 | 0.15833 ± 0.00643 | 5.539 | 2.49e-05 | 2.50 |
| 8 | 2/2 | 0.000859 | 0.085851 | 1.0000 | 0.000 | 0.14160 ± 0.01821 | 4.508 | 2.45e-05 | 2.49 |

- 8 步全部有效组 2/2；无 NaN/Inf/OOM；第 2 步起稳态约 2.5 s/step（含采样、WM reward、teacher-forcing 反向）。
- KL 从 0 上升（2: 0.0266 → 7: 0.2538 → 8: 0.0859），LoRA 参数每步发生真实更新（Δ L1 ~2.5e-5–5.4e-5），grad_norm 4.0–7.1。
- **ratio≡1.0 / clip_frac=0**：每个采样组只做一次 on-policy 更新，old/current 用同一 teacher-forcing 实现计算，因此 ratio 精确为 1；多 update epoch 的 clip 分支由 CPU 单测 `test_grpo_loss_clipping_and_mask_isolation` 覆盖。
- 采样与 teacher-forcing logprob 存在 bf16 数值差（记录为 `sampling_vs_tf_logp_mae` ~0.08–0.15）；GRPO 的 old/current/ref 统一用 teacher-forcing logprob，避免数值差被 PPO ratio 误放大；采样本身用于生成候选。

## 7. 开环测试报告

### 7.1 测试配置
- 对象：训练前后的同一 policy（仅 LoRA adapter 变化），同一 4 个 task9 提示，固定 sampling seed 1234、G=4。
- 指标：固定提示集的 WM 预测进度 delta 均值/组内 std（模型内奖励，不是环境成功）。

### 7.2 校验
- G05 base 加载成功：2,860,032,859 参数；LoRA 187 模块 / 10,443,496 参数；底座全部 requires_grad=False。
- WM 加载 missing=0 / unexpected=0；VJEPA encoder + ACValuePredictorV31 正常；动作/状态形状 [G,10,7]/[7] 对齐。
- 输入双相机 256×256；AR 动作解码/反归一化输出 [G,32,7]；adapter 回读 374 keys 全 finite。

### 7.3 指标

| 指标 | 训练前 | 训练后 | 样本量 | 判定 |
| --- | ---: | ---: | --- | --- |
| 固定提示 WM reward 均值 | 0.147400 | 0.160583 | 4 prompts × G=4 | 记录（+8.9%） |
| 固定提示组内 std 均值 | 0.007911 | 0.008351 | 同上 | 记录 |
| LIBERO 闭环成功率 | 未执行 | 未执行 | — | 不适用（非本次 smoke 目标） |

### 7.4 结论
链路通过：真实 G05 AR 权重 + LIBERO 观测 + task9 v3.3 WM 奖励完成采样、GRPO 损失、反向传播、LoRA 更新与 adapter 落盘；固定提示集 WM reward 有正向变化信号，但样本少、仅模型内奖励，**不能**据此声称策略收敛或闭环成功率提升。

## 8. 问题、风险与未覆盖项

- 固定提示集仅 4 个状态/单个 init state，非泛化评估；没有独立 held-out 提示集。
- WM reward 与真实任务成功的一致性未验证；可能有奖励偏差/cheat 风险，本报告不宣称无 reward hack。
- 未跑完整 E5（多任务、多 seed、2,000/400 集 LIBERO 闭环、Object 跨 suite、PPO 对照）；未做长训、多卡 FSDP、吞吐优化。
- 未修改既有 `finetune.py`、`serve_policy.py`、`G05Policy`/`ARHelper` 默认路径；RL 逻辑隔离在 `src/g05/rl/` 与 `scripts/grpo_g05_ar.py`。
- Storage 校验（`/root/workspace/agent-skills/storage-planning/scripts/check_storage.sh`）发现 `/mnt/shared` 顶层已有未归类目录 `cpfs_dataflow_code`、`uv-cache`（本次未创建/未移动）；本次 smoke 产物全部落在 `/mnt/shared/smoke/GalaxeaVLA__g05_ar_grpo__...`。

## 9. 复现与附件

```bash
cd /root/workspace/GalaxeaVLA
source .env
# 单元测试（CPU）
.venv/bin/python -m pytest -q tests/test_g05_ar_grpo.py tests/test_qwen35_08b_backbone.py tests/test_serve_policy_dynamic_batching.py tests/test_latent_future_tokens.py
# 启动器校验 + 本地 GPU smoke（建议在 tmux）
DRY_RUN=1 bash scripts/run/grpo_g05_ar.sh
tmux new-session -d -s g05_grpo_smoke -c /root/workspace/GalaxeaVLA \
  "RUN_ID=g05_ar_lora_grpo_smoke_8step_20261228 bash scripts/run/grpo_g05_ar.sh > /tmp/g05_grpo_smoke.log 2>&1; exec bash"
```

| 文件 | 内容 |
| --- | --- |
| `openspec/changes/add-g05-ar-grpo/` | OpenSpec 目标/设计/任务/规格 |
| `src/g05/rl/grpo.py` | 组内优势 + clipped GRPO/KL 数学 |
| `src/g05/rl/lora.py` | 零初始化 LoRA + 保存/加载/禁用 |
| `src/g05/rl/ar_policy.py` | AR 采样/logprob/动作解码 |
| `src/g05/rl/prompts.py` | LIBERO task9 提示采集 |
| `src/g05/rl/wm_reward.py` | task9 v3.3 WM 奖励 |
| `scripts/grpo_g05_ar.py` | 训练入口 |
| `configs/grpo/libero_g05_ar_lora_grpo_smoke_4090.yaml` | YAML 真源 |
| `scripts/run/grpo_g05_ar.sh` | bash 启动器 |
| `tests/test_g05_ar_grpo.py` | CPU 单测 |
| `/mnt/shared/smoke/GalaxeaVLA__g05_ar_grpo__g05_ar_lora_grpo_smoke_8step_20261228/final_report.md` | 运行目录自动最终报告（9 节模板校验通过） |

### 参考
- `docs/architecture/g05_model_structure_2026-12-20.md`
- `docs/reports/g05-libero-ar-finetune_2026-12-20.md`
- GRPO: arXiv:2402.03300
