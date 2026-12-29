---
title: "G0.5 base + task9 世界模型 LoRA-GRPO：GPU 利用率与训练吞吐优化报告"
date: 2026-12-29
status: final
category: reports
doc_type: optimization
tags: [G05, base, GRPO, LoRA, world-model, performance, GPU-utilization, bf16, constrained-decoding]
---

# G0.5 base + task9 世界模型 LoRA-GRPO：GPU 利用率与训练吞吐优化报告

> **一句话结论**：在本地单卡 RTX 4090 上，对 G0.5 base 的 task9 世界模型 LoRA-GRPO 训练做了三层低风险优化（bf16 权重常驻、LIBERO action 分组约束解码、GC freeze + 既有 prompt 缓存/去重前向），稳态步时从 **1.525 s → 0.82 s（1.86×）**，其中采样解码 **1.141 s → 0.463 s（2.46×）**；GPU 平均利用率 51.2% → **53.8%**，P90 利用率 70.8% → **80.6%（+9.8 pp）**，平均功率 203 → 223 W，峰值显存 16.24 → **15.01 GB**；bf16 单变量另带来 ~19% 步时下降与 38% 显存下降。剩余瓶颈是 17-token 串行 VLM decode（batch 8）；跨 prompt 批采样 probe 显示 batch16 可再换取 ~1.6× 轨迹吞吐，但会改变 optimizer-step 语义，本次未启用并已记录。
> **交互式网页可视化**：[http://127.0.0.1:8772/index.html](http://127.0.0.1:8772/index.html)（`bash scripts/serve_g05_base_rl_viewer.sh 8772`；含训练全流程、10k 曲线/单步拆解、GPU 优化、闭环负结果与报告下载）

## 1. 摘要

- **目标**：用未微调的 G0.5 base（`/mnt/shared/models/G05/g05-base/checkpoints/model_state_dict.pt`）+ task9 v3.3 best@23k 世界模型做 10k 步 LoRA-GRPO，并提高训练 GPU 利用率/吞吐。
- **基线问题**：base 预训练输出完整 `left_control + right_control`（36–39 个 action token），但 LIBERO 只用 `right_control`（right_ee_pose）；原来 fp32 权重在 autocast 下每次前向现场 cast，采样串行 decode 占步时 ~75%。
- **优化组合**：bf16 权重常驻（`model_weights_to_bf16: true`）；约束解码（强制 right_control 分组标记、logits 限制到 4096 action codebook，18 token，且训练/闭环服务共用同一语法）；`gc.collect()+gc.freeze()`；复用已有 cached prompt embedding、`old_logp=detach(current)`、关闭 VLM activation checkpointing。
- **实测收益**：峰值显存 16.24→15.01 GB（bf16 单独相比 fp320.26.10→16.24 GB），步时 1.525→0.82 s（相对 fp32 1.88→0.82，**2.29×**），GPU P90 利用率 70.8→80.6%，平均功率 203→223 W。
- **验收**：cached prompt TF vs 原路径 maxdiff=0；约束动作解码只产出 right_control（18 token），postprocess 得到 right_ee_pose/right_gripper hold，闭环 server 与训练语法一致；优化后 5 步/25 步训练无 NaN、loss/KL/grad 有限、adapter 374 keys 全 finite。最终 10k base 训练完成 **10,000/10,000 步、8489 s（2.36 h）、峰值 15.01 GB、有效组 100%**；闭环对照（held-out init 20–39，20 trials）base **16/20 (80%)**、zero-init LoRA 对照 **17/20 (85%)**、RL final **1/20 (5%)**、RL best **0/20**（adapter serving 路径无故障；WM 奖励提升但闭环退化，见 `docs/reports/g05-base-ar-lora-grpo-task9-10k_2026-12-29.md`）。

![perf](assets/g05-base-grpo-gpu-optimization_2026-12-29/fig_g05_base_grpo_perf.png)

## 2. 元信息

| 项目 | 值 |
| --- | --- |
| 日期 / 硬件 | 2026-12-29 / NVIDIA GeForce RTX 4090 24 GB-class（驱动显存 46068 MiB 可见） |
| 软件栈 | Python 3.10.16 / torch 2.7.1+cu128 / transformers 4.57.1 / flash-attn 2.8.0.post2 / triton 3.3.1 |
| 模型 | G0.5 base（2.86B，未微调）+ LoRA rank16/alpha32；task9 v3.3 best@23k 世界模型冻结奖励 |
| 任务 | LIBERO-Goal task9（turn on the stove），16 训练提示 + 4 验证提示，G=8 候选，10k steps |
| 基线 run / 优化 run | `smoke/GalaxeaVLA__g05_base_ar_grpo_perf_base`（bf16 baseline）、`..._perf_opt`（最终优化） |
| 配置真源 | `configs/grpo/libero_g05_base_ar_lora_grpo_task9_10k_4090.yaml`、`configs/task/libero_g05_base_ar_rl_bf16.yaml` |

## 3. 背景与目标

- base 策略在 task9 上零样本闭环差（1 trial 310 步失败），需要世界模型奖励 RL 从 base 学习。
- 初始实现每步串行采样 8 条候选，每条 36–39 action tokens（left/right control 两组），GPU-Util 平均仅 ~51%，功率 ~203 W（约 45% TDP），采样 decode 占步时 75%。
- 目标：在**不改变 RL 数学定义**（G=8、组内相对优势、kl3 参考 KL、单次 on-policy 更新）前提下提高吞吐与 GPU 利用率，并把证据、负结果和开关落盘。

## 4. 方法与过程

### 4.1 可信基线与观测（train-perf-tuning / gpu-profiling）

- 稳态口径：跳过第 1 步（含 autotune/预热），25 步训练日志求均值；GPU-Util 用 `nvidia-smi --query-gpu=timestamp,utilization.gpu,power.draw,memory.used` 每 0.2 s 采样，并严格裁剪到稳态训练时间窗口（去掉首尾 0.5 s/预热）。
- 分阶段计时（train.jsonl 每次记录 CPU 计时，另用 `GRPO_PROFILE=1` 抓过 torch profiler trace）：prefill / sample decode / decode_ar+postprocess / WM reward / TF current / TF ref / backward / optimizer。
- 基线分解（bf16 无约束，1.525 s/step）：**sample decode 1.141 s（75%）**、TF current 0.05、TF ref 0.05、backward 0.07、WM 0.06、decode_ar 0.03、prefill 0.05、opt 0.006；GPU-Util mean 51.2% / median 48% / P90 70.8%、power 203 W。判据：util 中等、功率 <50% TDP、sample 阶段为串行小 batch 前向 → host/launch 与小 batch 欠载混合受限。

### 4.2 逐项优化与单变量账

| 配置 | step (s) | sample decode (s) | GPU util mean | GPU util P90 | power (W) | peak mem (GB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A. fp32 权重 + 无约束（36–39 tok） | 1.88 | 1.45 | — | — | — | 26.10 |
| B. bf16 权重常驻 + 无约束 | 1.525 | 1.141 | 51.2% | 70.8% | 203.4 | 16.24 |
| **C. bf16 + 约束语法（18 tok）+ GC freeze** | **0.82** | **0.463** | **53.8%** | **80.6%** | **223.4** | **15.01** |

- **L1 bf16 权重常驻**：`model_weights_to_bf16: true`（`configs/task/libero_g05_base_ar_rl_bf16.yaml`），避免 fp32 权重在 autocast 内每次前向/每个 decode token 现场 cast；步时 1.88→1.525 s（−19%），采样 1.45→1.141 s（−21%），峰值显存 26.10→16.24 GB（−38%）。
- **L0/L2 约束动作语法**：LIBERO shape_meta 只需要 `right_control`（right_ee_pose）+ gripper hold；base 却生成 left_control + right_control 两套 residual 组（36–39 tokens），其中 left_control 被 postprocess 丢弃。新增 `sampling.constrain_action_keys: [right_control]`：强制 `<right_control_0>`/`<right_control_1>` 标记，code 位置只在 4096 action codebook 上采样，总序列固定 18 tokens。采样 1.141→0.463 s（**2.46×**），步时 1.525→0.82 s（**1.86×**），GPU P90 util 70.8→80.6%（+9.8 pp），功率 203→223 W，峰值显存 16.24→15.01 GB。
- **训练/服务一致性**：同一语法写入 task YAML `model.model_arch.ar.constrain_action_keys: [right_control]`；`G05Policy.generate_action` 在 serving 时也走约束 greedy decode（`scripts/serve_g05_lora_policy.py` 通过 task_config 加载），避免训练用 18 token 语法、闭环却按 36 token 语法采样的分布错位。
- **L2 GC freeze + 既有缓存设计**：`gc.collect(); gc.freeze()`（每步稳态抖动抑制）；沿用并扩展已有的 cached prompt embedding + cached prefill/TF（跳过重复视觉编码）、单次 on-policy 更新 `old_logp=detach(current)`、关闭 VLM activation checkpointing（显存 15 GB 仍安全）。

### 4.3 数值/功能验收

- cached prompt 路径：G=1 teacher-forced logprob 与原路径 max abs diff **0.0**；cached batch greedy 与原 batch1 greedy 一致；训练内部 old/current/ref 同口径（ratio≡1，单次 on-policy 更新）。
- 约束语法：5 步/25 步 debug 训练 valid=1/1、loss/KL/grad 有限、最终 adapter 374 keys finite；动作解码固定 18 tokens，postprocess 返回 `right_ee_pose` + 其余 keys 走 hold/absent 逻辑；闭环 serving 与训练使用同一 task config 语法，base 20 trials 16/20、zero-init adapter 17/20 验证 serving 路径可运行（注意单 trial 结果会受 batch/数值与初始状态影响，以 20 trials 为准）。
- GPU 利用率由 nvidia-smi 独立采样验证：优化前后相同 25 步、同一 JSONL 口径对比（见 §5）。

## 5. 结果

![perf](assets/g05-base-grpo-gpu-optimization_2026-12-29/fig_g05_base_grpo_perf.png)

- 步时：**1.525 → 0.82 s/step（1.86×）**；采样 decode：**1.141 → 0.463 s（2.46×）**。
- GPU 利用率：mean **51.2% → 53.8%**，median 48% → 49%，P90 **70.8% → 80.6%（+9.8 pp）**。
- 功率：**203.4 → 223.4 W（+9.8%）**；峰值显存：**16.24 → 15.01 GB**（相对 fp32 26.10 GB −42.5%）。
- 实测 10k base 训练（2026-12-29 10:58→13:19）：**10,000 步总墙钟 8489 s（2.36 h，含模型/世界模型加载与周期评测），平均 0.81 s/step**；基线外推 10k 纯训练约 4.2 h，实际接近 2.4 h。

## 6. 结论

- bf16 权重常驻 + LIBERO 动作组约束解码是本次最大收益的两项改动：合计让训练步时降到约 1/2.3（相对 fp32 无约束），采样解码降到 1/3 左右，并且把无用 left_control token 的生成/teacher-forcing 全部消除。
- 在单 prompt × G=8 的语义下，剩余 ~46% 的非 P90 利用率来自 17 个 token 串行 VLM 前向的 Python/launch 与小 batch 欠载（每个 token 需读 2.86B 参数一次，4090 上约 27 ms/token）；进一步提利用率需要改变批/图级别，而不是继续修 Python 小项。

## 7. 问题、风险与未覆盖项（含负结果地图）

- **mean util 仅 +2.6 pp**：因为采样仍是 17-token 串行小 batch 前向，GPU 利用率提升主要体现在 P90（+9.8 pp）与端到端吞吐（1.86×）；要显著提高平均 util 需要跨 prompt micro-batching 或 CUDA Graph/torch.compile。
- **负结果：`SparseKVCache.repeat_batch(G)` 复用 KV**：batch1 prefill 后 repeat KV 做 G=8 采样时，greedy token 与 batch1 不一致（GatedDeltaNet 状态复制与批前向数值路径不等价）；改为「缓存 embedding 后一次 batch=G 的 VLM prefill」，greedy 与原 batch1 一致，已放弃 repeat KV。
- **负结果：lr=5e-5 + 固定 KL β=0.02（无 adaptive KL）**：~75 步 KL 升至 >2 发散中止；改 lr=1e-5 + adaptive KL（target 0.05）后稳定完成 10k；base 实验再验证 lr=5e-5 + adaptive KL（KL 约 0.03、稳定性 200 步通过）并采用。
- **闭环效果不是性能优化收益**：最终 10k base 训练完成（见 `docs/reports/g05-base-ar-lora-grpo-task9-10k_2026-12-29.md`），固定验证 WM 奖励 0.0687→0.1405（best 0.1914@1k），但 held-out 闭环成功率 base 16/20→RL final 1/20（best 0/20），zero-init adapter 17/20 排除 serving 故障，说明 task9 WM 奖励存在 reward hacking/错位；需改进奖励或更强约束后再谈策略收益。
- **未采用：跨 prompt 批采样**。probe 测 batch8→batch16（2 prompts × G8）采样 0.459→0.565 s（2× 候选仅 1.23× 耗时，轨迹吞吐 1.63×），但会把 optimizer step 语义变为 2 prompts×G=8（若保持 10k steps 则数据量翻倍、墙钟变长），本次为保持与 AR20k 10k 实验的步数/候选口径一致未启用。
- **未采用/未验证：torch.compile、CUDA Graphs、SDPA/FlashAttention 后端切换**；模型是自定义 Qwen3.5 hybrid（GatedDeltaNet + SparseKVCache + MRoPE），静态图捕获/编译需改造 KV 布局，风险高于本轮收益；未跑即不写入最佳配置。
- **bf16 权重常驻**属于 L1 精度变化（标准 autocast 训练链路：权重直接以 bf16 常驻），已验证无 NaN、loss/KL/梯度有限与闭环可运行；未做与 fp32 base 逐 token 等价对比（bf16 与 fp32 数值本就有 bf16 级微差）。
- **约束语法假设**：只允许 `right_control`（LIBERO 仅 right_ee_pose + gripper hold）；若要扩展到其它 embodiment/WBC 多分组，需要按 shape_meta 动态生成 active keys 或关闭 `constrain_action_keys`。
- **GC freeze** 与约束解码同批启用，未单独做消融（预计收益小）；profiler trace（profile7）仅作归因，未用于吞吐口径。
- **策略效果负结果**：10k base RL 的闭环成功率从 base 16/20 降到 RL final 1/20 / RL best 0/20；零初始化 adapter 17/20 排除加载 bug。原因指向固定 16 提示 + task9 v3.3 WM progress 奖励的 reward hacking/分布漂移（WM 历史 500 点 Top-1 67.4% 低于 always-correct 73.4%）。

## 8. 后续工作

1. 多 prompt micro-batch（2/4 prompts × G8）配合 gradient accumulation，把 batch 提到 16/32 并保持总轨迹预算；需同时改 trainer 的 prefill/decode/TF 批处理与 WM 分组打分。
2. 为 decode 单步构造静态 KV/attention mask 的 CUDA Graph 或选择性 `torch.compile`（MLP/attention），目标把 token 级 CPU launch gap 从 ~13 ms 压低到 <5 ms。
3. 测试 `attn_implementation: sdpa` / FlashAttention 对 hybrid full-attention 层与 TF 前向的收益，并做数值对拍。
4. 在最终 base 10k adapter 上做 held-out init 20–39 闭环对比报告（与优化报告分开记录训练效果，不能把 perf 改动当策略效果）。

## 9. 附录

| 产物 | 路径 |
| --- | --- |
| 基线（bf16 无约束） | `smoke/GalaxeaVLA__g05_base_ar_grpo_perf_base/`（`train.jsonl` 含分阶段计时） |
| 优化版（bf16 + 约束 + gc） | `smoke/GalaxeaVLA__g05_base_ar_grpo_perf_opt/` |
| GPU 采样 CSV | `/tmp/gpu_util_base.csv`、`/tmp/gpu_util_opt.csv` |
| 约束/缓存探针 | `tools` 临时探针脚本（见 `/tmp/probe_*`；实现落在 `src/g05/rl/ar_policy.py`、`scripts/grpo_g05_ar.py`、`src/g05/models/g05/g05_policy.py`） |
| 训练配置 | `configs/grpo/libero_g05_base_ar_lora_grpo_task9_10k_4090.yaml`、`configs/task/libero_g05_base_ar_rl_bf16.yaml` |
| 图 | `docs/reports/assets/g05-base-grpo-gpu-optimization_2026-12-29/fig_g05_base_grpo_perf.png` |

## 10. 最佳配置（Best Configuration）

| 配置键 | 值 | 位置 | 理由 | 回退值 |
| --- | --- | --- | --- | --- |
| `model.model_weights_to_bf16` | `true` | `configs/task/libero_g05_base_ar_rl_bf16.yaml` | 权重 bf16 常驻，消除 cast 风暴，显存 −38% | `false`（恢复 fp32） |
| `model.model_arch.ar.constrain_action_keys` | `[right_control]` | 同上 | serving greedy 与训练语法一致（18 tokens） | 删除/`[]` |
| `sampling.constrain_action_keys` | `[right_control]` | `configs/grpo/libero_g05_base_ar_lora_grpo_task9_10k_4090.yaml` | 训练采样/teacher-forced logprob 限制在 right_control 分组（2 residual × (marker + 8 codes) = 18 tokens） | 删除/`[]` |
| `optimization.cache_prompt_embeds` | `true` | 同上 | 复用冻结 prompt embedding，跳过重复视觉编码 | `false` |
| `optimization.reuse_current_as_old` | `true` | 同上 | 单次 on-policy 更新精确省一遍 TF forward | `false` |
| `optimization.disable_vlm_checkpointing` | `true` | 同上 | 显存 15 GB 安全前提下减少重算 | `false` |
| `optimization.gc_freeze` | `true` | 同上 | 稳态 GC 抖动抑制 | `false` |
| `grpo.adaptive_kl` / `kl_target` | `true` / `0.05` | 同上 | 防止 KL 发散（200 步稳定性与 10k 验证） | `false` |

**可复制启动命令**：

```bash
cd /root/workspace/GalaxeaVLA && source .env
CONFIG_YAML=configs/grpo/libero_g05_base_ar_lora_grpo_task9_10k_4090.yaml \
  RUN_ID=g05_base_ar_lora_grpo_task9_10k_20261229 \
  bash scripts/run/grpo_g05_ar.sh
```

**调试/观测开关**：`GRPO_PROFILE=1 GRPO_PROFILE_START=4 GRPO_PROFILE_NUM=3`（torch profiler trace → run_dir/trace.json）；`GRPO_MAX_STEPS` / `--max-steps` 短跑；`DRY_RUN=1` 预检。

**性能与验收门槛**：稳态 step ≤0.9 s、sample decode ≤0.5 s、峰值显存 ≤16 GB、nvidia-smi P90 util ≥75%、loss/KL/grad 有限、adapter 374 keys finite；数值回退触发条件：出现 NaN/发散或闭环动作空间与 LIBERO 不匹配时，先移除 `constrain_action_keys`，再回退 `model_weights_to_bf16=false`。
