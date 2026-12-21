---
title: "G0.5 AR-only LIBERO 微调与 AR 闭环评测报告"
date: 2026-12-20
status: final
author: anqi.yang
category: reports
doc_type: reproduction
tags: [G05, LIBERO, autoregressive, fine-tune, success-rate]
---

# G0.5 AR-only LIBERO 微调与 AR 闭环评测报告

> **最终状态**：成功｜**RUN_ID**：`ar_bs8_5000`｜**生成时间**：2026-12-20 19:33
> **一句话结论**：从 `g05-base` 出发，用 AR-only 配置在单卡 RTX 4090 上完成 5,000 步 LIBERO 微调（2h38m，CE 4.53 → 3.08），最终权重在 LIBERO 4 个 suite × 10 trials/task 的 AR 闭环评测中取得 **383/400 = 95.75%**（n=400）；AR 路径为唯一动作来源，FM 路径关闭。
> **最终权重位置**：`/mnt/shared/smoke/GalaxeaVLA__libero_ar__20261220-160939__bs1-8bit-ar/checkpoints/libero_g05_ar_bs8_8bit_4090/ar_bs8_5000/checkpoints/step_5000.pt`　**训练数据集**：G05-LIBERO-Dataset（4 suites，277,540 个训练 samples）

## 1. 摘要

- 训练状态：成功完成 5,000/5,000 steps，无 NaN、无 OOM、无提前停止。
- 最终产物：AR-only 权重 `step_5000.pt`（11,440,526,683 bytes，sha256 `542747e8...60ec6`）；报告为本文档。
- 数据与规模：LIBERO 4 个 suite（`libero_10` / `libero_goal` / `libero_object` / `libero_spatial`）的 LeRobot v3.0 数据；训练 277,540 samples，验证 173 samples；每 sample 2 相机（256×256）、1 帧观测、动作 horizon 32；LIBERO 的 `right_ee_pose(6)+right_gripper(1)` 经 `GroupedPaddingMerger` 映射到 27D 统一布局，AR 仅训练实际存在的 `right_control` 与 `right_gripper`（21 个动作 token），其余部件按 no-op 丢弃。
- 基本配置摘要：`G05PolicyQwen35`（2.860B 参数）+ `g05-base` 初始化；bf16 autocast；global batch 8 = 1 GPU × bs8 × grad_accum 1；AdamW8bit；lr 1e-5、warmup 250、cosine 衰减；seed 7；AR-only（`discrete_action=true, continuous_action=false, predict_cot=false, fm.fm_weight=0`）。
- 训练效果：逐 step CE 4.5315 → 3.0808；1k-step 窗口均值 3.6339 → 3.2785；训练侧 action-token teacher-forcing accuracy 0.225 → 0.258。稳态吞吐 4.27 samples/s（0.534 steps/s），峰值显存约 41.5 GiB，总耗时 2h38m。
- AR 闭环测试：最终 checkpoint 在 4 suites × 10 tasks × 10 trials/task 上 **383/400 = 95.75%**；分 suite 为 Goal 94%、Spatial 97%、Object 99%、Long 93%。评测期间服务端日志明确显示 `AR Path enabled / FM Path disabled`。
- 参考：官方 `g05-libero`（FM-only）完整 2,000 集评测为 97.85%（1,957/2,000）；`g05-base` 的 AR 零样本探针为 0/1（goal task0，单 trial，非正式基线）。本次是 5,000 步、AR-only、400 集子集，**不等同**于官方 100,000 步协议，详见 §8。

## 2. 训练元信息

| 项目 | 值 |
| --- | --- |
| RUN_ID | `ar_bs8_5000` |
| 代码版本 | `main` @ `89f2322`（2026-08-13）；训练快照含本地 AR-only 优化补丁：`src/g05/models/g05/g05_model.py`、`src/g05/models/g05/g05_model_qwen35.py`（完整 diff 见 run 的 `wandb/git_diff.patch`）。评测时工作树另含 variable-length collate 修复（`inferencer.py`、`data_utils.py`，动态批处理需要）及无关 0.8B 改动 |
| 日期 / 时长 | 2026-12-20 16:28:21 → 2026-12-20 19:06:29（2h38m） |
| 硬件 | 1× NVIDIA GeForce RTX 4090，46,068 MiB 显存；16 vCPU；117 GiB RAM |
| 软件环境 | Python 3.10.16 / torch 2.7.1+cu128 / CUDA 12.8 / transformers 4.57.1 / flash-attn 2.8.0.post2 / bitsandbytes 0.49.2 |
| 训练启动入口 | `bash scripts/run/finetune.sh 1 libero_g05_ar_bs8_8bit_4090 exp_name=ar_bs8_5000` |
| 复现命令 | 见 §9.1；run 目录为 `/mnt/shared/smoke/GalaxeaVLA__libero_ar__20261220-160939__bs1-8bit-ar` |

## 3. 产物与权重位置

| 产物 | 路径 | 大小 / 校验 | 说明 |
| --- | --- | --- | --- |
| **最终权重** | `/mnt/shared/smoke/GalaxeaVLA__libero_ar__20261220-160939__bs1-8bit-ar/checkpoints/libero_g05_ar_bs8_8bit_4090/ar_bs8_5000/checkpoints/step_5000.pt` | 11,440,526,683 bytes；sha256 `542747e8a8716c236c462b3fd619ae6a00dc085a3fa546edf97091e6f4c60ec6` | 已用 `serve_policy_batched.py` 加载验证：Loaded 946/946，Missing 0，Unexpected 0 |
| 中间权重 / checkpoint | 同 run 的 `checkpoints/step_2500.pt` | 15,963,559,868 bytes | 含优化器状态的完整 checkpoint；保留用于后续续训/对比 |
| 模型 / 训练配置 | `configs/task/libero_g05_ar_bs8_8bit_4090.yaml`；run 内 `.hydra/config.yaml` | — | YAML 真源 + 生效配置快照 |
| 归一化 / 统计量 sidecar | run 内 `dataset_stats.json`（与 `data/stats/libero_stats.json` 一致） | 104 KB；sha256 `0d6984cf6d90db0628dc72e51b686a98ce5ed7f71b2eaf068b648e9f9f1ac236` | 训练和评测使用同一份 LIBERO 统计量 |
| Action tokenizer | run 内 `action_tokenizer.pt` | 484 MiB；sha256 `5088f64a...2dddace` | `checkpoints/action_tokenizer.pt` 的副本 |
| 训练日志 / trace | `logs/train_ar_bs8_5000.log`、`logs/train_ar_bs8_5000_history.csv`、`logs/train_ar_bs8_5000_loss.csv/.png` | — | 日志、W&B history、loss 曲线 |
| 冒烟产物 | `checkpoints/libero_ar/smoke_*`、`checkpoints/libero_g05_ar_bs8_8bit_4090/smoke_b16_1step` | — | 仅用于链路验证；最终结论不使用这些权重 |
| AR 评测产物 | `ar_eval_step5000_t10/{summary.json,server.log,*/client.log}` | — | 400 集 AR-only 闭环评测 |
| 最终报告 | `docs/reports/g05-libero-ar-finetune_2026-12-20.md` | — | 本文档 |

**权重位置确认**：

- 实际存放路径（相对存储根）：`smoke/GalaxeaVLA__libero_ar__20261220-160939__bs1-8bit-ar/checkpoints/libero_g05_ar_bs8_8bit_4090/ar_bs8_5000/checkpoints/step_5000.pt`。
- 存在性检查：存在；`last.pt -> checkpoints/step_5000.pt`；文件大小 11,440,526,683 bytes。
- 加载验证：AR 评测服务端以 `step_5000.pt` 启动，日志显示 `Loaded 946 / 946`、`Missing 0`、`Unexpected 0`；配置摘要显示 `AR Path enabled (discrete_action=True)`、`FM Path disabled (continuous_action=False)`。
- 使用的配置与 sidecar：`libero_g05_ar_bs8_8bit_4090.yaml`（及 run 内 `.hydra/config.yaml`）、run 内 `dataset_stats.json`、`action_tokenizer.pt`。

## 4. 训练数据集

| 项目 | 值 |
| --- | --- |
| 数据集名称 / 版本 | G05-LIBERO-Dataset（LeRobot v3.0）；4 个 suite：libero_10 / libero_goal / libero_object / libero_spatial |
| 存放路径 | `data/libero/libero_*_no_noops_lerobot`（软链到共享数据） |
| 规模 | 277,540 个训练 samples，173 个验证 samples；每 suite 10 个任务；2 相机（exterior、wrist_right），256×256，单帧观测；动作 horizon 32 |
| 数据划分 | 约 1 epoch 的 14%（40,000 / 277,540 samples）；`val_set_proportion=0.0001`，验证集 173 samples；本次未使用验证集做模型选择 |
| 动作 / state 口径 | LIBERO `right_ee_pose(6)` + `right_gripper(1)`；经 `GroupedPaddingMerger` 填入 27D `b1k_27dim` 布局（left/right arm、grippers、ee_pose、lower_body）；实际生成的 AR 目标只有 `right_control` 与 `right_gripper`，共 21 个 token（right_control 2 residual levels ×（1 marker + 8 codes）+ right_gripper 1 marker + 2 rule tokens） |
| 归一化统计量 | `data/stats/libero_stats.json`，sha256 `0d6984cf...9f1ac236`；训练和评测均使用 run 内同内容 `dataset_stats.json`；`norm_default_mode=q01/q99` |
| 数据过滤 / 权值 | `R1LiteJointActionFilter`（joint/eef/gripper 阈值 0）；4 suites 均匀权值 1.0；`dropout_noop_parts=true`；2 相机；无 CoT 标签，`predict_cot=false` |
| Action tokenizer | `checkpoints/action_tokenizer.pt`；ActionCodecV2，codebook 4096，`num_residuals=2`，5 个 parts（left_control/left_gripper/right_control/right_gripper/lower_body），`use_group_markers=true` |

## 5. 基本训练参数配置

- **YAML 真源**：`configs/task/libero_g05_ar_bs8_8bit_4090.yaml`
- **生效配置快照**：run 内 `.hydra/config.yaml`（与启动时 Hydra 组合结果一致；由 `tools/resolve_config.py ... --key model` 交叉核对）。

| 参数 | 生效值 | 来源 / 说明 |
| --- | --- | --- |
| 模型 / 框架 | `G05PolicyQwen35` / `G05ModelQwen35`，2.860B 参数 | `/model: g05`；动作头 AR-only |
| 预训练权重 | `checkpoints/g05-base/checkpoints/model_state_dict.pt` | 训练日志 `Loaded 946/946`，Missing 0，Unexpected 0 |
| 精度 | bf16 autocast；`model_weights_to_bf16=false` | 视觉/VLM 梯度检查点开启 |
| per-device batch | 8 | `model.batch_size=8` |
| 梯度累积 / global batch | 1 / 8 | `grad_accumulation_steps=1`；1 GPU |
| 序列长度 / action horizon | 2 相机 × 256×256；1 帧观测；horizon 32；AR 目标 21 token | `processor.num_output_cameras=2`、`data.obs_size=1`、`action_size=32` |
| 优化器 / 权重衰减 | AdamW8bit / 0.01 | `use_8bit_optimizer=true`；betas 0.9/0.95；`max_grad_norm=1.0` |
| 学习率 / scheduler | 1e-5 / warmup_constant_cosine；warmup 250；`constant_end_ratio=0.5`；`lr_min_ratio=0.1` | 最终 lr 1e-6 |
| 最大步数 / 存档间隔 | 5000 / 2500 | 实际 5000 steps；`eval_steps=100000`（训练中无验证） |
| seed / 确定性 | 7 / 未强制确定性 | 评测未显式固定新 seed，沿用 LIBERO 初始状态与 trial 序号 |
| 并行 / 卡数 / 拓扑 | DDP / 1 GPU | 单卡本地训练 |
| resume / 初始权重 | 否（从 g05-base 开始） | 训练结束保留 `step_2500.pt` 与 `step_5000.pt` |
| 其他关键开关 | `discrete_action=true`、`continuous_action=false`、`predict_cot=false`、`fm.fm_weight=0`、`ar.ce_weight=1.0`、`find_unused_parameters=true`、`use_torch_compile=false` | AR-only 跳过 FM/action-expert 前向（本地补丁）；AR 为唯一动作损失来源 |

## 6. 训练结果

| 指标 | 数值 | 条件 / 说明 |
| --- | --- | --- |
| 完成步数 / 总步数 | 5000 / 5000 | 无提前停止；最终 checkpoint 于 19:06 保存 |
| CE loss | 4.5315（step 0）→ 3.0808（最终）；1k 窗口均值 3.6339 → 3.2785；最小值 2.5527 | 逐 step 日志，见 `train_ar_bs8_5000_loss.csv`；无 NaN |
| 训练侧 action-token accuracy | 0.225（前 1k 窗口均值）→ 0.258（后 1k 窗口均值）；最终 0.2583 | teacher-forcing token-level 指标（非闭环 task success；口径见 §7.3） |
| 训练侧 overall accuracy | 0.297 → 0.327 | 同上 |
| 训练吞吐 | 0.5336 steps/s；4.269 samples/s；约 1.87 s/step | 单卡，bs8；W&B 最终 summary |
| 总耗时 | 2h38m | 16:28:21 → 19:06:29；含初始化、2500/5000 存档 |
| 峰值显存 | 约 41,474 MiB（约 40.5 GiB） | `nvidia-smi` 观测；剩余约 4.5 GiB |
| 梯度范数 | 9.13–16.90（裁剪前） | `max_grad_norm=1.0`；训练无 OOM/NaN |
| 训练过程问题 | 无 | 无重启；2500-step 完整 checkpoint 保存成功 |

**收敛/可接受性判断**：

- 本次训练步数是官方 `libero_ar.yaml`（100,000 steps）的 5%，样本量约为训练集的 0.14 epoch；CE 仍在下降，**不能宣称已收敛到官方长训水平**。不过，最终 AR 权重的闭环成功率已达到 95.75%（400 集），说明 5,000 步足以让 `g05-base` 的 AR 头适应 LIBERO 的右侧控制/夹爪动作分布。
- 训练侧 action-token accuracy 与闭环成功率的量纲不同：前者统计 21 个动作 token 的精确匹配，后者按任务完成二值判定；本报告以闭环成功率为验收指标，不把 token accuracy 等同于任务成功率。
- 训练日志与 loss 曲线：`logs/train_ar_bs8_5000.log`、`logs/train_ar_bs8_5000_loss.csv`、`logs/train_ar_bs8_5000_loss.png`。

## 7. 开环测试报告

> 本次用户要求的验收指标是 **LIBERO 闭环 AR 成功率**。本节以闭环 AR 评测作为推理验收；“开环动作误差（动作 L1/MAE）”本次未执行。服务端明确只启用 AR：`AR Path enabled (discrete_action=True)`、`FM Path disabled (continuous_action=False)`。

### 7.1 测试配置

| 项目 | 值 |
| --- | --- |
| 测试权重 | `/mnt/shared/smoke/GalaxeaVLA__libero_ar__20261220-160939__bs1-8bit-ar/checkpoints/libero_g05_ar_bs8_8bit_4090/ar_bs8_5000/checkpoints/step_5000.pt`（5,000 steps） |
| 测试数据集 / 划分 | LIBERO 4 suites（`libero_goal` / `libero_spatial` / `libero_object` / `libero_10`）；10 tasks/suite × 10 trials/task |
| 样本量 | 400 episodes（每 suite 100 episodes） |
| 测试命令 | 见 §9.2（`run_eval_ar.sh` 调用 `scripts/run/eval_libero.sh`，`--num_trials 10 --num_parallel 10 --max_batch_size 10`） |
| 环境 | 单卡 RTX 4090 48G；与训练一致的 Python/torch/transformers；AR-only 服务端 |
| 配置与 sidecar | `libero_g05_ar_bs8_8bit_4090.yaml`；`dataset_stats.json`；`action_tokenizer.pt`；`action_steps=10`、`num_steps_wait=20` |
| 评测耗时 | 约 16 分 28 秒（4 suites 并行，每 suite 10 个并行环境；400 episodes） |

### 7.2 加载与预处理校验

- 权重加载：成功；`Loaded 946 / 946`，Missing 0，Unexpected 0；服务端 `AR Path enabled`、`FM Path disabled`。
- 输入预处理：2 相机 256×256、1 帧观测、27D 状态/动作布局；与训练一致；`norm_default_mode=q01/q99`，统计量来自 run 内 `dataset_stats.json`。
- 动作头行为：AR 生成了 LIBERO 实际存在的右侧控制/夹爪 token；`left_control`/`left_gripper`/`lower_body` 因 no-op 被标记 absent 并在服务端/client 侧按缺失键处理；部分请求中 `right_gripper` 也被标记 absent 并由客户端补齐/保持。该行为是 `dropout_noop_parts=true` + AR marker 解析的固有现象，建议后续在更完整协议中单独审计。
- 输出形状：AR 解码为 32 步 × 27D 动作 chunk；LIBERO 只消费右侧部件；服务端返回 `action` 来自 `ar_action`。

### 7.3 指标

| 指标 | 数值 | 样本量 / 条件 | 通过阈值 | 判定 |
| --- | --- | --- | --- | --- |
| 闭环 AR 成功率（overall） | **383/400 = 95.75%**（Wilson 95% CI 93.3%–97.3%） | 4 suites × 10 tasks × 10 trials；AR-only | 记录性验收，无预先阈值 | 通过（评测完成） |
| libero_goal | 94/100 = 94.0% | 10 tasks × 10 trials | — | — |
| libero_spatial | 97/100 = 97.0% | 10 tasks × 10 trials | — | — |
| libero_object | 99/100 = 99.0% | 10 tasks × 10 trials | — | — |
| libero_10 | 93/100 = 93.0% | 10 tasks × 10 trials | — | — |
| AR 推理延迟（batch 级） | 平均 1.82 s / batch（n=788） | 动态批处理最大 batch 10；与 GPU/并行度有关 | — | — |
| 开环动作 L1/MAE | 未执行 | 本次未做离线动作误差评测 | — | 不适用 |

**对照**：

- `g05-base` AR 零样本单 trial（goal task0）为 0/1；`g05-libero`（FM-only）强行 AR 探针为 0/6。两者都是小样本探针，仅用于确认“必须做 AR 微调”。
- 官方 `g05-libero` FM-only 完整 2,000 集评测为 97.85%（1,957/2,000，来自既有 `docs/reproduction-report.md`）；本次为 AR-only、5,000 步、400 集子集，口径不同，不能直接等同于官方数字。

### 7.4 结论与证据

- **闭环判定**：通过。AR-only 5,000-step 权重在 400 集上达到 95.75%；4 个 suite 均在 93%–99% 区间。
- 证据：`ar_eval_step5000_t10/summary.json`、`ar_eval_step5000_t10/server.log`、`ar_eval_step5000_t10/*/client.log`、`logs/eval_ar_step5000_t10.log`。
- AR 服务端日志的 `Batch forward infer=...` 与 `Dropped absent action keys` 记录可用于复核延迟和 missing-key 行为。
- 失败样本/异常：整体 17/400 失败；分布见 `summary.json` 的 per-task 表；本次未做失败视频复核。

### 7.5 未执行时的说明

不适用：已执行闭环 AR 推理评测。未执行项为开环动作 MAE/L1（本任务不需要）和 50 trials/task 的 2,000 集全量协议（受单卡评测耗时限制；本次采用 10 trials/task 的 400 集平衡子集，预计全量需约 1.5 小时以上）。

## 8. 问题、风险与未覆盖项

- **样本量风险**：闭环结果来自 400 episodes（10 trials/task），不是官方 2,000 集协议；Wilson 95% CI 为 93.3%–97.3%。需要时可用同一命令把 `num_trials` 改为 50 做正式对比。
- **训练预算**：5,000 步仅为官方 100,000 步的 5%，且约 0.14 epoch；CE 仍处于下降段，不能宣称已收敛。当前 95.75% 是短训结果，继续训练可能继续变化。
- **代码差异**：训练时只改了 AR-only 跳过 FM/action-expert 前向的两个 tracked 文件（记录在 run 的 `wandb/git_diff.patch`）。评测工作树还包含 `src/g05/models/g05/inferencer.py`、`src/g05/utils/data/data_utils.py` 的 variable-length collate 修复（多请求动态 batching 需要），以及无关的 0.8B 改动。若从干净 checkout 复跑 400 集评测，需先合入 collate 修复；本次报告的命令依赖当前工作树。
- **动作头开关**：评测采用 `--task_config` 加载任务 YAML；服务端日志已验证 AR enabled、FM disabled。若改回默认 `continuous_action=true`，会走 FM 结果，结果不可比。
- **missing-key 行为**：AR 对 no-op 部件缺失是有意设计；`right_gripper` 也可能在部分请求中被标为 absent，由客户端补齐/保持。这会影响动作执行细节，是后续可优化的点。
- **其他未覆盖**：未测 EMA、未做多 seed 方差、未做开环动作误差、未测训练/推理 `torch.compile` 加速；未做 50 trials/task 全量评测。正式对标官方 100K-step 协议仍需更长训练与完整 2,000 集评测。

## 9. 复现与附件

### 9.1 复现步骤

```bash
# 工作目录：/root/workspace/GalaxeaVLA
# 前置：source .env；g05-base 权重、LIBERO 数据、action_tokenizer、stats 已就位
source .env
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
RUN=/mnt/shared/smoke/GalaxeaVLA__libero_ar__20261220-160939__bs1-8bit-ar
export G05_OUTPUT_DIR=$RUN/checkpoints

# 1) 训练（本报告使用；约 2h38m）
bash scripts/run/finetune.sh 1 libero_g05_ar_bs8_8bit_4090 exp_name=ar_bs8_5000 \
  > $RUN/logs/train_ar_bs8_5000.log 2>&1

# 2) AR-only LIBERO 闭环评测（本报告：400 episodes）
bash $RUN/scripts/run_eval_ar.sh \
  $RUN/checkpoints/libero_g05_ar_bs8_8bit_4090/ar_bs8_5000/checkpoints/step_5000.pt \
  10 $RUN/ar_eval_step5000_t10

# 3) 汇总
cat $RUN/ar_eval_step5000_t10/summary.json
```

### 9.2 证据文件

| 文件 / 路径 | 内容 |
| --- | --- |
| `docs/reports/g05-libero-ar-finetune_2026-12-20.md` | 本报告 |
| `configs/task/libero_g05_ar_bs8_8bit_4090.yaml` | 训练 YAML |
| `.../ar_bs8_5000/.hydra/config.yaml` | 生效配置快照 |
| `.../logs/train_ar_bs8_5000.log` | 训练完整 stdout |
| `.../logs/train_ar_bs8_5000_history.csv` | W&B history（CE、action accuracy、梯度范数等） |
| `.../logs/train_ar_bs8_5000_loss.csv` / `.png` | 逐 step loss 与 50-step 均值 |
| `.../wandb/git_diff.patch` | 训练时本地 AR-only 补丁 |
| `.../eval_collate.patch` | 评测时工作树的 variable-length collate 修复快照（`inferencer.py` + `data_utils.py`） |
| `.../ar_eval_step5000_t10/summary.json` | 400 集 AR 成功率汇总 |
| `.../ar_eval_step5000_t10/server.log` | 评测服务端日志（AR/FM 开关、加载、缺失键） |
| `.../checkpoints/.../step_5000.pt` | 最终权重（11.44 GB，sha256 见 §3） |

### 9.3 参考链接

- [G05 模型结构分析](../architecture/g05_model_structure_2026-12-20.md)
- [G0.5 复现报告](../reproduction-report.md)
- 官方 `g05-libero` FM 评测：97.85%（1,957/2,000），见上述复现报告。
