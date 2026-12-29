---
title: "libero_g05_fm_bs8_8bit_4090 训练最终报告（onedemo_random_full39_fm_1000_seed7_lr1e6）"
date: 2026-12-23
status: final
author: LXX
category: reports
doc_type: reproduction
run_id: "onedemo_random_full39_fm_1000_seed7_lr1e6"
task: "libero_g05_fm_bs8_8bit_4090"
tags: [G05, training, final-report, auto]
---

# libero_g05_fm_bs8_8bit_4090 训练最终报告

> **最终状态**：成功｜**RUN_ID**：`onedemo_random_full39_fm_1000_seed7_lr1e6`｜**生成时间**：2026-12-23T01:56:43+08:00
> **一句话结论**：训练完成 1000/1000 步；最终权重 `/root/workspace/wm_robust_vla/train/libero_g05_fm_bs8_8bit_4090/onedemo_random_full39_fm_1000_seed7_lr1e6/checkpoints/step_1000.pt`；开环测试：未执行（已跳过）（explicitly disabled by G05_OPEN_LOOP=0）。
> **最终权重位置**：`/root/workspace/wm_robust_vla/train/libero_g05_fm_bs8_8bit_4090/onedemo_random_full39_fm_1000_seed7_lr1e6/checkpoints/step_1000.pt`　**训练数据集**：`libero (40 dirs; 40 episodes / 3,585 frames / 49 tasks); 3,497 train samples`

## 1. 摘要

- 训练状态：成功完成 1000 步（exit_code=0）。
- 最终产物：权重 `/root/workspace/wm_robust_vla/train/libero_g05_fm_bs8_8bit_4090/onedemo_random_full39_fm_1000_seed7_lr1e6/checkpoints/step_1000.pt`（存在（10.65 GiB；sha256 `c5b862be3e424a12f28b922e2c2984c2978f513272a623d58d078fb9fb85f775`）），report `/root/workspace/GalaxeaVLA/docs/reports/train-libero-g05-fm-bs8-8bit-4090_2026-12-23-04.md`。
- 数据与规模：libero (40 dirs; 40 episodes / 3,585 frames / 49 tasks); 3,497 train samples；数据集版本 v3.0；train samples 3497；eval samples N/A。
- 基本配置摘要：g05.models.g05.g05_policy_qwen35.G05PolicyQwen35 + bf16，batch 8 × GPU 1 × grad_accum 1（global batch 8），max_steps 1000，seed 7。
- 训练效果：最终 loss 0.0320；吞吐 11.61 samples/s；峰值显存 36.56 GiB（allocated）。
- 开环测试：未执行（已跳过）；explicitly disabled by G05_OPEN_LOOP=0。

## 2. 训练元信息

| 项目 | 值 |
| --- | --- |
| RUN_ID | `onedemo_random_full39_fm_1000_seed7_lr1e6` |
| 代码版本 | `1b80d5322c5bdbfafc3bb8253d587551916fc8f7`（分支 `dev/alex`；是否有未提交改动：是） |
| 日期 / 时长 | 2026-12-23T01:26:54+08:00 → 2026-12-23T01:56:43+08:00（总耗时 0h 29m 49s） |
| 硬件 | NVIDIA GeForce RTX 4090 (46068 MiB); 16 CPU threads; 117.9 GiB RAM |
| 软件环境 | python=3.10.16 / platform=Linux-5.10.134-013.5.kangaroo.al8.x86_64-x86_64-with-glibc2.35 / torch=2.7.1+cu128 / transformers=4.57.1 / accelerate=1.8.1 / hydra=1.3.2 / flash_attn=2.8.0.post2 / cuda=12.8 / cuda_available=True |
| 训练启动入口 | `/root/workspace/GalaxeaVLA/scripts/run/finetune.sh`（归档副本：`/root/workspace/wm_robust_vla/train/libero_g05_fm_bs8_8bit_4090/onedemo_random_full39_fm_1000_seed7_lr1e6/archive/finetune.sh`） |
| 复现命令 | `G05_OUTPUT_DIR="/root/workspace/wm_robust_vla/train" EXP_NAME="onedemo_random_full39_fm_1000_seed7_lr1e6" bash scripts/run/finetune.sh 1 libero_g05_fm_bs8_8bit_4090 --dataset configs/data/one_demo_random_full.yaml ++model.max_steps=1000 ++model.batch_size=8 ++model.model_arch.checkpoint_action_expert=true ++model.learning_rate=1e-6` |

## 3. 产物与权重位置

| 产物 | 路径 | 大小 / 校验 | 说明 |
| --- | --- | --- | --- |
| **最终权重** | `/root/workspace/wm_robust_vla/train/libero_g05_fm_bs8_8bit_4090/onedemo_random_full39_fm_1000_seed7_lr1e6/checkpoints/step_1000.pt` | 10.65 GiB / sha256 `c5b862be3e424a12f28b922e2c2984c2978f513272a623d58d078fb9fb85f775` | 存在性：存在（10.65 GiB；sha256 `c5b862be3e424a12f28b922e2c2984c2978f513272a623d58d078fb9fb85f775`）；开环加载：未执行（已跳过） |
| 中间权重 / checkpoint | `/root/workspace/wm_robust_vla/train/libero_g05_fm_bs8_8bit_4090/onedemo_random_full39_fm_1000_seed7_lr1e6/checkpoints` | 1 个 step 文件 | step_1000.pt |
| 模型/训练配置 | `/root/workspace/GalaxeaVLA/configs/task/libero_g05_fm_bs8_8bit_4090.yaml`、`/root/workspace/wm_robust_vla/train/libero_g05_fm_bs8_8bit_4090/onedemo_random_full39_fm_1000_seed7_lr1e6/effective_config.json` | — | 原始 YAML 归档：`/root/workspace/wm_robust_vla/train/libero_g05_fm_bs8_8bit_4090/onedemo_random_full39_fm_1000_seed7_lr1e6/archive/task.yaml`；effective YAML：`/root/workspace/wm_robust_vla/train/libero_g05_fm_bs8_8bit_4090/onedemo_random_full39_fm_1000_seed7_lr1e6/effective_config.yaml` |
| 归一化/统计量 sidecar | `/root/workspace/wm_robust_vla/train/libero_g05_fm_bs8_8bit_4090/onedemo_random_full39_fm_1000_seed7_lr1e6/dataset_stats.json` | 97.25 KiB | 与权重同 run：是 |
| 训练日志 / trace | `/root/workspace/wm_robust_vla/train/libero_g05_fm_bs8_8bit_4090/onedemo_random_full39_fm_1000_seed7_lr1e6/logs/train_console.log` | 336.66 KiB | Hydra/Python 日志目录：`/root/workspace/wm_robust_vla/train/libero_g05_fm_bs8_8bit_4090/onedemo_random_full39_fm_1000_seed7_lr1e6/logs` |
| 冒烟产物（如有） | `不适用：正式 run` | — | 无 |
| 最终报告 | `/root/workspace/GalaxeaVLA/docs/reports/train-libero-g05-fm-bs8-8bit-4090_2026-12-23-04.md` | — | 本文档 |

**权重位置确认**：

- 实际存放路径：`/root/workspace/wm_robust_vla/train/libero_g05_fm_bs8_8bit_4090/onedemo_random_full39_fm_1000_seed7_lr1e6/checkpoints/step_1000.pt`
- 存在性检查：存在（10.65 GiB；sha256 `c5b862be3e424a12f28b922e2c2984c2978f513272a623d58d078fb9fb85f775`）
- 加载验证：训练日志 `946/946 keys loaded; partial=0; missing=0; unexpected=0`；开环测试 未执行（已跳过）。
- 使用的配置与 sidecar：`/root/workspace/GalaxeaVLA/configs/task/libero_g05_fm_bs8_8bit_4090.yaml`、`/root/workspace/wm_robust_vla/train/libero_g05_fm_bs8_8bit_4090/onedemo_random_full39_fm_1000_seed7_lr1e6/effective_config.json`、`/root/workspace/wm_robust_vla/train/libero_g05_fm_bs8_8bit_4090/onedemo_random_full39_fm_1000_seed7_lr1e6/dataset_stats.json`。

## 4. 训练数据集

| 项目 | 值 |
| --- | --- |
| 数据集名称 / 版本 | libero / v3.0 |
| 存放路径 | `/root/workspace/wm_robust_vla/one_demo_stove`<br>`/root/workspace/wm_robust_vla/random_rots/ep_rand_003`<br>`/root/workspace/wm_robust_vla/random_rots/ep_rand_004`<br>`/root/workspace/wm_robust_vla/random_rots/ep_rand_005`<br>`/root/workspace/wm_robust_vla/random_rots/ep_rand_006`<br>`/root/workspace/wm_robust_vla/random_rots/ep_rand_007`<br>`/root/workspace/wm_robust_vla/random_rots/ep_rand_008`<br>`/root/workspace/wm_robust_vla/random_rots/ep_rand_009`<br>`/root/workspace/wm_robust_vla/random_rots/ep_rand_010`<br>`/root/workspace/wm_robust_vla/random_rots/ep_rand_011`<br>`/root/workspace/wm_robust_vla/random_rots/ep_rand_013`<br>`/root/workspace/wm_robust_vla/random_rots/ep_rand_014`<br>`/root/workspace/wm_robust_vla/random_rots/ep_rand_015`<br>`/root/workspace/wm_robust_vla/random_rots/ep_rand_016`<br>`/root/workspace/wm_robust_vla/random_rots/ep_rand_017`<br>`/root/workspace/wm_robust_vla/random_rots/ep_rand_018`<br>`/root/workspace/wm_robust_vla/random_rots/ep_rand_020`<br>`/root/workspace/wm_robust_vla/random_rots/ep_rand_021`<br>`/root/workspace/wm_robust_vla/random_rots/ep_rand_023`<br>`/root/workspace/wm_robust_vla/random_rots/ep_rand_024`<br>`/root/workspace/wm_robust_vla/random_rots/ep_rand_027`<br>`/root/workspace/wm_robust_vla/random_rots/ep_rand_029`<br>`/root/workspace/wm_robust_vla/coverage_rots/ep_cov_579_0`<br>`/root/workspace/wm_robust_vla/coverage_rots/ep_cov_582_0`<br>`/root/workspace/wm_robust_vla/coverage_rots/ep_cov_585_0`<br>`/root/workspace/wm_robust_vla/coverage_rots/ep_cov_587_2`<br>`/root/workspace/wm_robust_vla/coverage_rots/ep_cov_588_0`<br>`/root/workspace/wm_robust_vla/coverage_rots/ep_cov_590_2`<br>`/root/workspace/wm_robust_vla/coverage_rots/ep_cov_592_0`<br>`/root/workspace/wm_robust_vla/coverage_rots/ep_cov_593_0`<br>`/root/workspace/wm_robust_vla/coverage_rots/ep_cov_594_0`<br>`/root/workspace/wm_robust_vla/coverage_rots/ep_cov_597_0`<br>`/root/workspace/wm_robust_vla/coverage_rots/ep_cov_599_0`<br>`/root/workspace/wm_robust_vla/coverage_rots/ep_cov_602_0`<br>`/root/workspace/wm_robust_vla/coverage_rots/ep_cov_605_0`<br>`/root/workspace/wm_robust_vla/coverage_rots/ep_cov_607_0`<br>`/root/workspace/wm_robust_vla/coverage_rots/ep_cov_608_0`<br>`/root/workspace/wm_robust_vla/coverage_rots/ep_cov_609_0`<br>`/root/workspace/wm_robust_vla/coverage_rots/ep_cov_610_0`<br>`/root/workspace/wm_robust_vla/coverage_rots/ep_cov_613_0` |
| 规模 | 40 episodes / 3,585 frames / 49 tasks |
| 数据划分 | train/eval split 配置：val_set_proportion=0.0001；train samples=3497；eval samples=N/A |
| 动作 / state 口径 | action_size=32，obs_size=1，action_dim=27，proprio_dim=27，horizon=32 |
| 归一化统计量 | `/root/workspace/wm_robust_vla/train/libero_g05_fm_bs8_8bit_4090/onedemo_random_full39_fm_1000_seed7_lr1e6/dataset_stats.json`（随 run 保存）；norm mode=q01/q99 |
| 数据过滤 / 权值 | 见 `/root/workspace/GalaxeaVLA/configs/task/libero_g05_fm_bs8_8bit_4090.yaml` 与归档 effective config；data target=g05.data.mixture_lerobot_dataset.MixtureLerobotDataset |

## 5. 基本训练参数配置

- **YAML 真源**：`/root/workspace/GalaxeaVLA/configs/task/libero_g05_fm_bs8_8bit_4090.yaml`（归档：`/root/workspace/wm_robust_vla/train/libero_g05_fm_bs8_8bit_4090/onedemo_random_full39_fm_1000_seed7_lr1e6/archive/task.yaml`）
- **生效配置快照**：`/root/workspace/wm_robust_vla/train/libero_g05_fm_bs8_8bit_4090/onedemo_random_full39_fm_1000_seed7_lr1e6/effective_config.json`（JSON，已解析）；YAML 副本：`/root/workspace/wm_robust_vla/train/libero_g05_fm_bs8_8bit_4090/onedemo_random_full39_fm_1000_seed7_lr1e6/effective_config.yaml`。

| 参数 | 生效值 | 来源 / 说明 |
| --- | --- | --- |
| 模型 / 框架 | `g05.models.g05.g05_policy_qwen35.G05PolicyQwen35` | `configs/task` + `configs/model` |
| 预训练权重 | `/mnt/data/GraspVLA-playground/smoke/GalaxeaVLA__dlc_fm_8xh200/libero_g05_fm_20k_dlc_8xh200_bs32/libero_g05_fm_20k_bs32_20261221/checkpoints/step_20000.pt` | YAML `model.pretrained_ckpt` / `model.model_arch.pretrained_model_path` |
| 精度 | bf16 | `model.enable_bf16_training`；weights_to_bf16=False |
| per-device batch | 8 | `model.batch_size` |
| 梯度累积 / global batch | 1 / 8 | batch×GPU×accum；world_size=1 |
| 序列长度 / action horizon | action_size=32；horizon=32 | YAML |
| 优化器 / 权重衰减 | AdamW8bit / 0.01 | `model` 配置 |
| 学习率 / scheduler | 1e-06 / warmup_constant_cosine / warmup 250 | `model` 配置 |
| 最大步数 / 存档间隔 | 1000 / 2500 | 实际完成 1000 |
| seed / 确定性 | 7 / 未强制确定性 | `configs/train.yaml` |
| 并行 / 卡数 / 拓扑 | DDP / 1 GPU(s) | 启动器 `/root/workspace/GalaxeaVLA/scripts/run/finetune.sh` |
| resume / 初始权重 | 否 / 从预训练开始 | `resume_ckpt`=None |
| 其他关键开关 | discrete_action=False，continuous_action=True，torch_compile=False | 见 effective config |

## 6. 训练结果

| 指标 | 数值 | 条件 / 说明 |
| --- | --- | --- |
| 完成步数 / 总步数 | 1000 / 1000 | exit_code=0 |
| 最终 loss | 0.0320 | ce_loss / 训练日志 |
| 训练吞吐 | 11.61 samples/s；1.451 steps/s | wandb summary |
| 总耗时 | 0h 29m 49s | 启动到训练结束 |
| 峰值显存 | 36.56 GiB allocated / 36.88 GiB reserved | 日志峰值（每进程） |
| 其他指标 | action_token_acc=0.0000；overall_acc=0.0000；MFU=0.3960 | wandb summary |

**训练过程问题**：无
**收敛/可接受性判断**：见最终 loss/指标与独立评测结果；本报告不替代质量评审。

## 7. 开环测试报告

> 必填。测试对象是最终权重，加载与训练同档位的配置/统计量。

### 7.1 测试配置

| 项目 | 值 |
| --- | --- |
| 测试权重 | `/root/workspace/wm_robust_vla/train/libero_g05_fm_bs8_8bit_4090/onedemo_random_full39_fm_1000_seed7_lr1e6/checkpoints/step_1000.pt`（checkpoint：`step_1000.pt`） |
| 测试数据集 / 划分 | libero / val（版本：v3.0） |
| 样本量 | max_datasets=1；eval_episodes_num=1；max_eval_batches=4 |
| 测试命令 | `/root/workspace/GalaxeaVLA/.venv/bin/python scripts/eval_open_loop.py --ckpt_path /root/workspace/wm_robust_vla/train/libero_g05_fm_bs8_8bit_4090/onedemo_random_full39_fm_1000_seed7_lr1e6/checkpoints/step_1000.pt max_datasets=1 eval_episodes_num=1 output_dir=/root/workspace/wm_robust_vla/train/libero_g05_fm_bs8_8bit_4090/onedemo_random_full39_fm_1000_seed7_lr1e6/open_loop max_eval_batches=4` |
| 环境 | NVIDIA GeForce RTX 4090 (46068 MiB); 16 CPU threads; 117.9 GiB RAM；Python 3.10.16 |
| 配置与 sidecar | `/root/workspace/wm_robust_vla/train/libero_g05_fm_bs8_8bit_4090/onedemo_random_full39_fm_1000_seed7_lr1e6/effective_config.json` / `/root/workspace/wm_robust_vla/train/libero_g05_fm_bs8_8bit_4090/onedemo_random_full39_fm_1000_seed7_lr1e6/dataset_stats.json`（实际输出：`/root/workspace/wm_robust_vla/train/libero_g05_fm_bs8_8bit_4090/onedemo_random_full39_fm_1000_seed7_lr1e6/open_loop`） |

### 7.2 加载与预处理校验

- 权重加载：训练日志 `946/946 keys loaded; partial=0; missing=0; unexpected=0`；最终开环状态：未执行（已跳过）。
- 输入预处理：图像/状态/动作按 `/root/workspace/wm_robust_vla/train/libero_g05_fm_bs8_8bit_4090/onedemo_random_full39_fm_1000_seed7_lr1e6/effective_config.json` 与 `/root/workspace/wm_robust_vla/train/libero_g05_fm_bs8_8bit_4090/onedemo_random_full39_fm_1000_seed7_lr1e6/dataset_stats.json` 重建；训练配置 norm mode=q01/q99。
- 归一化/反归一化：开环脚本加载 run 内 `dataset_stats.json`，与训练 sidecar 同档位。
- 输出形状：action_size=32，action_dim=27，horizon=32；由 `eval_open_loop.py` 校验。

### 7.3 指标

| 指标 | 数值 | 样本量 / 条件 | 通过阈值 | 判定 |
| --- | --- | --- | --- | --- |
| 开环动作 L1/MAE | 未执行 | explicitly disabled by G05_OPEN_LOOP=0 | — | 未判定 |

### 7.4 结论与证据

- **开环判定**：未执行（已跳过）；explicitly disabled by G05_OPEN_LOOP=0
- 图表/日志/产物路径：`/root/workspace/wm_robust_vla/train/libero_g05_fm_bs8_8bit_4090/onedemo_random_full39_fm_1000_seed7_lr1e6/open_loop`（eval.log、metrics.json、command.txt）
- 失败样本 / 异常：见 eval.log；本次未通过/未执行。

### 7.5 未执行时的说明

未执行/未完成原因：explicitly disabled by G05_OPEN_LOOP=0。
补测命令：`/root/workspace/GalaxeaVLA/.venv/bin/python scripts/eval_open_loop.py --ckpt_path /root/workspace/wm_robust_vla/train/libero_g05_fm_bs8_8bit_4090/onedemo_random_full39_fm_1000_seed7_lr1e6/checkpoints/step_1000.pt max_datasets=1 eval_episodes_num=1 output_dir=/root/workspace/wm_robust_vla/train/libero_g05_fm_bs8_8bit_4090/onedemo_random_full39_fm_1000_seed7_lr1e6/open_loop max_eval_batches=4`

## 8. 问题、风险与未覆盖项

- 已知问题：无（以日志与快照为准）。
- 风险：训练结果需结合独立闭环/质量评测；单次 run 不代表长训收敛。
- 未覆盖：开环测试 未执行（已跳过）：explicitly disabled by G05_OPEN_LOOP=0
- 对后续训练的前置建议：迁移/重训前复用本 run 的 effective config、archive 和 dataset stats。

## 9. 复现与附件

### 9.1 复现步骤

```bash
# 工作目录：<repo>/
# 前置条件：source .env（或让启动器自动加载）；确认权重、数据和 GPU。
G05_OUTPUT_DIR="/root/workspace/wm_robust_vla/train" EXP_NAME="onedemo_random_full39_fm_1000_seed7_lr1e6" bash scripts/run/finetune.sh 1 libero_g05_fm_bs8_8bit_4090 --dataset configs/data/one_demo_random_full.yaml ++model.max_steps=1000 ++model.batch_size=8 ++model.model_arch.checkpoint_action_expert=true ++model.learning_rate=1e-6
```

### 9.2 证据文件

| 文件 / 路径 | 内容 |
| --- | --- |
| `/root/workspace/wm_robust_vla/train/libero_g05_fm_bs8_8bit_4090/onedemo_random_full39_fm_1000_seed7_lr1e6/logs/train_console.log` | 训练控制台日志 |
| `/root/workspace/wm_robust_vla/train/libero_g05_fm_bs8_8bit_4090/onedemo_random_full39_fm_1000_seed7_lr1e6/effective_config.json` | 生效配置快照 |
| `/root/workspace/wm_robust_vla/train/libero_g05_fm_bs8_8bit_4090/onedemo_random_full39_fm_1000_seed7_lr1e6/archive/task.yaml` | 原始 task YAML 归档 |
| `/root/workspace/wm_robust_vla/train/libero_g05_fm_bs8_8bit_4090/onedemo_random_full39_fm_1000_seed7_lr1e6/archive/finetune.sh` | 启动脚本归档 |
| `/root/workspace/wm_robust_vla/train/libero_g05_fm_bs8_8bit_4090/onedemo_random_full39_fm_1000_seed7_lr1e6/dataset_stats.json` | 归一化/统计量 sidecar |
| `/root/workspace/wm_robust_vla/train/libero_g05_fm_bs8_8bit_4090/onedemo_random_full39_fm_1000_seed7_lr1e6/open_loop` | 开环测试结果/日志 |
| `/root/workspace/GalaxeaVLA/docs/reports/train-libero-g05-fm-bs8-8bit-4090_2026-12-23-04.md` | 本报告 |

### 9.3 参考链接

- 训练脚本：`/root/workspace/GalaxeaVLA/scripts/run/finetune.sh`（归档 `/root/workspace/wm_robust_vla/train/libero_g05_fm_bs8_8bit_4090/onedemo_random_full39_fm_1000_seed7_lr1e6/archive/finetune.sh`）
- 数据集/权重来源：见 `/root/workspace/GalaxeaVLA/configs/task/libero_g05_fm_bs8_8bit_4090.yaml` 与 effective config
- 报告索引：`docs/README.md`
