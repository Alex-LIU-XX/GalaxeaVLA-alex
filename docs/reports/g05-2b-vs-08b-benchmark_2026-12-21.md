---
title: "G0.5 Qwen3.5-2B vs 0.8B 骨干：AR 微调与 batch 性能对比报告"
date: 2026-12-21
status: final
author: anqi.yang
category: reports
doc_type: optimization
tags: [G05, LIBERO, Qwen3.5-0.8B, backbone, batch-sweep, AR, benchmark]
---

# G0.5 Qwen3.5-2B vs 0.8B 骨干：AR 微调与 batch 性能对比报告

> **最终状态**：完成（2B / 0.8B 各 5,000 步 AR-only 微调 + 400 集 AR 闭环评测 + 训练/推理 batch 扫描）｜**RUN_ID**：2B `ar_bs8_5000`，0.8B `ar_08b_bs8_5000`｜**生成时间**：2026-12-21 02:30
> **一句话结论**：在相同 5,000 步 / batch 8 / AR-only 配方下，0.8B 骨干训练吞吐仅比 2B 高约 18%、峰值显存低约 45%，AR 闭环成功率却从 95.75% 降到 6.00%；但 0.8B 没有对应的 G05-base 预训练权重，只能从 Qwen3.5-0.8B 初始化 VLM/vision，AR 头与动作 token 行需要从头学习，因此该成功率差距同时包含“骨干容量”和“缺少 G05 预训练”两个因素，不能全部归因于 0.8B 参数规模。
> **最终权重位置**：2B `.../GalaxeaVLA__libero_ar__.../ar_bs8_5000/checkpoints/step_5000.pt`；0.8B `.../GalaxeaVLA__libero_ar_08b__.../ar_08b_bs8_5000/checkpoints/step_5000.pt`　**训练数据集**：LIBERO 4 suites，277,540 samples

## 1. 摘要

- 训练：两种骨干均完成 5,000/5,000 steps，batch 8、lr 1e-5、AdamW8bit、AR-only（FM disabled）、单卡 RTX 4090。
- 2B（从 `g05-base` 初始化）：峰值显存 41,474 MiB，训练 2h38m，4.27 samples/s，最终 CE 3.08；400 集 AR 闭环评测 **383/400 = 95.75%**。
- 0.8B（从 `Qwen3.5-0.8B` 初始化；无 0.8B G05-base）：峰值显存 22,740 MiB，训练 2h14m，5.05 samples/s，最终 CE 4.59；400 集 AR 闭环评测 **24/400 = 6.00%**。
- Batch 扫描结论：2B 在 batch 16 发生 OOM（观测 44,708 MiB），最高可用 batch 8（4.22 samples/s）；0.8B 在 batch 32 仍可运行（33,624 MiB，14.81 samples/s），同 batch 8 下达 4.70 samples/s。**0.8B 的主要训练价值是显存余量带来更大的 batch，从而放大吞吐；单看同 batch，每步只快约 10%–18%。**
- 推理扫描结论：0.8B 相比 2B 的 AR server 端推理只有小幅提升：batch 1 时 452 ms vs 460 ms，batch 32 时 1,589 ms vs 1,808 ms；吞吐从 2.21 到 20.14 req/s（2B 为 2.17 到 17.70 req/s）。**推理瓶颈不完全在参数规模，图像预处理/视觉编码/固定请求开销占比较高。**
- 关键限制：0.8B 的 6.00% 是“从通用 Qwen3.5-0.8B 初始化 + 5,000 步”的结果，不是与 2B 同等 G05 预训练条件下的公平对比；若目标是 LIBERO 可用策略，应先获得 G05-base-0.8B 或显著延长训练。

| 对比项 | 2B（g05-base init） | 0.8B（Qwen3.5-0.8B init） |
| --- | --- | --- |
| 参数量（训练时） | 2,860.03 M | 1,492.64 M |
| 5000 步 wall time | 2h38m | 2h14m |
| 训练吞吐（5k run） | 0.5336 steps/s / 4.269 samples/s | 0.6319 steps/s / 5.055 samples/s |
| 训练峰值显存 | 41,474 MiB | 22,740 MiB |
| 最终 CE / action-token acc | 3.081 / 0.258 | 4.594 / 0.187 |
| AR 闭环（400 episodes） | 383/400 = 95.75% | 24/400 = 6.00% |
| 推理 batch 1 | 460 ms / 2.17 req/s | 452 ms / 2.21 req/s |
| 推理 batch 32 | 1,808 ms / 17.70 req/s | 1,589 ms / 20.14 req/s |

## 2. 训练元信息

| 项目 | 值 |
| --- | --- |
| RUN_ID | 2B `ar_bs8_5000`；0.8B `ar_08b_bs8_5000` |
| 代码版本 | `main @ 89f2322`；训练快照含本地 AR-only 跳过 FM/action-expert 前向补丁（两文件，见各 run 的 `wandb/git_diff.patch`）；评测工作树含 variable-length collate 修复；0.8B 模型配置/别名来自本轮并行工作树改动 |
| 日期 / 时长 | 2B：2026-12-20 16:28:21 → 19:06:29（2h38m）；0.8B：2026-12-20 21:51:44 → 2026-12-21 00:05:35（2h14m） |
| 硬件 | 1× NVIDIA GeForce RTX 4090，46,068 MiB 显存；16 vCPU；117 GiB RAM |
| 软件环境 | Python 3.10.16 / torch 2.7.1+cu128 / CUDA 12.8 / transformers 4.57.1 / flash-attn 2.8.0.post2 / bitsandbytes 0.49.2 |
| 训练入口 | `bash scripts/run/finetune.sh 1 <task_config> exp_name=<exp>` |
| 2B 训练配置 | `configs/task/libero_g05_ar_bs8_8bit_4090.yaml` |
| 0.8B 训练配置 | `configs/task/libero_g05_08b_ar_bs8_8bit_4090.yaml` |
| 2B 初始化 | `checkpoints/g05-base/checkpoints/model_state_dict.pt`（Loaded 946/946） |
| 0.8B 初始化 | `model.model_arch.pretrained_model_path=/mnt/shared/models/Qwen3.5-0.8B`；VLM 320 keys mapped、1 missing（tied lm_head）；vision loaded；action expert random；**无 0.8B G05-base checkpoint** |
| 0.8B 权重加载 | VLM/vision from Qwen3.5-0.8B；4,110 个新 action token 行经 `resize_embedding` 初始化；action expert 随机但 AR-only 不使用 |

## 3. 产物与权重位置

| 产物 | 路径 | 大小 / 校验 | 说明 |
| --- | --- | --- | --- |
| **2B 最终权重** | `/mnt/shared/smoke/GalaxeaVLA__libero_ar__20261220-160939__bs1-8bit-ar/checkpoints/libero_g05_ar_bs8_8bit_4090/ar_bs8_5000/checkpoints/step_5000.pt` | 11,440,526,683 bytes；sha256 `542747e8a8716c236c462b3fd619ae6a00dc085a3fa546edf97091e6f4c60ec6` | 已由 AR eval 加载：946/946，Missing 0，Unexpected 0 |
| **0.8B 最终权重** | `/mnt/shared/smoke/GalaxeaVLA__libero_ar_08b__20261220-194439__bs8-8bit-ar/checkpoints/libero_g05_08b_ar_bs8_8bit_4090/ar_08b_bs8_5000/checkpoints/step_5000.pt` | 5,970,885,991 bytes；sha256 `83659c46cea4bebd8af52aa85f31108072740796a852b11321893ce95de3232e` | 已由 AR eval 加载：802/802，Missing 0，Unexpected 0 |
| 中间权重 | 两个 run 的 `step_2500.pt` | 2B 15.96GB / 0.8B 7.2GB | 含优化器状态；保留 |
| 模型 / 训练配置 | 上述 task YAML；各 run 的 `.hydra/config.yaml` | — | 真源 + 生效快照 |
| 归一化 sidecar | 各 run 的 `dataset_stats.json`（与 `data/stats/libero_stats.json` 一致） | sha256 `0d6984cf...9f1ac236` | LIBERO 训练/评测同档 |
| AR 评测汇总 | 2B `.../ar_eval_step5000_t10/summary.json`；0.8B `.../ar_eval_step5000_t10/summary.json` | — | 均为 400 episodes |
| 训练/评测日志 | 各 run 的 `logs/train_*.log`、`logs/eval_ar_step5000_t10.log`、W&B offline | — | 可复核 loss、精度、缺失键 |
| Benchmark 根目录 | `/mnt/shared/smoke/GalaxeaVLA__backbone_bench__20261220-2308__g05-2b-vs-08b` | — | 训练/推理 batch 扫描、CSV、图 |
| 对比报告 | `docs/reports/g05-2b-vs-08b-benchmark_2026-12-21.md` | — | 本文档 |

**权重位置确认**：

- 2B：存在；`last.pt -> checkpoints/step_5000.pt`；AR eval server 日志 `AR Path enabled / FM Path disabled`，加载 946/946。
- 0.8B：存在；`last.pt -> checkpoints/step_5000.pt`；AR eval server 日志 `AR Path enabled / FM Path disabled`，加载 802/802。
- 两者均使用同一 27D `b1k_27dim` LIBERO 数据布局与 `action_tokenizer.pt`；未混用 20D 的 `g05-libero` tokenizer。

## 4. 训练数据集

| 项目 | 值 |
| --- | --- |
| 数据集名称 / 版本 | G05-LIBERO-Dataset（LeRobot v3.0）；libero_10 / libero_goal / libero_object / libero_spatial |
| 存放路径 | `data/libero/libero_*_no_noops_lerobot` |
| 规模 | 277,540 训练 samples，173 验证 samples；4 suites × 10 tasks；2 相机（exterior、wrist_right）256×256；1 帧观测；动作 horizon 32 |
| 数据划分 | 5,000 × 8 = 40,000 samples ≈ 0.14 epoch；验证集 173 samples（本次未用于模型选择） |
| 动作 / state 口径 | LIBERO `right_ee_pose(6)` + `right_gripper(1)` → `GroupedPaddingMerger` 填入 27D；AR 目标只含 `right_control`/`right_gripper`，共 21 个 token；`left_control`/`left_gripper`/`lower_body` 为 no-op |
| 归一化统计量 | `data/stats/libero_stats.json`，sha256 `0d6984cf...9f1ac236`；`norm_default_mode=q01/q99` |
| 过滤 / 权值 | `R1LiteJointActionFilter` 阈值 0；4 suites 均匀权值；`dropout_noop_parts=true`；无 CoT，`predict_cot=false` |
| Action tokenizer | ActionCodecV2，codebook 4096，`num_residuals=2`，5 个 parts，`use_group_markers=true` |

## 5. 基本训练参数配置

- **YAML 真源**：2B `configs/task/libero_g05_ar_bs8_8bit_4090.yaml`；0.8B `configs/task/libero_g05_08b_ar_bs8_8bit_4090.yaml`。
- **生效配置快照**：各 run 的 `.hydra/config.yaml`；0.8B 与 2B 仅模型组与初始化不同，其余训练/数据配置相同。

| 参数 | 2B | 0.8B |
| --- | --- | --- |
| 模型 / 框架 | `G05PolicyQwen35`；2,860.03 M params | `G05PolicyQwen35`；1,492.64 M params |
| VLM / Vision | Qwen3.5-2B：hidden 2048 / 24 layers；vision 24 层 | Qwen3.5-0.8B：hidden 1024 / 24 layers；vision 12 层 / hidden 768 |
| 预训练权重 | `g05-base`（946 keys） | Qwen3.5-0.8B（320 keys, 1 missing expected）；action expert random |
| 精度 | bf16 autocast；`model_weights_to_bf16=false` | 同左 |
| per-device batch / grad accum | 8 / 1（global 8） | 8 / 1（global 8） |
| 优化器 | AdamW8bit；wd 0.01；betas 0.9/0.95；grad clip 1.0 | 同左 |
| 学习率 / scheduler | 1e-5；warmup 250；warmup_constant_cosine；`constant_end_ratio=0.5` | 同左 |
| 最大步数 / 存档间隔 | 5000 / 2500 | 5000 / 2500 |
| 并行 / 卡数 | DDP / 1 GPU | DDP / 1 GPU |
| 其他 | AR-only：`discrete=true`、`continuous=false`、`predict_cot=false`、`fm_weight=0`；checkpoint_vision/vlm 开启 | 同左 |

## 6. 训练结果

### 6.1 5,000 步完整训练对比

| 指标 | 2B | 0.8B |
| --- | --- | --- |
| 完成步数 / 总步数 | 5000 / 5000 | 5000 / 5000 |
| 总 wall time | 2h38m | 2h14m |
| 训练吞吐（W&B summary） | 0.5336 steps/s；4.269 samples/s | 0.6319 steps/s；5.055 samples/s |
| 峰值显存（nvidia-smi） | 41,474 MiB | 22,740 MiB |
| 最终 CE / 1k 窗口均值 | 3.081 / 3.279 | 4.594 / 4.877 |
| 最终 action-token accuracy | 0.258 | 0.187 |
| 最终 overall accuracy | 0.328 | 0.260 |
| 训练噪声 / 异常 | 无 NaN/OOM；grad norm 9.1–16.9（裁剪前） | 无 NaN/OOM；grad norm 9.8–5916（裁剪前，前 50 步有尖峰；`max_grad_norm=1.0` 裁剪） |

![Training loss comparison](assets/g05-2b-vs-08b-benchmark_2026-12-21/training_loss_comparison.png)

**解读**：

- 0.8B 在**相同 batch 8** 下只比 2B 快约 18%（5.055 vs 4.269 samples/s），显存降低约 45%（22.7GB vs 41.5GB）。参数减半没有带来等比例吞吐提升，说明训练步时中存在较大固定开销或非参数量主导的部分；本轮未做逐层 profile，不能仅凭这些数字断言具体瓶颈。
- 0.8B 的 CE/action accuracy 明显落后于 2B：最终 CE 4.59 vs 3.08，action-token acc 0.187 vs 0.258。主要混杂因素是：2B 从 G05-base 初始化（AR 头已见过大规模机器人/动作 token 数据），而 0.8B 没有 G05-base，只能从通用 Qwen3.5-0.8B 初始化并从头学习 4,110 个 action token 行。

### 6.2 训练 batch 扫描（短程 10 步，跳过前 5 步）

扫描设置：同一 task YAML，`model.max_steps=10`、`logger.log_steps=1`、`checkpointing_steps=100000`；稳态取第 6–9 步的 4 个区间（W&B `_runtime`）；内存为 0.5s 采样峰值。2B batch 16 发生 OOM，0.8B 全部 1–32 成功。

| batch | 2B step (ms) | 2B samples/s | 2B peak (MiB) | 0.8B step (ms) | 0.8B samples/s | 0.8B peak (MiB) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 704.1 | 1.42 | 36,842 | 414.4 | 2.41 | 19,486 |
| 2 | 1,034.2 | 1.93 | 37,476 | 661.4 | 3.02 | 19,944 |
| 4 | 1,690.9 | 2.37 | 38,852 | 986.3 | 4.06 | 20,900 |
| 8 | 1,897.4 | 4.22 | 41,474 | 1,702.4 | 4.70 | 22,740 |
| 16 | OOM（44,708 MiB） | — | 44,708 | 1,778.3 | 9.00 | 26,418 |
| 32 | 未运行（16 已 OOM） | — | — | 2,160.7 | 14.81 | 33,624 |

![Training batch scaling](assets/g05-2b-vs-08b-benchmark_2026-12-21/training_batch_scaling.png)

**解读**：

- 2B 的显存墙在 batch 8→16 之间：batch 8 峰值 41,474 MiB，batch 16 OOM；短扫 bs8 的 1.897s/step 与 5k 长跑 bs8 的 1.874s/step 基本一致，说明短扫能代表该档稳态。
- 0.8B 到 batch 32 仍只用 33,624 MiB（约 32.8 GiB）；bs32 相对 bs8 的 samples/s 提高 **3.15×**（14.81 vs 4.70）。因此在“吞吐优先、显存允许”的训练场景，0.8B 可通过更大 batch 获得显著收益；但这会改变优化步数和学习率/调度语义，必须重新确认收敛性。
- 0.8B 的 batch 扫描结果中，8→16→32 的 step 时间分别 1.70→1.78→2.16s；0.8B 的瓶颈开始从固定开销转向随 batch 增长的计算/显存压力。
- 2B batch 1 的 samples/s 很低（1.42）但单步仅 0.70s，说明其固定开销占比较高；batch=1 的吞吐不能代表生产训练吞吐。

## 7. 开环测试报告

> 本次用户要求的验收指标是 **AR 闭环成功率与 AR 推理速度**。开环动作误差（动作 L1/MAE）未执行；以下 §7 记录闭环成功率、推理 batch 扫描和加载校验。

### 7.1 测试配置

| 项目 | 2B | 0.8B |
| --- | --- | --- |
| 测试权重 | `.../ar_bs8_5000/checkpoints/step_5000.pt` | `.../ar_08b_bs8_5000/checkpoints/step_5000.pt` |
| 测试数据集 / 划分 | LIBERO 4 suites；10 tasks/suite × 10 trials/task | 同左 |
| 样本量 | 400 episodes（每 suite 100） | 400 episodes（每 suite 100） |
| AR 严格性 | `AR Path enabled`，`FM Path disabled` | 同左 |
| 推理配置 | action_steps=10，num_steps_wait=20，max_batch_size=10 | 同左 |
| 环境 | 单卡 RTX 4090；Python/torch 同训练 | 同左 |

### 7.2 加载与预处理校验

- 2B：AR 服务端加载 946/946，Missing 0，Unexpected 0；0.8B：加载 802/802，Missing 0，Unexpected 0。
- 两者都只使用 AR 头；服务器日志均显示 `AR Path enabled`、`FM Path disabled`。
- 两者使用同一 27D LIBERO 数据布局和同一 `dataset_stats.json`；缺失的 `left_control`/`left_gripper`/`lower_body` 为设计内 no-op 缺失，客户端按缺失键处理。
- 0.8B 在仅训练 2 步的随机 AR 头单集探针中约 6.2s/次，5k 训练后约 0.43–0.45s/次，说明训练让 AR 生成长度明显缩短；该探针不能作为模型质量对照。

### 7.3 AR 闭环成功率

| 指标 | 2B | 0.8B |
| --- | --- | --- |
| Overall | **383/400 = 95.75%**（Wilson 95% CI 93.7%–97.8%） | **24/400 = 6.00%**（Wilson 95% CI 3.65%–8.35%） |
| libero_goal | 94/100 = 94.0% | 14/100 = 14.0% |
| libero_spatial | 97/100 = 97.0% | 6/100 = 6.0% |
| libero_object | 99/100 = 99.0% | 4/100 = 4.0% |
| libero_10 | 93/100 = 93.0% | 0/100 = 0.0% |

![AR success comparison](assets/g05-2b-vs-08b-benchmark_2026-12-21/ar_success_comparison.png)

- 0.8B 在 5k 步下**不是完全学不会**：`libero_goal` task 7（turn on the stove）10/10、`libero_spatial` task 2 6/10，以及其他零散任务有少量成功；但整体仍远未达到可用策略水平。
- 0.8B 的成功率低于 2B 并不能单独解释为“0.8B 容量不够”：两者初始化/预训练不匹配。2B 使用 G05-base（有 G05 机器人数据预训练与 AR 动作头）；0.8B 使用 Qwen3.5-0.8B（无 G05-base），且 action expert 随机初始化。**要公平比较骨干容量，需要 G05-base-0.8B 或等预算预训练后再做同样的 5k AR 微调。**

### 7.4 AR 推理 batch 扫描

设置：final checkpoint；server 端 `--max_batch_size N`、`--max_wait_ms 1000`；每个 N 使用 N 条并行 episode（task0），采集 `Batch forward: infer=...` 的服务端耗时；丢弃每个 server 的前 2 个 batch；`waited` 实测均为 0.0 ms。

| batch | 2B infer (ms/batch) | 2B n_batches | 2B req/s | 0.8B infer (ms/batch) | 0.8B n_batches | 0.8B req/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 460.1 | 12 | 2.17 | 452.2 | 28 | 2.21 |
| 2 | 521.3 | 11 | 3.84 | 493.8 | 28 | 4.05 |
| 4 | 578.9 | 11 | 6.91 | 562.2 | 28 | 7.11 |
| 8 | 752.6 | 10 | 10.63 | 688.1 | 28 | 11.63 |
| 16 | 1,136.6 | 10 | 14.08 | 987.9 | 28 | 16.20 |
| 32 | 1,807.8 | 10 | 17.70 | 1,588.8 | 28 | 20.14 |

![Inference batch scaling](assets/g05-2b-vs-08b-benchmark_2026-12-21/inference_batch_scaling.png)

**解读**：

- batch 1 时两种骨干的 server 端延迟几乎相同（452 vs 460 ms）；batch 32 时 0.8B 延迟低约 12%、吞吐高约 14%。**0.8B 的推理优势远小于参数减半的预期，说明 prefill/图像处理/AR 解码之外的固定开销占比很高。**
- 两种骨干的吞吐都随 batch 增加而上升，但单请求延迟也随 batch 近似线性增长；如果看单请求延迟/SLO，batch 1–4 更合适；如果看总吞吐，batch 16–32 更高。
- 该表是 server-side infer 时间，不含客户端 WebSocket/网络/仿真环境开销；2B 的 n_batches 较少是因为 task0 成功较早结束，并非 server 少处理请求。

### 7.5 结论与证据

- **闭环判定**：2B 通过（95.75%）；0.8B 已完成评测但成功率仅 6.00%，按可用策略标准未通过。
- **训练吞吐**：0.8B 同 batch 8 略快（5.055 vs 4.269 samples/s，约 +18%），显存低约 45%；但可通过 batch 32 达到 14.81 samples/s，这是其最大训练优势。
- **推理吞吐**：0.8B 仅比 2B 高约 2%–14%（batch 1→32）；两者 AR 推理延迟都随 batch 增长，batch 32 时单 batch 约 1.6–1.8s。
- 证据：`ar_eval_step5000_t10/summary.json`、各 run 的 `server.log`、`logs/train_*.log`、benchmark 目录下的 `logs/train_bench_summary.csv`、`logs/infer_bench_summary.csv`、`train/`、`infer/`。

### 7.6 未执行时的说明

- 开环动作 L1/MAE：未执行（本任务不需要）。
- 官方 50 trials/task × 4 suites = 2,000 episodes 全量协议：未执行；本次两骨干均为 400 episodes 子集（10 trials/task），来源相同，可相对比较，但数值不是官方完整协议口径。
- 推理侧显存：未系统采样；仅训练侧显存做了完整 batch 扫描。
- 2B 的 batch 32 训练：未运行，因为 batch 16 已 OOM。
- 0.8B 更长训练（≥10k steps）与 G05-base-0.8B 初始化：未执行。

## 8. 问题、风险与未覆盖项

- **初始化不匹配是最大解释变量**：0.8B 没有 G05-base checkpoint；当前只能从 Qwen3.5-0.8B 加载 VLM/vision，action expert 随机，4,110 个新 action token 行需要从零学习。5k 步 / 0.14 epoch 对无机器人预训练的 AR 头明显不足。当前 6.00% 不能代表 G05-0.8B 的上限。
- **训练预算**：两者都只跑 5,000 steps（官方 `libero_ar.yaml` 为 100,000 steps）；0.8B CE 仍在下降，不能宣称收敛。
- **基准测试口径**：训练 batch 扫描为 10 步短程、取 4 个稳态区间；batch 1/2 的吞吐受固定开销影响较大。2B 在 bs4→bs8 时 step time 只增加约 12% 而 samples/s 提升约 78%，可能存在内核/批处理效应或短程噪声，但 bs8 的短扫与 5k 长跑吻合（1.897 vs 1.874s/step）。0.8B bs8 短扫 1.702s/step vs 长跑 1.583s/step，差异约 7%。
- **推理基准口径**：单 task0、单次运行、每个 N 不同 server 进程；2B task0 成功较早使 n_batches 只有 10–12（0.8B 为 28）；测量为 server-side infer，不含客户端/仿真。绝对延迟会随硬件/并发波动，但相对趋势稳定。
- **代码状态**：工作树存在未提交的 AR-only patch、0.8B config/test/quick-start 改动和 variable-length collate 修复；训练快照与当前工作树不完全相同，报告 §2/§9 记录了依赖。
- **0.8B 的 action expert 是随机初始化且 AR-only 不使用**；这不影响 AR 结果，但未来若做 AR+FM 联合训练必须重新初始化/加载。
- **0.8B 早期梯度尖峰**：从随机 AR 头开始训练时，raw grad norm 在 step 10 达到 5916、step 20 为 2313、step 50 为 225；step≥100 的中位数为 12、最大仍达 128。靠 `max_grad_norm=1.0` 裁剪后无 NaN/OOM；更长训练/更大学习率前应检查这一现象。
- **未覆盖**：未做 2B/0.8B 的 2,000 集全量评测、未做多 seed 方差、未做逐层 profile（无法进一步归因训练/推理瓶颈）、未测推理显存和 `torch.compile`。

## 9. 复现与附件

### 9.1 复现步骤

```bash
# 工作目录：/root/workspace/GalaxeaVLA
source .env
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
RUN08=/mnt/shared/smoke/GalaxeaVLA__libero_ar_08b__20261220-194439__bs8-8bit-ar
RUN2=/mnt/shared/smoke/GalaxeaVLA__libero_ar__20261220-160939__bs1-8bit-ar

# 0.8B 5000 步 AR-only 训练
G05_OUTPUT_DIR=$RUN08/checkpoints bash scripts/run/finetune.sh 1 \
  libero_g05_08b_ar_bs8_8bit_4090 exp_name=ar_08b_bs8_5000 \
  > $RUN08/logs/train_ar_08b_bs8_5000.log 2>&1

# 0.8B 400 集 AR 闭环评测
bash $RUN08/scripts/run_eval_ar.sh \
  $RUN08/checkpoints/libero_g05_08b_ar_bs8_8bit_4090/ar_08b_bs8_5000/checkpoints/step_5000.pt \
  10 $RUN08/ar_eval_step5000_t10

# 训练 batch sweep（10 步/档；2B 在 bs16 停于 OOM）
BENCH=/mnt/shared/smoke/GalaxeaVLA__backbone_bench__20261220-2308__g05-2b-vs-08b
bash $BENCH/scripts/bench_train_sweep.sh

# 推理 batch sweep（1/2/4/8/16/32）
bash $BENCH/scripts/bench_infer_batch.sh 2b \
  $RUN2/checkpoints/libero_g05_ar_bs8_8bit_4090/ar_bs8_5000/checkpoints/step_5000.pt \
  configs/task/libero_g05_ar_bs8_8bit_4090.yaml \
  $RUN2/checkpoints/libero_g05_ar_bs8_8bit_4090/ar_bs8_5000/dataset_stats.json
bash $BENCH/scripts/bench_infer_batch.sh 08b \
  $RUN08/checkpoints/libero_g05_08b_ar_bs8_8bit_4090/ar_08b_bs8_5000/checkpoints/step_5000.pt \
  configs/task/libero_g05_08b_ar_bs8_8bit_4090.yaml \
  $RUN08/checkpoints/libero_g05_08b_ar_bs8_8bit_4090/ar_08b_bs8_5000/dataset_stats.json

# 汇总
python $BENCH/scripts/summarize_train_bench.py --bench-root $BENCH --skip 5 \
  --out $BENCH/logs/train_bench_summary.csv
python $BENCH/scripts/summarize_infer_bench.py --bench-root $BENCH \
  --out $BENCH/logs/infer_bench_summary.csv
```

### 9.2 证据文件

| 文件 / 路径 | 内容 |
| --- | --- |
| `docs/reports/g05-2b-vs-08b-benchmark_2026-12-21.md` | 本报告 |
| `docs/reports/assets/g05-2b-vs-08b-benchmark_2026-12-21/` | loss / 训练 batch / 推理 batch / 成功率图表 |
| `configs/task/libero_g05_08b_ar_bs8_8bit_4090.yaml` | 0.8B 训练 YAML |
| 0.8B run `.../ar_08b_bs8_5000/.hydra/config.yaml` | 生效配置快照 |
| 0.8B run `logs/train_ar_08b_bs8_5000.log` / `_loss.png` / `_history.csv` | 训练日志与曲线 |
| 0.8B `ar_eval_step5000_t10/summary.json` / `server.log` | 400 集闭环结果 / AR 服务日志 |
| 2B `ar_eval_step5000_t10/summary.json` / `server.log` | 对照 400 集闭环结果 |
| Benchmark `logs/train_bench_summary.csv` / `logs/infer_bench_summary.csv` | batch 扫描汇总 |
| Benchmark `train/2b|08b/*.mem`、`infer/{2b,08b}/n*/server.log` | 原始显存采样与推理日志 |
| 0.8B / 2B 最终权重 | 见 §3 绝对路径与 sha256 |

### 9.3 参考链接

- [2B AR 微调与评测报告](g05-libero-ar-finetune_2026-12-20.md)
- [G05 模型结构分析](../architecture/g05_model_structure_2026-12-20.md)
- [G0.5 复现报告](../reproduction-report.md)
- [Qwen3.5-0.8B 权重目录](/mnt/shared/models/Qwen3.5-0.8B)
