---
title: "G0.5 AR vs FM 20k：DLC 全量 LIBERO / LIBERO-plus RoboScope 闭环评测与训练/推理速度对比报告"
date: 2026-12-22
status: final
author: orion
category: reports
doc_type: testing
tags: [G05, LIBERO, LIBERO-plus, AR, FM, DLC, RoboScope, closed-loop, speed]
---

# G0.5 AR vs FM 20k：DLC 全量 LIBERO / LIBERO-plus RoboScope 闭环评测与训练/推理速度对比报告

> **最终状态**：完成｜**生成时间**：2026-12-22  
> **一句话结论**：DLC 8×L20X 上使用 RoboScope 官方口径完成全量闭环评测。LIBERO（2,000 episodes/model）AR **95.80%**、FM **97.45%**（+1.65 pp，p=0.047）；LIBERO-plus（10,030 tasks/model）AR **71.36%**、FM **74.03%**（+2.67 pp，McNemar p=2.6×10⁻¹⁰）。纯服务端推理 FM 比 AR 快约 **1.8×**（batch 1/10 分别为 1.79×/1.83×）；但全量闭环中仿真与 reset 开销占主导，LIBERO-plus 端到端 FM 只比 AR 快约 **15.6%**（按 suite 评测墙钟累计）。  
> **最终权重**：AR `.../libero_g05_ar_20k_bs32_20261221/checkpoints/step_20000.pt`（sha256 `ea8823aa...`）；FM `.../libero_g05_fm_20k_bs32_20261221/checkpoints/step_20000.pt`（sha256 `ce95e508...`）。

## 1. 摘要

| 全量 RoboScope 评测 | AR | FM | Δ（FM−AR） | 配对 95% CI | 检验 |
|---|---:|---:|---:|---:|---|
| LIBERO 2,000 episodes/model | 1916/2000 = **95.80%** | 1949/2000 = **97.45%** | **+1.65 pp** | [+0.25, +3.35] pp | task paired t=2.05，p=0.047 |
| LIBERO-plus 10,030 tasks/model | 7157/10030 = **71.36%** | 7425/10030 = **74.03%** | **+2.67 pp** | [+1.84, +3.52] pp | McNemar p=2.6×10⁻¹⁰ |

- **LIBERO 全量**：4 suites × 10 tasks × 50 official initial states，两个模型各 2,000 episodes；FM 在 spatial（+3.0 pp）和 libero_10（+3.4 pp）提升最大，goal 打平，object 接近打平。
- **LIBERO-plus 全量**：4 suites 共 10,030 个扰动任务（每个任务 1 episode）；FM 总体领先 2.67 pp，且在 7 个 OOD 类别中的 6 个更高。**Camera Viewpoints 是唯一 AR 更好的类别**（56.35% vs 52.10%，FM −4.25 pp）。
- **OOD 最弱维度**：两个模型都是 Sensor Noise（41.79% / 47.28%）与 Camera Viewpoints（56.35% / 52.10%）；Light Conditions 与 Background Textures 最强（90.5%–97.1%）。
- **推理速度**：固定输入、同一 L20X、服务端计算 latency p50，batch 1 为 542.90 ms（AR）vs 302.55 ms（FM），AR/FM = **1.79×**；动态 batching 常用 batch 10 为 655.29 vs 357.48 ms，**1.83×**。实际全量 plus 评测中，FM 的 node throughput 为 357.3 steps/s vs AR 323.2 steps/s（+10.5%），四套 suite 评测墙钟累计少约 15.6%，因为环境仿真与 reset 占主导。
- **训练速度**：同配置 8×L20X、单卡 BS32（global batch 256）、20,000 步训练循环 AR 为 **0.916 steps/s / 1.092 s/step（6h03m57s）**，FM 为 **1.061 steps/s / 0.943 s/step（5h14m17s）**，FM 快约 **1.16×**；FM 峰值显存 92.36 GiB vs AR 65.50 GiB（8× flow samples）。
- **训练 loss**：AR CE loss 由 step 10 的 4.30 降至 step 20000 的 0.094；FM flow-matching loss 由 step 20 的 0.139 降至 0.00475（两者目标函数不同，绝对值不可直接比较）。曲线见 §5.4。
- **完整性**：两个 DLC 任务均 `Succeeded`、`failed=0`；RoboScope shard merge 校验全部通过，无缺失任务、无重复记录；10,030 个任务全部有 AR/FM 配对结果。

## 2. 实验设置与协议

### 2.1 权重与训练配方

两个权重均为 G0.5 2B `g05-base` 初始化、LIBERO 4 suites、20k steps、单卡 batch 32（8 卡 global batch 256）；推理代码统一到 `GalaxeaVLA_dlc @ e5171de8b5d212c7ea3565cd1730a8770eda15f9`。

| 项目 | AR-only | FM-only |
|---|---|---|
| 初始化 | `g05-base` | `g05-base` |
| 步数 / checkpoint | 20,000；保留 `step_10000.pt` / `step_20000.pt` | 同左 |
| 动作路径 | `discrete_action=true`, `continuous_action=false` | `discrete_action=false`, `continuous_action=true` |
| 动作头损失 | `fm.joint_training=false`, `fm_weight=0`, `ar.ce_weight=1` | `fm.joint_training=true`, `fm_weight=1.0`, `num_flow_samples=8`, `ar.ce_weight=0` |
| 最终权重 SHA256 | `ea8823aa861c35349371cb023f16d60ba4949cbab2454ab23a075cf207d25919` | `ce95e508b0aa345c541d8a662425a20095268c3b1d08c77c9806f5bbaa98538f` |
| 权重加载 | 946/946，Missing 0，Unexpected 0 | 同左 |

**可训练参数**：模型总参数 **2,860.03 M**（AR/FM 相同，已按绑定权重去重）。**实际获得梯度的参数**：AR-only **2,225.42 M**（不含未参与前向的 action_expert 634.61 M；其中 vision 331.42 M、VLM 1,889.75 M、proprio 4.26 M）；FM-only **2,809.70 M**（跳过 AR CE 后，最后一层 VLM 的 q/o/MLP 及部分 norm 共 50.34 M 无梯度）。若按 `requires_grad=True` / 优化器参数组口径，两者名义可训练参数均为 **2,860.03 M**；AR 的 action_expert 仍在优化器中但无梯度、不更新（`find_unused_parameters=true`）。口径核对：step_10000 optimizer state 覆盖 AR 623/945、FM 937/945 个参数张量。

> 训练 loss 分别为 AR CE 0.0873 与 FM loss 0.0055；目标函数不同，不可直接比较。本报告只比较闭环推理结果。

### 2.2 RoboScope 全量评测协议

| 项目 | LIBERO | LIBERO-plus |
|---|---|---|
| 评测框架 | RoboScope Kit 0.15.0，官方 `libero-v1` | RoboScope Kit 0.15.0，官方 `libero-plus-v1` |
| 任务集 / 规模 | 4 suites × 10 tasks；每任务 50 episodes；共 2,000/model | 4 suites，共 10,030 个扰动任务；每任务 1 episode；共 10,030/model |
| 指令来源 | 官方 LIBERO `Task.language` | 官方 LIBERO-plus 环境 `Task.language` |
| seed / settle steps | 7 / 10 | 7 / 10 |
| action representation | `libero.delta-eef-v1`；action chunk 10 | 同左 |
| 并发拓扑 | 每个模型 8 shards，每 shard 1 GPU、K=16 workers、G=1 policy replica | 同左 |
| 评估模式 | `--eval-mode fast`（`dynamic-batching`） | 同左 |
| 运行顺序 | 4 suites 串行，AR 后 FM；每 suite 8 shards 并行 | 同左 |
| DLC 资源 | 1 节点 8×L20X；任务 `dlc81c45ntrr4iwf`；Duration 7,598 s | 1 节点 8×L20X；任务 `dlc95ahorfv7qjtj`；Duration 14,361 s |

- 8 个 shard 各绑定一张 GPU，以 `--shard-index i --shard-count 8` 运行；合并前 RoboScope 校验分片数、任务覆盖、记录唯一性与计数一致性。
- `fast` 模式启用 RoboScope 自带的 action-request 合并动态 batching；G0.5 策略声明 `max_batch_size=10`、`coalesce_action_requests=true`、`supported_action_chunk_sizes=(10,)`。
- 为同机并行 shard，在 `roboscope_latest` 中增加 `ROBOSCOPE_BASE_PORT` 环境变量覆盖（16694 + 100×shard），仅影响服务端口，不改 benchmark 逻辑。
- LIBERO 官方 worker 使用 reset history 复现 native episode 起始分布；8 个 shard 各自构造历史，因此存在可观的 reset 回放开销，但也因此复现了官方初始状态语义。
- **指令口径提醒**：RoboScope LIBERO-plus 使用环境 `Task.language`（例如非语言扰动任务的指令会带 `table 1`、`view ... noise ...` 等任务名称后缀）；此前本地 700 集 VJEPA 审阅子集使用的是 canonical instruction（去掉这些后缀）。两种口径不可直接横比，类别级方向仍可对照。

### 2.3 DLC 环境

- 资源配额 `quota1p18mbugdq4`，cn-beijing；镜像 `zerith-registry-vpc.cn-beijing.cr.aliyuncs.com/data_model/starvla_train_orion:0819-flat`；PyTorchJob 1 Pod，8 GPU，184 CPU，1800 GiB memory/shared memory。
- 主环境 Python 3.10.16、torch 2.7.1+cu128；LIBERO-plus 使用独立 venv（Python 3.10.16）。
- 受控测速设备：NVIDIA L20X（单卡，torch 2.7.1+cu128）；观测快照 `speed_obs_goal_task0.npz` sha256 `e2a57a97...`。
- 任务状态：LIBERO `dlc81c45ntrr4iwf` 15:20:45 开始运行，17:13:42 结束；LIBERO-plus `dlc95ahorfv7qjtj` 15:20:45 开始运行，19:06:26 结束。两者中间都经历过约 12–13 分钟 DLC 排队。

## 3. LIBERO 全量结果

| Suite | AR | FM | Δ（FM−AR） | task-paired 95% CI |
|---|---:|---:|---:|---:|
| libero_goal | 478/500 (95.6%) | 478/500 (95.6%) | 0.0 pp | [−2.2, +2.2] pp |
| libero_spatial | 474/500 (94.8%) | 489/500 (97.8%) | +3.0 pp | [+0.6, +5.6] pp |
| libero_object | 496/500 (99.2%) | 497/500 (99.4%) | +0.2 pp | [−0.6, +1.0] pp |
| libero_10 | 468/500 (93.6%) | 485/500 (97.0%) | +3.4 pp | [−0.4, +9.0] pp |
| **Overall** | **1916/2000 = 95.80%** | **1949/2000 = 97.45%** | **+1.65 pp** | **[+0.25, +3.35] pp** |

![LIBERO full suite success](assets/libero-ar-vs-fm-20k-dlc-full_2026-12-22/libero_roboscope_suites.png)

- Wilson 95% CI：AR [94.83%, 96.59%]；FM [96.66%, 98.06%]。
- 40 个 task 配对：Δ=+1.65 pp，SE=0.80 pp，t=2.05，bootstrap 95% CI [+0.25, +3.35] pp，p=0.047；差异处于显著边缘。
- 两个模型各 40 个 task × 50 episodes 全部完成；`result.episodes=500`/suite，官方 task 行均 50 episodes；shard merge 校验通过。
- **协议对照**：同权重在 DLC 自写 harness（settle=20、动态 batch ≤10）的 2,000 episodes/model 为 AR 96.40% / FM 96.85%（Δ +0.45 pp）；RoboScope 官方协议（settle=10、fast）下 FM 优势扩大到 +1.65 pp。由于 settle steps 与 reset 历史实现不同，**两个协议的数字不可直接混用**；本报告以 RoboScope 全量为准。

## 4. LIBERO-plus 全量结果

### 4.1 总体与 suite

| Suite | AR | FM | Δ（FM−AR） | 95% CI（task paired） |
|---|---:|---:|---:|---:|
| libero_goal | 1797/2591 (69.36%) | 1824/2591 (70.40%) | +1.04 pp | [−0.58, +2.62] pp |
| libero_spatial | 1696/2402 (70.61%) | 1858/2402 (77.35%) | +6.74 pp | [+5.00, +8.53] pp |
| libero_object | 1980/2518 (78.63%) | 1972/2518 (78.32%) | −0.32 pp | [−1.87, +1.23] pp |
| libero_10 | 1684/2519 (66.85%) | 1771/2519 (70.31%) | +3.45 pp | [+1.83, +5.12] pp |
| **Overall** | **7157/10030 = 71.36%** | **7425/10030 = 74.03%** | **+2.67 pp** | **[+1.84, +3.52] pp** |

![LIBERO-plus full suite success](assets/libero-ar-vs-fm-20k-dlc-full_2026-12-22/libero_plus_roboscope_suites.png)

- Wilson 95% CI：AR [70.46%, 72.23%]；FM [73.16%, 74.88%]。
- 10,030 个 task 全配对：FM 单独成功 1,030 个、AR 单独成功 762 个；McNemar 精确双侧 p=2.6×10⁻¹⁰；task-level bootstrap 95% CI [+1.84, +3.52] pp，t=6.34。
- 每个 suite 的任务数与官方 manifest 完全一致（2402/2518/2591/2519），`selection` 为 full；无缺失任务、无重复 task id；所有 task 都有 AR/FM 结果。

### 4.2 按 OOD 类别

| OOD 类别 | n（AR/FM 相同） | AR | FM | Δ（FM−AR） | task paired 95% CI |
|---|---:|---:|---:|---:|---:|
| Background Textures | 1076 | 974/1076 = 90.52% | 1005/1076 = 93.40% | +2.88 pp | [+0.74, +5.11] pp |
| Camera Viewpoints | 1599 | 901/1599 = 56.35% | 833/1599 = 52.10% | **−4.25 pp** | [−6.63, −1.81] pp |
| Language Instructions | 1537 | 1128/1537 = 73.39% | 1182/1537 = 76.90% | +3.51 pp | [+1.43, +5.60] pp |
| Light Conditions | 1142 | 1066/1142 = 93.35% | 1109/1142 = 97.11% | +3.77 pp | [+2.01, +5.43] pp |
| Objects Layout | 1525 | 1207/1525 = 79.15% | 1242/1525 = 81.44% | +2.30 pp | [+0.39, +4.20] pp |
| Robot Initial States | 1550 | 1212/1550 = 78.19% | 1297/1550 = 83.68% | +5.48 pp | [+3.35, +7.68] pp |
| Sensor Noise | 1601 | 669/1601 = 41.79% | 757/1601 = 47.28% | +5.50 pp | [+3.12, +7.87] pp |

![LIBERO-plus category success](assets/libero-ar-vs-fm-20k-dlc-full_2026-12-22/libero_plus_roboscope_categories.png)

- FM 在 7 类中的 6 类更高，提升最大的是 Sensor Noise（+5.50 pp）、Robot Initial States（+5.48 pp）、Light Conditions（+3.77 pp）、Language Instructions（+3.51 pp）；Camera Viewpoints 是唯一 AR 更好的类别（AR +4.25 pp）。
- 类别差异未做多重比较校正；但样本量按类 1,076–1,601，95% CI 均不含 0，方向可用于后续 OOD 分析。
- 两个模型最薄弱维度一致：Sensor Noise（41.79% / 47.28%）与 Camera Viewpoints（56.35% / 52.10%）；Light Conditions / Background Textures 最强（90.5%–97.1%）。
- 与本地 700 集 VJEPA 子集相比，全量总体低约 1.6–2.0 pp（AR 73.3%→71.36%，FM 75.6%→74.03%），但 FM 相对 AR 的优势方向一致（子集 +2.3 pp，全量 +2.67 pp）。绝对差异同时包含任务全集难度构成与 `Task.language` 指令口径差异。

### 4.3 全量类别与子集类别对照

| 类别 | 本地 700 AR | 本地 700 FM | 全量 AR | 全量 FM |
|---|---:|---:|---:|---:|
| Background Textures | 94.0% | 91.0% | 90.52% | 93.40% |
| Camera Viewpoints | 60.0% | 56.0% | 56.35% | 52.10% |
| Language Instructions | 69.0% | 79.0% | 73.39% | 76.90% |
| Light Conditions | 94.0% | 98.0% | 93.35% | 97.11% |
| Objects Layout | 82.0% | 84.0% | 79.15% | 81.44% |
| Robot Initial States | 76.0% | 82.0% | 78.19% | 83.68% |
| Sensor Noise | 38.0% | 39.0% | 41.79% | 47.28% |

> 子集使用 canonical instruction，且每类 100 个分层抽样任务；全量使用全部 10,030 个任务与 RoboScope 默认 `Task.language`，因此该表仅用于方向性对照，不作为同一协议的复现。

## 5. 训练与推理：速度与 loss

### 5.1 服务端纯计算延迟（L20X，固定输入）

固定 LIBERO goal task0 的同一份 observation（`speed_obs_goal_task0.npz`，sha256 `e2a57a97...`），同卡、同一 `PolicyInferencer`，每档 5 次 warmup + 30 次 trial；表内为含 preprocess/infer/postprocess 的 wall time p50，不含环境仿真、网络与 policy bridge 开销。

| Batch | AR p50 (ms) | FM p50 (ms) | AR/FM | Bootstrap 95% CI ratio | AR req/s | FM req/s |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 542.90 | 302.55 | **1.794** | [1.710, 1.816] | 1.84 | 3.31 |
| 2 | 561.36 | 309.71 | 1.813 | [1.785, 1.840] | 3.56 | 6.46 |
| 4 | 578.91 | 315.49 | 1.835 | [1.782, 1.861] | 6.91 | 12.68 |
| 8 | 633.59 | 335.37 | 1.889 | [1.850, 1.915] | 12.63 | 23.85 |
| 10 | 655.29 | 357.48 | **1.833** | [1.796, 1.863] | 15.26 | 27.97 |
| 16 | 717.25 | 384.51 | 1.865 | [1.836, 1.885] | 22.31 | 41.61 |
| 32 | 929.98 | 539.86 | 1.723 | [1.703, 1.766] | 34.41 | 59.27 |

![L20X latency and throughput](assets/libero-ar-vs-fm-20k-dlc-full_2026-12-22/speed_latency_throughput.png)

- **结论**：FM 的流匹配单次前向一次生成整个 action chunk；AR 需要逐 token 自回归解码动作与夹爪 token，因此单次服务端计算 AR 比 FM 慢约 **1.8×**。
- 该结果与历史 4090 对比（AR/FM≈1.9×）和 5k checkpoint 对比（1.74×）方向一致；L20X 上绝对值更快，比例接近。
- 该测速不含环境仿真和 policy bridge 的网络/序列化开销；后者在全量闭环中会占明显比例。

### 5.2 真实 RoboScope 全量吞吐

下表使用每个 shard 的 `metrics.evaluation_s`（不含策略加载）与 `result.total_steps`；`suite 墙钟累计` 是把每个 suite 内最慢 shard 的 `evaluation_s` 按运行顺序相加（4 suites 串行），更接近实际评测窗口。

| Benchmark | Model | Node steps/s | Per-GPU steps/s | 4-suite 评测墙钟累计 (s) | policy wait 占比范围 |
|---|---:|---:|---:|---:|---:|
| LIBERO | AR | 107.1 | 13.9 | 3,070 | 0.77 – 0.87 |
| LIBERO | FM | 103.8 | 13.5 | 3,013 | 0.61 – 0.74 |
| LIBERO-plus | AR | 323.2 | 43.0 | 6,703 | 0.59 – 0.62 |
| LIBERO-plus | FM | 357.3 | 48.2 | 5,799 | 0.39 – 0.43 |

- **LIBERO**：评测墙钟累计 AR 3,070 s vs FM 3,013 s（FM 约少 1.9%）；policy wait 占比 FM 明显更低（0.61–0.74 vs 0.77–0.87），但 reset history 回放与仿真主导总时长，且两个模型成功路径的步数不同（AR 328,809 步，FM 312,790 步），因此 node steps/s 不能单独当作推理速度。整体上，LIBERO 的端到端墙钟差异很小。
- **LIBERO-plus**：FM 的 node throughput 为 357.3 steps/s vs AR 323.2（**+10.5%**）；四套 suite 墙钟累计 5,799 s vs 6,703 s（FM 约快 **15.6%**）；FM 的 policy wait 占比 0.39–0.43，显著低于 AR 的 0.59–0.62。
- **为什么 plus 的端到端加速比（约 1.1–1.16×）小于纯服务端（1.8×）**：全量 plus 中 policy wait 占比 40%–62%，剩余时间是 MuJoCo/robosuite 仿真、EGL 渲染、图像处理、reset 与进程间传输。纯推理 1.8× 的优势只有在 policy 占主导时才会等比例转化为端到端加速。
- 策略加载：每个 suite 的 8 个 shard 并行加载，单 shard 均值约 43–85 s（并发加载时更慢）；实际完整任务 Duration 分别为 LIBERO 7,598 s（2h06m）与 LIBERO-plus 14,361 s（3h59m），其中包含约 12–13 分钟 DLC 排队、环境解包、策略加载、评测与合并。

### 5.3 训练阶段速度（20k, DLC 8×L20X）

训练日志来自两个 20k DLC run 的 `logs/train_console.log`（最终 tqdm 行）与 `train.log`（首末时间戳）；自动训练报告里的 wandb summary 吞吐字段为 N/A，因此这里直接按日志重算。

| 指标 | AR | FM | FM vs AR |
|---|---:|---:|---:|
| 训练硬件 / 并行 | 8×L20X, DDP；batch 32/GPU，global 256 | 同左 | — |
| 训练循环耗时（20k steps） | 21,837 s = 6h03m57s | 18,857 s = 5h14m17s | FM 少 49m40s（−13.6%） |
| 平均步时 | 1.092 s/step | 0.943 s/step | AR/FM = 1.158× |
| 训练步吞吐 | 0.916 steps/s | 1.061 steps/s | FM ×1.158 |
| 样本吞吐（global batch 256） | 234.5 samples/s | 271.5 samples/s | FM ×1.158 |
| 峰值显存（allocated / reserved） | 65.50 / 65.81 GiB | 92.36 / 92.58 GiB | FM allocated +41% |
| 进程总墙钟（含启动/最终存档） | 6h05m54s | 5h16m35s | FM 少 49m19s |

- 训练循环耗时取自最终 tqdm 的 elapsed；包含中途 step 10,000 的存档，不含进程启动和最终 step 20,000 的存档。AR 与 FM 使用相同训练数据、相同单卡 batch 32 与 8 卡 DDP 配置。
- **训练速度和推理速度方向一致**：FM 的 step 时间比 AR 短约 14%，但 FM 因 `num_flow_samples=8` 的 8 倍 flow batch 带来更高显存占用（92.36 GiB vs 65.50 GiB）。这是训练阶段的速度/显存 trade-off，不能与前述推理速度直接等同。

### 5.4 训练 loss 曲线（AR / FM）

数据取自两个 20k run 的 SwanLab 本地备份（每 10 个训练 step 记录一次 `ce_loss` / `fm_loss`）。图中浅色线为原始 batch loss，深色线为 500-step 窗口（50 个记录点）的滚动均值。

![Training loss curves](assets/libero-ar-vs-fm-20k-dlc-full_2026-12-22/training_loss_curves.png)

- AR CE loss：step 10 为 4.30，step 20000 原始值为 0.0938；FM flow-matching loss：step 20 为 0.139，step 20000 原始值为 0.00475。两条曲线均平稳下降，20k 步内未出现发散。
- AR 与 FM 的 loss 目标函数不同（token CE vs flow-matching MSE），y 轴量级和下降速度不可直接比较；这里只展示各自训练收敛过程。训练日志 tqdm 的末步值（0.0873 / 0.0055）与 SwanLab 最后记录（0.0938 / 0.00475）存在小差异，来自最后 batch 噪声与记录步不同。
- 原始数据：`ART/training_loss_curves.csv`；SwanLab backup：AR `.../swanlab/run-20261221_194555-w5sakzdzloq6ezg7ie2t3/backup.swanlab`，FM `.../swanlab/run-20261221_205947-12qs0wqbausmquituo4uo/backup.swanlab`。

## 6. 与已有结果的对照

| 协议 | LIBERO AR | LIBERO FM | Δ（FM−AR） |
|---|---:|---:|---:|
| 本地 4090 clean 400 集（10 trials/task，settle 20） | 95.5% | 97.0% | +1.5 pp |
| DLC 自写 harness 全量 2,000 集（settle 20） | 96.40% | 96.85% | +0.45 pp |
| **DLC RoboScope 全量 2,000 集（settle 10，fast）** | **95.80%** | **97.45%** | **+1.65 pp** |

| 协议 | LIBERO-plus AR | LIBERO-plus FM | Δ（FM−AR） |
|---|---:|---:|---:|
| 本地 4090 VJEPA 700 集子集（canonical instruction） | 73.3% | 75.6% | +2.3 pp |
| **DLC RoboScope 全量 10,030 任务（Task.language，fast）** | **71.36%** | **74.03%** | **+2.67 pp** |

- 三个协议下 FM 都更高，但差异幅度从 +0.45 pp 到 +2.67 pp 不等，不能把这些差异当成单一“模型能力”的精确估计；协议、指令口径、settle steps 与 FM 采样随机性都会影响绝对值和差值。
- 唯一的官方全量口径是本报告的 RoboScope 结果；本地 400/700 与自定义 DLC 2,000 集结果只作为对照。

## 7. 复现与证据

### 7.1 复现入口

代码根目录（DLC 挂载只读）：`/mnt/shared/code/alex/GalaxeaVLA_eval`

```bash
# 两个 RoboScope 全量任务，各挂 1 节点 8×L20X
bash /mnt/shared/code/alex/GalaxeaVLA_eval/eval_dlc/run_roboscope_libero_job.sh
bash /mnt/shared/code/alex/GalaxeaVLA_eval/eval_dlc/run_roboscope_plus_job.sh

# 结果校验、配对统计、图表
python3 eval_dlc/analyze_roboscope.py --art "$ART" --benchmark libero
python3 eval_dlc/analyze_roboscope.py --art "$ART" --benchmark libero_plus
python3 eval_dlc/analyze_roboscope_stats.py --art "$ART" --benchmark libero --bootstrap 10000
python3 eval_dlc/analyze_roboscope_stats.py --art "$ART" --benchmark libero_plus --bootstrap 10000
python3 eval_dlc/analyze_roboscope_speed.py --art "$ART" --benchmark libero
python3 eval_dlc/analyze_roboscope_speed.py --art "$ART" --benchmark libero_plus
```

- 每个任务的具体请求 JSON、提交记录与监控日志在 `ART/submissions/roboscope_{libero,plus}_request.json`、`*_submit.txt`、`monitor.log`。
- `roboscope_g05_policy.py` 负责把 RoboScope observation 映射到 G0.5 原始输入（CHW 图像、`right_ee_pose` = eef pos + axis-angle、`right_gripper`、`language.instruction`），返回值转为 7-D `ActionChunk`；action_steps=10，max_batch=10，coalesce=true。
- `ROBOSCOPE_BASE_PORT` 补齐 shard 端口隔离；`roboscope_g05_policy.sh` 固定使用主 venv 与 staged kit；`run_roboscope_*.sh` 负责 8×GPU shard 启动、合并与失败记录。

### 7.2 证据路径

| 产物 | 路径 |
|---|---|
| LIBERO 原始输出 | `/mnt/data/GraspVLA-playground/smoke/GalaxeaVLA__dlc_eval_full__20261222/roboscope/libero/{ar,fm}/<suite>/{shard0..7,merged}/` |
| LIBERO-plus 原始输出 | `.../roboscope/libero_plus/{ar,fm}/<suite>/{shard0..7,merged}/` |
| 全量校验/汇总 | `ART/roboscope_libero_analysis.json`、`ART/roboscope_libero_plus_analysis.json` |
| 配对统计与类别 | `ART/roboscope_libero_stats.json`、`ART/roboscope_libero_plus_stats.json` |
| 端到端吞吐 | `ART/roboscope_libero_speed.json`、`ART/roboscope_libero_plus_speed.json` |
| 任务明细 CSV | `ART/libero_full_tasks_roboscope.csv`、`ART/libero_plus_tasks_roboscope.csv` |
| 运行溯源总表 | `ART/roboscope_run_summary.json` |
| 受控测速 | `ART/speed/{ar,fm}/{trials.csv,summary.json,bench.log}`、`ART/speed_analysis.json` |
| 训练速度原始日志 | AR：`.../GalaxeaVLA__dlc_ar_8xh200/libero_g05_ar_20k_dlc_8xh200_bs32/libero_g05_ar_20k_bs32_20261221/{train.log,logs/train_console.log}`；FM：`.../GalaxeaVLA__dlc_fm_8xh200/libero_g05_fm_20k_dlc_8xh200_bs32/libero_g05_fm_20k_bs32_20261221/{train.log,logs/train_console.log}` |
| 训练 loss 数据 / 曲线 | `ART/training_loss_curves.csv`；`docs/reports/assets/libero-ar-vs-fm-20k-dlc-full_2026-12-22/training_loss_curves.png`；SwanLab backup 见 §5.4 |
| 本地子集对照 | `/mnt/shared/smoke/GalaxeaVLA__libero_eval_ar_vs_fm_20k__20261222/` |
| 历史报告 | `docs/reports/libero-ar-vs-fm-20k-ood_2026-12-22.md` |

## 8. 限制与说明

- **fast 模式与 FM 随机性**：`fast` 启用动态 batching 会改变 action request 合并顺序；FM flow-matching 采样使用进程内 RNG，批次顺序可能造成 FM 结果与 strict 模式或重复运行之间存在小差异。本报告所有全量数字在同一 fast 口径下比较，未做多 seed 重复。
- **指令口径**：RoboScope 默认使用环境 `Task.language`（含扰动任务后缀）；本地 700 用 canonical instruction。两者差异不能当作纯 OOD 效应；若要与本地 VJEPA 协议对齐，需要在 RoboScope 侧增加 canonical instruction 适配。
- **LIBERO reset history**：官方 worker 为复现 native episode 起始状态按序回放 reset；本报告 8 个 shard 各自维护 reset history，导致每个 suite 有额外 reset 开销，这是 LIBERO 端到端速度远低于纯推理、以及 AR/FM 墙钟差异较小的主要原因。
- **worker 重试**：首个 suite 出现少量 worker 首次请求超时并被 RoboScope 自动重启/重排（事件日志已记录），最终所有 shard 均完成、合并记录完整；这不是成功率差异的来源。
- **多重比较**：类别级 95% CI 未做多重比较校正；共 7 个类别、样本量超过 10,000 tasks，方向性信号较强，但正式结论仍建议对类别做校正确认。
- **DLC 排队**：两个任务的 Duration 包含约 12–13 分钟 DLC 排队时间；它们在同一时段并行运行，均使用 1 个 8×L20X 节点。
- 本报告只评测 step_20000 单权重；权重路径与哈希见 §2.1。

## 9. 结论与建议

1. **FM 在两个全量口径都更好，且 LIBERO-plus 的差异在 10,030 个任务上统计显著**：LIBERO +1.65 pp（p=0.047，边缘显著）；LIBERO-plus +2.67 pp（McNemar p=2.6×10⁻¹⁰）。
2. **FM 的优势集中在 Language Instructions、Robot Initial States、Sensor Noise、Light Conditions 和 Background Textures**；Camera Viewpoints 是唯一 AR 更高的类别（AR +4.25 pp），是 FM 的明确短板。
3. **推理速度**：纯服务端 FM 比 AR 快约 1.8×（batch 1/10 为 1.79×/1.83×）；但全量 plus 中环境仿真/reset 占主导，端到端 FM 的优势只有约 10.5% node throughput / 15.6% suite wall time。若要进一步加速评测，应优先优化环境侧（共享 reset history、减少 shard 重复回放、渲染开销），而不是只优化 policy 推理。
4. **训练速度**：相同 8×L20X、单卡 BS32 下，FM 的训练步时更短（0.943 vs 1.092 s/step，20k 步约 5h14m vs 6h04m，快约 16%），但峰值显存更高（92.36 vs 65.50 GiB）。训练与推理两个阶段的方向一致：FM 更快，但 FM 用显存换吞吐。
5. **OOD 风险仍然是 Sensor Noise 和 Camera Viewpoints**：两者都只有 42%–56%。若部署场景包含相机视角变化，AR 当前更值得作为基线，FM 需要针对 Camera Viewpoints 做数据增广或微调。
6. **建议后续复跑**：固定 FM 采样种子并做多 seed 重复；增加 canonical instruction 的 RoboScope 适配以与 VJEPA 协议对齐；对 7 个类别做多重比较校正；将 reset history 在 8 个 shard 间共享以缩短 LIBERO 评测时间。
