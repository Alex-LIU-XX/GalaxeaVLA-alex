---
title: "G05 LIBERO AR-only 与 FM-only 推理速度对比"
category: reports
doc_type: optimization
date: 2026-12-21
status: final
author: "AI agent"
tags: [G05, LIBERO, AR, FM, inference-latency, benchmark]
related:
  commits: [89f2322]
  paths:
    - configs/task/libero_g05_ar_bs8_8bit_4090.yaml
    - scripts/serve_policy_batched.py
    - src/g05/models/g05/inferencer.py
supersedes: null
superseded_by: null
---

# G05 LIBERO AR-only 与 FM-only 推理速度对比

> **一句话结论**：在单卡 RTX 4090、bf16 autocast、未启用 `torch.compile`、batch=1、固定 LIBERO `libero_goal` task0 输入下，本地 AR-only 5k 微调权重的服务端计算 p50 为 **453.5 ms**（n=30），官方 FM-only LIBERO 权重为 **261.3 ms**（n=30）；AR 的 p50 是 FM 的 **1.735 倍**（95% CI **1.713–1.763**，即高 73.5%）。差异的绝大部分落在动作生成阶段，而不是 VLM prefill。两臂的 checkpoint、训练配方和 action_dim 不同，因此这是**部署对比**，不能单独归因于 AR/FM 算法。

**目录**

- [1. 摘要](#1-摘要)
- [2. 元信息](#2-元信息)
- [3. 背景与目标](#3-背景与目标)
- [4. 方法与过程](#4-方法与过程)
- [5. 结果](#5-结果)
- [6. 结论](#6-结论)
- [7. 问题、风险与未覆盖项](#7-问题风险与未覆盖项)
- [8. 后续工作](#8-后续工作)
- [9. 附录](#9-附录)

## 1. 摘要

- **主结果**：batch=1 时，AR 的 p50 为 453.5 ms、p95 为 475.0 ms；FM 的 p50 为 261.3 ms、p95 为 289.1 ms。AR/FM 的 p50 比为 1.735（95% CI 1.713–1.763），p50 绝对差为 +192.2 ms（95% CI +186.8–197.0）；两组各 n=30。
- **吞吐**：batch=1 时 AR 为 2.20 req/s，FM 为 3.79 req/s（AR 为 FM 的 58.1%）；batch=32 时 AR 为 29.97 req/s，FM 为 45.59 req/s（AR 为 FM 的 65.7%）。
- **差异位置**：batch=1 时两者的 VLM prefill 几乎相同（AR 51.9 ms，FM 52.1 ms），差异集中在动作阶段：AR 392.5 ms，FM 199.0 ms，差 193.5 ms，即总差 192.2 ms 的绝大部分。该输入上 AR 生成 19 个 token（18 个动作 code + 1 个 stop），FM 走 10 个 Euler step。
- **规模效应**：AR/FM 的 p50 比在 batch=4 达到峰值 1.870，随后因 prefill 占比上升、AR 动作阶段摊薄而在 batch=32 降到 1.523；在所有被测 batch 上 AR 都更慢。
- **边界与归因**：这是“本地 AR-only 微调权重 vs 官方 FM-only 权重”的部署对比。两臂的 checkpoint、训练数据、动作头和 action_dim（27 vs 20）不同，不能把 1.735× 全部写成纯算法效应。WebSocket 端到端口径下 p50 为 489.0 ms vs 312.9 ms（1.563×），排序不变，但包含传输和服务端 INFO 日志开销。

## 2. 元信息

| 项目 | 值 |
| --- | --- |
| 代码版本 | `89f2322`（`docs (readme): cite G0.5 arXiv paper`，dirty=true）；工作树 diff SHA-256 `837b4592a1e8de8a…`，manifest 记录 39 个 dirty/untracked 条目 |
| 环境 | Python 3.10.16 / torch 2.7.1+cu128 / CUDA 12.8 / transformers 4.57.1 / flash-attn 2.8.0.post2 |
| 硬件 | 1× NVIDIA GeForce RTX 4090，46,068 MiB，驱动 595.104.02，功耗上限 450 W；16 vCPU / 117 GiB RAM |
| 数据/输入 | LIBERO `libero_goal` task0，任务 `open the middle drawer of the cabinet`；固定观测快照 2×256×256、1 帧、右侧 7D state；190,189 bytes，SHA-256 `5a524be49acb…` |
| 日期 | 2026-12-21 |
| 总耗时 | 数据采集约 16 min（10:22–10:38，含加载、pilot、正式扫描、sentinel 和 WS 交叉验证） |
| 复跑入口 | 见 §4.4；原始脚本与日志在 `/mnt/shared/smoke/GalaxeaVLA__g05_ar_vs_fm_inference_speed__20261221/` |
| 方法规范 | `agent-skills/comparison-experiment`：charter → manifest → 预热/正式测量 → bootstrap → 报告 |

## 3. 背景与目标

1. **问题 1**：在 LIBERO 固定输入、单卡 4090、bf16、无编译、batch=1 下，本地 AR-only 5k 微调权重与官方 FM-only LIBERO 权重的推理延迟差多少？  
   **验收标准**：给出 p50、p95、n、AR/FM 比值和 95% CI；无 OOM、无异常；有可复核的原始 trial。
2. **问题 2**：差异随 batch 如何变化？  
   **验收标准**：batch 1/2/4/8/16/32 的 p50、吞吐和比值齐全；标出峰值与反转点（如有）。
3. **问题 3**：差异落在哪个阶段？  
   **验收标准**：预处理、VLM prefill、动作阶段、后处理的可比分解；能给出与总差对应的量级。
4. **问题 4（边界）**：这是部署对比还是机制对比？  
   **验收标准**：列出混杂矩阵，不把不同 checkpoint 的差异强行归因于单一动作头，并给出实际 WebSocket 边界的交叉检查。

本报告只回答**推理速度**，不比较任务成功率、动作精度或策略质量。

## 4. 方法与过程

### 4.1 实验臂

| 臂 | 权重/实现 | 配置/动作头 | 训练来源 | 备注 |
| --- | --- | --- | --- | --- |
| A（AR） | `/mnt/shared/smoke/GalaxeaVLA__libero_ar__20261220-160939__bs1-8bit-ar/checkpoints/libero_g05_ar_bs8_8bit_4090/ar_bs8_5000/checkpoints/step_5000.pt` | `discrete_action=true`，`continuous_action=false`，`predict_cot=false`，`action_dim=27`，`obs_size=1` | `g05-base` → LIBERO 5,000 步 AR-only 微调 | 11,440,526,683 bytes；SHA-256 `542747e8a871…60ec6` |
| B（FM） | `/mnt/shared/models/G05/g05-libero/model.pt`（`checkpoints/g05-libero/model.pt`） | `discrete_action=false`，`continuous_action=true`，`predict_cot=false`，`action_dim=20`，`obs_size=1`，10 个 Euler step | 官方 `g05-libero` | 11,440,381,065 bytes；SHA-256 `432f225c7647…e795` |

两臂均使用 2 相机、256×256 输入、32 步动作 chunk、bf16 autocast、无 `torch.compile`；模型加载各约 29.3 s，加载时间不计入正式延迟。

### 4.2 控制项与混杂矩阵

| 因素 | AR | FM | 相同？ | 对结论的影响 |
| --- | --- | --- | --- | --- |
| 权重/训练 | 本地 5k AR 微调 | 官方 LIBERO FM | **否** | 关键混杂；只能做部署对比 |
| 动作头 | AR-only | FM-only | **否** | 待比较的技术差异 |
| action_dim | 27（LIBERO 仅右侧部位 active） | 20 | **否** | 输出维度/后处理不同，是部署配置的一部分 |
| 输入 | 同一固定快照，2×256×256，1 帧 | 同左 | 是 | 两配置 shape 一致 |
| 代码/工作树 | 同一 `89f2322` + 同一 dirty diff | 同左 | 是 | 同一测量脚本、同一进程配置 |
| 精度/编译 | bf16 autocast，`model_weights_to_bf16=false`，compile off | 同左 | 是 | 不覆盖编译加速场景 |
| batch/缓存 | 显式 batch，1–32；每次请求重算，不启用 chunk 缓存 | 同左 | 是 | 不覆盖 chunk 缓存命中场景 |
| 硬件/独占 | 单卡 4090，空闲启动 | 同左 | 是 | 无其他 GPU 计算进程 |
| seed | 0 | 0 | 是 | FM 采样噪声固定 |

**对比类型**：部署对比（as-is）。机制层面的“AR 头 vs FM 头”需要同权重、同输出维度、只切换一个开关的实验；本报告不做该归因。后续同权重对照已完成，见 [G05-base 同权重 AR/FM 单开关对照](g05-base-ar-vs-fm-controlled_2026-12-21.md)。

### 4.3 测量协议

- **主指标**：batch 请求的 `wall_ms`，以及 `amortized_per_request_ms = wall_ms / batch`；batch=1 的 p50 为主，p95 为次指标。
- **计时边界**：服务端计算 = `build_obs_dict` + processor 预处理 + 模型前向/解码 + 后处理；**不含** WebSocket 传输、动态 batcher 排队、LIBERO 环境步进、模型加载。
- **batch 梯度**：1, 2, 4, 8, 16, 32。
- **预热/正式**：每个 batch 5 次 warm-up，随后 30 次正式 trial；正式 trial 全部保留，无剔除。
- **顺序**：AR 与 FM 分别在独立进程中顺序运行；两臂使用同一固定输入，不是同一时刻的 ABBA 配对。因此统计上采用**独立组 bootstrap**，不按 trial 序号硬配对。
- **漂移检查**：正式扫描后各重跑一次 batch=1 sentinel（各 30 trials）。
- **分析**：`paired_bootstrap.py`（独立组，10,000 次重采样，seed=0，95% 百分位 CI），AR/FM 为 `median(AR) / median(FM)`。

### 4.4 复跑命令

工作目录：`/root/workspace/GalaxeaVLA`。以下变量在同一个 shell 中定义：

```bash
export BENCH=/mnt/shared/smoke/GalaxeaVLA__g05_ar_vs_fm_inference_speed__20261221
export AR_CKPT=/mnt/shared/smoke/GalaxeaVLA__libero_ar__20261220-160939__bs1-8bit-ar/checkpoints/libero_g05_ar_bs8_8bit_4090/ar_bs8_5000/checkpoints/step_5000.pt
export FM_CKPT=checkpoints/g05-libero/model.pt
export OBS=$BENCH/data/libero_goal_task0.npz

# AR: 5,000-step AR-only LIBERO checkpoint
.venv/bin/python "$BENCH/scripts/bench_inference.py" \
  --tag ar --ckpt_path "$AR_CKPT" \
  --task_config configs/task/libero_g05_ar_bs8_8bit_4090.yaml \
  --obs "$OBS" --batches 1,2,4,8,16,32 --warmup 5 --trials 30 \
  --out_dir "$BENCH/results" \
  --trial_csv "$BENCH/results/ar_trials.csv" \
  --summary_json "$BENCH/results/ar_summary.json"

# FM: official g05-libero FM-only checkpoint
.venv/bin/python "$BENCH/scripts/bench_inference.py" \
  --tag fm --ckpt_path "$FM_CKPT" \
  --obs "$OBS" --batches 1,2,4,8,16,32 --warmup 5 --trials 30 \
  --out_dir "$BENCH/results" \
  --trial_csv "$BENCH/results/fm_trials.csv" \
  --summary_json "$BENCH/results/fm_summary.json"
```

独立组 bootstrap：

```bash
python3 /root/workspace/agent-skills/comparison-experiment/scripts/paired_bootstrap.py \
  --csv "$BENCH/results/latency_b1.csv" --baseline FM --candidate AR \
  --metric latency_ms --direction lower --resamples 10000 --json \
  > "$BENCH/results/effect_b1.json"
```

## 5. 结果

### 5.1 batch=1 主结果

| 指标（batch=1） | FM | AR | AR/FM 或差值 | 95% CI | n |
| --- | --- | --- | --- | --- | --- |
| 服务端计算 p50 | 261.3 ms | 453.5 ms | **1.735×**（+192.2 ms） | 比值 1.713–1.763；差值 186.8–197.0 | 30 / 30 |
| 服务端计算 p95 | 289.1 ms | 475.0 ms | 1.643×（+185.9 ms） | — | 30 / 30 |
| 吞吐 | 3.79 req/s | 2.20 req/s | **0.581×**（FM/AR = 1.72×） | — | 30 / 30 |

- 在 batch=1 下，AR 的 p50 比 FM 高 **73.5%**，吞吐只有 FM 的 **58.1%**。
- 两臂独立组 bootstrap 的 p50 比值 CI 为 1.713–1.763，完全不跨 1。
- p95 的样本量为 30；p95 的比值只作点估计，不声称尾部分布的精确置信区间。

### 5.2 batch 规模效应

| batch | FM p50（p95） | AR p50（p95） | AR/FM p50 [95% CI] | FM 吞吐 | AR 吞吐 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 261.3（289.1） | 453.5（475.0） | 1.735 [1.713, 1.763] | 3.79 | 2.20 |
| 2 | 263.2（291.4） | 478.4（520.2） | 1.817 [1.789, 1.844] | 7.48 | 4.12 |
| 4 | 270.4（289.0） | 505.5（546.6） | 1.870 [1.851, 1.893] | 14.64 | 7.81 |
| 8 | 325.4（366.8） | 577.8（614.0） | 1.776 [1.752, 1.793] | 24.25 | 13.74 |
| 16 | 435.9（453.7） | 738.2（803.2） | 1.694 [1.663, 1.709] | 36.42 | 21.45 |
| 32 | 697.1（728.1） | 1061.8（1108.7） | 1.523 [1.507, 1.541] | 45.59 | 29.97 |

- 每个 batch 每组 n=30；单位为 ms（延迟）和 req/s（吞吐）。比值 CI 为独立组 bootstrap 95% CI。
- AR/FM 比值在 batch=4 最高（1.870），之后下降；batch=32 时降到 1.523。这与 prefill 占比上升、AR 动作阶段在更大 batch 下被摊薄一致。
- 所有被测 batch 上 AR 都更慢；没有出现在某个 batch 上反超的交叉点。
- 峰值 PyTorch 显存：batch=1 为 AR 15,338.7 MiB / FM 15,265.4 MiB；batch=32 为 AR 16,515.1 MiB / FM 16,501.8 MiB。两臂在 32 均未 OOM。

![图 1：AR 与 FM 的 batch 规模效应。左图为 batch 级延迟（实线 median，虚线 p95），右图为吞吐；两臂均为 n=30。](assets/g05-ar-vs-fm-inference-speed_2026-12-21/latency_scaling.png)

### 5.3 阶段分解（batch=1）

| 阶段（中位数） | FM | AR | AR − FM |
| --- | ---: | ---: | ---: |
| 预处理（processor） | 3.2 ms | 3.2 ms | 0.0 ms |
| VLM prefill | 52.1 ms | 51.9 ms | −0.2 ms |
| 动作阶段（含动作 token 后处理） | 199.0 ms | 392.5 ms | **+193.5 ms** |
| 输出后处理 | 0.3 ms | 0.3 ms | 0.0 ms |
| 请求 wall p50 | 261.3 ms | 453.5 ms | +192.2 ms |

- 各阶段取各自中位数；`build_obs` 另约 0.1 ms，未在表中单列。阶段中位数之和与 wall p50 的差来自分布的非加性/调度开销，不能把表中各行相加当作精确分解。
- AR 的模型侧 `ar_decode_ms` 为 388.1 ms，动作阶段合计 392.5 ms，其中约 4.4 ms 为动作 token 的 processor 侧解码。FM 的 `fm_action_ms` 为 198.9 ms，动作阶段合计 199.0 ms。
- 本输入上 AR 生成 19 个 token（18 个动作 code + 1 个停止 token）；FM 为 10 个 Euler step。按步数摊分，AR 约 20.4 ms/生成 token，FM 约 19.9 ms/step，单步成本接近；AR 用更长的串行步数（19 vs 10）换来了约 1.95× 的模型侧动作解码成本。
- 同一个差异在总请求上只有 1.735×，是因为 VLM prefill（约 52 ms）和预处理等公共成本没有随动作头翻倍。
- batch=32 时，AR 的动作阶段为 533.7 ms，其中模型 `ar_decode_ms` 428.4 ms、processor 侧约 105.3 ms；FM 动作阶段为 187.9 ms。大 batch 下 AR 的 processor 侧动作 token 解码成为额外成本，预填充则与 FM 接近（405.5 vs 398.9 ms）。

![图 2：batch=1 的阶段中位数。VLM prefill 两臂接近，动作阶段 AR 为 392.5 ms、FM 为 199.0 ms。](assets/g05-ar-vs-fm-inference-speed_2026-12-21/stage_breakdown_b1.png)

### 5.4 测量边界交叉验证

| 边界 | AR p50 | FM p50 | AR/FM |
| --- | ---: | ---: | ---: |
| 服务端计算（本报告主口径，脚本直调） | 453.5 ms | 261.3 ms | 1.735 |
| `serve_policy_batched` 日志 `infer`（batch=1，30 trials） | 456.6 ms | 282.2 ms | 1.618 |
| WebSocket 客户端端到端（batch=1，30 trials） | 489.0 ms | 312.9 ms | 1.563 |

- 三次测量排序一致；绝对值和比值随边界变化。主口径去掉了 WebSocket、动态 batcher 和服务端每请求日志；`serve_policy_batched` 的 `infer` 包含服务端构造 obs、线程包装和日志中的 `infer` 字段计算。
- AR 在服务端会为每个请求打印 `Dropped absent action keys` WARNING 和完整 `Batch timing` breakdown；FM 没有这条 WARNING。端到端比值低于主口径，部分来自这些服务端日志/包装成本，不能解释为 AR 算法本身变快。
- 若目标是**模型/算法机制**，看主口径；若目标是**当前部署的端到端 SLA**，看 WebSocket 口径。两者不能混用。

### 5.5 漂移与运行完整性

- AR batch=1 sentinel：452.3 ms vs 正式 453.5 ms（−0.3%）。
- FM batch=1 sentinel：257.0 ms vs 正式 261.3 ms（−1.6%）。
- 无 OOM、无 timeout、无 NaN、无服务崩溃；所有正式 trial 保留。batch=32 两臂均完成。
- 模型加载各 29.3 s，未计入请求延迟；加载时间不是上述差异的来源。

## 6. 结论

| 目标 | 结论 | 依据 |
| --- | --- | --- |
| 问题 1：batch=1 谁快 | **FM 更快**；AR p50 是 FM 的 1.735×（95% CI 1.713–1.763），吞吐为 FM 的 58.1% | §5.1 |
| 问题 2：batch 规模效应 | AR 在所有被测 batch 上更慢；比值 1.523–1.870，batch=4 最大，batch=32 收窄 | §5.2 |
| 问题 3：差异在哪 | **动作阶段**；batch=1 动作阶段差 193.5 ms，prefill 基本持平；AR 19 步 vs FM 10 步 | §5.3 |
| 问题 4：能否归因到动作头 | **不能单独归因**；checkpoint、训练配方、action_dim 均不同；这是部署对比 | §4.2、§7 |

**可操作结论**：

1. 在这套 4090 + eager bf16 + 无编译 + batch=1 的 LIBERO 部署上，官方 FM-only 权重的单请求延迟更低、吞吐更高；AR 的动作生成阶段是主要成本。
2. AR 的延迟可通过减少串行 token 步数、优化 tokenizer/processor 解码、启用 `torch.compile`/FlashRT/CUDA graph 等方式优化；本报告没有验证这些优化后的结果。
3. 本报告不评价策略质量。不能因为 FM 更快就推断 FM 成功率更高，也不能因为 AR 在之前的工作中取得了 95.75% 的闭环成功率就推断它在速度上与 FM 等价；速度与成功率是两个独立指标。

## 7. 问题、风险与未覆盖项

- **权重/训练混杂**：AR 臂是 `g05-base` 的 5,000 步 LIBERO AR-only 微调，FM 臂是官方 `g05-libero`。两臂的训练数据、步数、动作头、输出维度和权重都不同，1.735× 不能写成“纯 AR 算法比 FM 慢 1.735×”。
- **输入单一**：只测了 `libero_goal` task0 的一个固定观测；速度对图像内容不敏感，但不同任务/动作模式、相机分辨率、观测帧数可能改变 prefill 与动作阶段的比例。
- **顺序独立运行**：两臂分别在不同进程中顺序跑，不是同一时刻的 ABBA 配对；sentinel 未显示明显漂移，但热/时钟漂移不能完全排除。统计上采用独立组 bootstrap，而不是把 trial 序号伪造为配对。
- **边界**：主口径不含 WebSocket、动态 batcher 排队、日志和服务端线程包装；实际端到端值见 §5.4，明显更高且比值不同。
- **编译/精度**：未启用 `torch.compile`、FlashRT、CUDA graph、量化或更激进的 kernel；这些会改变绝对延迟和相对排名，需重新测量。
- **batch 上限**：只测到 batch=32；显存余量仍大，但没有验证 64/128 或并发多客户端。AR 的 processor 解码成本在更大 batch 可能继续放大。
- **p95 样本量**：每条件 30 trials；p50 的 CI 很窄，p95 只作点估计，未做 100+ trials 的尾部估计。
- **token 数**：19 个生成 token 来自本固定输入的一次 probe（18 个动作 code + 1 个停止 token）；自回归采样/absent-key 行为在不同输入上可能使步数略有变化。
- **未做成功率/精度**：本报告没有任务成功率、动作误差、闭环评测；不要把它当作策略质量对比。
- **工作树**：manifest 记录 `dirty=true`，diff hash 为 `837b4592a1e8de8a…`；严格复现需同步该工作树或记录具体补丁。代码版本不是干净 release commit。

## 8. 后续工作

| 优先级 | 事项 | 验证方式 |
| --- | --- | --- |
| P0 | 同权重、同输入、同 action_dim 的 AR/FM 单开关对照 | **已完成**，见 [G05-base 同权重 AR/FM 单开关对照](g05-base-ar-vs-fm-controlled_2026-12-21.md)；1.744×（95% CI 1.707–1.783） |
| P1 | 启用 `torch.compile` / FlashRT / CUDA graph 后重测 AR 与 FM | 同协议、同 batch 1–32，报告绝对延迟与比值是否反转 |
| P1 | 优化 AR 的 19 步串行解码和 processor 侧 token 解码 | 在 batch=1/32 上拆出 model decode 与 processor decode；目标动作阶段接近 FM |
| P2 | 多输入、多任务、更大 batch、并发/动态 batcher | 至少 10 个 task 输入、batch 64/128、多客户端；报告 p50/p95/p99 |
| P2 | 与服务端日志/传输开销解耦 | 低日志等级或按请求计时；区分“模型快”与“服务端当前配置快” |
| P2 | 加入成功率/动作误差的帕累托对比 | 同协议测 400+ episodes，回答“快 1.7× 是否值得精度取舍” |

## 9. 附录

### 9.1 证据文件

| 文件 | 内容 |
| --- | --- |
| `/mnt/shared/smoke/GalaxeaVLA__g05_ar_vs_fm_inference_speed__20261221/plan.md` | 预注册的 charter、比较口径、停止规则、运行后补录 |
| `/mnt/shared/smoke/GalaxeaVLA__g05_ar_vs_fm_inference_speed__20261221/manifest.json` | git/dirty diff、GPU/驱动、Python/torch、权重 SHA-256、输入 SHA-256 |
| `/mnt/shared/smoke/GalaxeaVLA__g05_ar_vs_fm_inference_speed__20261221/results/ar_trials.csv` | AR 原始 trial（batch, trial, wall_ms, 阶段耗时, 显存） |
| `/mnt/shared/smoke/GalaxeaVLA__g05_ar_vs_fm_inference_speed__20261221/results/fm_trials.csv` | FM 原始 trial |
| `/mnt/shared/smoke/GalaxeaVLA__g05_ar_vs_fm_inference_speed__20261221/results/ar_summary.json` | AR 各 batch 汇总与阶段中位数 |
| `/mnt/shared/smoke/GalaxeaVLA__g05_ar_vs_fm_inference_speed__20261221/results/fm_summary.json` | FM 各 batch 汇总与阶段中位数 |
| `/mnt/shared/smoke/GalaxeaVLA__g05_ar_vs_fm_inference_speed__20261221/results/comparison_table.csv` | 报告表 5.2 的机器可读版本 |
| `/mnt/shared/smoke/GalaxeaVLA__g05_ar_vs_fm_inference_speed__20261221/results/effect_b*.json` | 各 batch 的 bootstrap 效应量/CI |
| `/mnt/shared/smoke/GalaxeaVLA__g05_ar_vs_fm_inference_speed__20261221/results/sentinel/` | AR/FM batch=1 sentinel |
| `/mnt/shared/smoke/GalaxeaVLA__g05_ar_vs_fm_inference_speed__20261221/results/ws_*.json` | WebSocket 端到端交叉验证 |
| `/mnt/shared/smoke/GalaxeaVLA__g05_ar_vs_fm_inference_speed__20261221/logs/` | 加载、运行、sentinel、WS、token 计数日志 |
| `/mnt/shared/smoke/GalaxeaVLA__g05_ar_vs_fm_inference_speed__20261221/scripts/` | benchmark、manifest、绘图、WS、token 计数脚本 |
| `docs/reports/assets/g05-ar-vs-fm-inference-speed_2026-12-21/` | 报告图 1、图 2 |

### 9.2 权重与校验

| 对象 | 路径 | 大小 / SHA-256 |
| --- | --- | --- |
| AR 权重 | `/mnt/shared/smoke/GalaxeaVLA__libero_ar__20261220-160939__bs1-8bit-ar/checkpoints/libero_g05_ar_bs8_8bit_4090/ar_bs8_5000/checkpoints/step_5000.pt` | 11,440,526,683 bytes / `542747e8a8716c236c462b3fd619ae6a00dc085a3fa546edf97091e6f4c60ec6` |
| FM 权重 | `/mnt/shared/models/G05/g05-libero/model.pt` | 11,440,381,065 bytes / `432f225c7647bdab77bfa2c2b397dc38cf8631bd70c92b85b261ff2817c1e795` |
| 固定输入 | `/mnt/shared/smoke/GalaxeaVLA__g05_ar_vs_fm_inference_speed__20261221/data/libero_goal_task0.npz` | 190,189 bytes / `5a524be49acbe98b48724ff3eaaec528c657db53284f92ac6d019cb4b9adc0db` |

### 9.3 原始日志

- AR 全量扫描：`/mnt/shared/smoke/GalaxeaVLA__g05_ar_vs_fm_inference_speed__20261221/logs/ar_full.log`
- FM 全量扫描：`/mnt/shared/smoke/GalaxeaVLA__g05_ar_vs_fm_inference_speed__20261221/logs/fm_full.log`
- sentinel：`logs/ar_sentinel.log`、`logs/fm_sentinel.log`
- WebSocket：`logs/ws_ar_server.log`、`logs/ws_fm_server.log`、`logs/ws_ar_client.log`、`logs/ws_fm_client.log`
- token 步数 probe：`logs/ar_gen_steps.log`（`generated_ids` shape `[1,19]`）
- 异常扫描：正式 AR/FM/sentinel 日志无 OOM、timeout、NaN、Traceback。

### 9.4 方法参考

- 对比实验规范：`/root/workspace/agent-skills/comparison-experiment/SKILL.md`
- 环境/权重指纹：`scripts/capture_manifest.py`
- 效应量与 CI：`scripts/paired_bootstrap.py`
