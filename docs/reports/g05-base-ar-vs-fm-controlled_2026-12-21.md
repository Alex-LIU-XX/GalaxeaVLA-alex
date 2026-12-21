---
title: "G05-base 同权重 AR/FM 单开关推理速度对照"
category: reports
doc_type: optimization
date: 2026-12-21
status: final
author: "AI agent"
tags: [G05, AR, FM, same-weight, inference-latency, controlled]
related:
  commits: [89f2322]
  paths:
    - configs/task/libero_g05_ar_bs8_8bit_4090.yaml
    - scripts/serve_policy_batched.py
    - src/g05/models/g05/inferencer.py
supersedes: null
superseded_by: null
---

# G05-base 同权重 AR/FM 单开关推理速度对照

> **一句话结论**：在同一 `g05-base` 权重、同一 LIBERO 固定输入、同一 27D action layout 下，只切换动作路径；AB/BA 交替、30 个 paired round 的 batch=1 服务端计算 p50 为 **AR 463.2 ms vs FM 265.6 ms**，AR/FM = **1.744 倍**（95% CI **1.707–1.783**），30/30 个 pair 中 AR 都更慢。该 1.744× 与部署对比的 1.735× 一致，说明前一份报告的差异不是由 checkpoint/训练/action_dim 混杂单独造成的。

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

- **主结果（paired）**：batch=1，AR p50 463.2 ms、p95 500.5 ms；FM p50 265.6 ms、p95 298.3 ms。AR/FM 的 p50 比为 **1.744**（95% CI 1.707–1.783），p50 绝对差为 +197.5 ms（95% CI +191.3–205.7）；n=30 pairs，AR 30/30 更慢。
- **差异位置**：paired 阶段中位数中，VLM prefill 两臂接近（AR 52.5 ms，FM 53.1 ms），动作阶段 AR 402.6 ms、FM 202.8 ms；模型侧 `ar_decode` 398.1 ms vs `fm_action` 202.7 ms。
- **动作步数**：该固定输入上 AR 生成 19 个 token（18 个动作 code + 1 个停止 token），FM 走 10 个 Euler step；按步数摊分约 20.95 vs 20.27 ms/步。AR 的串行步数约 1.9×，对应动作阶段约 1.99×。
- **batch 规模（顺序扫描）**：AR/FM 的 p50 比在 batch=4 最高（1.958），batch=32 为 1.475；所有这些 batch 上 AR 都更慢。
- **与前一份报告一致**：部署对比（本地 AR 5k vs 官方 FM）为 1.735×（95% CI 1.713–1.763）；本同权重对照为 1.744×（1.707–1.783），区间重叠、结论一致。这说明“AR 更慢”不是由两臂权重不同单独造成的。
- **范围**：`g05-base` 不是 LIBERO 微调权重；本报告只测速度，不评价任务成功率/动作质量。

## 2. 元信息

| 项目 | 值 |
| --- | --- |
| 代码版本 | `89f2322`（dirty=true）；工作树 diff SHA-256 `ae56c61d7da7…`，manifest 记录 39 个 dirty/untracked 条目 |
| 环境 | Python 3.10.16 / torch 2.7.1+cu128 / CUDA 12.8 / transformers 4.57.1 / flash-attn 2.8.0.post2 |
| 硬件 | 1× NVIDIA GeForce RTX 4090，46,068 MiB，驱动 595.104.02，450 W；16 vCPU / 117 GiB RAM |
| 权重 | `checkpoints/g05-base/checkpoints/model_state_dict.pt`；11,440,519,964 bytes；SHA-256 `072211e5b2f5ef036729bae673f3f44da40adbea5c0044af55fe2fb8af654327` |
| 输入 | 同一 LIBERO `libero_goal` task0 固定快照；2×256×256、1 帧、右侧 7D state；190,189 bytes；SHA-256 `5a524be49acb…` |
| 日期 | 2026-12-21 |
| 总耗时 | 约 20 min（顺序扫描 10:48–10:56；sentinel 10:59–11:01；配对 11:05–11:07） |
| 复跑入口 | 见 §4.4；产物在 `/mnt/shared/smoke/GalaxeaVLA__g05_ar_vs_fm_inference_speed__20261221/` |
| 方法规范 | `agent-skills/comparison-experiment`：charter → manifest → warm-up → 顺序/配对测量 → bootstrap → 报告 |

## 3. 背景与目标

前一份部署对比 [G05 LIBERO AR-only 与 FM-only 推理速度对比](g05-ar-vs-fm-inference-speed_2026-12-21.md) 得到一个 1.735× 的差异，但两臂的 checkpoint、训练配方、动作头和 action_dim 不同，只能称为部署对比。本实验补齐其 P0：**同一权重、同一输入、同一 action_dim，只切换 AR/FM 动作路径**。

1. **问题 1**：同权重下，AR vs FM 的 batch=1 延迟差多少？  
   **验收标准**：同 checkpoint、同输入、同 27D；只改 `discrete_action`/`continuous_action`；给出 paired p50、n、比值和 95% CI。
2. **问题 2**：差异是否仍然落在动作阶段？  
   **验收标准**：prefill 与动作阶段分解；AR 生成步数与 FM Euler step 对齐说明。
3. **问题 3**：batch 规模是否改变方向？  
   **验收标准**：batch 1/2/4/8/16/32 的 p50、比值、吞吐；标出峰值。
4. **问题 4**：与部署对比是否一致？  
   **验收标准**：两个比值及 CI 可比较；不把不同实验当成同一实验。

本报告只回答**推理速度**，不比较任务成功率、动作精度或策略质量。

## 4. 方法与过程

### 4.1 实验臂（同权重，只切动作路径）

两臂均从 `checkpoints/g05-base/checkpoints/model_state_dict.pt` 加载，使用同一个 LIBERO task YAML、同一 processor、同一固定输入，`action_dim=27`、`proprio_dim=27`、`obs_size=1`、`predict_cot=false`。

| 臂 | 权重 | `discrete_action` | `continuous_action` | 动作路径 |
| --- | --- | ---: | ---: | --- |
| A（AR） | g05-base | true | false | AR 离散 token |
| B（FM） | g05-base | false | true | FM 连续动作 |

这是单开关：**只改动作路径的两个互斥开关**；其余配置、权重、输入、精度、batch、缓存全部相同。两臂是分别从同一 checkpoint 构建的独立模型实例。

### 4.2 控制项与混杂矩阵

| 因素 | AR | FM | 相同？ | 对结论的影响 |
| --- | --- | --- | --- | --- |
| 权重/训练 | g05-base | g05-base | **是** | 排除了 checkpoint/训练差异 |
| action_dim / proprio_dim | 27 / 27 | 27 / 27 | **是** | 排除了输出维度差异 |
| 输入 | 同一快照，2×256×256，1 帧 | 同左 | 是 | 排除了输入差异 |
| task config / processor | `libero_g05_ar_bs8_8bit_4090.yaml` | 同左 | 是 | 同一 LIBERO processor |
| 动作路径 | AR-only | FM-only | **否（唯一开关）** | 本实验要测的变量 |
| predict_cot | false | false | 是 | 排除了 CoT 长度差异 |
| 精度/编译 | bf16 autocast，compile off | 同左 | 是 | 不覆盖编译优化场景 |
| batch/缓存 | batch=1 配对；另做 1–32 顺序扫描 | 同左 | 是 | 配对主结果无缓存复用 |
| 硬件/独占 | 单卡 4090 | 同左 | 是 | 正式数据采集时无其他 GPU 任务 |

### 4.3 测量协议

- **主结果（paired）**：同一进程加载两个模型，5 次 warm-up；30 个 round，每个 round 内两臂背靠背各测一次，顺序按 round 交替 `AR→FM` / `FM→AR`（AB/BA）。按 round 配对，使用 `paired_bootstrap.py` 的 paired bootstrap（10,000 次，seed=0，95% 百分位 CI）。
- **规模效应（顺序）**：另做 batch=1/2/4/8/16/32、每 batch 5 warm-up + 30 trials 的顺序扫描；这是独立组协议，用于 batch 趋势和吞吐，不用它的 batch=1 比值替代 paired 主结果。
- **计时边界**：服务端计算 = `build_obs_dict` + processor 预处理 + 模型前向/解码 + 后处理；不含 WebSocket、动态 batcher 排队、LIBERO 环境步进、模型加载。
- **漂移检查**：顺序扫描后各臂 batch=1 sentinel；paired 本身用 AB/BA 平衡顺序。
- **资源**：paired 两模型同时加载占 22,144 MiB，峰值 26,410 MiB；无 OOM。顺序单模型峰值约 15.3–16.5 GiB。

### 4.4 复跑命令

工作目录：`/root/workspace/GalaxeaVLA`。

```bash
export BENCH=/mnt/shared/smoke/GalaxeaVLA__g05_ar_vs_fm_inference_speed__20261221
export BASE_CKPT=checkpoints/g05-base/checkpoints/model_state_dict.pt
export TASK=configs/task/libero_g05_ar_bs8_8bit_4090.yaml
export OBS=$BENCH/data/libero_goal_task0.npz

# 1) paired batch=1：两臂同时加载，AB/BA 交替
.venv/bin/python "$BENCH/scripts/bench_pair_batch1.py" \
  --ckpt_path "$BASE_CKPT" --task_config "$TASK" --obs "$OBS" \
  --rounds 30 --warmup 5 \
  --out_dir "$BENCH/results/base_pair" \
  --csv "$BENCH/results/base_pair/base_pair_trials.csv" \
  --summary "$BENCH/results/base_pair/base_pair_summary.json"

# 2) 顺序 batch 1–32：用于规模效应/吞吐
# AR 臂
.venv/bin/python "$BENCH/scripts/bench_inference.py" \
  --tag base_ar --ckpt_path "$BASE_CKPT" --task_config "$TASK" --obs "$OBS" \
  --batches 1,2,4,8,16,32 --warmup 5 --trials 30 \
  --override model.model_arch.discrete_action=true \
  --override model.model_arch.continuous_action=false \
  --override model.model_arch.predict_cot=false \
  --out_dir "$BENCH/results" \
  --trial_csv "$BENCH/results/base_ar_trials.csv" \
  --summary_json "$BENCH/results/base_ar_summary.json"

# FM 臂
.venv/bin/python "$BENCH/scripts/bench_inference.py" \
  --tag base_fm --ckpt_path "$BASE_CKPT" --task_config "$TASK" --obs "$OBS" \
  --batches 1,2,4,8,16,32 --warmup 5 --trials 30 \
  --override model.model_arch.discrete_action=false \
  --override model.model_arch.continuous_action=true \
  --override model.model_arch.predict_cot=false \
  --out_dir "$BENCH/results" \
  --trial_csv "$BENCH/results/base_fm_trials.csv" \
  --summary_json "$BENCH/results/base_fm_summary.json"
```

Paired bootstrap：

```bash
python3 /root/workspace/agent-skills/comparison-experiment/scripts/paired_bootstrap.py \
  --csv "$BENCH/results/base_pair/base_pair_trials.csv" \
  --baseline FM --candidate AR --metric latency_ms --direction lower \
  --pair-col round --resamples 10000 --json > "$BENCH/results/base_pair_effect.json"
```

## 5. 结果

### 5.1 主结果（paired, batch=1）

| 指标 | FM | AR | AR/FM | 95% CI | n |
| --- | ---: | ---: | ---: | ---: | ---: |
| p50 | 265.6 ms | 463.2 ms | **1.744×** | 1.707–1.783 | 30 pairs |
| p95 | 298.3 ms | 500.5 ms | 1.678× | — | 30 pairs |
| mean | 269.3 ms | 468.8 ms | 1.741× | — | 30 pairs |
| 胜率（AR 更快） | — | — | **0/30** | — | 30 pairs |

- p50 差值为 **+197.5 ms**（95% CI +191.3–205.7）；paired bootstrap 的比值 CI 不跨 1。
- 30 个 round 中 AR 全部比 FM 慢；没有出现 AR 更快的 round。
- 因为两臂在同一 round 内背靠背测量、顺序交替，这个结果比单独顺序扫描更不受时钟/热漂移影响。

### 5.2 差异位置（paired, batch=1）

| 阶段（中位数） | FM | AR | AR − FM |
| --- | ---: | ---: | ---: |
| 预处理（processor） | 3.3 ms | 3.4 ms | +0.1 ms |
| VLM prefill | 53.1 ms | 52.5 ms | −0.6 ms |
| 动作阶段 | 202.8 ms | 402.6 ms | **+199.8 ms** |
| 输出后处理 | 0.3 ms | 0.3 ms | 0.0 ms |
| 请求 wall p50 | 265.6 ms | 463.2 ms | +197.5 ms |

- `build_obs` 约 0.1 ms，未单列；阶段中位数之和与 wall p50 有小的非加性差异。
- AR 的 `ar_decode_ms` 中位数为 398.1 ms，动作阶段合计 402.6 ms；FM 的 `fm_action_ms` 为 202.7 ms，动作阶段合计 202.8 ms。
- 本固定输入上 AR 生成 19 个 token（18 个动作 code + 1 个停止 token），FM 为 10 个 Euler step。模型侧按步摊分约 20.95 vs 20.27 ms/步；串行步数约 1.9×，动作阶段约 1.96×（模型侧）到 1.99×（含 processor）。
- VLM prefill 两臂几乎相同，说明差异不是“AR 的视觉/语言编码更慢”，而是后续的动作生成路径。

![图 1：同权重 AR/FM 的 paired batch=1 阶段中位数。prefill 接近，动作阶段 AR 为 402.6 ms、FM 为 202.8 ms。](assets/g05-base-ar-vs-fm-controlled_2026-12-21/stage_breakdown_b1.png)

### 5.3 batch 规模效应（顺序扫描）

| batch | FM p50（p95） | AR p50（p95） | AR/FM p50 [95% CI] | FM 吞吐 | AR 吞吐 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 264.9（282.8） | 490.3（519.1） | 1.851 [1.770, 1.904] | 3.71 | 2.02 |
| 2 | 258.4（271.6） | 502.8（540.7） | 1.946 [1.905, 1.962] | 7.63 | 3.94 |
| 4 | 273.9（311.2） | 536.1（584.3） | 1.958 [1.902, 2.009] | 14.27 | 7.39 |
| 8 | 328.5（345.2） | 608.2（653.1） | 1.851 [1.805, 1.877] | 24.13 | 13.13 |
| 16 | 442.4（480.1） | 780.0（817.2） | 1.763 [1.714, 1.797] | 35.77 | 20.56 |
| 32 | 717.4（743.9） | 1058.0（1113.9） | 1.475 [1.454, 1.497] | 44.59 | 30.09 |

- 每个 batch 每臂 n=30，单位为 ms / req/s。此表是顺序独立组扫描，用于 batch 趋势；其 batch=1 比值 1.851 与 paired 主结果 1.744 的差异来自顺序/漂移（见 §5.5）。
- AR/FM 比值在 batch=4 最高（1.958），batch=32 收窄到 1.475。与 prefill 占比上升、AR 动作阶段被更大 batch 摊薄一致。
- 所有被测 batch 上 AR 都更慢，没有交叉点。

![图 2：同权重 AR/FM 的 batch 规模效应（顺序扫描）。左图为 batch 级延迟（median/p95），右图为吞吐；两臂各 n=30。](assets/g05-base-ar-vs-fm-controlled_2026-12-21/latency_scaling.png)

### 5.4 与部署对比的一致性

| 实验 | 权重/输入/action_dim | AR p50 | FM p50 | AR/FM [95% CI] |
| --- | --- | ---: | ---: | ---: |
| 部署对比（前一份报告） | 本地 AR 5k vs 官方 FM；LIBERO 1-frame；27 vs 20 | 453.5 ms | 261.3 ms | **1.735 [1.713, 1.763]** |
| 同权重对照（本报告，paired） | g05-base；LIBERO 1-frame；27 vs 27 | 463.2 ms | 265.6 ms | **1.744 [1.707, 1.783]** |

- 比值几乎相同，CI 重叠；同权重对照复现了部署对比的方向和量级。
- 因此，前一份报告的 1.735× 不是由两臂 checkpoint/训练/输出维度混杂单独造成的；在本设置下，AR 动作路径本身就是主要成本。
- 但两组实验的绝对延迟和输出质量不能直接互换：部署臂是 LIBERO 微调权重，本报告是 `g05-base`；两者都只测了 1-frame、eager bf16、固定的 LIBERO 输入。

![图 3：部署对比与同权重对照的 batch=1 AR/FM p50 比值。两组 CI 重叠，方向与量级一致。](assets/g05-base-ar-vs-fm-controlled_2026-12-21/ratio_comparison.png)

### 5.5 漂移、配对与运行完整性

- 顺序扫描 batch=1 为 AR 490.3 ms / FM 264.9 ms（1.851）；顺序 sentinel 为 AR 469.0 ms / FM 274.3 ms（1.710）。
- paired 主结果为 AR 463.2 ms / FM 265.6 ms（1.744），落在顺序扫描与 sentinel 之间；30/30 个 pair 同向。
- 这说明顺序运行每臂约有 4% 的方向性漂移（比值约差 8%）；本报告以 AB/BA 平衡顺序的 paired 测量为主，以顺序扫描只做 batch 规模趋势。
- 正式顺序扫描与 paired 数据均在 GPU 独占下采集；一次非正式 paired pilot 检测到外部 GPU 任务占用，已作废、未纳入。正式 paired 两模型同时加载 22,144 MiB，峰值 26,410 MiB，无 OOM。
- 正式 AR/FM 顺序扫描、sentinel、paired 日志均无 NaN、timeout 或 Traceback。

## 6. 结论

| 目标 | 结论 | 依据 |
| --- | --- | --- |
| 问题 1：同权重下谁快 | **FM 更快**；AR p50 是 FM 的 1.744×（95% CI 1.707–1.783），30/30 pairs AR 更慢 | §5.1 |
| 问题 2：差异在哪 | **动作阶段**；prefill 接近，动作阶段 402.6 vs 202.8 ms；AR 19 步 vs FM 10 步 | §5.2 |
| 问题 3：batch 规模 | AR 在所有 batch 都慢；比值 1.475–1.958，batch=4 最大；batch=32 收窄 | §5.3 |
| 问题 4：与部署对比是否一致 | **一致**；1.744× vs 1.735×，CI 重叠 | §5.4 |

**结论**：在 `g05-base`、同一固定 `libero_goal` 输入、同一 27D action layout、eager bf16、无编译的 4090 上，只切换动作路径，AR 在 batch=1 比 FM 慢约 **1.74×**；差异集中在 19 个 AR token 的串行解码与动作阶段，而不是 VLM prefill。该结果将前一份部署报告的“不能归因”推进到“在受控权重下，动作路径本身足以复现同等量级的差异”。

**仍需保留的边界**：`g05-base` 不是 LIBERO 微调权重，AR/FM 的输出质量没有比较；编译、FlashRT、量化、多帧输入和多任务可能改变绝对值和相对排序。

## 7. 问题、风险与未覆盖项

- **权重质量不是本实验目标**：`g05-base` 是预训练权重，不是 LIBERO 策略；本报告只测速度，不声称其动作质量。 
- **动作输出可能不同**：AR 该输入生成 19 个 token；FM 输出 27D 连续动作。两者 action_dim 相同，但输出语义/质量未评估。
- **paired 的加载方式**：paired 同时加载两个模型（22.1 GiB），与单模型部署的内存状态不同；绝对值可能略异，但两臂在同一进程内配对，比值是可比的。顺序扫描与部署报告更接近单模型加载。
- **输入单一**：只测 `libero_goal` task0 的一个固定观测；只使用 1-frame，而 `g05-base` 预训练使用 6-frame；这不影响两臂对照，但限制外推到原生多帧部署。
- **编译/精度**：未启用 `torch.compile`、FlashRT、CUDA graph、量化；这些可能改变绝对延迟和相对比值。
- **batch 上限**：顺序扫描只到 batch=32；未测 64/128、并发客户端、动态 batcher 或 chunk 缓存。paired 只在 batch=1。
- **统计**：paired n=30 pairs；p95 只作点估计；p99 未测。顺序扫描的 batch=1 比值受时钟/热漂移影响，因此主结果用 paired。
- **工作树**：manifest 记录 `dirty=true`、diff hash `ae56c61d7da7…`；严格复现需同一工作树或补丁。
- **外部任务**：一次非正式 paired pilot 被外部 GPU 任务污染，已作废；正式数据在 GPU 空闲时采集。

## 8. 后续工作

| 优先级 | 事项 | 验证方式 |
| --- | --- | --- |
| P0 | 在 `torch.compile` / FlashRT / CUDA graph 下重测同权重 AR/FM | 同协议 paired batch=1 + 顺序 batch 1–32，检查比值是否反转 |
| P0 | 在 LIBERO 微调权重上做同权重双头对照（如获得双头 checkpoint） | 同权重、同 27D、只切动作路径；验证 1.74× 是否跨训练分布保持 |
| P1 | 用原生 6-frame / 多 episode 输入测 pair | 至少 10 个输入、6 frame、同权重；报告 p50/p95 |
| P1 | 优化 AR 的 19 步串行解码与 processor 侧 token 解码 | 目标动作阶段接近 FM；同时报告质量/成功率 |
| P2 | 加入任务成功率/动作误差的帕累托对比 | 同协议测 400+ episodes，判断速度差异是否值得质量取舍 |
| P2 | 更大 batch、多客户端、chunk cache | 测 batch 64/128、并发与缓存命中；报告吞吐与 p99 |

## 9. 附录

### 9.1 证据文件

| 文件 | 内容 |
| --- | --- |
| `/mnt/shared/smoke/GalaxeaVLA__g05_ar_vs_fm_inference_speed__20261221/plan_base_control.md` | 同权重对照 charter、控制项与运行后记录 |
| `/mnt/shared/smoke/GalaxeaVLA__g05_ar_vs_fm_inference_speed__20261221/manifest_base_control.json` | 同权重对照的 git、GPU、环境、g05-base SHA-256、输入 SHA-256 |
| `/mnt/shared/smoke/GalaxeaVLA__g05_ar_vs_fm_inference_speed__20261221/results/base_pair/base_pair_trials.csv` | paired batch=1 原始 trial（round / order / arm / wall / 阶段） |
| `/mnt/shared/smoke/GalaxeaVLA__g05_ar_vs_fm_inference_speed__20261221/results/base_pair_effect.json` | paired bootstrap 效应量/CI |
| `/mnt/shared/smoke/GalaxeaVLA__g05_ar_vs_fm_inference_speed__20261221/results/base_ar_trials.csv` | 顺序 AR 原始 trial |
| `/mnt/shared/smoke/GalaxeaVLA__g05_ar_vs_fm_inference_speed__20261221/results/base_fm_trials.csv` | 顺序 FM 原始 trial |
| `/mnt/shared/smoke/GalaxeaVLA__g05_ar_vs_fm_inference_speed__20261221/results/base_comparison_table.csv` | batch 规模表 5.3 的机器可读版本 |
| `/mnt/shared/smoke/GalaxeaVLA__g05_ar_vs_fm_inference_speed__20261221/logs/base_pair.log` | paired 主结果日志 |
| `/mnt/shared/smoke/GalaxeaVLA__g05_ar_vs_fm_inference_speed__20261221/logs/base_ar_gen_steps.log` | g05-base AR 19 token probe（18 code + stop token 91） |
| `docs/reports/assets/g05-base-ar-vs-fm-controlled_2026-12-21/` | 图 1–3 |

### 9.2 权重与校验

| 对象 | 路径 | 大小 / SHA-256 |
| --- | --- | --- |
| g05-base 权重 | `/mnt/shared/models/G05/g05-base/checkpoints/model_state_dict.pt` | 11,440,519,964 bytes / `072211e5b2f5ef036729bae673f3f44da40adbea5c0044af55fe2fb8af654327` |
| 固定输入 | `/mnt/shared/smoke/GalaxeaVLA__g05_ar_vs_fm_inference_speed__20261221/data/libero_goal_task0.npz` | 190,189 bytes / `5a524be49acbe98b48724ff3eaaec528c657db53284f92ac6d019cb4b9adc0db` |

### 9.3 关键设置

- AR：`discrete_action=true, continuous_action=false`；`predict_cot=false`；生成序列 `generated_ids` shape `[1,19]`，`decoded_action_tokens` 长度 18。
- FM：`discrete_action=false, continuous_action=true`；`predict_cot=false`；10 个 Euler step；输出 27D。
- 两者：`observation` 1 帧、2 相机 256²、`action_size=32`、`bf16 autocast`、`use_torch_compile=false`。

### 9.4 方法参考

- 对比实验规范：`/root/workspace/agent-skills/comparison-experiment/SKILL.md`
- 前一份部署对比：`docs/reports/g05-ar-vs-fm-inference-speed_2026-12-21.md`
- 环境/权重指纹：`scripts/capture_manifest.py`
- 效应量与 CI：`scripts/paired_bootstrap.py`
