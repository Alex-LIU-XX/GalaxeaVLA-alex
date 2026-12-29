---
title: "G0.5 AR vs FM 20k：LIBERO 本地闭环推理与 LIBERO-plus OOD 对比报告"
date: 2026-12-22
status: final
author: orion
category: reports
doc_type: testing
tags: [G05, LIBERO, LIBERO-plus, AR, FM, 4090, OOD, closed-loop]
---

# G0.5 AR vs FM 20k：LIBERO 本地闭环推理与 LIBERO-plus OOD 对比报告

> **最终状态**：完成｜**生成时间**：2026-12-22  
> **一句话结论**：本地单卡 4090 上，LIBERO clean 400 集 AR 95.5%、FM 97.0%（Δ +1.5 pp）；LIBERO-plus 700 集 OOD 子集 AR 73.3%、FM 75.6%（Δ +2.3 pp）。FM 在两个口径上都略高，但配对 bootstrap 95% CI 均包含 0，当前样本量下未检出稳定差异。  
> **最终权重**：AR `.../GalaxeaVLA__dlc_ar_8xh200/.../step_20000.pt`（sha256 `ea8823aa...`）；FM `.../GalaxeaVLA__dlc_fm_8xh200/.../step_20000.pt`（sha256 `ce95e508...`）。  
> **后续更新**：DLC 8×L20X 上 RoboScope 官方全量的 LIBERO（2,000 集/模型）与 LIBERO-plus（10,030 任务/模型）闭环结果、推理速度与协议差异，见 [libero-ar-vs-fm-20k-dlc-full_2026-12-22.md](libero-ar-vs-fm-20k-dlc-full_2026-12-22.md)。

## 1. 摘要

| 评测 | AR | FM | Δ（FM−AR） | 配对 bootstrap 95% CI | 配对 t |
|---|---:|---:|---:|---:|---:|
| LIBERO clean 400 集 | 382/400 = **95.5%** | 388/400 = **97.0%** | **+1.5 pp** | [-1.0, +4.0] pp | 1.18 |
| LIBERO-plus OOD 700 集 | 513/700 = **73.3%** | 529/700 = **75.6%** | **+2.3 pp** | [-0.9, +5.4] pp | 1.45 |

- **clean LIBERO**：4 suites × 10 tasks × 10 trials；AR 与 FM 均接近该 400 集协议的上限。FM 高 6 个 episode（1.5 pp），但 40 个 task 的配对检验 CI 跨 0。
- **LIBERO-plus OOD**：700 个分层任务中 FM 多成功 16 个（2.3 pp）；700 个 task 配对 CI 同样跨 0。该 700 集为随机分层子集，**不是完整 10,030 任务官方口径**。
- **OOD 主要短板**：Sensor Noise 只有 38%（AR）/39%（FM），Camera Viewpoints 为 60%/56%；Light Conditions 与 Background Textures 仍保持 91%–98%。FM 在 Language Instructions 上高 10 pp（t≈2.4），AR 在 Camera Viewpoints 高 4 pp；这些是未做多重比较校正的探索性信号。
- **结论**：当前证据支持“总体指标上 FM 在 clean 和 OOD 都不低于 AR，且略高”，但差异幅度落在抽样误差内；不能据此宣称 FM 显著更好。
- 全程无 OOM、无 Traceback；两个 checkpoint 均加载 946/946 keys，AR/FM 路径开关核对正确。

## 2. 实验对象与设置

### 2.1 权重与训练配方

两个权重均为 G0.5 2B `g05-base` 初始化、LIBERO 4 suites、20k steps、单卡 batch 32（8 卡 global batch 256）；训练代码在推理时统一到 commit `e5171de`（AR 训练 commit 为 `46f3763`，两者代码无模型差异）。

| 项目 | AR-only | FM-only |
|---|---|---|
| 初始化 | `g05-base` | `g05-base` |
| 步数 / checkpoint | 20,000；保留 `step_10000.pt` / `step_20000.pt` | 同左 |
| 动作路径 | `discrete_action=true`, `continuous_action=false` | `discrete_action=false`, `continuous_action=true` |
| 动作头损失 | `fm.joint_training=false`, `fm_weight=0`, `ar.ce_weight=1` | `fm.joint_training=true`, `fm_weight=1.0`, `num_flow_samples=8`, `ar.ce_weight=0` |
| 最终权重 SHA256 | `ea8823aa861c35349371cb023f16d60ba4949cbab2454ab23a075cf207d25919` | `ce95e508b0aa345c541d8a662425a20095268c3b1d08c77c9806f5bbaa98538f` |
| 权重加载 | 946/946，Missing 0，Unexpected 0 | 同左 |

> 训练 loss 分别为 AR CE 0.0873 与 FM loss 0.0055；目标函数不同，**不可直接比较**。本报告只比较闭环推理结果。
>
> 推理使用权重：AR `/mnt/data/GraspVLA-playground/smoke/GalaxeaVLA__dlc_ar_8xh200/libero_g05_ar_20k_dlc_8xh200_bs32/libero_g05_ar_20k_bs32_20261221/checkpoints/step_20000.pt`；FM `/mnt/data/GraspVLA-playground/smoke/GalaxeaVLA__dlc_fm_8xh200/libero_g05_fm_20k_dlc_8xh200_bs32/libero_g05_fm_20k_bs32_20261221/checkpoints/step_20000.pt`。

### 2.2 推理协议

| 项目 | LIBERO clean 400 | LIBERO-plus OOD 700 |
|---|---|---|
| 任务集 | 4 suites × 10 tasks × 10 trials | 4 suites × 7 categories × 25 tasks（随机种子 7 分层抽样） |
| episodes | 400 | 700 |
| 每任务 rollout | 10 | 1 |
| 初始状态 | 官方每任务 init states 循环 | 每任务第 1 个官方 init state |
| 指令 | 标准 LIBERO task language | VJEPA 审阅协议：非语言扰动使用 canonical instruction；Language Instructions 使用改写后的 task language |
| seed / settling | 7 / 20 steps | 7 / 10 steps |
| 动作 chunk | `action_steps=10` | `action_steps=10` |
| 服务端 | `serve_policy_batched`，动态 batch ≤10，`max_wait=1000ms` | 同左 |
| 并行 | 4 个 suite client × 10 envs | 同左 |
| 硬件 | 单卡 RTX 4090 48 GB | 同左 |
| 代码 / LIBERO-plus | `GalaxeaVLA_dlc @ e5171de`；LIBERO-plus `4976dc3`，资产 zip sha256 `96764a4b...` | 同左 |

两条协议**不完全相同**（20 vs 10 settling steps、10 trials/task vs 1 episode/task、指令来源不同），clean→OOD 的绝对掉落只能作参考，不能当成纯分布偏移的因果效应。FM 推理含流匹配采样噪声，本轮未固定 server 端 GPU RNG；任务、初始状态与评估 seed 固定。AR 路径无采样噪声。

## 3. LIBERO clean 400 结果

| Suite | AR | FM | Δ |
|---|---:|---:|---:|
| libero_goal | 97/100 (97.0%) | 95/100 (95.0%) | -2.0 pp |
| libero_spatial | 92/100 (92.0%) | 97/100 (97.0%) | +5.0 pp |
| libero_object | 100/100 (100.0%) | 99/100 (99.0%) | -1.0 pp |
| libero_10 | 93/100 (93.0%) | 97/100 (97.0%) | +4.0 pp |
| **Overall** | **382/400 (95.5%)** | **388/400 (97.0%)** | **+1.5 pp** |

![LIBERO clean suite success](assets/libero-ar-vs-fm-20k-ood_2026-12-22/libero_clean_suites.png)

- Wilson 95% CI：AR [93.0%, 97.1%]；FM [94.8%, 98.3%]。
- 40 个 task 配对：FM 优 9 个、AR 优 5 个、持平 26 个；Δ均值 +1.5 pp，SE 1.27 pp，t=1.18，bootstrap CI [-1.0, +4.0] pp。
- 参考：历史 5k AR 权重在相同 400 集协议下为 383/400（95.75%）。训练 recipe 不同（5k/BS8/8bit vs 20k/BS32/8×H200），只能说明 clean 400 已接近该评测协议上限，不能直接当作“步数无收益”的证据。
- 运行墙钟（含模型加载、仿真、失败长尾）：AR 15m15s，FM 11m21s；不是纯模型前向测速。

## 4. LIBERO-plus 700 集 OOD 结果

### 4.1 总体与 suite

| Suite | AR | FM | Δ |
|---|---:|---:|---:|
| libero_goal | 120/175 (68.6%) | 120/175 (68.6%) | 0.0 pp |
| libero_spatial | 129/175 (73.7%) | 145/175 (82.9%) | +9.1 pp |
| libero_object | 149/175 (85.1%) | 137/175 (78.3%) | -6.9 pp |
| libero_10 | 115/175 (65.7%) | 127/175 (72.6%) | +6.9 pp |
| **Overall** | **513/700 (73.3%)** | **529/700 (75.6%)** | **+2.3 pp** |

- Wilson 95% CI：AR [69.9%, 76.4%]；FM [72.3%, 78.6%]。
- 700 个 task 配对：FM 优 69 个、AR 优 53 个、持平 578 个；Δ均值 +2.3 pp，SE 1.58 pp，t=1.45，bootstrap CI [-0.9, +5.4] pp。
- 相对 clean 400，AR 95.5%→73.3%（-22.2 pp），FM 97.0%→75.6%（-21.4 pp）；协议与任务集不同，仅作参考。
- 运行墙钟：AR 49m13s，FM 41m57s（含模型加载、仿真与长尾失败）。

### 4.2 按扰动类别

| OOD 类别 | AR | FM | Δ |
|---|---:|---:|---:|
| Camera Viewpoints | 60/100 (60.0%) | 56/100 (56.0%) | -4.0 pp |
| Robot Initial States | 76/100 (76.0%) | 82/100 (82.0%) | +6.0 pp |
| Language Instructions | 69/100 (69.0%) | 79/100 (79.0%) | +10.0 pp |
| Light Conditions | 94/100 (94.0%) | 98/100 (98.0%) | +4.0 pp |
| Background Textures | 94/100 (94.0%) | 91/100 (91.0%) | -3.0 pp |
| Sensor Noise | 38/100 (38.0%) | 39/100 (39.0%) | +1.0 pp |
| Objects Layout | 82/100 (82.0%) | 84/100 (84.0%) | +2.0 pp |

![LIBERO-plus category success](assets/libero-ar-vs-fm-20k-ood_2026-12-22/libero_plus_categories.png)

- 每类 n=100，误差棒为 Wilson 95% CI；类别差异没有做多重比较校正。Language Instructions 的 +10 pp（配对 t≈2.4）是最强的探索性信号，但 7 类同时检验下不能直接当作已确认差异。
- suite 层面方向不一致（FM 在 spatial/10 更高，AR 在 object 更高），而总体 CI 跨 0；说明 FM 的优势并不稳定地覆盖所有任务。
- **最薄弱维度**：Sensor Noise（38%/39%）与 Camera Viewpoints（56%/60%）；**最稳健维度**：Light Conditions 与 Background Textures（91%–98%）。

## 5. 讨论

1. **clean 上两者都在高分区间。** AR 与 FM 的 400 集差值仅 6 个 episode，CI 跨 0；FM 的 +1.5 pp 不能作为“显著更优”的证据。
2. **OOD 上方向相同、幅度仍小。** 700 集中 FM 多成功 16 个 episode（+2.3 pp），CI 跨 0；整体 OOD 掉落主要由 Sensor Noise、Camera 和 Language 等维度贡献，AR/FM 的薄弱类别高度重合。
3. **类别之间存在 trade-off。** FM 在 Language Instructions（+10 pp）和 Robot Initial States（+6 pp）更好，AR 在 Camera Viewpoints（+4 pp）和 Background Textures（+3 pp）更好；但类别样本只有 100，且 suite 差异方向不一致。结论应保持为“探索性”。
4. **这是部署对比，不是机制归因。** 两个权重虽然都来自同一数据、同一 20k/BS32 配方，但动作路径、损失目标与 FM 采样机制不同；不能把差异归因到某一个单独开关。
5. **运行成本与吞吐。** 本轮 plus 700 集在 40 个并行 env 下耗时约 42–49 分钟/模型；全量 10,030 个任务在单卡上预计需要数小时到十余小时/模型，因此本次采用 700 分层子集并在报告中明确标注。

## 6. 限制与已知问题

- **不是官方全量**：LIBERO-plus 官方全量为 10,030 个任务；本轮只跑了 700 个分层任务（4 suites × 7 类 × 25），不能当作官方榜单分数。
- **clean 与 plus 协议不同**：settling steps（20 vs 10）、trials/task（10 vs 1）、指令来源（LIBERO task language vs canonical manifest）均不同；clean 与 OOD 的绝对差值含协议效应。
- **指令口径**：LIBERO-plus 子集采用 VJEPA 审阅协议，非语言扰动使用 canonical instruction，避免把视觉/状态扰动同时混成语言扰动；因此与使用原始 `task.language` 的榜单不可直接横比。
- **FM 随机性**：FM 推理含流匹配噪声采样，本轮未固定 server 端 RNG；任务/初始状态/评估 seed 固定，但 FM 结果可能在重复运行间有波动。
- **自动开环指标异常**：训练结束自动开环报告中的 AR `ar_action_l1=14.44` 超出归一化动作范围（约 ±0.94），token_acc=1.0 也异常；FM 的 `fm_action_l1=0.0110` 看起来正常。本报告以闭环成功率为准，未用开环数值下结论，建议单独排查 AR 的 `decode_ar`/开环评测口径。
- **子集抽样方差**：700 任务为随机种子 7 的固定分层样本；只代表这一组 700 任务，不同随机种子会有抽样方差。

## 7. 复现与证据

### 7.1 复现入口

```bash
# 工作目录：/root/workspace/GalaxeaVLA_dlc
ART=/mnt/shared/smoke/GalaxeaVLA__libero_eval_ar_vs_fm_20k__20261222

# LIBERO clean 400（AR 与 FM）
bash "$ART/config/run_full_both.sh"

# LIBERO-plus OOD 700（AR 与 FM；会启动两组 server/client）
bash "$ART/config/run_plus_both.sh"
```

### 7.2 证据文件

| 产物 | 路径 |
|---|---|
| clean AR / FM 汇总 | `/mnt/shared/smoke/GalaxeaVLA__libero_eval_ar_vs_fm_20k__20261222/{ar_step20000_t10,fm_step20000_t10}/summary.json` |
| clean 分析（CI、配对、时延） | `.../libero400_analysis.json`, `.../clean400_bootstrap.json` |
| clean 服务端/客户端日志 | `.../{ar,fm}_step20000_t10/server.log` 与各 suite `client.log` |
| LIBERO-plus AR / FM 结果 | `.../plus700_{ar,fm}/{libero_spatial,libero_object,libero_goal,libero_10}/episodes.jsonl` |
| LIBERO-plus 分析 | `.../libero_plus700_analysis.json`, `.../plus700_bootstrap.json` |
| LIBERO-plus 合法性校验 | `.../plus700_{ar,fm}_validation.json`（均为 700/700，身份/指令/类别匹配；`complete:false` 为子集预期） |
| LIBERO-plus 任务清单 / 选择 | `.../libero_plus_tasks.json`, `.../plus700_selection.json`（sha256 见 `plus700_provenance.json`） |
| 环境与来源指纹 | `.../manifest.json`, `.../plus700_provenance.json`, `.../logs/sha256sums.txt` |
| 图表 | `assets/libero-ar-vs-fm-20k-ood_2026-12-22/{libero_clean_suites.png,libero_plus_categories.png}` |

### 7.3 环境

- 推理：单卡 NVIDIA GeForce RTX 4090（46,068 MiB），主环境 `torch 2.7.1+cu128`、`transformers 4.57.1`、`numpy 1.26.4`、`robosuite 1.4.0`、`mujoco 3.3.2`。
- LIBERO-plus 仿真：独立 venv，`torch 2.5.1+cpu`、`torchvision 0.20.1+cpu`、`robosuite 1.4.1`、`mujoco 3.2.3`、`robomimic 0.3.0`、`bddl 1.0.1`、`gym 0.25.2`、Python 3.10.16。
- LIBERO-plus：官方仓库 commit `4976dc30028e805ff8094b55501d532c48fec182`；assets.zip sha256 `96764a4bfbdaea98d4411598caeab235458318fe0f549611b93d1a323027b3cf`。
- 代码：`GalaxeaVLA_dlc` commit `e5171de8b5d212c7ea3565cd1730a8770eda15f9`（推理工作树；manifest 中 `dirty=true` 仅来自未跟踪的 `docs/dlc/` 元数据）。

## 8. 结论与建议

1. **本地闭环结论**：clean LIBERO 400 集 AR 95.5% vs FM 97.0%；LIBERO-plus OOD 700 集 AR 73.3% vs FM 75.6%。FM 两个口径均略高，但差值不显著；当前 400/700 样本不足以证明 FM 稳定优于 AR。
2. **OOD 风险画像**：两个模型都对 Sensor Noise 与 Camera Viewpoints 敏感，尤其 Sensor Noise 只有约 38%–39%；Light/Background 扰动下鲁棒性明显更好。若继续做鲁棒性优化，Sensor Noise 和 Camera 应是优先项。
3. **如果要对标官方榜单**：需要跑完整 10,030 个 LIBERO-plus 任务，并采用写死的官方指令/协议；建议固定 FM 推理 RNG 或做多 seed 重复，以区分噪声与真实差异。
4. **如果要确认 FM 的 Language 优势**：当前只有 100 个任务/类别、t≈2.4、未做多重比较校正；建议单独扩大 Language 与 Robot Initial States 两类样本，再下结论。
5. **开环问题**：AR 自动开环 L1 异常，建议先排查 `decode_ar` 与开环评测口径；在确认前，不应引用该开环数值做 AR/FM 质量对比。
