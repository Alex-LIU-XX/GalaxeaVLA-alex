---
title: "具身智能 VLA 自回归方案：2025–2026 可复现研究调研"
category: survey
doc_type: survey
date: 2026-12-16
status: final
author: alex
tags: [调研, 具身智能, VLA, 自回归, 开源代码]
related:
  commits: []
  paths: []
supersedes: null
superseded_by: null
conventions_exempt: null
---
# 具身智能 VLA 自回归方案：2025–2026 可复现研究调研

> 一句话结论：纳入 13 篇（5 篇顶会 + 8 篇大厂/机构预印本或官方项目页，13/13 有官方代码/项目页），主线是「VLM 即策略（VLM-as-Actor）的统一 token 流」与「推理-动作交错 + 长上下文 + RL + 实时解码」；最值得先看 ORA（用户指定锚点）、G0.5、AR-VLA，最值得先复现 π0-FAST（openpi 全栈 Apache-2.0）或 G0.5（2B、单卡可跑，非商用许可），最大风险是 ORA 尚无正式论文/训练代码未开源，以及多篇官方仓库许可缺失、benchmark 协议不可直接横比。

<!--
本报告由 agent_skills/research-survey 生成，模板见
agent_skills/research-survey/templates/survey-report.md。
所有链接核验日期：2026-12-16；仅做静态核验，未在本机实际运行论文代码。
-->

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

---

## 1. 摘要

- **覆盖范围**：时间窗口 2024-12-16 至 2026-12-16（实际纳入首次公开 2025-01 至 2026-12），共 `13` 篇（顶会 `5` 篇：RSS 2025 ×2、RSS 2026、NeurIPS 2025、EMNLP 2025；大厂/机构预印本或技术报告 `8` 篇，含 1 篇尚无 arXiv 的官方项目页工作 ORA），分 4 个子方向。
- **主线判断**：自回归（Autoregressive, AR）VLA 正从「把离散动作塞进 VLM 词表」的 π0-FAST/SpatialVLA/UniVLA 路线，转向「推理与动作在同一长上下文 token 流 + RL + 实时解码」的 ORA/G0.5/PEAR 路线；同时出现连续 AR action expert（AR-VLA）、AR+diffusion 混合（HybridVLA）、潜动作 AR（OpenDriveLab UniVLA）以及投机/并行解码加速（Spec-VLA、Trailblazer-R）。最大分歧是：纯离散 AR 在真机精度与延迟上是否足以替代 flow matching/diffusion。
- **最值得先看**：P01 ORA（2026 年实时长上下文 AR VLM-as-Actor 锚点，9B、1M context、30 Hz，含用户指定的 `#gallery/shelf-two-boxes` 演示）、P02 G0.5（2B VLM-as-Actor，权重+微调全开源、7 组 benchmark）、P04 AR-VLA（连续 AR action expert，直接回应 AR 的误差累积与频率失配）。
- **最值得先复现**：P05 π0-FAST（openpi，Apache-2.0，3B，带 base/DROID checkpoint、训练与推理 recipe、LIBERO/DROID 评测）；其次是 P02 G0.5（2B、单卡推理与微调，但需接受非商用 G0.5 Community License）。
- **最大风险**：ORA 技术报告标注 coming soon、训练/RL 未发布，指标全部来自官方项目页自报；SpatialVLA、AR-VLA、BAAI UniVLA、Trailblazer-R 仓库无 LICENSE，RynnVLA-002 仅 README 徽标写 Apache-2.0 未见 LICENSE 文件；LIBERO/SimplerEnv/BEHAVIOR/ABC/DROID 协议与训练数据差异大，数字不可直接排榜；全文仅静态核验，未实际跑代码。

## 2. 元信息

| 项目        | 值                                                                                                                                                                      |
| ----------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 调研方向    | 具身智能中的自回归（Autoregressive, AR）视觉-语言-动作（Vision-Language-Action, VLA）模型：离散动作 token、连续/潜动作自回归、推理-动作交错、长上下文与解码加速         |
| 时间窗口    | 2024-12-16 至 2026-12-16（首次公开日期）；实际纳入 2025-01 至 2026-12                                                                                                   |
| 检索日期    | 2026-12-16                                                                                                                                                              |
| 文献范围    | arXiv API（8 组 raw query，单组上限 60）、arXiv abs/HTML 全文、会议/OpenReview 与官方仓库说明、官方项目页、GitHub 组织仓库；Hugging Face 仅查模型卡文字信息，未写入外链 |
| 纳入 / 排除 | 去重候选 270 篇 → 深度核验 30 篇 → 纳入 13 篇；排除 17 篇（无官方代码 9、边界外/非 AR-VLA 7、同系列合并去重 1）                                                       |
| 代码核验    | `verify_links.py --report ... --github` 通过 43/43（0 error，0 warning）；13/13 均有官方仓库或官方项目页直链；核验日期 2026-12-16                                     |
| 报告位置    | `docs/survey/autoregressive-vla-survey_2026-12-16.md`                                                                                                                 |
| 日期        | 2026-12-16                                                                                                                                                              |

## 3. 背景与目标

### 3.1 研究问题

1. **RQ1**：2025–2026 年具身智能 AR VLA 有哪些技术路线（离散动作 token 流、连续/潜动作 AR、AR+diffusion 混合、长上下文推理-动作交错、解码加速）？各自如何表示动作、处理延迟与误差累积？
2. **RQ2**：哪些工作真正开源了官方代码、权重、训练/推理入口与评测？代码完整度、许可与复现门槛如何？
3. **RQ3**：纯 AR 动作生成与 flow matching/diffusion 相比的能力边界在哪？长上下文、真机泛化、实时性与可复现性还有哪些空白？

### 3.2 纳入与排除标准

| 维度       | 纳入                                                  | 排除                                                                                     |
| ---------- | ----------------------------------------------------- | ---------------------------------------------------------------------------------------- |
| 时间       | 2024-12-16 后首次公开，优先近 12 个月                 | 超窗基础工作（如 OpenVLA 2024-06、RT-2 2023）只在背景提及，不立卡                        |
| 来源       | 顶会/顶刊，或大厂/顶级实验室/机构技术报告与官方项目页 | 来源不明、无官方来源的聚合页                                                             |
| 相关性     | 直接研究 AR 动作生成、AR VLA 架构/训练/解码加速       | 纯 flow/diffusion、纯 VLM 理解、自动驾驶/导航 AR 为主、非 VLM 纯动作策略（仅在边界说明） |
| 代码       | 作者/机构维护的官方仓库或官方项目页直链、可访问       | 无代码、仅社区复现、仅「coming soon」、匿名项目页                                        |
| 数据与结论 | 有可核查的实验表、benchmark/协议或官方结果页          | 只有 demo、无协议说明                                                                    |

### 3.3 范围边界

- 覆盖：机器人操作（单臂/双臂/桌面/移动操作）的自回归 VLA、VLM-as-Actor 统一 token 流、连续 AR action expert、潜动作 AR、AR 解码加速；另纳入 1 篇非 VLM 的轨迹自回归策略（P11 Chain-of-Action）作为「动作级 AR 解码范式」参照，并纳入 robot-use agent 形态的 PEAR（P03）作为「无专用动作头、文本生成末端位姿」的自回归延伸。
- 不覆盖：自动驾驶 AR VLA（AutoVLA、Trailblazer 等 driving VLA）、纯 flow matching/diffusion 模型（π0.5、π0.7、GR00T 2、SmolVLA、π*0.6 等仅作趋势对比）、纯视频生成/世界模型（TAPESTRY、V-JEPA 2）、纯动作分词器全面评测（见已有 `action-tokenizer-survey_2026-12-15.md`）、导航/无人机。
- 术语约定：VLA（视觉-语言-动作模型）、AR（自回归）、Action Tokenizer（动作分词器）、Action Chunk（动作块/动作分块）、Flow Matching（流匹配）、Diffusion（扩散）、FSQ（Finite Scalar Quantization，有限标量量化）、VQ（Vector Quantization，向量量化）、DCT（Discrete Cosine Transform，离散余弦变换）、BPE（Byte Pair Encoding，字节对编码）、KV Cache（键值缓存）、Speculative Decoding（投机解码）、CoT（Chain-of-Thought，思维链）、RUA（Robot-Use Agent，机器人使用智能体）、RL（Reinforcement Learning，强化学习）、GRPO（Group Relative Policy Optimization，组相对策略优化）、RSS/NeurIPS/EMNLP（机器人科学与系统 / 神经信息处理系统 / 自然语言处理经验方法会议）。

### 3.4 领域发展时间脉络

> 说明：本报告时间窗为 2024-12-16 至 2026-12-16；下表把窗口之前的奠基工作标为「背景（超窗）」以解释来路，不为其单独立卡。窗内工作关联论文卡片 Pxx。

| 阶段                                    | 时间              | 里程碑 / 代表工作                                                      | 关键变化（问题 → 方法 → 影响）                                                                                                                                                                                           | 证据                                                                                                                                                                |
| --------------------------------------- | ----------------- | ---------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 0. 起点：动作 token 化与开源基线        | 2023-07           | RT-2（背景，超窗）                                                     | 把机器人动作编码成文本 token，VLM 直接以 next-token 预测输出动作，确立「动作即 token」范式；动作仅逐维粗粒度离散化                                                                                                         | [arXiv:2307.15818](https://arxiv.org/abs/2307.15818)                                                                                                                 |
| 0. 起点：开源离散 token VLA             | 2024-06           | OpenVLA（背景，超窗）                                                  | 7B 开源 VLA 用逐维分箱动作 token，成为后续 AR 动作编码/分词器工作的通用对照底座                                                                                                                                            | [arXiv:2406.09246](https://arxiv.org/abs/2406.09246)                                                                                                                 |
| 0. 对照路线：flow matching VLA          | 2024-10           | π0（背景，超窗，非 AR 对照）                                          | 用 flow matching 直接生成连续动作块，以高精度/低延迟立下对照标尺；AR VLA 之后的核心问题变成「token 压缩能否追平连续生成」                                                                                                  | [arXiv:2410.24164](https://arxiv.org/abs/2410.24164)                                                                                                                 |
| 1. AR VLA 规模化与动作表示分流          | 2025-01 ~ 2025-03 | FAST / π0-FAST（P05）、SpatialVLA（P06）、HybridVLA（P10）            | AR VLA 开始规模化：FAST 用 DCT+BPE 压缩动作 token 支撑 10k 小时训练；SpatialVLA 用自适应空间动作网格；HybridVLA 在同一 LLM 内融合 AR 与 diffusion                                                                          | [P05](https://arxiv.org/abs/2501.09747)、[P06](https://arxiv.org/abs/2501.15830)、[P10](https://arxiv.org/abs/2503.10631)                                              |
| 1. 潜动作、全离散统一序列与轨迹 AR      | 2025-05 ~ 2025-06 | UniVLA-OpenDriveLab（P07）、UniVLA-BAAI（P08）、Chain-of-Action（P11） | 从「动作 token 化」扩展到「潜动作/统一序列」：P07 利用无动作视频做任务中心潜动作 AR；P08 把视觉/语言/动作放进同一全离散序列；P11 以反向轨迹 AR 作连续动作 token 参照；同期 WorldVLA 后来并入 P09                           | [P07](https://arxiv.org/abs/2505.06111)、[P08](https://arxiv.org/abs/2506.19850)、[P11](https://arxiv.org/abs/2506.09990)、[WorldVLA](https://arxiv.org/abs/2506.21539) |
| 2. 世界模型与解码加速成为独立分支       | 2025-07 ~ 2025-11 | Spec-VLA（P12）、RynnVLA-002（P09）                                    | 两条工程矛盾显性化：Spec-VLA 用投机解码 + 松弛接受把 AR 串行解码提速 1.42×；RynnVLA-002 把 AR 动作世界模型统一起来，并暴露纯离散 AR 的误差累积与真机泛化问题                                                              | [P12](https://arxiv.org/abs/2507.22424)、[P09](https://arxiv.org/abs/2511.17502)                                                                                      |
| 3. 连续 AR 专家与推理-动作统一 token 流 | 2026-03 ~ 2026-08 | AR-VLA（P04）、G0.5（P02）                                             | AR-VLA 用独立连续 AR action expert + 长寿命历史缓存解耦慢感知与高频控制；G0.5 用单 decoder 同时生成 CoT 与动作 token，开启 VLM 即策略的统一 token 流                                                                       | [P04](https://arxiv.org/abs/2603.10126)、[P02](https://arxiv.org/abs/2608.11739)                                                                                      |
| 4. 长上下文实时、RL 与动作级加速        | 2026-11 ~ 2026-12 | PEAR（P03）、TrailBlazer-R（P13）、ORA（P01）                          | 2026 年下半年三条新主线汇合：PEAR 用纯仿真 RL 训练 robot-use agent；TrailBlazer-R 按动作分量并行 draft 加速 WorldVLA/RynnVLA；ORA 以 9B、1M 上下文、5 token/动作块 30 Hz 把「推理-动作交错 + RL + 实时长上下文」推到系统级 | [P03](https://arxiv.org/abs/2611.18562)、[P13](https://arxiv.org/abs/2611.36064)、[P01](https://ora-omni.github.io/)                                                   |

**时间脉络小结**：RT-2/OpenVLA 先确立「动作即 token」的自回归范式，π0 用 flow matching 立下实时与精度的对照标尺；2025 年 AR VLA 沿动作分词压缩、空间动作网格、潜动作/全离散统一序列、AR+diffusion 混合与世界模型多条路线铺开，同时出现投机解码加速；2026 年重心转向推理-动作统一 token 流（G0.5、ORA）、连续 AR action expert（AR-VLA）、RL（PEAR、ORA）与长上下文实时系统。领域问题已从「AR 能否做 VLA」变为「如何让 AR VLA 同时满足实时、长程、泛化与可复现」，而统一延迟-成功率评测、跨本体 token scaling 与百万 token 稳定性仍待解决（§5.5、§7）。

## 4. 方法与过程

### 4.1 检索策略

| 来源              | 检索式/入口                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              | 时间范围               | 候选数                                                        |
| ----------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------- | ------------------------------------------------------------- |
| arXiv API         | 8 组 raw query：`all:"autoregressive vision-language-action"`；`all:"action tokens" AND all:robot`；`all:"discrete action" AND all:"vision-language-action"`；`all:"autoregressive" AND all:robot AND all:manipulation`；`all:"vision-language-action" AND all:"discrete"`；`all:"vision-language-action" AND all:"reasoning" AND all:"action"`；`all:"robot foundation model" AND all:"autoregressive"`；`all:VLA AND all:"autoregressive"`（`search_arxiv.py --raw-query --max 60`） | 2024-12-01..2026-12-16 | 348 条命中 / 270 篇按 arXiv ID 去重（部分查询触达 60 条上限） |
| 会议 / 官方仓库   | RSS 2025/2026、NeurIPS 2025、EMNLP 2025 的论文 comment/abs 与官方仓库说明交叉核对                                                                                                                                                                                                                                                                                                                                                                                                                        | 2025–2026             | 5 篇入正文                                                    |
| 项目页 / 用户线索 | ORA 官方项目页（用户指定 `#gallery/shelf-two-boxes`）与 GitHub 仓库；G0.5/SpatialVLA/HybridVLA 官方项目页                                                                                                                                                                                                                                                                                                                                                                                              | 2026                   | 1 篇 ORA 无 arXiv，按其官方项目页核验                         |
| 代码线索          | arXiv comment/HTML 全文、项目页、GitHub 组织（OpenGalaxea、mit-han-lab、amazon-far、OpenDriveLab、ByteDance-Seed 等）                                                                                                                                                                                                                                                                                                                                                                                    | —                     | 30 篇进入全文/元数据核验                                      |

### 4.2 筛选与核验流程

```text
arXiv 8 组检索：348 条命中 → 按 arXiv ID 去重 270 篇
  → 标题/摘要筛选 30 篇（含 ORA 项目页直查）
  → 打开论文/项目页 + 官方仓库，确认官方代码与产物 21 篇
  → 按 AR-VLA 边界与同系列去重：纳入 13 篇
  → 逐篇精读并填写卡片（13 篇）
  → validate_survey.py + verify_links.py 校验
```

- 深度核验 30 篇；纳入 13 篇（12 篇 arXiv + ORA 官方项目页/仓库）。
- 无官方代码排除：`9` 篇（VSpark 2611.22666、Devol-ONE 2609.32193、Coarse-to-Control 2606.07107、BlockVLA 2605.13382、FASTer 2512.04952、OmniSAT 2510.09667、CoT-VLA 2503.22020、PD-VLA 2503.02310、iFlyBot-VLA 2511.01914；均未找到作者/机构维护的可访问方法仓库，不进入正文与推荐）。
- 边界外/非 AR-VLA 排除：`7` 篇（Dense Policy 2503.13217、FreqPolicy 2506.01583：非 VLM 纯动作 AR 策略；Meituan-Robotics-0 2611.08577：离散 token 预训练但最终 policy 走 flow matching；TAPESTRY 2610.36823：视频 diffusion 共享 backbone；FlashVLA 2608.27384：flow matching 流式解码而非 AR；OpenRUA 2610.02459、uni-robot-agent 2611.01560：编码/ROS agent harness，并非动作 token 自回归 VLA）。
- 同系列合并去重：`1` 篇（WorldVLA 2506.21539 并入 RynnVLA-002 卡片；代码仓库已由 WorldVLA 升级为 RynnVLA-002，同时保留 WorldVLA 训练/评测入口）。
- ORA 说明：截至 2026-12-16，官方项目页与 README 均标注技术报告 `coming soon`，未在 arXiv 检索到该工作；本报告按用户指定纳入，并以官方项目页 + GitHub README + 权重/评测脚本为证据源，不冒充已发表论文。
- 代码核验命令：`python3 agent_skills/research-survey/verify_links.py --report docs/survey/autoregressive-vla-survey_2026-12-16.md --github`。
- 访问日期：所有外部链接均在 `2026-12-16` 核对；论文指标来自 arXiv/官方项目页原文，调研判断单独标注；未运行任何训练或推理代码。

## 5. 结果

### 5.1 分类全景

| 子方向                                   | 代表工作                                                                                | 主要问题                                                                    | 共同趋势                                                                                    |
| ---------------------------------------- | --------------------------------------------------------------------------------------- | --------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------- |
| A. 原生 token 流 VLM-as-Actor 自回归 VLA | P02 G0.5、P05 π0-FAST、P06 SpatialVLA、P08 BAAI UniVLA、P09 RynnVLA-002、P10 HybridVLA | 让 VLM 自己生成动作而非仅作编码器；动作 token 压缩、精度与推理-动作统一目标 | 学习式/VQ 动作 tokenizer、CoT 与动作共享权重、世界模型后训练、混合 diffusion 补连续控制精度 |
| B. 连续/潜动作自回归与动作专家           | P04 AR-VLA、P07 OpenDriveLab UniVLA、P11 Chain-of-Action（非 VLM 参照）                 | 离散 token 破坏连续控制、误差累积；慢 VLM 与高频控制的频率失配              | 连续动作 token/潜动作；长寿命 KV/滚动本体历史；反向/双向轨迹生成；LoRA/轻量 decoder 解耦    |
| C. 长上下文、实时与 RL 自回归智能体      | P01 ORA、P03 PEAR                                                                       | 30 Hz 实时控制与分钟级上下文记忆；如何从仿真 RL 迁移真机                    | 线性注意力+全注意力混合与 KV 驱逐；1M/260k token 上下文；Dr. GRPO / RURL；推理与动作交错    |
| D. 自回归解码加速                        | P12 Spec-VLA、P13 Trailblazer-R                                                         | AR 串行解码延迟高，需低损/可调加速                                          | 投机解码 + 并行验证；松弛接受/控制器容差；小型 drafter + target 冻结                        |

### 5.2 论文筛选总表

| ID  | 论文                                                           | 首次公开 | 来源/机构                                      | 子方向                     | 基础模型 / 参数量                                    | 代码状态                              | 一句话贡献                                                                        |
| --- | -------------------------------------------------------------- | -------- | ---------------------------------------------- | -------------------------- | ---------------------------------------------------- | ------------------------------------- | --------------------------------------------------------------------------------- |
| P01 | [ORA 官方项目页](https://ora-omni.github.io/)                   | 2026-12  | Amazon FAR（官方项目页；技术报告 coming soon） | C 长上下文/实时 AR         | Qwen3.5-9B；总 9B，冻结 12.6M FSQ decoder            | 官方部分（推理/评测，训练 RL 未发布） | 9B 实时全模态动作模型：推理与动作同流、1M 上下文、5 token/动作块 30 Hz 双臂控制   |
| P02 | [G0.5](https://arxiv.org/abs/2608.11739)                        | 2026-08  | 预印本 / Galaxea（OpenGalaxea）                | A 原生 token 流            | Qwen3.5 2B；总参/可训练未单独报告                    | 官方完整（非商用许可）                | 单 decoder 同时输出 CoT 与动作 token，跨本体 ActionCodec，7 组 benchmark 开源全栈 |
| P03 | [PEAR](https://arxiv.org/abs/2611.18562)                        | 2026-11  | 预印本 / MIT + Inco AI + NVIDIA 等             | C 实时 RL 智能体           | Qwen3.8-27B；总 27B，可训练未报告                    | 官方完整（Apache-2.0）                | 纯仿真 RL、无演示把 27B 推理模型训练成文本生成末端位姿的 robot-use agent          |
| P04 | [AR-VLA](https://arxiv.org/abs/2603.10126)                      | 2026-03  | RSS 2026 / INSAIT + KU Leuven                  | B 连续 AR 专家             | PaliGemma-3B + 300M action expert（共 3.3B）         | 官方完整（仓库无 LICENSE）            | 独立连续 AR action expert + Hybrid KV/DTR，保持长历史并解耦慢感知与高频控制       |
| P05 | [FAST / π0-FAST](https://arxiv.org/abs/2501.09747)             | 2025-01  | 预印本 / Physical Intelligence 等              | A 原生 token 流            | PaliGemma-3B；总约 3B，全参微调                      | 官方完整（openpi，Apache-2.0）        | DCT+BPE 动作分词器 + π0-FAST，AR VLA 可训练 10k 小时数据且训练省 5×             |
| P06 | [SpatialVLA](https://arxiv.org/abs/2501.15830)                  | 2025-01  | RSS 2025 / 上海 AI Lab 等                      | A 原生 token 流            | PaliGemma2；论文未报告参数量（官方权重名 4b）        | 官方完整（仓库无 LICENSE）            | Ego3D 位置编码 + 自适应动作网格，1.1M episodes 预训练空间动作 token               |
| P07 | [UniVLA（OpenDriveLab）](https://arxiv.org/abs/2505.06111)      | 2025-05  | RSS 2025 / HKU + OpenDriveLab + AgiBot         | B 潜动作 AR                | Prismatic-7B；后训练可训练约 123M（含 12.6M head）   | 官方完整（Apache-2.0）                | 任务中心潜动作 token 自回归 + 轻量 decoder，用无动作视频跨本体迁移                |
| P08 | [UniVLA（BAAI，Unified VLA）](https://arxiv.org/abs/2506.19850) | 2025-06  | 预印本（仓库标注 ICLR 2026）/ BAAI 等          | A 原生 token 流            | Emu3 同构 8.5B；全参数 8.5B                          | 官方完整（仓库无 LICENSE）            | 视觉/语言/动作全离散同序列 AR，统一世界模型后训练与策略微调                       |
| P09 | [RynnVLA-002](https://arxiv.org/abs/2511.17502)                 | 2025-11  | 预印本 / 阿里 DAMO + 湖畔 + 浙大               | A 原生 token 流 + 世界模型 | Chameleon（规模未报告）；Action Transformer 另计     | 官方完整（许可待确认）                | 统一 AR 动作世界模型；发现离散 AR 误差累积，用 action attention mask 与连续头缓解 |
| P10 | [HybridVLA](https://arxiv.org/abs/2503.10631)                   | 2025-03  | 预印本 / PKU HMI 等                            | A 混合 AR+diffusion        | Prismatic VLM（LLaMA-2-7B / Phi-2 2.7B）             | 官方完整（MIT）                       | 同一 LLM 协同 AR next-token 与 diffusion 去噪，推理时自适应融合两路动作           |
| P11 | [Chain-of-Action](https://arxiv.org/abs/2506.09990)             | 2025-06  | NeurIPS 2025 / ByteDance Seed 等               | B 轨迹 AR 参照             | 无 VLM 底座；ImageNet ResNet-18 + 4/7 层 Transformer | 官方完整（Apache-2.0）                | 反向轨迹自回归：从目标关键帧动作倒推整条轨迹，连续动作 token                      |
| P12 | [Spec-VLA](https://arxiv.org/abs/2507.22424)                    | 2025-07  | EMNLP 2025 / 清华 + 澳门大学等                 | D 解码加速                 | OpenVLA-7B（冻结）+ Eagle-2 式 drafter               | 官方完整（MIT）                       | 首个 VLA 投机解码框架；按动作 token 距离松弛接受，1.42× 加速                     |
| P13 | [TrailBlazer-R](https://arxiv.org/abs/2611.36064)               | 2026-11  | 预印本 / 香港城大 + MBZUAI                     | D 解码加速                 | WorldVLA / RynnVLA-002（冻结）+ 三分支轻量 drafter   | 官方部分/需谨慎（无 LICENSE）         | 按平移/旋转/夹爪三子任务并行 draft，控制器容差验证，1.42–1.44×                  |

### 5.3 论文卡片

<!-- paper:P01 -->

### P01 | ORA：9B 实时长上下文全模态自回归动作模型

- **发表**：2026-12（官方项目页与代码仓库；技术报告标注 coming soon，截至 2026-12-16 未检索到 arXiv；按机构技术报告/预印本状态对待）
- **机构/来源**：Amazon FAR（GitHub 组织 `amazon-far`）；官方项目页与仓库，技术报告作者名单尚未发布
- **论文链接**：[ORA 官方项目页（技术报告 coming soon）](https://ora-omni.github.io/)
- **代码链接**：[amazon-far/Ora](https://github.com/amazon-far/Ora)
- **项目页**：[ORA Gallery（含 shelf-two-boxes 演示）](https://ora-omni.github.io/#gallery/shelf-two-boxes)
- **代码核验**：官方部分（推理、评测、playground 完整；Training 与 Reinforcement learning 均标注 Coming soon）；Apache-2.0（代码与六套 checkpoint 均 Apache-2.0）；最近更新 2026-12-15；含 policy 与 DFlash2 drafter 的 NVFP4/FP8/BF16 权重、SGLang/TensorRT-LLM 后端、LMMS 与 ABC 仿真评测、Hugging Face Space 与双臂 YAM 真机 playground；核验日期 2026-12-16
- **基础模型**：Qwen3.5-9B 初始化；混合架构 24 层 Gated DeltaNet 线性注意力 + 8 层全注意力（训练用 FlexAttention 掩码），连续 RoPE 支持 1M token 上下文；mid-training 全参数训练（含视觉编码器），RL 阶段冻结视觉编码器；词表新增 4,098 token（4,096 action codes + `<|robot_task_done|>` + `<|action_mask|>`）；另配冻结的 12.6M 参数 FSQ action decoder
- **参数量**：总参数 9B（Qwen3.5-9B 底座）；冻结 12.6M FSQ action decoder；可训练参数量未报告（mid-training 全参、RL 除视觉编码器外可训练）
- **研究问题**：能否让单个 VLM 自回归模型在 30 Hz 双臂实时控制（167 ms 周期）内自主决定「何时推理、何时行动」，同时保持 5–10 分钟连续交互的长上下文，而不依赖外挂 System 2 规划器、temporal ensembling 或 action inpainting
- **核心方法**：单一长上下文自回归 token 流。每个 6 Hz 控制步并行 prefill 约 1,000 观测 token（三路相机帧 + 20 维本体状态按 256 档离散化约 83 token）；首个生成 token 决定 turn 类型：action token 开启固定 5 token 动作块、`<think>` 开启 grounding reasoning、`<|robot_task_done|>` 终止任务。5 个 FSQ token 解码为 5 个 30 Hz 双臂动作步（每步 20 维：每臂相对平移 3 + 6D 旋转 + 夹爪），即 100 个连续值；推理时提前一个 chunk 预测，并对常规观测步做 selective KV eviction（仅 reasoning turn/用户指令/干预保留在全注意力 KV，Gated DeltaNet 保留递推状态）。RL 阶段用 Dr. GRPO 在 reasoning 与 action token 上联合优化，仅用二元任务成功奖励；训练时以 10% 概率把 2–6 步动作轮替换为 `<|action_mask|>` 做动作历史掩码
- **数据与评测**：行为数据约 96% 真机双臂遥操作（近 2,000 个任务）、约 3% 仿真遥操作、约 1% 合成；RL 在 ABC 仿真做 200 次更新（20 固定起点/任务）；评测含 ABC 29 任务 × 20 seeds = 580 trials、75 个桌面推理任务 × 20 = 1,500 trials、104 任务总集、9 个视觉语言基准共 15,923 例；延迟在 BF16 下测 5-token chunk 与 reasoning turn。项目页 Gallery（含用户指定的 shelf-two-boxes）提供实机/仿真 episode 回放及 reasoning/grounding/action chunk/timing 数据
- **关键结果（论文声称）**：ABC 29 任务 BF16 成功率 72.6%（421/580），FP8 69.0%（400/580）；ABC 由 mid-trained 45.3% 升至 72.6%（+168 胜/10 负，win:loss 16.8:1，ever-solved 74.1%）；104 任务总体 20.2% → 46.3%；桌面推理 75 任务 10.5%（157/1500）→ 36.2%（543/1500），可解任务 29 → 49/75；分类别：dexterity 41% → 56.5%（82 → 113/200）、grounding 70% → 87.5%（28 → 35/40）、symbolic & long-horizon 48.2% → 78.6%（106 → 173/220）、counting & memory 39.2% → 83.3%（47 → 100/120）；BF16 下 5-token 动作块解码中位 58.6 ms，100% 中途 reasoning turn 能在 167 ms 内完成（中位 78.8 ms）；成功 ABC trial 平均 25.7 s（400 solved FP8），每 episode 平均 0.24M input tokens。项目页自述与 GPT-6.2 Astra / Claude Fable 5.2 的对比因训练数据、输入、时限不同不可直接比较
- **复现要点**：仓库与权重开放（Apache-2.0）：`scripts/playground_setup.sh --models-only --precision fp8 --skip-drafter` 拉取 FP8 policy；推理后端可选 SGLang（多站吞吐）或 TensorRT-LLM（低延迟）；`scripts/playground.sh --setup --gpus 0 --stations 1` 起 Isaac Sim 仿真 playground，真机为双臂 YAM + 3 路 RealSense（`--preset real --station-adapter yam_real`）；`scripts/eval/run_ora_lmms_eval.sh --tasks erqa --limit 1` 验证 VLM 能力；训练/RL 未发布；9B + 1M 上下文显存需求未在 README 明列，优先用 FP8/NVFP4 或 HF Space 验证
- **局限/适用边界**：无 arXiv/同行评审论文（技术报告 coming soon），所有数字来自官方项目页自报、未独立复核；训练与 RL 代码未开源；动作空间固定为每 chunk 5 token/5 步、4,096 codes（换人形/灵巧手需重训 action codec）；长 CoT 仍可能造成偶发停顿（页面自述长开合计划有 rare pauses）；真机评测以自采双臂遥操作任务为主；对比 GPT-6/Claude 非受控实验；项目页明确标注与 Astra/Fable 分数不可直接比
- **调研判断**：2026 年「VLM-as-Actor + 长上下文 + RL + 实时化」最有代表性的锚点，也是用户点名的 shelf-two-boxes 演示来源；对 starVLA 类自回归架构最值得借鉴的是混合注意力（线性+全注意力）与 selective KV eviction、5-token FSQ chunk、Dr. GRPO 联合优化 reasoning/action。建议作为第一精读对象并先跑推理/HF Space；训练复现需等代码发布或以 G0.5/π0-FAST 替代

<!-- /paper -->

<!-- paper:P02 -->

### P02 | G0.5：单解码器统一推理与动作的自回归 VLA

- **发表**：2026-08（arXiv:2608.11739，预印本；Galaxea；论文页未标注已录用会议）
- **机构/来源**：Galaxea（OpenGalaxea；作者含 Yicheng Liu、Zibin Dong 等）
- **论文链接**：[arXiv:2608.11739](https://arxiv.org/abs/2608.11739)
- **代码链接**：[OpenGalaxea/GalaxeaVLA](https://github.com/OpenGalaxea/GalaxeaVLA)
- **项目页**：[opengalaxea.github.io/G05](https://opengalaxea.github.io/G05/)
- **代码核验**：官方完整（训练/微调/推理/仿真与真机部署脚本、configs、tests；权重 g05-base、g05-droid、g05-libero、g05-robotwin20、g05-so101 等在 Hugging Face）；许可 G0.5 Community License（非商用，含有限专利条款）；最近更新 2026-08-13；核验日期 2026-12-16
- **基础模型**：Qwen3.5 2B 视觉语言模型初始化；保留 VLM 为策略本体（VLM-as-Actor），单一 transformer decoder 在同一 next-token 目标下生成 reasoning token 与 action token；视觉记忆模块每 4 层插入分解式时空注意力（预训练采样 5 秒内 6 帧 + 随机历史帧 dropout，历史 token 在最后一层丢弃以控延迟）；跨本体 ActionCodec 将异构动作映射为 27 维统一空间（左臂 9 + 左夹爪 1 + 右臂 9 + 右夹爪 1 + 下肢 7），学习式残差 VQ tokenizer 仅对活跃运动组输出 token；预训练联合训练，微调阶段更新全参（论文未逐项报告冻结模块与 ActionCodec 参数量）
- **参数量**：底座 Qwen3.5 2B；论文未单独报告总参数、可训练参数及 ActionCodec 参数量
- **研究问题**：主流 VLM-as-Encoder + flow-matching action expert 让 VLM 退化为条件编码器，丢失原生 CoT/上下文学习/提示控制；如何在基础模型规模上让 VLM 自己生成推理与动作，同时避免离散动作 token 过多导致解码低效
- **核心方法**：三类设计：(1) 结构化跨本体 tokenization：27 维动作空间 + 残差 VQ ActionCodec + 活跃自由度预测，新增本体无需新增 tokenizer/action head 参数；(2) 原生 CoT：推理 token 可含 Subtask、BBox、Trace、ActionHint，与动作 token 共享 decoder/context/目标，而非外挂模块；(3) 视觉记忆与 web/VQA co-training：用同一 cross-entropy 目标混合动作与 VQA 样本（README 列 VQA:action = 1:4）；部署时 ActionCodec 将动作 token 解码为连续控制并按 chunk 闭环重规划
- **数据与评测**：预训练混合 14 个本体（真机+仿真）与大规模 web/embodied VQA（DROID 不在基础预训练中，后续 post-train）；自动标注 pipeline 用 Gemini 3 与 Doubao Seed 2.0 Pro 生成动作 hint/原子任务描述/grounding；评测 7 组设置：R1-Lite/R1-Pro 真机微调、BEHAVIOR-1K 2025 Challenge（50 个长程家庭移动操作任务，10,000 条 demos/1,100+ 小时，10 episodes/任务）、DROID 环境/物体级零样本（10 任务）、Bridge-SimplerEnv（4 任务）、RoboTwin 2.0、LIBERO（4 套 10 任务 × 50 trials）、PP Bench 语言跟随/放置；基线 π0.5、GR00T-N1.7、MolmoAct2-DROID 等，微调统一 16×H20、4–10 h 对齐算力
- **关键结果（论文声称）**：LIBERO 平均 98.9%（Spatial 98.4、Object 100.0、Goal 98.6、Long 98.6）；RoboTwin 2.0 93.3%；Bridge-SimplerEnv 87.3%；DROID 零样本 82.5%（vs π0.5-DROID 57.5%、MolmoAct2-DROID 52.0%）；BEHAVIOR-1K 任务成功分数 31.4%（vs π0.5 26.3%、挑战赛冠军 26.1%）；R1-Lite/R1-Pro 真机微调 76.7%（vs π0.5 53.3%、GR00T-N1.7 24.4%）；PP Bench 50 h 设定语言跟随 84.4%、任务成功 75.0%（给出 Target Visual 时 98.4%/84.4%）；作者称推理/动作同流使 prompt 可直接调节动作粒度与任务时域（给零样本定性探针）
- **复现要点**：仓库含 `scripts/run/finetune.sh`（初始化自 g05-base）、LIBERO/RoboTwin 2.0/DROID/SO-100/R1 Lite/R1 Pro 部署入口与权重；推理需 >8 GB 显存、推荐 RTX 4090（仓库表）；微调 `torchrun` 分布式数据并行（每卡完整副本）；先审 G0.5 Community License（仅学术/个人/教育/内部评估等 Permitted Purpose，禁止商用部署）；G0.5 非商用许可下商用需另行授权
- **局限/适用边界**：预训练轨迹条数/小时数未在正文报告；BEHAVIOR-1K 长程绝对成功率仍只有 31.4%；CoT 提示控制只有零样本定性探针，未系统量化；依赖多模态 API 自动标注与自采 14 本体数据；自定义非商用许可证；论文未报告总参/可训练参数与绝对推理延迟；LIBERO 98.9% 已在接近饱和区间，与其他模型的训练数据/微调预算差异需注意
- **调研判断**：2026 年「VLM-as-Actor」路线最系统、最完整的开源工作之一：2B 可单卡推理、权重+微调+评测齐全、覆盖 7 组差异很大的 benchmark；与 ORA 同属原生 AR token 流，但 G0.5 侧重跨本体与推理/动作同流，ORA 侧重实时长上下文与 RL。若可接受非商用许可，最值得优先复现（先 LIBERO/RoboTwin 验证 98.9%/93.3%）

<!-- /paper -->

<!-- paper:P03 -->

### P03 | PEAR：在仿真中用 RL 训练推理模型原生使用真机

- **发表**：2026-11（arXiv:2611.18562，预印本 / 机构技术报告；MIT + Inco AI + NVIDIA + UC Berkeley + UCSD）
- **机构/来源**：MIT、Inco AI、NVIDIA、UC Berkeley、UCSD 等（通讯作者 Song Han）
- **论文链接**：[arXiv:2611.18562](https://arxiv.org/abs/2611.18562)
- **代码链接**：[mit-han-lab/pear](https://github.com/mit-han-lab/pear)
- **项目页**：无独立项目页（论文、Blog、文档入口见 GitHub README）
- **代码核验**：官方完整（异步 RL 训练框架 verl+LMCache、LIBERO/LIBERO-Plus/LIBERO-Pro/RoboDojo/RoboLab-120 与 9 个通用基准评测、vLLM 模型服务与 YAM/SO-101 机器人 station、Hugging Face 权重 Qwen3.8-27B-PEAR / PEAR-Fast / NVFP4 / DFlash2 drafter）；Apache-2.0；最近更新 2026-12-15；核验日期 2026-12-16
- **基础模型**：Qwen3.8-27B 开源推理模型；不使用独立动作头或动作分词器，模型以文本/CoT 直接生成下一个末端执行器位姿，再由逆运动学与控制器执行；训练只做 RL、无模仿演示；论文未报告模块冻结策略（RL 策略优化 27B 主模型）
- **参数量**：总参数 27B（Qwen3.8-27B）；可训练参数量未报告（另含 DFlash2 drafter、NVFP4 量化权重等推理加速组件）
- **研究问题**：GPT-6 Astra/Claude Fable 等闭源前沿模型已能做 zero-shot robot-use agent，而开源权重模型明显落后；能否仅用仿真 RL、零演示，把开源推理模型训练成原生操作真机的 agent，并迁移到未见机器人、真机与新指令
- **核心方法**：Robot-Use Agent (RUA) 形态：每轮观察相机视图与机械臂状态 → 输出 CoT 推理 → 生成下一末端位姿文本 → IK/控制器执行 → 结果追加进长上下文（LIBERO 256k、RoboDojo 160k token），无额外 harness。PEAR 训练引擎基于 verl 实现完全异步 RL（GRPO、动态采样、score centering、FSDP+序列并行、梯度检查点、LMCache prefix cache、MTP 投机解码）；RURL 训练课程：先在 LIBERO Goal/Spatial/Object 148 步 → 全四 suite 至 225 步 → 再加 RoboDojo 两个任务 115 步；采用推理强度 `xhigh` 做训练
- **数据与评测**：训练只用 LIBERO 四 suite + RoboDojo 两任务（general_pickup、align_blocks）的仿真 RL，无演示；评测：LIBERO 2,000 episodes、LIBERO-Plus、LIBERO-Pro（新任务/换物体位置）、LIBERO-only 与 final checkpoint 的 zero-shot 迁移、RoboDojo、RoboLab-120、真机双臂 YAM/SO-101 试验（60% vs base 0%）、9 个推理/编码/视觉基准（EvalScope）；硬件 H100/H200/GB300；部署支持单 GB300/RTX PRO 6000/RTX 5090，NVFP4 + DFlash2 在 GB300 解码 747 tok/s、RTX 5090 221 tok/s（论文评测用 BF16）
- **关键结果（论文声称）**：LIBERO 成功率由 base 1.6% 升至 74.4%（GPT-6.1 Sol max effort 76.2%、GPT-6 Astra max effort 80.6%；medium effort 49.3%/48.1%）；LIBERO-Pro 新任务在熟悉场景中 57.4% vs π0.5 0.75%；仿真训练后零真机数据在真机双臂机器人完成 60% 试验（仅 LIBERO 训练得 23%，base 0%）；LIBERO-Plus 与指令跟随/新任务迁移优于 π0.5；9 个通用推理/编码/视觉基准无可见退化；xhigh 推理每轮约 4.3 s、low 约 1.1 s（GB300 747 tok/s）
- **复现要点**：`git clone https://github.com/mit-han-lab/pear && bash scripts/install.sh libero_run` 后启动 Ray 集群；训练需多卡 H100/H200/GB300（H100：FSDP8×SP8 @32,512 tok/GPU；GB300：FSDP4×SP4 @69,632 tok/GPU，FlashAttention-3/4、activation offload、LMCache）；部署单卡可跑（GB300/RTX PRO 6000/RTX 5090，260k context 单卡）；权重与服务/训练/评测脚本均开源（Apache-2.0）
- **局限/适用边界**：作者自述未能扩展训练（算力受限），只覆盖 2 个仿真器与少量任务（LIBERO + 2 个 RoboDojo 任务），且从 27B base 起步；xhigh 推理链很长（可达 32k tokens，单次动作超过 30 s），未做长度惩罚（后续 PEAR-Fast 才加）；NVFP4 降精度且拉长 CoT，评测用 BF16；不是传统离散动作 token VLA（输出文本末端位姿，依赖 IK），动作空间受位姿接口限制；LIBERO 74.4% 仍落后 GPT-6 Astra 80.6%
- **调研判断**：2026 年「推理模型直接当 robot-use agent」的代表作，与 ORA/G0.5 的「动作 token 自回归」互补：证明纯仿真 RL、零演示、无 harness 也能迁移真机，且保留通用能力；训练门槛高（多卡 H100/GB300），但部署栈与权重完整，可先复现单卡推理/服务化。适合想走 RL+长上下文而非离散动作 token 的团队重点阅读

<!-- /paper -->

<!-- paper:P04 -->

### P04 | AR-VLA：自回归 action expert 与长寿命历史缓存

- **发表**：2026-03（arXiv:2603.10126 v2；RSS 2026 录用）
- **机构/来源**：INSAIT（Sofia University）、KU Leuven、Flanders Make@KU Leuven
- **论文链接**：[arXiv:2603.10126](https://arxiv.org/abs/2603.10126)
- **代码链接**：[insait-institute/AR-VLA-lerobot](https://github.com/insait-institute/AR-VLA-lerobot)
- **项目页**：无独立项目页（代码、视频与配置入口见官方仓库）
- **代码核验**：官方完整（LeRobot 外部 policy package `lerobot_policy_art`，lerobot-v2 分支提供 specialist 复现/ACT/DP 基线，Hugging Face 权重集合 `you2who/ar-vla`）；许可：仓库未检出 LICENSE 文件（无可核实 SPDX）；最近更新 2026-05-04；核验日期 2026-12-16
- **基础模型**：generalist 使用 PaliGemma-3B（SigLIP-So400m 27 层视觉 + Gemma-2b 18 层语言）VLM 主干，加 300M 参数 AR Action Expert（18 层 Transformer decoder，hidden 1024，RoPE 动态重锚定），采用 knowledge insulation 防遗忘；specialist 使用 ResNet-18 + 4 层 Transformer decoder（与 ACT 同架构/同参数量作为紧凑「VLM」对照）；Phase-1 只用动作标签预训练 action expert 20,000 步（bs 1024），Phase-2 多模态对齐；动作是连续 latent token（线性 encoder/decoder），非离散词表
- **参数量**：generalist 总参数 3B + 300M = 3.3B（PaliGemma-3B + 300M action expert）；specialist AR Actor 参数量未报告（与 ACT 参数规模对齐）；可训练参数：Phase-1 仅 action expert（20k 步），Phase-2 端到端训练，具体可训练数未报告
- **研究问题**：主流 VLA 每个新观测重置上下文、按动作块预测，存在 Markov 瓶颈与视觉/控制频率失配（慢 VLM + 高频动作）；如何用真正自回归的动作专家维护历史状态，同时异步接收可刷新 VLM 特征并保持时间一致
- **核心方法**：独立 AR Action Expert 以连续因果动作序列建模 `P(a_t | a_<t, VL prefix, state)`；Hybrid KV Cache 维护「可刷新 VLM 视觉-语言 prefix + 滚动本体历史」；Dynamic Temporal Re-anchoring (DTR) 与 RoPE 重锚定在训练/推理中补偿感知滞后（perception staleness）；推理时动作线程高频独立运行、VLM 慢频刷新（如 WidowX 每 4 动作刷新一次）；Phase-1 动作-only 预训练让专家先学运动语法，Phase-2 多模态对齐
- **数据与评测**：generalist：BridgeV2 训练，SimplerEnv Visual Matching 4 任务 + 真机 WidowX（5 Hz），与同 3B+300M 规模的 π0-FAST*、π0.5* 以及 CogACT/OpenVLA/Octo/SpatialVLA 对比；specialist：PushT、ALOHA cube transfer、ALOHA peg insertion（script/human demos），对比 ACT/DP；历史感知任务 PushT2、Stack3；指标含成功率、推理频率/平滑度、历史感知与消融
- **关键结果（论文声称）**：SimplerEnv Visual Matching 平均 61.5%（Spoon 75.0、Carrot 54.2、Block 20.8、Eggplant 95.8），高于 CogACT 52.1%（+9.4 pp）、π0.5* 51.0%、π0-FAST* 49.0%、OpenVLA 1.0%；specialist：PushT max IoU 0.920 / 成功率 60.40（DP 0.957/65.20，ACT 0.800/52.00）；ALOHA cube script/human 97.33/67.33（ACT 86.00/50.00）；ALOHA peg insertion script/human 54.67/6.67（ACT 32.00/20.00）；论文称 AR-VLA 在历史感知与轨迹平滑度上明显优于 reactive 基线，动作线程可高于 VLM 刷新频率运行
- **复现要点**：安装 LeRobot v0.4.2，再 `pip install -e .` 安装本外部 policy 包；训练入口 `lerobot-train --policy.discover_packages_path=lerobot_policy_art --policy.type=art --dataset.repo_id=you2who/pusht2-teleop-v30 --env.type=pusht --env.task=PushT2-v0 --steps=200000 --batch_size=64`；generalist 权重在 Hugging Face `you2who/ar-vla`；specialist 结果见 `lerobot-v2` 分支 README；Phase-1 在单张 A6000 约 2 小时（20k 步 bs1024）；无 LICENSE，发布/商用前需联系作者确认
- **局限/适用边界**：视觉上下文仍是单帧快照（仅本体历史全缓存，无视觉历史），作者将其列为未来工作；generalist 仅 BridgeV2/SimplerEnv；specialist 结果混合（PushT/PushT2 上不如 DP 的 IoU/成功率，ALOHA human-demo peg insertion 仅 6.67%）；需要 knowledge insulation 才能保住 VLM 语义先验；仓库无许可证、权重在个人 HF 账号；论文未报告训练总开销/显存
- **调研判断**：连续 AR action expert 路线最清晰的工作，直接回应「不做离散 token 也能自回归」以及 VLA 频率失配问题；对 starVLA 的动作头设计参考价值高，代码基于 LeRobot 集成门槛中低。值得优先复现 SimplerEnv 对照（61.5% vs π0-FAST* 49.0%），但需先解决许可证问题

<!-- /paper -->

<!-- paper:P05 -->

### P05 | FAST / π0-FAST：高效动作分词与 10k 小时 AR VLA

- **发表**：2025-01（arXiv:2501.09747，预印本 / 机构技术报告；Physical Intelligence 等；论文未标注会议录用）
- **机构/来源**：Physical Intelligence、UC Berkeley、Stanford
- **论文链接**：[arXiv:2501.09747](https://arxiv.org/abs/2501.09747)
- **代码链接**：[Physical-Intelligence/openpi](https://github.com/Physical-Intelligence/openpi)
- **项目页**：无独立项目页（PI 官方博客与 openpi README 含模型/checkpoint 说明）
- **代码核验**：官方完整（openpi 提供 π0-FAST 训练/微调/推理与 `pi0_fast_base`、`pi0_fast_droid` checkpoint，含 LIBERO/DROID/ALOHA 示例；README 称 DROID 训练为近似开源实现）；Apache-2.0（另有 Gemma 许可）；最近更新 2026-08-24；核验日期 2026-12-16
- **基础模型**：π0-FAST 基于 π0 的 PaliGemma-3B VLA（SigLIP 视觉编码器 + Gemma-2B 语言模型）；不使用流匹配 action expert，直接由完整 VLM 对动作 token 做 next-token 预测；微调不冻结权重；FAST/FAST+ 是免训练的 DCT + BPE 动作 tokenizer（BPE 词表 1024，动作 token 覆盖 VLM 最不常用词表项）
- **参数量**：总参数约 3B（PaliGemma-3B；论文指出 AR 解码使用完整 2B 语言模型，而 diffusion π0 的 action expert 为 300M）；可训练参数为全部约 3B（论文注明 fine-tune without weight freezing）；FAST 分词器无可训练参数
- **研究问题**：AR VLA 在 20–50 Hz 高频灵巧数据上用逐维逐时刻分箱（binning）学不动——相邻时刻高度相关导致 next-token 学习信号低；需要压缩且高保真的动作 tokenization，让 AR VLA 可扩展到 10k 小时级机器人数据
- **核心方法**：FAST 对归一化后的 1 秒动作 chunk 做 DCT 频域变换 → 按尺度舍入 → BPE 压缩为 1024 词表 token；解码完全可逆；FAST+ 在 100 万条真实机器人轨迹上训练成跨本体通用 tokenizer；π0-FAST 以标准 next-token prediction 训练，训练目标与 π0-flow 对齐；另做 tokenization 消融与 diffusion 对照
- **数据与评测**：FAST+ 数据为 1M 真实机器人轨迹（跨本体/动作空间/控制频率）；π0-FAST 训练数据达 10k 小时机器人数据（DROID 15 Hz、table bussing 20 Hz、t-shirt folding 50 Hz、grocery bagging、toast out of toaster 50 Hz、laundry folding 等）；评测含 LIBERO 仿真与多项真机任务；DROID 零样本在 3 个校区做定性演示/失败视频（未报告系统成功率）；与本报告相关的主要指标是 token 压缩率、训练算力节省与推理延迟
- **关键结果（论文声称）**：高频任务上 binning 完全学不会而 FAST 可训练；1 秒 chunk 的 token 数：5 Hz BridgeV2 35→20、15 Hz DROID 105→29、20 Hz Bussing 140→28、50 Hz Shirt Fold 700→53；π0-FAST 在多项灵巧/长程任务上达到与 π0 diffusion 相当性能，训练 GPU 小时最多减少 5×；首次使强通用策略可在 DROID 上零样本（仅语言提示）在未见环境执行简单桌面操作；openpi 提供 π0-FAST-DROID 与 π0-FAST base 权重
- **复现要点**：openpi（Apache-2.0）开箱即用：`pi0_fast_base` / `pi0_fast_droid` 自动从 `gs://openpi-assets` 下载；`examples/libero`、`examples/droid`、`examples/aloha_real` 有微调/推理配置；论文附录报告 3B 模型 3 epoch（240k iter、bs256）在 8×H100 约 4 天（普通硬件需按规模缩减）；AD 解码每 1 秒 chunk 需 30–60 个动作 token；DROID 训练数据/流程需按 README 准备（近似实现）
- **局限/适用边界**：AR 推理慢——论文报告 π0-FAST 每 1 秒 chunk 在 4090 约 750 ms（30–60 token），而 diffusion π0 约 100 ms（10 步、300M action expert）；DROID 零样本仅定性视频、无系统成功率；FAST 的压缩率/重建精度有 trade-off，且依赖离线固定的动作归一化统计与动作空间配置；openpi 的 DROID 训练流程是近似开源实现；未给出 π0-FAST 与 π0 在所有任务上的逐项数值表（论文主要用图表/附录）
- **调研判断**：AR VLA 的奠基性工作与当前最成熟、许可最清晰的开源栈；FAST+ 是动作 tokenizer 的事实标准基线，π0-FAST 是「想改得动、跑得通」复现的首选；其约 750 ms/chunk 的延迟正是后续 Spec-VLA、Trailblazer-R、连续 action expert（AR-VLA） 等工作的出发点

<!-- /paper -->

<!-- paper:P06 -->

### P06 | SpatialVLA：空间动作网格与自回归空间 token

- **发表**：2025-01（arXiv:2501.15830；RSS 2025 录用；上海 AI Lab、复旦、上交、浙大、上海科大、TeleAI）
- **机构/来源**：上海人工智能实验室（OpenDriveLab/IPEC 相关）、复旦大学、上海交通大学、浙江大学、上海科技大学、TeleAI
- **论文链接**：[arXiv:2501.15830](https://arxiv.org/abs/2501.15830)
- **代码链接**：[SpatialVLA/SpatialVLA](https://github.com/SpatialVLA/SpatialVLA)
- **项目页**：[spatialvla.github.io](https://spatialvla.github.io/)
- **代码核验**：官方完整（预训练/微调/自定义数据集/评测脚本，README 有 Hugging Face Transformers 用法与模型 zoo，权重 `IPEC-COMMUNITY/spatialvla-4b-224-pt` 等）；许可：仓库未检出 LICENSE 文件（无可核实 SPDX）；最近更新 2025-06-23；核验日期 2026-12-16
- **基础模型**：PaliGemma2 初始化（SigLIP Vision Tower + Gemma2Model）；额外组件：Vision Zoe 深度估计反投影得到 Ego3D 位置编码（输入 224×224 单第三人称图像）、SpatialVLA MultiModal Projector、随机初始化的 Spatial Embedding 与 Ego3D MLP；预训练更新视觉编码器、LLM 与动作 token 全参数；动作侧用 Adaptive Action Grids 按全网动作统计自适应离散 7D 动作（ΔT/ΔR/gripper），token 嵌入用三线性插值迁移到新网格
- **参数量**：论文未报告总参数量/可训练参数量（底座为 PaliGemma2）；官方权重名 `spatialvla-4b-224-pt` 标明 4B 级 checkpoint；动作词表 V=8194，每动作块 4 步预测 12 个 spatial action tokens；推理 8.5 GB 显存
- **研究问题**：现有 VLA 直接学 2D 特征到低维动作的映射，缺 3D 空间理解与跨机器人可迁移的动作表征；如何注入 3D 先验并把连续动作变成可自适应重离散化的空间 token
- **核心方法**：单图 → SigLIP 语义特征 + Zoe depth 反投影 3D 坐标 → Ego3D Position Encoding 注入视觉 token → PaliGemma2 自回归 next-token（交叉熵）预测 spatial action tokens（每个 token 编码 3D 网格上的一格）→ 反离散为连续动作 chunk；新机器人/新 setup 时用动作统计重新构造 action grid，并对新 token 嵌入做三线性插值初始化后微调
- **数据与评测**：预训练 1.1M 真实机器人 episodes（OXE 子集 + RH20T，单第三人称相机），64×A100 GPU 10 天、bs 2048；评测：SimplerEnv Google Robot（Visual Matching / Variant Aggregation 零样本+微调）、WidowX BridgeV2（零样本+微调）、LIBERO 四套（每任务 50 demos，3 随机种子 × 500 trials）、24 个真机任务/3 个仿真环境、7 组真机 WidowX 评测（77 rollouts）与 Franka 适配；单张 4090 约 20 Hz 推理
- **关键结果（论文声称）**：SimplerEnv Google Robot 零样本 VM 71.9% / VA 75.1%（微调 VM 75.1% / VA 70.7%）；WidowX 零样本 34.4% / 微调 42.7%（Put Eggplant 微调达 100%）；LIBERO 微调平均 78.1%（排名第一，Spatial 88.2%），但 LIBERO-Long 偏弱（作者归因于缺长时程观察架构）；Ego3D 位置编码与 Adaptive Action Grids 消融有效；在未见真实机器人上做零样本与快速适配
- **复现要点**：`transformers >= 4.47.0` + `AutoModel.from_pretrained("IPEC-COMMUNITY/spatialvla-4b-224-pt", trust_remote_code=True)`；8.5 GB 显存、单 4090 约 20 Hz；仓库含 pre-train/fine-tune/custom-dataset，需准备 OXE/RH20T 数据才能从头预训练（64×A100×10 天门槛高）；建议用官方权重微调/评测；无 LICENSE，发布/商用前需确认
- **局限/适用边界**：只条件于单张第三人称 RGB、无本体状态/腕部相机/多视角；长程任务（LIBERO-Long）弱；动作网格与动作统计绑定，换本体需要重离散化；无 LICENSE；主分支代码较旧，README 提示新版在 `lerobot-branch` 开发；Zoe 深度模块增加依赖与推理开销
- **调研判断**：空间离散动作 token 自回归的代表作，Ego3D + adaptive action grid 在 AR VLA 里少见地把动作表征与 3D 空间绑定；适合做动作 tokenization/新本体迁移参考。复现优先用 HF 权重微调，不建议从零预训练

<!-- /paper -->

<!-- paper:P07 -->

### P07 | UniVLA（OpenDriveLab）：任务中心潜动作自回归与无动作视频预训练

- **发表**：2025-05（arXiv:2505.06111；RSS 2025 录用）
- **机构/来源**：香港大学、OpenDriveLab、AgiBot
- **论文链接**：[arXiv:2505.06111](https://arxiv.org/abs/2505.06111)
- **代码链接**：[OpenDriveLab/UniVLA](https://github.com/OpenDriveLab/UniVLA)
- **项目页**：无独立项目页（README 标注 Demo Page Coming Soon）
- **代码核验**：官方完整（三阶段训练/后训练/真机/LIBERO/CALVIN/Room2Room 评测脚本、模型 zoo：lam-stage-1、lam-stage-2、预训练 policy 等 Hugging Face 权重）；Apache-2.0；最近更新 2025-11-19；核验日期 2026-12-16
- **基础模型**：Prismatic-7B VLM 初始化（SigLIP + DINOv2 融合视觉编码器 + LLaMA-2 7B）；先用 DINO 特征空间的 VQ latent action model 学任务中心潜动作，再让 VLM 自回归预测潜动作 token（向量符号扩展特殊动作 token，|C| 个 code，4 个 token 编码一个 chunk 对应 16^4 vs OpenVLA 256^7 组合）；后训练用 LoRA 微调 VLM + 12.6M 参数 action head（总可训练约 123M）；另有约 10.8M 轻量 latent-action decoder 解码具体本体动作
- **参数量**：总参数未报告（底座 Prismatic-7B）；可训练参数约 123M（后训练 LoRA + 12.6M action head；论文另称轻量 decoder 为 10.8M）
- **研究问题**：现有 VLA 依赖大规模动作标注、难以跨本体/跨环境迁移；如何从互联网视频、人类视频与跨本体机器人数据中提取可迁移的任务中心动作知识，并低成本适配新本体
- **核心方法**：三阶段：(1) 用逆动力学在语言条件下学习 task-centric latent action，并解耦 task-irrelevant 动态（冻结其 codebook/参数）；(2) 在 OpenX + GNM 导航 + Ego4D 人类视频上大规模预训练 Prismatic-7B 自回归预测潜动作 token；(3) 部署时用轻量 action decoder 把潜动作解码成具体本体动作 chunk，可只训 decoder 或用 LoRA 微调；支持历史潜动作回灌
- **数据与评测**：预训练 latent action model 用 OpenX + GNM 导航 + Ego4D 人类视频（均非目标 LIBERO 数据）；评测 LIBERO（四套 10 任务 × 50 demos）、CALVIN（ABC→D/ABCD→D）、SimplerEnv-Bridge、Room2Room/VLN-CE 导航、真机 4 类操作任务（AgileX 等）；预训练仅 960 A100-hours（对比 OpenVLA 21,500 A100-hours）；后训练 32×A100 约 30 小时/20k steps；4090 上约 10 Hz 闭环推理（chunk 12）
- **关键结果（论文声称）**：LIBERO（Full 预训练）平均 95.2%（Spatial 96.5、Object 96.8、Goal 95.6、Long 92.0；Human-only 88.7、Bridge-only 92.5），较 OpenVLA 平均提升 18.5%；CALVIN ABCD→D 平均连续完成任务数 4.63（5 连 85.1%？论文为 0.985/0.961/0.931/0.899/0.851，Avg Len 4.63；ABC→D 4.41）；SimplerEnv 平均 69.8%（论文称较基线 42.7% 提升）；导航任务较此前 SOTA 提升 29.6%、真机任务提升 36.7%；仅 10% LIBERO 演示时 Goal 86.3% 仍高于全量 OpenVLA 79.2%；任务中心潜动作可视化聚焦末端执行器与交互物体
- **复现要点**：Apache-2.0；README 提供 3 阶段完整 recipe 与 HF 模型 zoo（`qwbu/univla-latent-action-model` 等 stage-1/2 与 policy 权重）；数据需按脚本准备 OXE/Ego4D（RLDS 转换）；后训练示例命令：`torchrun --standalone --nnodes 1 --nproc-per-node 8 main.py fit --config config/lam-stage-2.yaml`；真机实验需自定义 action decoder；7B 模型 + 双视觉编码器需较高显存
- **局限/适用边界**：潜动作固定粒度与预定义 codebook 未必最优（作者自述需自适应机制）；依赖语言标注做 task-centric 解耦；未系统验证网络规模视频 scaling、与 world model 结合、in-context learning（均列为未来工作）；真机任务数量有限；全量预训练需 OXE/Ego4D 工程准备
- **调研判断**：潜动作自回归路线代表，与离散动作 token AR（π0-FAST/G0.5）形成清晰对照：优势是 token 更紧凑（16^4）、预训练成本低、可直接吸收无动作视频；如果团队想利用人类视频/无动作视频做跨本体预训练，这篇是首要参考。复现可从 HF 权重后训练/评测开始，全量预训练需较大数据工程

<!-- /paper -->

<!-- paper:P08 -->

### P08 | UniVLA（BAAI，Unified Vision-Language-Action Model）：全离散统一 AR 序列

- **发表**：2025-06（arXiv:2506.19850；预印本/技术报告；CASIA、BAAI、THU 等；官方仓库描述标注 ICLR 2026，arXiv 页面未核实录用信息）
- **机构/来源**：CASIA（中科院自动化所）、BAAI（智源）、清华大学等
- **论文链接**：[arXiv:2506.19850](https://arxiv.org/abs/2506.19850)
- **代码链接**：[baaivision/UniVLA](https://github.com/baaivision/UniVLA)
- **项目页**：无独立项目页（模型权重与项目入口见 README）
- **代码核验**：官方完整（训练/评测/预测脚本、CALVIN/LIBERO/SimplerEnv/真机/自动驾驶配置、Hugging Face 权重 `Yuqi1997/UniVLA`）；许可：仓库未检出 LICENSE 文件（论文页标注 CC BY-NC-SA 4.0）；最近更新 2025-10-15；核验日期 2026-12-16
- **基础模型**：8.5B 纯自回归 Transformer，初始化自 Emu3 第一阶段视觉-语言对齐 checkpoint（同架构）；视觉用 VQ 图像 tokenizer（空间压缩 8×），动作使用 1st/99th 分位归一化后的相对动作并采用 FAST 分词器（vocab 1024 替换词表末尾）；语言/图像/动作全部表示为离散 token，用 boi/eoi/boa/eoa 特殊 token 分隔；全参数训练，未报告冻结模块
- **参数量**：总参数 8.5B（与 Emu3 同规模）；可训练参数 8.5B（全参数训练）
- **研究问题**：现有 VLA 多依赖额外视觉 encoder 且只输出动作，忽略视频中的时间因果结构；如何用单一原生多模态 AR token 模型统一视觉理解、世界建模与策略学习，并从大规模视频中获益
- **核心方法**：把图像、语言、动作都离散化并交错成单一序列（`language, image_tokens, action_tokens, image_tokens, action_tokens...`）；两阶段训练：(1) 世界模型后训练：在 622K 机器人视频上只监督视觉 token 预测未来帧，学习物理动态；(2) 策略微调：在目标数据上监督动作 token（FAST），可用 6 帧历史与世界建模混训；同一模型支持文本监督 grounding、视觉监督 world modeling、动作监督 policy 以及 VQA 保留
- **数据与评测**：后训练 622K 机器人视频（机器人操作数据集）；微调评测 CALVIN（ABC→D/ABCD→D）、LIBERO（4 suite，按 500 episodes 平均）、SimplerEnv-Bridge；真机 ALOHA 操作；自动驾驶 NAVSIM（扩展应用）；附录报告 32×A100 40GB 全参训练 50k steps 约 4–5 天（后训练/微调阶段配置）
- **关键结果（论文声称）**：CALVIN ABCD→D 平均连续完成任务数 4.63（1–5 步 0.985/0.961/0.931/0.899/0.851），ABC→D 4.41；LIBERO 平均 95.5%（Spatial 95.4、Object 98.8、Goal 93.6、Long 94.0；Long 从此前 69.0% 提升到 94.0%；高于 π0-FAST 85.5%）；SimplerEnv-Bridge 平均 69.8%（从此前 42.7% 提升）；真机 ALOHA 与 NAVSIM 可用；世界模型后训练、历史 6 帧、视觉预测消融均有效；保留多模态理解能力
- **复现要点**：repo 提供训练/评测脚本与 HF 权重 `Yuqi1997/UniVLA`；8.5B 全参训练需 32×A100 40GB 级资源与 622K 视频数据（数据未随仓库打包，需要自行按机器人数据集清单准备）；推理依赖 Emu3 VQ tokenizer 与 FAST tokenizer；仓库无 LICENSE，论文 CC BY-NC-SA，商用需谨慎
- **局限/适用边界**：8.5B 全 AR 逐步解码慢、显存/算力门槛高（论文未给出推理延迟）；作者自述后训练 scalability 受算力限制、仅是早期结果；视觉 VQ tokenizer 重建质量影响世界建模；真实机器人任务有限；仓库无 LICENSE；ICLR 2026 录用仅见仓库描述，未从 OpenReview/会议页核实
- **调研判断**：everything-as-tokens 原生 AR 路线指标最强的工作之一（LIBERO 95.5 / CALVIN 4.63），是理解「视觉世界模型 + 动作统一 AR」的代表；与 G0.5（2B VLM+action codec）相比，它用 8.5B 统一所有模态。若目标是世界模型/多模态 AR，这篇必读；但 8.5B + 自备 622K 视频复现门槛高，建议先读方法与消融、再从 HF 权重推理/微调起步

<!-- /paper -->

<!-- paper:P09 -->

### P09 | RynnVLA-002（WorldVLA 系列）：AR 动作世界模型与误差累积对策

- **发表**：2025-11（arXiv:2511.17502；预印本；前身为 2025-06 的 WorldVLA arXiv:2506.21539）
- **机构/来源**：DAMO Academy（阿里巴巴）、Hupan Lab、浙江大学
- **论文链接**：[arXiv:2511.17502](https://arxiv.org/abs/2511.17502)
- **代码链接**：[alibaba-damo-academy/RynnVLA-002](https://github.com/alibaba-damo-academy/RynnVLA-002)
- **项目页**：无独立项目页（原 WorldVLA 仓库链接已重定向/更名至本仓库）
- **代码核验**：官方完整（仓库 news 明确 2025-11-10 由 WorldVLA 升级为 RynnVLA-002，同时释放模型、训练代码、LIBERO 与真机 LeRobot 评测；含 Chameleon 权重下载脚本与 `rynnvla-002/` 训练/推理/评测入口）；许可：README 徽标标 Apache-2.0，但仓库根目录未检出 LICENSE 文件（GitHub API 无许可元数据）；最近更新 2025-12-02；核验日期 2026-12-16
- **基础模型**：Chameleon（统一图像理解与生成的自回归 backbone）初始化；共享 token 空间：图像 VQ tokenizer + 文本/state/action tokenizers（动作离散为同词表 token）；WorldVLA 提出、RynnVLA-002 继承动作 attention mask，使当前动作仅看文本/图像、屏蔽先前动作；为真机/泛化额外加轻量连续 Action Transformer head（并行解码、双向注意力）并支持离散/连续两种输出；Chameleon 具体参数规模论文未在正文给出
- **参数量**：论文未报告总参数/可训练参数（底座 Chameleon 规模未在正文标注）；Action Transformer head 参数量未报告
- **研究问题**：VLA 与 world model 通常割裂，且 AR 生成动作序列时先前错误会沿时间传播导致 chunk 误差累积；能否在同一 AR backbone 内统一动作预测与未来图像预测、并缓解 AR 动作误差累积
- **核心方法**：单一 Chameleon 式自回归模型联合训练两个目标：VLA 目标（图像+语言/状态→动作）与 action-conditioned world modeling 目标（图像+动作→未来图像），共享参数与 token 空间，可按查询走 VLA 或 world model；离散动作 chunk 生成时用专用 action attention mask（当前动作不依赖先前动作，只依赖文本/视觉），缓解因果误差传播；真机阶段引入连续 Action Transformer head 缓解离散泛化差与顺序解码慢；论文消融离散 vs 连续、world model 助益
- **数据与评测**：LIBERO 四 suite（无机器人数据预训练设定；chunk=10 for Spatial/Long、5 for Object/Goal；2 历史帧；动作 mask α=10）；真机 LeRobot SO100 两个 pick-place 任务（248/249 demos，对比 π0、π0.5、GR00T N1.5）；world model 用清洗后 video-action 数据按 90/10 split；LIBERO 结果区分 RynnVLA-002-Discrete（纯离散 AR）与 Continuous（加连续头）
- **关键结果（论文声称）**：LIBERO 无预训练：RynnVLA-002-Discrete 平均 93.3%（Spatial 94.2、Object 96.8、Goal 94.6、Long 87.6），RynnVLA-002-Continuous 平均 97.4%（99.0、99.8、96.4、94.4）；world model 与 VLA 互相增强（消融中联合训练优于单独 VLA/world model）；真机 LeRobot 集成 world model 将整体成功率提升 50%（相对）；作者发现纯离散 AR 在真机泛化差且推理慢（顺序解码），需连续 Action Transformer head 补救
- **复现要点**：仓库含 `rynnvla-002/` 训练/推理与 LIBERO/LeRobot 评测脚本（如 `eval_7B_lerobot_action_head.sh`、`pretoken_world_model.py`）；需从 `Alibaba-DAMO-Academy/WorldVLA` HF 仓库下载 Chameleon tokenizer/base model 权重（README Step 0）；数据需按配置预分词；训练 Chameleon 级模型需较高显存；仓库无 LICENSE 文件，使用前需向作者确认
- **局限/适用边界**：纯离散 AR 在真机泛化差、顺序解码慢——实际真机高分依赖连续 Action Transformer head，削弱纯 AR action token 卖点；world model 图像生成质量、域迁移与额外计算仍未解决（作者自述）；真机仅 2 个 pick-place 任务；Chameleon 参数规模/训练算力/推理延迟未在正文报告；仓库无 LICENSE 文件；LIBERO 97.4% 是连续头结果，纯 AR 离散为 93.3%
- **调研判断**：动作世界模型 + AR 动作生成方向的核心参考；最重要的工程教训是「纯离散 AR action chunk 会误差累积，需要 attention mask 或连续头」，以及「world model 联合训练能反哺 VLA」。若要做 AR world model 或 WorldVLA 系加速（TrailBlazer-R 即基于它），代码+权重齐全，但需先解决许可证与连续头依赖

<!-- /paper -->

<!-- paper:P10 -->

### P10 | HybridVLA：单一 LLM 内协同 AR 与 diffusion 动作生成

- **发表**：2025-03（arXiv:2503.10631；预印本；PKU HMI Lab 等；论文未标注会议录用）
- **机构/来源**：北京大学多媒体信息处理国家重点实验室（PKU-HMI）等
- **论文链接**：[arXiv:2503.10631](https://arxiv.org/abs/2503.10631)
- **代码链接**：[PKU-HMI-Lab/Hybrid-VLA](https://github.com/PKU-HMI-Lab/Hybrid-VLA)
- **项目页**：[hybrid-vla.github.io](https://hybrid-vla.github.io/)
- **代码核验**：官方完整（训练/推理脚本、RLBench 环境、Toy 推理示例；大规模预训练 checkpoint 与 Simulation-Finetuned checkpoint 已发布，权重经百度网盘；训练需自备 LLaMA-2-7b 的 HF 访问权限）；MIT；最近更新 2025-10-03；核验日期 2026-12-16
- **基础模型**：Prismatic VLM 初始化，7B（LLaMA-2-7B）与 2.7B（Phi-2）两种 LLM 规模；DINOv2 + SigLIP 视觉编码器；在同一 LLM 内用特殊 marker token 组织多模态输入、diffusion tokens 与 AR tokens，LLM 同时做离散 next-token 预测与 diffusion 去噪；训练更新 LLM 与注入的 MLP 参数
- **参数量**：7B 或 2.7B（LLM 规模）；可训练参数为 LLM + 注入 MLP（论文未逐项报告具体参数量）；无独立 action expert
- **研究问题**：纯 AR VLA 把动作离散化会破坏连续控制精度；纯 diffusion VLA 只把 VLM 当特征条件编码器，没利用 token-level 推理与预训练语义；能否在一个 LLM 内协同两种动作生成并互相增强
- **核心方法**：结构化混合序列（multimodal inputs + diffusion tokens + AR tokens）；协作训练 recipe 将扩散去噪并入 next-token 预测过程并联合优化；推理时同时产生 diffusion 与 AR 两路动作预测，用置信度做 collaborative action ensemble 自适应融合；另提供 HybridVLA-dif 变体（训练用双路、推理只用 diffusion）加速；全流程在一个 LLM 内共享权重
- **数据与评测**：预训练 35 个机器人数据集/760K 轨迹/33M 帧（Open X-Embodiment + DROID + ROBOMIND 等），消耗 10K+ A800 GPU 小时；仿真 RLBench 10 任务 multi-task（20 rollouts/任务，3 次评估）；真机 Franka 单臂 5 任务 + AgileX 双臂 5 任务（每任务 100 条遥操作 demos，单任务设定）；另做未见物体/背景/位置/光照泛化实验与消融
- **关键结果（论文声称）**：RLBench 10 任务平均成功率 74%（HybridVLA 7B；HybridVLA-dif 7B 66%，HybridVLA 2.7B 58%，HybridVLA-ar 7B 62%），较 OpenVLA 与 CogACT 分别高 33%/14%（作者对比）；真机 Franka 单臂平均 83%、双臂平均 71%（HybridVLA-dif 80%/66%；π0 2.6B 45%/55%；CogACT 单臂 61%）；作者称仿真/真机平均成功率较前 SOTA 提升 14%/19%；推理频率 6.1 Hz（7B AR 融合）、HybridVLA-dif 9.4 Hz、2.7B 12.3 Hz
- **复现要点**：repo（MIT）提供 `vla.load_vla` 推理与 `scripts/test_toy.py`、训练脚本（需 8×A100、LLaMA-2-7B HF token，写 `.hf_token`）；checkpoint 在百度网盘（稳定性/速度需自备）；RLBench 环境在 repo 内；训练需先大规模机器人预训练（760K 轨迹/10K A800 小时）才能复现 74%；建议直接用已发布 checkpoint 做推理/消融
- **局限/适用边界**：混合而非纯 AR；推理仍受 AR 串行拖累（7B 融合仅 6.1 Hz，需要 dif 变体才 9.4 Hz）；协同训练稳定性敏感（消融中 Ex5 掉到 0.22 成功率）；预训练成本 10K A800 小时；权重经百度网盘、LLaMA-2 需单独授权；真机评测为单任务设定、任务数有限；未报告推理显存与 LLM 外 action head 的具体参数
- **调研判断**：回答「AR 与 diffusion 能否在同一模型互补」的重要对照；核心启示是纯 AR 的离散化/精度问题可用同权重 diffusion 路补足，同时保留 AR 的 token-level 推理，但推理速度与训练复杂度上升。适合作为 starVLA action head 的设计对照，不建议作为首选复现对象

<!-- /paper -->

<!-- paper:P11 -->

### P11 | Chain-of-Action：反向轨迹自回归与连续动作 token

- **发表**：2025-06（arXiv:2506.09990；NeurIPS 2025 录用）
- **机构/来源**：ByteDance Seed、阿德莱德大学、新加坡国立大学、中科院、CSIRO
- **论文链接**：[arXiv:2506.09990](https://arxiv.org/abs/2506.09990)
- **代码链接**：[ByteDance-Seed/Chain-of-Action](https://github.com/ByteDance-Seed/Chain-of-Action)
- **项目页**：无独立项目页（论文与仓库 README 含演示与一键评测入口）
- **代码核验**：官方完整（训练/评测脚本、Hydra 配置、HF 权重 `Solomonz/Chain-of-Action` 与数据集 `Solomonz/Chain-of-Action`，一键 `bash scripts/eval.sh task=push_button` 自动下载权重/数据）；Apache-2.0；最近更新 2025-12-13；核验日期 2026-12-16
- **基础模型**：无预训练 VLM 底座；ImageNet 预训练 ResNet-18 多视角视觉编码器 + 从零训练的 Transformer encoder-decoder（4 层 encoder、7 层 decoder，含 multi-token prediction 辅助头）；连续动作 token 由线性 encoder/decoder 映射（非离散 codebook）；无语言指令条件（每任务 specialist 策略）
- **参数量**：论文未报告总参数量/可训练参数量；从零训练（仅 ResNet-18 用 ImageNet 预训练）；每任务数据为数十条演示（RLBench/真机 35–81 demos）
- **研究问题**：主流正向 next-step/chunk 预测是局部到全局，长程执行时误差逐步累积；如何把轨迹生成改为显式目标导向（从目标关键帧动作倒推），同时保持连续动作精确度与可变长轨迹
- **核心方法**：Trajectory Autoregressive Modeling：首个 token 为任务目标的稳定关键帧动作（goal 编码），后续动作 token 反向自回归生成，直到预测动作足够接近当前夹爪状态（dynamic stopping）；连续动作 token（线性投影 latent）+ 反向时序 ensemble + multi-token prediction 平衡 chunk 建模与全局结构；encoder-decoder Transformer 以多视角图像+状态为条件
- **数据与评测**：RLBench-10 / RLBench-18 / RLBench-60（4 视角 128×128，Franka Panda，脚本演示；每任务单 H100 训练）；真机 Fetch 7-DoF 移动操作机器人 8 个厨房任务（每任务 35–81 条人类演示、10 trials）；对比 ACT、Diffusion Policy、Octo、PerAct、3D Diffuser Actor、RVT-2 等；仿真与真机均为 specialist 策略
- **关键结果（论文声称）**：RLBench-10 平均成功率 0.756（ACT 0.488、DP 0.416、Octo 0.644）；RLBench-18 平均 0.552（ACT 0.389、DP 0.326）；RLBench-60 上相对 ACT 在 81.7% 任务上更高；真机 8 个厨房任务平均 0.613 vs ACT 0.463（+15%）；反向 ensemble 将无 ensemble 的 0.756 提升（消融）；空间泛化优于对照；真机策略在带 4070 的笔记本上 10 Hz 运行，PD 控制器 1000 Hz
- **复现要点**：`conda create -n coa python=3.9` + `bash scripts/init.sh`（装依赖与 RLBench）；一键评测自动下载 HF snapshot/数据；训练脚本 `scripts/train.sh`；真机部署需 Fetch/ROS 与绝对末端位姿控制器；单 H100/任务训练，资源门槛不高；Apache-2.0 可商用
- **局限/适用边界**：不是 VLM/VLA——无语言条件、无预训练底座、每任务独立训练 specialist，跨任务/场景/指令泛化有限；依赖关键帧启发式与动态停止阈值；动作 token 是连续 latent，需联合训练 encoder/decoder/多 token 预测头；真机仅 Fetch 单任务厨房评测；RLBench 使用脚本演示，与人类演示差距需注意
- **调研判断**：不在 VLM-VLA 正统路线上，但提供了「反向轨迹自回归 + 连续动作 token + 多 token 预测」的另类 AR 解码范式，对缓解 AR 误差累积与 chunk 设计有直接借鉴意义；如 starVLA 考虑改 AR 动作输出方向，值得精读其反向建模与 ensemble；主线复现仍优先 π0-FAST/G0.5

<!-- /paper -->

<!-- paper:P12 -->

### P12 | Spec-VLA：VLA 投机解码与松弛接受

- **发表**：2025-07（arXiv:2507.22424 v2；EMNLP 2025 主会录用）
- **机构/来源**：清华大学 NICS-EFC、澳门大学、Infinigence AI 等
- **论文链接**：[arXiv:2507.22424](https://arxiv.org/abs/2507.22424)
- **代码链接**：[PineTreeWss/SpecVLA](https://github.com/PineTreeWss/SpecVLA)
- **项目页**：无独立项目页（论文与 README 含全部代码/权重下载）
- **代码核验**：官方完整（基于 OpenVLA 的完整代码、`specdecoding` 实现、4 套 LIBERO draft checkpoints（Google Drive）、draft 数据生成与训练脚本、实验脚本）；MIT；最近更新 2025-12-16；核验日期 2026-12-16
- **基础模型**：主模型 OpenVLA（Prismatic-7B，7B VLM）冻结验证；draft model 继承 Eagle-2 的轻量 draft 结构、tree attention 与 dynamic draft tree（最大 50 节点、深度 4、top-8 候选）；仅训练 draft，不微调 backbone 全参；动作是 OpenVLA 的离散动作 token（每步 7 维动作离散词表）
- **参数量**：主模型 OpenVLA-7B（总参数 7B）；draft 模型参数量未报告；可训练参数仅 draft 模型（backbone 冻结；具体可训练数未报告）
- **研究问题**：自回归 VLA（如 OpenVLA）逐步解码动作 token 延迟高；LLM 投机解码直接迁移到 VLA 时，动作预测困难 + greedy 解码导致收益很小；如何在 VLA 场景下提升接受长度并加速而不明显损失成功率
- **核心方法**：将投机解码引入 VLA：轻量 draft model 一次提出多个候选动作 token（tree attention 并行候选），主 VLA 一次前向并行验证；提出基于动作 token 相对距离的 relaxed acceptance（阈值 r 允许语义相近的 draft action token 被接受），提升 acceptance length；draft 用冻结目标模型生成的数据训练（Eagle-2 式特征/隐藏状态对齐）；无需改 VLA 架构，可与量化结合
- **数据与评测**：LIBERO 四套（Goal/Object/Spatial/Long，每任务 50 trials；50 trials/task）；对比 AR 基线、直接应用 SD（non-relaxed）、relaxed SD；额外分析 acceptance length 分布、位置接受率、与 int8/int4 量化组合；训练 draft 用 4×Tesla A100 (80G)、6 小时、bs16；测速在 A100-80G
- **关键结果（论文声称）**：平均 acceptance length 2.10 → 2.94（+44%），相对 OpenVLA AR 基线最高 1.42× 加速（论文摘要 1.42×；README 写 22–42% acceleration）；relaxed SR：LIBERO-Goal 74.4%（AR 78.0%）、Object 85.0%（89.0%）、Spatial 85.8%（85.0%）、Long 55.0%（52.0%）——有升有降、总体接近，论文称不损成功率；直接 SD 仅 1.08–1.15×；int8/int4 量化反而更慢，但可与 Spec-VLA 叠加
- **复现要点**：repo MIT；`pip install -r requirements-min.txt` → `cd openvla && pip install -e .`；按 README 先运行 `train-scripts/ge_data_all_openvla_goal.py` 等生成 draft 数据，再训练 draft（约 6 h / 4×A100 80G），最后评测；4 套 LIBERO draft checkpoints 可直接下载使用；需自备 OpenVLA-7B 权重与 LIBERO 环境；无真机实验
- **局限/适用边界**：仅 LIBERO 仿真、无真机；未处理 action chunking；relaxed acceptance 是近似接受（Goal/Object 成功率略降，Long 略升），精度-速度需按阈值 r 调节；draft 需按任务 suite 单独训练/下载；同时容纳 draft+7B target 显存；代码基于旧版 OpenVLA，新模型需改适配
- **调研判断**：VLA 投机解码的开山工作，工程门槛低、代码许可清晰（MIT），适合作为加速实验基线；与 TrailBlazer-R 对比：Spec-VLA 是 token 级 draft + 距离松弛接受，TrailBlazer-R 是动作分量级 non-AR draft + 控制器容差验证。两者都说明 AR VLA 可在小幅精度代价下获得约 1.4× 加速

<!-- /paper -->

<!-- paper:P13 -->

### P13 | TrailBlazer-R：动作分量级投机解码加速 WorldVLA/RynnVLA-002

- **发表**：2026-11（arXiv:2611.36064；预印本；香港城市大学、MBZUAI）
- **机构/来源**：City University of Hong Kong、Mohamed bin Zayed University of Artificial Intelligence (MBZUAI)
- **论文链接**：[arXiv:2611.36064](https://arxiv.org/abs/2611.36064)
- **代码链接**：[DanileHaibo/Trailblazer-R](https://github.com/DanileHaibo/Trailblazer-R)
- **项目页**：无独立项目页（README 含结果表、资产下载与评测命令）
- **代码核验**：官方部分/需谨慎（提供 draft 权重 `weights/`、资产下载 `tools/download_assets.py`、WorldVLA/RynnVLA-002 的 LIBERO 评测入口、结果 JSON；README 未给出 drafter 训练入口）；许可：仓库未检出 LICENSE 文件；最近更新 2026-11-26（0 star、社区验证少）；核验日期 2026-12-16
- **基础模型**：目标模型 WorldVLA 与 RynnVLA-002（冻结，保持原架构与参数，离散 AR 动作生成）；三个轻量非自回归 drafter 分别预测平移连续性、旋转连续性、夹爪时机；target 单次 block 因果前向联合验证；draft 在 target 生成的候选动作上训练；目标模型具体参数规模论文未报告（RynnVLA-002 为 Chameleon 级 AR 世界模型）
- **参数量**：目标模型 WorldVLA / RynnVLA-002 的具体参数量未报告；三个 drafter 参数量未报告；可训练参数仅 drafter（target 冻结）
- **研究问题**：自回归 VLA 串行生成动作延迟高；现有加速方法多减少计算但未消除动作生成的串行依赖；如何在不改 target 架构与权重的前提下加速并保持闭环比任务成功率
- **核心方法**：把 7 维动作预测拆成三个行为子任务（平移连续性、旋转连续性、抓取时机），由轻量 non-AR drafter 提前生成候选动作路径；target 模型在共享动作上下文中一次因果前向联合验证；controller-aware verification 用物理单位容差 + 夹爪状态一致判定接受完整动作（近似 speculative decoding），取代纯 token 级接受
- **数据与评测**：LIBERO 四套，每套 500 episodes（10 任务 × 50 initial states）；目标 WorldVLA 与 RynnVLA-002；对比 native AR、既有 VLA 加速方法、π0-FAST 等参考；硬件 NVIDIA L20 服务器（4×L20 训练 drafter）+ Jetson AGX Orin 64GB 边缘部署（LIBERO-Spatial 选定任务）；评测任务完成耗时、加速比与成功率
- **关键结果（论文声称）**：论文表 II 配对评测：WorldVLA native 平均 77.7% → 77.6%（1.44×），RynnVLA-002 93.2% → 93.0%（1.42×）；四 suite 平均 1.42–1.44× 任务完成加速，成功率平均差 ≤0.2 pp；L20 上 WorldVLA 74.8 s → 51.9 s、RynnVLA-002 72.5 s → 51.1 s；Jetson AGX Orin 64GB 上选定 Spatial 任务 1.42–1.52×；仓库 README 另给出一组独立结果（WorldVLA 四套平均 74.1% → 74.2%、1.58×；RynnVLA-002 92.8% → 91.1%、1.41×；逐 suite 1.29–1.87×），与论文配对评测口径不同，需以论文/仓库 JSON 为准
- **复现要点**：Linux + NVIDIA GPU 约 48 GB + CUDA 12.1 + EGL + Python 3.10；`bash tools/setup_external.sh` 准备 external WorldVLA/LIBERO；WorldVLA 与 RynnVLA-002 建议分两个 venv；`python tools/download_assets.py --model worldvla --output "$TB_ASSETS"`（约 56 GB/模型）；draft 权重随仓库 `weights/` 提供；评测命令：`python -m rynnvla.evaluate --official-repo external/rynnvla --libero-repo external/LIBERO --base-path "$TB_ASSETS/rynnvla/VLA_model_256" --tokenizer-path "$TB_ASSETS/worldvla/base_model" --image-tokenizer-path "$TB_ASSETS/worldvla/chameleon/tokenizer"`；`--mode native/spec` 可单跑一侧
- **局限/适用边界**：近似接受可能改变动作分布（仅 LIBERO 平均接近，逐 suite 仓库结果 WorldVLA 有 +0.4 到 -1.2 pp 波动，RynnVLA-002 明显下降 92.8→91.1）；仅验证 WorldVLA/RynnVLA-002 两个目标模型；Jetson 仅选部分 Spatial 任务；仓库无 LICENSE、0 star、README 为中文，drafter 训练代码未在 README 给出；论文与仓库结果表口径不一致（配对评测 1.42–1.44× vs README 1.29–1.87×），复现需固定协议
- **调研判断**：2026 年 AR VLA 加速的新方向——用动作物理分量设计 drafter + 控制器语义容差，免改 target、部署轻量；若 starVLA 输出离散 AR 动作（WorldVLA/RynnVLA 类），可直接借鉴三分支 draft+block 验证；代码只覆盖推理/评测且许可缺失，适合作为实验基线而非生产依赖

<!-- /paper -->

### 5.4 横向对比

| 工作                       | 基础模型                                                    | 参数量（总/可训练）                                        | 动作输出                                                  | 训练数据                                                                   | 评测环境                                                                                   | 关键优势                                                                         | 代码完整度                                          | 最适合的场景                                              |
| -------------------------- | ----------------------------------------------------------- | ---------------------------------------------------------- | --------------------------------------------------------- | -------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------ | -------------------------------------------------------------------------------- | --------------------------------------------------- | --------------------------------------------------------- |
| P01 ORA                    | Qwen3.5-9B（24 GDN + 8 全注意力，1M context）               | 总 9B / 冻结 12.6M FSQ decoder；其余可训练数未报告         | 离散 FSQ action token（5 token = 5 步 30 Hz 双臂动作块）  | ~96% 真机双臂遥操作（近 2,000 任务）+ ~3% 仿真 + ~1% 合成 + ABC 仿真 RL    | ABC 29 任务（580 trials）、75 桌面推理任务（1,500）、104 任务、9 个 VLM 基准、真机 Gallery | 实时 30 Hz、167 ms 周期、1M 上下文、推理/动作同流、Dr. GRPO RL、开源权重与推理栈 | 官方部分（推理/评测；训练 RL 未发布）               | 实时长程双臂操作、长上下文推理-动作交错、RL 后训练研究    |
| P02 G0.5                   | Qwen3.5 2B VLM（VLM-as-Actor）                              | 底座 2B / 总参、可训练参数未报告                           | 离散 VQ ActionCodec token（27-D 跨本体动作空间，活跃组）  | 14 本体机器人数据 + web/embodied VQA；DROID 后训练                         | LIBERO、RoboTwin 2.0、SimplerEnv-Bridge、DROID、BEHAVIOR-1K、R1-Lite/Pro 真机、PP Bench    | 单 decoder 生成 CoT+动作、跨本体 codec、权重/微调/评测全开源、7 基准强           | 官方完整（非商用许可）                              | 跨本体通用 VLA、可解释 CoT、预算有限想跑 2B 自回归        |
| P03 PEAR                   | Qwen3.8-27B 推理模型（文本生成末端位姿）                    | 总 27B / 可训练未报告                                      | 文本 CoT + 下一末端位姿（IK 执行）                        | 纯仿真 RL：LIBERO 四 suite + RoboDojo 2 任务，无演示                       | LIBERO、LIBERO-Plus/Pro、RoboDojo、RoboLab-120、真机双臂 YAM/SO-101、9 通用基准            | RL-only 无演示、长上下文、sim-to-real 迁移、Apache-2.0 训练/部署/权重全开源      | 官方完整（Apache-2.0）                              | 推理模型做 robot-use agent、RL 后训练、强泛化/指令跟随    |
| P04 AR-VLA                 | PaliGemma-3B + 300M AR action expert                        | 3.3B（3B+300M）/ 可训练数未报告                            | 连续动作 token 因果序列（非离散词表）                     | BridgeV2（generalist）+ PushT/ALOHA specialist + 动作-only 预训练          | SimplerEnv Visual Matching、真机 WidowX、PushT/ALOHA、PushT2/Stack3                        | 连续 AR、Hybrid KV/DTR 处理感知滞后、历史感知与平滑、LeRobot 易集成              | 官方完整（无 LICENSE）                              | 高频控制、需长历史/平滑轨迹、替换 action head             |
| P05 π0-FAST               | PaliGemma-3B（π0 VLM）                                     | 约 3B / 约 3B（全参微调）                                  | DCT+BPE 动作 token（1024 词表，30–60 token/秒 chunk）    | 10k 小时机器人数据（DROID 15 Hz、50 Hz 折叠等）；FAST+ 1M 轨迹             | LIBERO + 真机多任务（DROID 零样本定性）                                                    | 最成熟开源栈（openpi）、Apache-2.0、训练省 5×、checkpoint/训练/评测齐全         | 官方完整（Apache-2.0）                              | 首个复现、DROID/LIBERO 微调、AR 动作 tokenization 基线    |
| P06 SpatialVLA             | PaliGemma2 + Ego3D + Adaptive Action Grids                  | 论文未报告 / 未报告（权重名 4b）                           | 离散空间动作 token（自适应 3D 网格，12 token/4 步）       | 1.1M 真实机器人 episodes（OXE 子集 + RH20T）                               | SimplerEnv、WidowX、LIBERO、真机 Franka/WidowX 等                                          | 3D 空间先验 + 自适应网格可重离散化、HF 直接加载、20 Hz/8.5 GB                    | 官方完整（无 LICENSE）                              | 空间动作表征、新本体动作网格适配、轻量推理                |
| P07 UniVLA（OpenDriveLab） | Prismatic-7B + task-centric latent action VQ                | 总参未报告 / 后训练约 123M（含 12.6M head；decoder 10.8M） | 潜动作 token 自回归 + 轻量 decoder 输出连续 chunk         | OpenX + GNM + Ego4D 人类视频；960 A100-hours 预训练                        | LIBERO、CALVIN、SimplerEnv、Room2Room、真机                                                | 无动作视频/人类视频预训练、token 紧凑 16^4、成本低、跨本体                       | 官方完整（Apache-2.0）                              | 利用无动作视频预训练、跨本体迁移、低成本后训练            |
| P08 UniVLA（BAAI）         | Emu3 同构统一多模态 AR                                      | 8.5B / 8.5B 全参                                           | 离散 FAST 动作 token（与图像/语言同序列）                 | 622K 机器人视频世界模型后训练 + 机器人数据微调                             | CALVIN、LIBERO、SimplerEnv-Bridge、真机 ALOHA、NAVSIM                                      | 全模态统一 AR、世界模型后训练、LIBERO 95.5/CALVIN 4.63                           | 官方完整（无 LICENSE；论文 CC BY-NC-SA）            | 多模态统一建模、世界模型+策略一体、强仿真指标             |
| P09 RynnVLA-002            | Chameleon（统一图像/文本 AR）+ 连续 Action Transformer head | 未报告 / 未报告                                            | 离散 AR 动作 token（可加连续 head 输出）                  | LIBERO（无预训练）+ 真机 LeRobot SO100（248/249 demos）+ video-action 数据 | LIBERO 四套、真机 LeRobot SO100、world modeling                                            | AR 动作世界模型、action attention mask、离散/连续可切、权重+训练开源             | 官方完整（README 徽标 Apache-2.0，无 LICENSE 文件） | 世界模型/动作图像联合建模、AR 误差累积研究、LIBERO 强基线 |
| P10 HybridVLA              | Prismatic VLM（LLaMA-2-7B / Phi-2 2.7B）                    | 7B 或 2.7B / LLM+MLP（未细列）                             | 同一 LLM 内离散 AR token + diffusion 连续动作融合         | 35 数据集 / 760K 轨迹 / 33M 帧（OXE+DROID+ROBOMIND），10K+ A800 h          | RLBench 10 任务、真机 Franka/AgileX、泛化实验                                              | AR 推理 + diffusion 精度互补、同权重双路、真机/仿真强                            | 官方完整（MIT）                                     | 研究 AR/diffusion 混合 head、精度优先且可接受较低频率     |
| P11 Chain-of-Action        | 无 VLM；ResNet-18 + 4/7 层 Transformer                      | 未报告 / 从零训练                                          | 连续动作 token（反向自回归整条轨迹）                      | RLBench 脚本演示；Fetch 真机 8 任务 35–81 demos/任务                      | RLBench-10/18/60、真机 Fetch 厨房 8 任务                                                   | 反向轨迹 AR、连续 token、动态停止、多 token 预测、Apache-2.0                     | 官方完整（Apache-2.0）                              | 动作级 AR 解码/误差累积研究、低算力 specialist 策略       |
| P12 Spec-VLA               | OpenVLA-7B（冻结）+ Eagle-2 式 drafter                      | 主模型 7B / 仅 draft（未报告）                             | 离散动作 token（投机解码 + 松弛接受）                     | LIBERO 四套 + 主模型生成数据训练 draft（4×A100 6h）                       | LIBERO 四套（50 trials/task，A100 测速）                                                   | 免改架构、仅训 draft、最高 1.42×、MIT、4 套 draft ckpt                          | 官方完整（MIT）                                     | AR VLA 推理加速、token 级投机解码基线                     |
| P13 TrailBlazer-R          | WorldVLA / RynnVLA-002（冻结）+ 三分支 drafter              | 目标与 drafter 参数量均未报告                              | 离散 AR 动作（平移/旋转/夹爪分量 draft + 控制器容差接受） | LIBERO 四套（500 eps/suite）+ target 生成动作训练 drafter（4×L20）        | LIBERO 四套、Jetson AGX Orin 64GB                                                          | 免改 target、动作物理分量 draft、1.42–1.44×、可上边缘设备                      | 官方部分/需谨慎（无 LICENSE，无训练入口）           | 离散 AR 世界模型加速、边缘部署实验                        |

> 可比性说明：LIBERO（四套各 10 任务、常 50 trials/task 或 500 episodes/suite，且是否预训练/微调数据差异大）、SimplerEnv（Bridge-WidowX vs Google Robot 协议不同）、CALVIN（ABC→D vs ABCD→D）、DROID（零样本真机 vs 微调）、BEHAVIOR-1K（Task Success Score）、ABC（29 任务×20 seeds）、各工作自采真机任务均不可直接横比；例如 LIBERO 平均已被 G0.5（98.9%）、RynnVLA-002 Continuous（97.4%）、UniVLA BAAI（95.5%）、OpenDriveLab UniVLA（95.2%）推到接近饱和，而 SimplerEnv-Bridge 上 G0.5 为 87.3%、BAAI UniVLA 69.8%，AR-VLA 在 SimplerEnv Visual Matching 为 61.5%——差异同时包含任务集难度、预训练数据、动作表示与训练预算。另：参数量口径是否包含冻结视觉编码器、动作 expert/head/drafter、teacher/量化权重均不一致，比较时必须注明。

### 5.5 趋势、分歧与空白

- **趋势 1（token 流回归 + 动作 token 压缩）**：AR VLA 从逐维 binning（RT-2/OpenVLA）→ DCT+BPE（π0-FAST/FAST+）→ 学习式 VQ/FSQ（G0.5 ActionCodec、ORA 4096 codes + 5 token/chunk、SpatialVLA 自适应网格、BAAI UniVLA 用 FAST 动作 token）演进；共同目标是把动作块压到极短序列以降低 AR 解码延迟。
- **趋势 2（VLM 从编码器回归决策者）**：G0.5、ORA、BAAI UniVLA、RynnVLA-002 都把「推理/世界预测/动作」放进同一个 AR 流；G0.5/ORA 进一步证明 CoT 与动作共享权重可以零样本提示调节动作粒度，而不是外挂 planner。AR-VLA 则用连续 AR action expert 在另一条轴上实现「动作专家自己记住历史」。
- **趋势 3（RL 成为 2026 新主线）**：ORA 用 Dr. GRPO 直接在 reasoning+action token 上做 on-policy RL；PEAR 用 RURL 在纯仿真、零演示下 RL 训练 27B 模型并迁移真机；RynnVLA-002/WorldVLA 仍以监督学习为主。AR 的精确 log-probability 使其天然适配 RL，这是相对 diffusion 的结构性优势（G0.5/ORA 均强调）。
- **趋势 4（长上下文与记忆）**：ORA（1M token，24 GDN 线性层 + 8 全注意力 + selective KV eviction）、AR-VLA（Hybrid KV Cache + DTR）、G0.5（视觉记忆 6 帧/5 s）、PEAR（160k–260k 上下文）都在解决「分钟级长程 + 高频控制」的上下文窗口问题；KV 驱逐/重锚定成为新工程关键词。
- **趋势 5（AR 解码加速成为独立子方向）**：Spec-VLA（token 级 draft + 距离松弛接受，1.42×）、TrailBlazer-R（动作分量级 non-AR draft + 控制器容差，1.42–1.44×）、以及未达代码门槛的 PD-VLA（Jacobi 并行）、BlockVLA（block diffusion）、FASTer（block-wise AR + 轻量 expert）、VSpark（投机解码）；共同矛盾是「无损 vs 近似接受」与「是否需要重训 backbone」。
- **分歧/反例 1（纯离散 AR 的边界）**：π0-FAST 论文承认 AR 每 chunk 约 750 ms vs diffusion π0 约 100 ms 的延迟劣势；RynnVLA-002 发现纯离散 AR 动作在真机泛化差、顺序解码慢，真机高分依赖额外连续 Action Transformer head（LIBERO 97.4% 是连续头，纯离散 93.3%）；WorldVLA 发现 AR 动作块误差累积→ action attention mask；HybridVLA 用 diffusion 路补精度（RLBench 74% vs 纯 AR 62%）。反方是 G0.5（98.9% LIBERO / 82.5% DROID）与 ORA（30 Hz 实时、72.6% ABC），说明在压缩 token、长上下文、RL 与高效推理加持下，纯 AR 仍可追平或超过 flow 路线。
- **分歧/反例 2（世界模型是否值得）**：RynnVLA-002/WorldVLA 报告 VLA 与 world model 互相增强；BAAI UniVLA 用 622K 视频做世界模型后训练把 LIBERO Long 从 69.0 拉到 94.0；但两者都未报告推理延迟收益，且 world model 增加训练成本与图像生成质量风险，真实收益需按任务验证。
- **空白 1（统一评测协议缺失）**：LIBERO 已饱和且训练数据不一致（G0.5 预训练含 14 本体、RynnVLA 无机器人预训练、PEAR 无演示 RL、AR-VLA 仅 BridgeV2），缺少「同一数据预算/同一延迟预算下 AR vs flow」的对照；真机长程任务（>1 分钟）评测仍少，ORA 的 ABC 与 G0.5 的 BEHAVIOR 是少数例外。
- **空白 2（误差累积与长 CoT 延迟）**：AR 动作误差累积、KV 驱逐/位置外推在百万 token 下的稳定性、推理-动作切换的实时保证（ORA 167 ms、PEAR xhigh 4.3 s/轮、可到 32k CoT token）缺统一理论/基准；PEAR-Fast 的长度惩罚与 ORA 的 5-token 固定预算代表两种不同解法。
- **空白 3（动作 tokenizer 与模型联合 scaling）**：FAST/G0.5/ORA/RynnVLA 的 tokenizer 差异巨大（DCT+BPE、VQ ActionCodec、FSQ、Chameleon token），但缺「token 数/词表大小 vs 成功率 vs 延迟」的跨模型 scaling 曲线；跨本体统一动作空间（27-D）只在 G0.5 少量本体验证。
- **空白 4（许可与可复现）**：2026 最强的两个开源 AR 系统里，ORA 训练/RL 未发布，G0.5 为非商用许可；另有 4 篇官方仓库无 LICENSE、1 篇徽标与仓库不一致（RynnVLA-002）；π0-FAST 的 DROID 训练是近似实现且论文许多真机结果只给视频/图表；这会直接影响二次开发与商用复现路径。

## 6. 结论

| 研究问题 | 结论                                                                                                                                                                                                                                                                                                                                                                            | 主要依据                                 |
| -------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------- |
| RQ1      | 2025–2026 AR VLA 已形成四条路线：A 原生 token 流 VLM-as-Actor（π0-FAST、SpatialVLA、两篇 UniVLA、RynnVLA-002、G0.5、HybridVLA）；B 连续/潜动作 AR（AR-VLA、OpenDriveLab UniVLA、非 VLM 的 Chain-of-Action）；C 长上下文/实时 + RL（ORA、PEAR）；D 解码加速（Spec-VLA、TrailBlazer-R）。动作表示从离散分箱走向 DCT+VQ/FSQ 极致压缩与连续 latent 两种对立方案                   | §5.1 分类全景、§5.3 卡片、§5.4 对比表 |
| RQ2      | 13/13 有官方仓库或官方项目页；完整度分层：Apache-2.0/MIT 且含训练+权重+评测的有 π0-FAST（openpi）、PEAR、G0.5（非商用）、OpenDriveLab UniVLA、HybridVLA、Chain-of-Action、Spec-VLA；部分/受限：ORA（推理完整、训练/RL coming soon）、TrailBlazer-R（仅推理/评测+draft 权重）；无 LICENSE 风险：SpatialVLA、AR-VLA、BAAI UniVLA、TrailBlazer-R，RynnVLA-002 徽标与仓库不一致    | §5.2 总表、各卡片「代码核验」、§7      |
| RQ3      | AR 的长期优势是概率精确、可原生长上下文/CoT、兼容 RL；主要短板是串行延迟（π0-FAST ~750 ms/chunk、PEAR xhigh ~4.3 s/轮）与离散化/误差累积（RynnVLA-002/WorldVLA 已实测）。2026 前沿用混合注意力+KV 驱逐（ORA）、RL（ORA/PEAR）、连续 AR expert（AR-VLA）、投机/并行解码（Spec-VLA/TrailBlazer-R）缓解；空白在统一延迟-成功率评测、跨本体 token scaling、百万 token 稳定性与许可 | §5.5 趋势/分歧/空白、§7                |

**推荐阅读顺序**：P01 ORA（先看项目页 Gallery `shelf-two-boxes` 理解 5-token action chunk 与 reasoning 交错，再读 README/代码）→ P02 G0.5（完整 VLM-as-Actor 配方与 7 组 benchmark）→ P05 π0-FAST（动作 tokenizer 与 openpi 全家桶）→ P04 AR-VLA（连续 AR action expert 与频率解耦）→ P03 PEAR（RL-only robot-use agent）→ P12/P13（加速）→ P06/P07/P08/P09/P10/P11（按需）。

**推荐复现顺序**：P05 π0-FAST（Apache-2.0、3B、openpi 训练/权重/评测入口最全，先跑 LIBERO/DROID 推理与微调）→ P02 G0.5（2B、单卡推理+微调、7 基准，需确认非商用许可）→ P04 AR-VLA（LeRobot 集成、SimplerEnv 61.5% 对照，需作者确认许可）→ P12 Spec-VLA（MIT、4 套 draft 权重可直接测 1.42×）→ P01 ORA（仅推理/Sim playground；训练等开源）→ P03 PEAR（多卡 H100/GB300 才考虑训练）。

## 7. 问题、风险与未覆盖项

- **ORA 证据风险**：截至 2026-12-16 无 arXiv/同行评审论文，技术报告标注 `coming soon`，所有数字（72.6% ABC、30 Hz、58.6 ms、1M context 等）来自官方项目页/README 自报，未独立复核；训练与 RL 代码未发布（Training / Reinforcement learning 均 Coming soon）；项目页与 GPT-6.2 Astra/Claude Fable 5.2 的对比已被页面自己标注为训练数据/输入/时限不同、不可直接比较。
- **代码与许可风险**：SpatialVLA、AR-VLA、BAAI UniVLA、TrailBlazer-R 仓库未检出 LICENSE（GitHub API 无 SPDX）；RynnVLA-002 README 徽标标 Apache-2.0 但根目录无 LICENSE 文件；G0.5 为非商用 G0.5 Community License（含专利与授权硬件限制条款），商用需另行授权；HybridVLA 训练需 LLaMA-2 HF 授权、权重走百度网盘；openpi 的 DROID 训练流程被 README 称为近似开源实现；PEAR/ORA 权重量化版本（NVFP4/FP8）需特定 GPU（Blackwell/Ada 等）才能发挥性能。
- **证据与可比性风险**：各工作评测协议差异大（LIBERO 是否预训练、每任务 50 trials vs 500 episodes/suite、SimplerEnv Google vs WidowX、CALVIN ABC→D vs ABCD→D、BEHAVIOR-1K TSS、ABC 29×20 seeds、DROID 零样本真机 vs 微调、自采真机任务数量不一）；LIBERO 接近饱和（95%+）导致区分度下降；部分论文只给图表/视频或附录表格（π0-FAST 的 DROID 只有定性视频无系统成功率）；世界模型增益（RynnVLA-002「+50%」为相对值）需要原始实验细节才能横比；论文与仓库结果表存在差异（TrailBlazer-R 论文配对评测 1.42–1.44× vs 仓库 README 1.29–1.87×/平均 1.58×）。
- **复现工程风险**：AR VLA 的 tokenizer 与动作归一化统计、数据集格式强绑定（FAST+、G0.5 ActionCodec、ORA FSQ、Chameleon tokenizer、SpatialVLA grid、UniVLA codebook）；真机复现需要双臂平台与相机布置（ORA YAM + 3 RealSense、G0.5 R1-Lite/Pro、PEAR YAM/SO-101、AR-VLA WidowX）；全量预训练/RL 成本高（SpatialVLA 64×A100×10 天、HybridVLA 10K A800 小时、PEAR 多卡 H100/GB300、ORA 9B+1M context、BAAI UniVLA 8.5B/32×A100 4–5 天）；部分仓库代码/分支较旧（SpatialVLA 主分支 vs lerobot-branch、Spec-VLA 基于旧 OpenVLA）或仅覆盖部分链路（ORA 无训练、TrailBlazer-R 无 drafter 训练入口）。
- **未覆盖**：无官方代码/匿名项目页而排除 9 篇（VSpark、Devol-ONE、Coarse-to-Control、BlockVLA、FASTer、OmniSAT、CoT-VLA、PD-VLA、iFlyBot-VLA，他们可能与正文工作同期或更强，但无法过代码硬门槛）；边界外 7 篇（Dense Policy、FreqPolicy、Meituan-Robotics-0、TAPESTRY、FlashVLA、OpenRUA、uni-robot-agent）；合并 1 篇（WorldVLA 归入 RynnVLA-002）；未纳入自动驾驶 AR VLA（AutoVLA、Trailblazer、AR driving VLA 等）、π0.7/GR00T 2/π*0.6 等 2026 flow+RL 模型（非 AR，仅趋势参照）、以及纯动作分词器（见 `action-tokenizer-survey_2026-12-15.md`）。
- **未验证项**：全文仅做静态核验（论文/项目页/仓库/许可/链接），未在本机安装依赖、未运行任何推理或训练、未复跑任何 benchmark 数字；代码最近更新时间与许可状态基于 2026-12-16 的 GitHub API/README 检查（部分 GitHub API 调用限流，链接可达性由 `verify_links.py` 独立确认）；Hugging Face 权重/模型卡仅按仓库文本引用，未逐个打开核验（本环境访问 HF 较慢，未将其写入外链）。

## 8. 后续工作

| 优先级 | 事项                                                                                                                                               | 针对论文      | 验证方式                                                                                                                       |
| ------ | -------------------------------------------------------------------------------------------------------------------------------------------------- | ------------- | ------------------------------------------------------------------------------------------------------------------------------ |
| P0     | 在 LIBERO 上用 openpi 跑通 π0-FAST base/DROID 推理与 LIBERO 微调，记录成功率与单 chunk 延迟（目标复现论文 ~30–60 token/chunk、750 ms@4090 量级） | P05           | 记录 `examples/libero` 评测成功率、chunk 延迟与 GPU 显存；与 openpi/论文数值对照并注明数据/配置差异                          |
| P0     | 审阅 G0.5 许可后，用 `g05-libero` / `g05-robotwin20` 权重复现 LIBERO 98.9%、RoboTwin 2.0 93.3%，并测 2B 模型单卡延迟                           | P02           | 跑通推理/`scripts/run/finetune.sh`，记录成功率、显存、延迟；对照论文表 3                                                     |
| P1     | 在 LeRobot + SimplerEnv 复现 AR-VLA generalist（BridgeV2 权重），对照论文 61.5% 与 π0-FAST*/π0.5* 49.0/51.0                                      | P04           | 用官方 LeRobot 命令跑 SimplerEnv Visual Matching 4 任务，记录每任务成功率与动作平滑度；先解决 LICENSE 问题                     |
| P1     | 在 LIBERO 复现 Spec-VLA 的 4 套 draft checkpoint，实测 acceptance length/speedup 与 SR 权衡；再尝试接入自有 AR VLA                                 | P12           | 记录 AR vs Spec-VLA（non-relaxed/relaxed）SR、acceptance length、speedup；验证 MIT 代码与旧 OpenVLA 兼容性                     |
| P1     | 精读 ORA 项目页 Gallery（shelf-two-boxes 等）与代码，整理 5-token FSQ codec + selective KV eviction + Dr. GRPO 的可迁移模块；跟踪技术报告发布      | P01           | 下载 NVFP4/FP8 权重在可用 GPU 上跑 HF Space/仿真 playground；复现 LMMS 评测；若训练代码发布再排 RL 小规模实验                  |
| P2     | 在单卡 GB300/RTX 5090 或 H100 节点上评估 PEAR 部署栈与 LIBERO 小规模 RL（如算力允许）                                                              | P03           | 用官方 install/deploy 文档跑 LIBERO 评测 1.6%→（部分步）验证训练曲线与推理延迟；记录显存/吞吐                                 |
| P2     | 对比 RynnVLA-002 离散 vs 连续 head、WorldVLA/RynnVLA-002 + TrailBlazer-R 在 LIBERO 的成功率/耗时，量化纯 AR 的误差累积与加速收益                   | P09、P13      | 复跑 LIBERO 四套 500 episodes，记录 Discrete/Continuous、native/spec 的 SR、耗时与加速比；固定评估协议后对照论文与 README 差异 |
| P2     | 把 G0.5/ORA 的 token 预算与延迟做成内部基线表，评估迁移到 starVLA 现有架构（动作 tokenizer、chunk 长度、KV 策略）的可行性                          | P01、P02、P04 | 对比自有 QwenPI/pi05 系列在 LIBERO/RoboTwin 的吞吐与成功率；输出设计评审文档                                                   |

## 9. 附录

### 9.1 检索与筛选记录

- 检索日期：2026-12-16；工具：`agent_skills/research-survey/search_arxiv.py`（raw query）、web 搜索（仅用于发现候选与核对元数据，结论均回到论文/官方仓库）、arXiv abs/HTML、GitHub 官方仓库与项目页。
- 检索式与命中（`--since 2024-12-01 --raw-query --max 60`，截至 2026-12-16）：

| 检索式                                                                | 命中条数                            |
| --------------------------------------------------------------------- | ----------------------------------- |
| `all:"autoregressive vision-language-action"`                       | 14                                  |
| `all:"action tokens" AND all:robot`                                 | 59                                  |
| `all:"discrete action" AND all:"vision-language-action"`            | 40                                  |
| `all:"autoregressive" AND all:robot AND all:manipulation`           | 50                                  |
| `all:"vision-language-action" AND all:"discrete"`                   | 59                                  |
| `all:"vision-language-action" AND all:"reasoning" AND all:"action"` | 57                                  |
| `all:"robot foundation model" AND all:"autoregressive"`             | 9                                   |
| `all:VLA AND all:"autoregressive"`                                  | 60（触达上限）                      |
| 合计（含重复）                                                        | 348 条命中；按 arXiv ID 去重 270 篇 |

- 筛选计数：去重候选 270 → 标题/摘要筛选并进入全文/元数据深度核验 30（含 ORA 官方项目页直查）→ 纳入 13。
- 无官方代码排除 9 篇：VSpark 2611.22666、Devol-ONE 2609.32193、Coarse-to-Control 2606.07107、BlockVLA 2605.13382、FASTer 2512.04952、OmniSAT 2510.09667、CoT-VLA 2503.22020、PD-VLA 2503.02310、iFlyBot-VLA 2511.01914（均不进入正文与推荐）。
- 边界外 7 篇：Dense Policy 2503.13217、FreqPolicy 2506.01583（非 VLM 纯动作策略）；Meituan-Robotics-0 2611.08577（最终 flow matching policy）；TAPESTRY 2610.36823（视频 diffusion backbone）；FlashVLA 2608.27384（flow matching 流式解码）；OpenRUA 2610.02459、uni-robot-agent 2611.01560（编码/ROS agent harness，非动作 token AR VLA）。
- 同系列合并 1 篇：WorldVLA 2506.21539 并入 P09 RynnVLA-002（代码仓库已由 WorldVLA 升级为 RynnVLA-002，两项工作共享评测与代码线）。
- ORA 不在 arXiv 检索命中中：由用户提供官方项目页线索，按官方项目页 + GitHub 仓库 + README 纳入；截至 2026-12-16 技术报告仍未上线。

### 9.2 链接与结构校验

- `validate_survey.py`：通过；13 篇论文卡片，0 error，8 warning（8 warning 均为「已发表 13–23 个月，注意优先选择近 12 个月工作」的提醒，所有卡片均在 24 个月时间窗内；P01–P04、P13 为近 12 个月工作）。
- `verify_links.py --report ... --github`：通过 43/43 项，0 error，0 warning（外链可达性与 GitHub 元数据均正常；首次运行时 GitHub 网页/项目页出现 3 次偶发 TLS 握手超时，重试后全部恢复 HTTP 200）。
- `check_docs.py docs`：通过（本文位于 `docs/survey/`，已登记到 `docs/README.md` 总索引，front matter 与日期一致）。
- 校验命令：
  ```bash
  python3 agent_skills/research-survey/validate_survey.py docs/survey/autoregressive-vla-survey_2026-12-16.md --min-papers 8 --max-age-years 2
  python3 agent_skills/research-survey/verify_links.py --report docs/survey/autoregressive-vla-survey_2026-12-16.md --github
  python3 agent_skills/report-spec/check_docs.py docs
  ```
- 未验证项：未运行任何代码/权重；Hugging Face 链接未作为外链写入（仅文字引用），其权重与模型卡未逐一打开核验。

### 9.3 参考链接

- ORA 官方项目页：https://ora-omni.github.io/ （访问日期 2026-12-16）；ORA Gallery（shelf-two-boxes）：https://ora-omni.github.io/#gallery/shelf-two-boxes （访问日期 2026-12-16）；代码：https://github.com/amazon-far/Ora （访问日期 2026-12-16）
- G0.5 论文：https://arxiv.org/abs/2608.11739 （访问日期 2026-12-16）；代码：https://github.com/OpenGalaxea/GalaxeaVLA （访问日期 2026-12-16）；项目页：https://opengalaxea.github.io/G05/ （访问日期 2026-12-16）
- PEAR 论文：https://arxiv.org/abs/2611.18562 （访问日期 2026-12-16）；代码：https://github.com/mit-han-lab/pear （访问日期 2026-12-16）
- AR-VLA 论文：https://arxiv.org/abs/2603.10126 （访问日期 2026-12-16）；代码：https://github.com/insait-institute/AR-VLA-lerobot （访问日期 2026-12-16）
- FAST / π0-FAST 论文：https://arxiv.org/abs/2501.09747 （访问日期 2026-12-16）；代码：https://github.com/Physical-Intelligence/openpi （访问日期 2026-12-16）
- SpatialVLA 论文：https://arxiv.org/abs/2501.15830 （访问日期 2026-12-16）；代码：https://github.com/SpatialVLA/SpatialVLA （访问日期 2026-12-16）；项目页：https://spatialvla.github.io/ （访问日期 2026-12-16）
- UniVLA（OpenDriveLab）论文：https://arxiv.org/abs/2505.06111 （访问日期 2026-12-16）；代码：https://github.com/OpenDriveLab/UniVLA （访问日期 2026-12-16）
- UniVLA（BAAI）论文：https://arxiv.org/abs/2506.19850 （访问日期 2026-12-16）；代码：https://github.com/baaivision/UniVLA （访问日期 2026-12-16）
- RynnVLA-002 论文：https://arxiv.org/abs/2511.17502 （访问日期 2026-12-16）；前身 WorldVLA：https://arxiv.org/abs/2506.21539 （访问日期 2026-12-16）；代码：https://github.com/alibaba-damo-academy/RynnVLA-002 （访问日期 2026-12-16）
- HybridVLA 论文：https://arxiv.org/abs/2503.10631 （访问日期 2026-12-16）；代码：https://github.com/PKU-HMI-Lab/Hybrid-VLA （访问日期 2026-12-16）；项目页：https://hybrid-vla.github.io/ （访问日期 2026-12-16）
- Chain-of-Action 论文：https://arxiv.org/abs/2506.09990 （访问日期 2026-12-16）；代码：https://github.com/ByteDance-Seed/Chain-of-Action （访问日期 2026-12-16）
- Spec-VLA 论文：https://arxiv.org/abs/2507.22424 （访问日期 2026-12-16）；代码：https://github.com/PineTreeWss/SpecVLA （访问日期 2026-12-16）
- TrailBlazer-R 论文：https://arxiv.org/abs/2611.36064 （访问日期 2026-12-16）；代码：https://github.com/DanileHaibo/Trailblazer-R （访问日期 2026-12-16）
