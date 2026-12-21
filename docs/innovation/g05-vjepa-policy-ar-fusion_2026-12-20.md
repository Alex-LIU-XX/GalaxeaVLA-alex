---
title: "G0.5 × V-JEPA Policy：AR 动作 token 与未来潜变量预测的融合创新点提案"
date: 2026-12-20
status: draft
author: alex
category: innovation
doc_type: proposal
repos: [GalaxeaVLA, VJEPA-Policy-alex]
target_venue: "NeurIPS / ICLR / ICML"
tags: [G05, V-JEPA, autoregressive, world-model, action-token, future-latent]
---

# G0.5 × V-JEPA Policy：AR 动作 token 与未来潜变量预测的融合创新点提案

> **一句话结论**：最值得做的是 **LFT（Latent Future Tokens）**——把 V-JEPA Policy 的未来潜变量预测蒸馏成 G0.5 的离散 AR token，让模型在动作 token 之前先预测一小段“未来 latent token”，全部用 next-token CE 训练；**不保留 VJEPA 的 flow-matching 动作专家，推理时也不需要 VJEPA 分支**。
>
> 范围：只考虑 **AR-only** 方案（`discrete_action=true`、`continuous_action=false`、`fm.fm_weight=0`）。VJEPA-Policy 的 future predictor 是资产；它的 flow action expert 明确排除。
>
> 证据基线：G0.5 官方 AR 主结果 LIBERO 98.9%；本仓 AR-only 5,000 步 400 集闭环 95.75%；VJEPA-Policy Pretrained Predictor 98.70% LIBERO / 91.50% LIBERO-Plus；VLA-JEPA 97.2 / 79.5；JEPA-WAM 96.7 / 79.2，π0.5 实例化 97.8 / 86.3。
>
> 审稿评分（10 分制，提案阶段）：LFT **6.0/10**、CFLD 5.9、FIP 5.0、AF-WM 5.3；均为 **E0**（没有新增实验）。评分按“主会审稿人看当前材料”给出，不是录用概率；口径为六维加权 + 证据等级封顶（`agent-skills/research-innovation-mining/references/reviewer-rubric.md` §2），逐项依据见各方案 `#### 12. 顶会审稿评分`。
>
> 说明：本报告是**研究提案**，没有新增实验结果；所有已发表数字都标了来源。报告刻意把“能讲清为什么”放在“模块怎么接”之前。

## 0. 结论速览

| 排名 | 方案 | 对应缺口 | 核心科学主张 | 贡献类型 | 裁缝风险（0–5） | 审稿评分（0–10） | 证据等级 | 2 周可验证性 | 建议 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | **LFT**：Latent Future Tokens | G1、G2 | 把 VJEPA 的未来 latent 离散成 AR token，和 G0.5 动作 token 共享同一条因果流与 next-token CE；未来预测成为动作生成的一部分，而不是外挂 flow 动作头 | 新机制 + 新证据 | 1.7 | 6.0 | E0 | 高 | 首选探针；当前 6.0 边缘，不是主会候选 |
| 2 | **CFLD**：Causal Future-Latent Distillation | G3 | 用冻结的双向 VJEPA 预测器做教师，把未来感知表征蒸馏进 G0.5 的因果 hidden；训练时有未来，推理时零额外 VJEPA 开销 | 新训练机制 | 1.9 | 5.9 | E0 | 高 | 备选；P1 失败后再做，先做 teacher future query 对照 |
| 3 | **FIP**：Future-Informed Prefix | G1、G3 | 把 VJEPA 预测器的 future-informed context K/V 压成软 prefix，让 G0.5 AR 动作头在不改动作 token 的前提下读取未来感知的世界状态 | 新接口/系统 | 2.3 | 5.0 | E0 | 中 | 作为 P1 的强基线和消融，不单独当旗舰 |
| 4 | **AF-WM**：Action-Free World-Model Pretraining | G1、G5 | 先在 DROID 无动作视频上预训练 VJEPA predictor，再迁移到 G0.5 的 AR 动作 token；检验 action-free future pretraining 是否对离散 AR VLA 有效 | 新证据/训练配方 | 2.2 | 5.3 | E0 | 中低 | 第二篇/后续；算力和数据前置 |

**调研最关键的 3 个发现**：

1. **G0.5 已经不缺 AR 动作头**：它缺的是“未来”这一层。G0.5 的 visual memory 只回看数秒；VJEPA-Policy 的价值恰恰是显式预测未来 latent。把两者结合，应该补未来建模，而不是重做 AR。
2. **VJEPA-Policy 最可迁移的资产是 predictor，不是 action expert**：它的 action expert 是 flow-matching、连续 7D/29D；G0.5 是 27D 五部件 ActionCodec 的离散 AR token。保留 flow 会直接违背“AR-only”，也会引入 action space 不匹配。**只取 predictor，丢掉 action expert**，是这条路最干净的分工。
3. **最接近的几篇已经把“V-JEPA + 世界模型”做过了**：VLA-JEPA 用 latent action token + flow；JEPA-WAM 用 joint current-future target + shared predictor + flow；JEPA-VLA 用 V-JEPA2 embedding + gated cross-attention。**空位是“V-JEPA future latent 作为 AR 动作流里的第一类 token”**，以及“双向 teacher → 因果 AR student 的蒸馏”。如果只是再加一个辅助 loss 或一个 cross-attention 分支，审稿人很容易说“JEPA-WAM applied to G0.5”。

**最值得先做**：方案 1（LFT）。**但核心理由是“它最匹配 G1/G2、2 周可证伪”，不是“它已经够主会”；当前审稿评分 6.0/10（E0，边缘）。** 先在 LIBERO-Long + LIBERO-Plus 子集上做 2 周探针：预测 8–16 个 future latent token，和 AR-only、辅助 MSE（方案 2）、future-informed prefix（方案 3）对比。若 latent token 的 CE 接近随机、或动作成功率没有超过 AR-only，就立刻转 CFLD（方案 2）；在探针补齐关键对照前，不要按主会候选直接投入 6–8 周主实验。

**不建议做**：把 G0.5 的 Qwen3.5 视觉塔直接换成 V-JEPA，或做“双视觉塔 + gated cross-attention”当作旗舰。JEPA-VLA 已经展示了 V-JEPA2 embedding 的 gated fusion，这种方案更像强工程基线，拼盘风险高、解释成本低。

**三个关键判断**：

1. 如果只用两个仓库，就是 `<GalaxeaVLA>` 的 AR 动作 token 流 + `<VJEPA-Policy-alex>` 的未来 latent predictor；VJEPA 的 action expert 不进入方法。
2. LIBERO 已经接近饱和（G0.5 98.9、VJEPA-Policy 98.7），**只涨 LIBERO 0.1 不够**；主证据必须是 LIBERO-Plus / long-horizon / 低数据 / 真机，加上机制分析。
3. 最能打动审稿人的不是“两个模型拼起来”，而是：**未来 latent 被表达成 AR token 后，动作 token 的似然和泛化是否真的变好；以及双向世界模型的知识如何进入因果策略。**

## 1. 资产盘点

### 1.1 仓库快照

| 仓库 | 任务 / 输入输出 | 核心机制 | 监督信号 | 数据与评测 | 可复用资产 | 成熟度 | 许可 / 来源 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `<GalaxeaVLA>` | 多视角 RGB + 指令 + 本体状态 → 动作 chunk | Qwen3.5 2B VLM-as-actor；27D 五部件 ActionCodec；native CoT；视觉记忆；可选 FM 头 | AR next-token CE（CoT + 动作 token）；可选 FM 速度损失 | G0.5 预训练 14 本体；LIBERO / RoboTwin / DROID / BEHAVIOR / 真机；官方 LIBERO 98.9% | AR 动作 token 流、ActionCodec、CoT 模板、视觉记忆、AR-only 训练配方 | 2.86B 全量模型；已有 AR-only 5k 基线 95.75%（400 集） | G0.5 Community License；OpenGalaxea |
| `<VJEPA-Policy-alex>` | 多视角视频 + 语言 + 状态 → 未来 latent / 动作 | 冻结 V-JEPA 2.1 ViT-L；24 层 future-latent predictor；24 层 flow action expert；predictor K/V 条件化 action | 未来 latent L1 + flow-matching 动作损失 | LIBERO / LIBERO-Plus / RoboCasa-GR1；Pretrained Predictor 98.70% / 91.50% | V-JEPA 2.1 encoder、future-latent predictor、predictor-only pretraining、K/V 接口 | 0.9B 总参数（0.6B 可训练）；本地无 repo 内权重 | MIT（代码）；Meta V-JEPA 2.1 权重需单独确认 |

**当前 AR-only 基线的意义**：`docs/reports/g05-libero-ar-finetune_2026-12-20.md` 已经从 `g05-base` 做了 5,000 步 AR-only LIBERO 微调（`discrete_action=true`、`continuous_action=false`、`fm.fm_weight=0`），400 集闭环 **383/400 = 95.75%**。它不是官方 98.9% 的同预算对照，但足以证明：**AR-only 路径在本仓库是通的**，新方法可以在同一训练入口上做控制变量。当前本地补丁在 `src/g05/models/g05/g05_model.py:556`、`src/g05/models/g05/g05_model_qwen35.py:466` 跳过 FM / action-expert 前向；配置见 `configs/task/libero_g05_ar_bs8_8bit_4090.yaml`。

### 1.2 机制账本

| ID | 仓库 | 机制 | 解决什么问题 | 关键假设 | 收益 | 代价 / 失效条件 | 证据 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| M1 | G0.5 | AR 动作 token 流：27D 五部件 ActionCodec，按活跃部件发离散 token | 让 VLM 直接作为 actor，避免独立连续动作专家 | 动作可被 codec 离散化；token 因果可生成 | 统一推理/训练；动作 token 有精确 likelihood；可接 RL | codec 量化误差；长 chunk 的 token 数；active-part 解析复杂 | `src/g05/models/g05/helpers/ar_helper.py:191`；`configs/task/libero_g05_ar_bs8_8bit_4090.yaml` |
| M2 | G0.5 | native CoT：Subtask / BBox / Trace / ActionHint 与动作 token 同一 CE | 把推理和动作放进同一生成流 | 文本 CoT 对当前任务有用；标注可得 | 可切换 CoT 模式；保留 VLM 推理能力 | 主 benchmark 可用 no-CoT；长时增益样本小 | `src/g05/data_processor/processor/samples_builder.py:265` |
| M3 | G0.5 | visual memory：ViT 内部 T+S 注意力注入多秒历史 | 给 VLM 补短期历史 | 历史帧与当前帧可对齐；T+S 注意力足够 | 长时/遮挡有帮助 | 只有数秒；最后一层丢历史 token | `src/g05/models/g05/qwen35/vision.py:539` |
| M4 | VJEPA-Policy | future-latent predictor：context tokens + future queries 双向自注意力，输出未来 latent 与逐层 context K/V | 显式建模未来视觉状态 | V-JEPA latent 空间包含可预测动力学；instruction/state 条件足够 | 未来感知的 context K/V；预测未来 latent | 双向注意力在推理时不能用未来；predictor 需额外训练 | `src/vjepa_policy/models/wm_predictor.py:365` |
| M5 | VJEPA-Policy | predictor-only pretraining：DROID 视频-指令对，无动作标签 | 从大规模视频获取未来建模知识 | 未来建模知识可迁移到下游控制 | 大幅提升 LIBERO-Plus（91.5） | 需要 DROID 数据与预训练算力 | `src/vjepa_policy/models/predictor_pretraining.py:1`；`scripts/pretrain_droid_predictor.py` |
| M6 | VJEPA-Policy | flow-matching action expert：读取 predictor K/V，连续动作 | 连续动作生成 | 动作流形可由 flow 学；K/V 条件有效 | 连续动作平滑；强 baseline | 需要去噪步；与 G0.5 27D 离散动作空间不匹配；**本提案排除** | `src/vjepa_policy/models/action_expert.py:221` |
| M7 | G0.5 | AR-only 训练路径：跳过 FM/action-expert 前向 | 避免无用的 FM 计算 | AR token 足以作为唯一动作目标 | 更省显存；单卡可跑 | 依赖本地补丁；非官方主干默认路径 | `src/g05/models/g05/g05_model_qwen35.py:466`；`docs/reports/g05-libero-ar-finetune_2026-12-20.md` |

### 1.3 跨仓库关系诊断

| 关系 | 证据 | 可转化的问题 | 不建议的用法 |
| --- | --- | --- | --- |
| **互补** | G0.5 提供 AR 动作 token 与 cross-embodiment codec；VJEPA-Policy 提供未来 latent predictor 与 V-JEPA 2.1 latent 空间 | 让 future latent 成为 AR 动作流的一部分 | 把 VJEPA 的 flow action expert 接到 G0.5 的动作头上 |
| **冲突** | VJEPA predictor 是双向注意力 + future queries；G0.5 是因果 AR；VJEPA 动作是连续 flow；G0.5 动作是离散 token | 双向 teacher → 因果 student；连续 future latent → 离散 token | 直接把 VJEPA predictor 的输出当因果输入（会泄漏未来） |
| **冗余** | VJEPA action expert 与 G0.5 AR action head 都在解决“动作生成” | 只保留一个动作出口：G0.5 AR | 同时保留两个动作头，最后靠加权融合 |
| **不可比** | VJEPA 7D/29D 连续动作 vs G0.5 27D 五部件 ActionCodec；两者数据/动作空间不同 | 用 G0.5 动作空间，VJEPA 只提供视觉未来 | 在 LIBERO 上直接比较两者的绝对成功率 |
| **共享瓶颈** | G0.5 视觉记忆只有数秒、没有显式未来预测；VJEPA 的 predictor 正是未来预测，但它的动作头是 flow | 未来感知的 latent 表征 + AR 动作 token | 把 VJEPA 当第二个视觉 encoder  简单地拼接 |

**如果只用两个仓库**：就是这两个。问题不是“要不要用”，而是“VJEPA 的哪一部分进入 G0.5、以什么接口进入、是否需要在推理时保留”。本报告给出的答案是：**先只用 predictor 的未来 latent / K/V；动作出口始终是 G0.5 AR；flow action expert 不进入方法。**

### 1.4 不纳入的资产

| 资产 | 不纳入原因 | 可作为什么 |
| --- | --- | --- |
| VJEPA flow-matching action expert | 用户明确要求 AR-only；连续 7D/29D 与 G0.5 27D 五部件 codec 不匹配；会引入去噪步与额外推理成本 | 论文中的强基线/上界参照（但需说明动作空间不同） |
| VJEPA 的 T5-XXL 文本编码器 | G0.5 已有自己的 tokenizer / 文本通路；再加一个冻结 T5 会引入双文本空间与额外显存 | 不纳入；若做跨模型对齐可做分析 |
| G0.5 的 FM 动作头 | 与 AR-only 设定冲突；本地 AR-only 补丁已跳过 | 作为“AR vs FM”对照，不作为主方法 |
| 直接替换 G0.5 视觉塔为 V-JEPA | 会丢掉 Qwen3.5 的语义/CoT 能力；JEPA-VLA 已展示 gated fusion；这更像工程基线 | 不作为旗舰；最多作为双塔融合对照 |
| 双视觉塔 + gated cross-attention | 拼盘风险高、推理成本高；JEPA-VLA 已做过 V-JEPA2 embedding 的 gated fusion | 作为 P2/P3 的强基线，而非创新点 |

## 2. 自主调研

> **先调研，后提案。** 本节在写 §3 之前完成。检索时间：2026-12-20。检索方式：`web_search` + arXiv/ar5iv 原文 + 两个仓库的本地 docs/code；没有把搜索摘要当论文结论。

### 2.1 调研范围与检索策略

- **任务 / 领域**：autoregressive VLA、latent world-action model、future-latent prediction、discrete action tokenization。
- **时间窗**：2025–2026 为主；V-JEPA / V-JEPA 2 作为背景；concurrent work 覆盖 2026-02 至 2026-09。
- **检索源**：arXiv、ar5iv、GitHub、本地 `docs/`；**未系统检索 OpenReview / Semantic Scholar 的会议版**，因此可能漏掉最新中稿版或未上 arXiv 的 concurrent work。
- **检索式**（实际用过的 4 组核心式）：
  - `"V-JEPA Policy" world-action model predictive visual latents`
  - `"G0.5" "One Autoregressive Stream for Robot Reasoning and Action"`
  - `VLA-JEPA latent world model vision-language-action 2026`
  - `JEPA-WAM learning vision-language-action policies joint-embedding world modeling`
- **纳入标准**：直接涉及 V-JEPA / 未来 latent / AR VLA / 世界模型与动作生成的论文；有 arXiv 或项目页；能读到方法/实验设置。
- **排除标准**：只有标题/二手摘要、无法确认方法、与 AR VLA 无关的纯视频生成、纯 planning（除非提供机制对照）。
- **覆盖声明**：本调研足以判断最近邻与主要 gap，不足以宣称“没有其他 concurrent work”；论文投稿前必须再做一轮最近 6 个月检索。

### 2.2 领域地图

- **任务定义**：输入多视角观测、语言指令、机器人状态，输出未来动作 chunk；AR VLA 把动作编码为离散 token，用 next-token CE 生成。
- **主流 benchmark / 指标**：LIBERO 四 suite（Spatial / Object / Goal / Long）、LIBERO-Plus 七类扰动、RoboTwin 2.0、DROID、BEHAVIOR、真机；指标为 task success rate（LIBERO-Plus 分扰动轴报告）。
- **主流方法族**：
  1. VLM-as-encoder + flow/diffusion action expert（π0 / π0.5 / GR00T）；
  2. VLM-as-actor + 离散动作 token（G0.5、WorldVLA、OpenVLA）；
  3. latent world-action model：V-JEPA / 视频生成器 / 未来 latent 先验（VJEPA-Policy、VLA-JEPA、JEPA-WAM、JEPA-VLA、Fast-WAM）。
- **常见假设**：动作可由 codec 离散化；未来 latent 可由当前上下文预测；语言/状态条件足够；训练时有未来帧，推理时没有。
- **已知瓶颈**：
  - LIBERO 接近饱和，边际提升难证明；
  - AR 动作 token 有暴露误差（error accumulation）与 token 效率问题；
  - 双向未来预测器与因果 AR 推理之间存在 train/inference gap；
  - V-JEPA latent 与离散动作 token 之间缺少原生接口；
  - 现有 latent WAM 多依赖 flow action head，部署成本高。

**领域发展时间脉络（3–5 个里程碑）**：

| 阶段 | 时间 | 代表工作 | 关键变化（问题 → 方法 → 影响） | 证据 |
| --- | --- | --- | --- | --- |
| 视频预测表征 | 2025-06 | V-JEPA 2 / WorldVLA | 视频预测从像素转向 latent；AR world model 开始统一动作与未来帧 | [V-JEPA 2](https://arxiv.org/abs/2506.09985)；[WorldVLA](https://arxiv.org/abs/2506.21539) |
| latent 动作/世界模型 | 2026-02 | VLA-JEPA / JEPA-VLA | 把 JEPA/latent 目标接入 VLA；V-JEPA embedding 开始作为额外视觉先验 | [VLA-JEPA](https://arxiv.org/abs/2602.10098)；[JEPA-VLA](https://arxiv.org/abs/2602.11832) |
| 训练时未来、推理时去掉 | 2026-03 | V-JEPA 2.1 / Fast-WAM | 未来建模的主要收益在训练表征；推理时未来想象可以移除 | [V-JEPA 2.1](https://arxiv.org/abs/2603.14482)；[Fast-WAM](https://arxiv.org/abs/2603.16666) |
| 统一 AR VLA / 共享预测器 | 2026-08 | G0.5 / JEPA-WAM | G0.5 把推理和动作放进一条 AR 流；JEPA-WAM 用 shared predictor 做 latent transition + flow action | [G0.5](https://arxiv.org/abs/2608.11739)；[JEPA-WAM](https://arxiv.org/abs/2608.09381) |
| predictor 预训练 + flow 策略 | 2026-09 | VJEPA-Policy | 冻结 V-JEPA 2.1 latent + future predictor + flow expert；action-free DROID predictor pretraining 显著提升 OOD | [VJEPA-Policy](https://arxiv.org/abs/2609.37250) |

> 这条时间线说明：**未来建模本身的收益已被反复证明；未解决的是“如何把它变成 AR 动作 token 的一部分”，而不是“要不要未来建模”。**

### 2.3 近邻工作卡

| ID | 工作 | 问题 / 场景 | 机制 | 关键假设 | 证据 / 结果 | 局限 | 与我们的关系 | 链接 / 代码 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| W1 | G0.5 | 通用 VLA；长时、跨本体、推理+动作 | Qwen3.5 VLM-as-actor；27D 五部件 ActionCodec；native CoT；视觉记忆 | AR token 足以表达动作；CoT 与动作共享 CE | LIBERO 98.9%；真机 76.7%；DROID 82.5% | 没有显式未来预测；visual memory 仅数秒；未报告 LIBERO-Plus | 我们的 AR 底座 | [arXiv](https://arxiv.org/abs/2608.11739) / [GitHub](https://github.com/OpenGalaxea/GalaxeaVLA) |
| W2 | VJEPA-Policy | 用预测 visual latent 做 WAM | 冻结 V-JEPA 2.1；instruction-conditioned future predictor；flow action expert；predictor K/V 条件动作 | 未来 latent 足以支撑 WAM；预测器可迁移 | 98.70% LIBERO / 91.50% LIBERO-Plus（Pretrained Predictor） | 动作头是 flow；双向 predictor 不能直接因果推理；动作空间 7D/29D | 我们的 teacher/资产 | [arXiv](https://arxiv.org/abs/2609.37250) / [GitHub](https://github.com/breez3young/VJEPA-Policy) |
| W3 | VLA-JEPA | 用 JEPA 预训练增强 VLA | V-JEPA2 视觉状态；latent action token；world model；flow action head | 未来 latent 目标可学动作相关状态转移 | LIBERO 97.2% / LIBERO-Plus 79.5% | flow head；latent action token 不是 AR 动作 token；多阶段 | 最近邻，P1 必须正面对比 | [arXiv](https://arxiv.org/abs/2602.10098) / [GitHub](https://github.com/ginwind/VLA-JEPA) |
| W4 | JEPA-WAM | 共享 predictor 做 latent transition + action | V-JEPA2.1 joint current-future target；shared Qwen2.5 predictor；flow action expert；部署时去掉 target branch | 未来 transition 监督能直接塑造动作生成 backbone | 96.7% LIBERO / 79.2% LIBERO-Plus；π0.5 实例化 86.3% | flow head；连续 action；不是 AR token 流 | 最近邻，P2 必须正面对比 | [arXiv](https://arxiv.org/abs/2608.09381) |
| W5 | JEPA-VLA | 把 V-JEPA2 embedding 接入 VLA | 冻结 V-JEPA2；gated cross-attention 注入 VLA；不训练未来 predictor | 视频预测表征补 VLA 的视觉短板 | Basic VLA LIBERO 61.7→69.1，LIBERO-Plus 18.9→25.6；OpenVLA-OFT LIBERO 90.3→96.4 | 只做 embedding 融合；没有未来 predictor；不是 AR | 最近的 V-JEPA 融合 baseline；P2/P3 必须对比 | [arXiv](https://arxiv.org/abs/2602.11832) |
| W6 | WorldVLA | 统一动作与未来图像生成 | AR 离散图像 token + 动作 token；action attention mask | 像素 token 可表达未来；世界模型与动作模型互相增强 | LIBERO 79.1/81.8（256/512） | 像素 token 重、外观偏置；动作 7 token；没有 V-JEPA latent；不是跨本体 codec | P1 的“AR 未来 token”最近邻；必须区分 latent vs pixel | [arXiv](https://arxiv.org/abs/2506.21539) / [GitHub](https://github.com/alibaba-damo-academy/WorldVLA) |
| W7 | Fast-WAM | 世界动作模型是否需要测试时未来想象 | 训练时视频/未来建模，推理时跳过未来预测；控制变量对比 | 未来建模的收益主要在训练表征 | 与 imagine-then-execute 竞争；190ms；去掉视频 co-training 掉点明显 | 不是 AR 动作 token；没有 V-JEPA teacher；没有 G0.5 | 支持 P1/P2 的“训练时有未来、推理时去掉” | [arXiv](https://arxiv.org/abs/2603.16666) / [project](https://yuantianyuan01.github.io/FastWAM/) |
| W8 | V-JEPA 2.1 | 视频预测表征 | dense predictive loss + deep self-supervision + multi-modal tokenizer | 预测性 latent 可作机器人表征 | 300M/1B/2B 模型；robot 任务强 | 不是策略；没有 action token | 我们的视觉 latent 空间 | [arXiv](https://arxiv.org/abs/2603.14482) / [GitHub](https://github.com/facebookresearch/vjepa2) |

**读法**：W1 是 AR 底座；W2 是未来 latent teacher；W3/W4 是最近的 latent WAM；W5 是 V-JEPA 特征融合；W6 是 AR 未来 token 的最近邻；W7 是“训练时未来、推理时去掉”的证据；W8 是视觉表征基础。**P1 的增量必须同时避开 W3/W4 的 flow head 和 W6 的 pixel token。**

### 2.4 缺口地图（G1–G5）

| 缺口 | 证据（哪些工作/失败） | 为什么还没解决 | 我们的资产能否回答 | 可做的贡献类型 | 风险 |
| --- | --- | --- | --- | --- | --- |
| G1 | AR VLA（G0.5）没有显式未来预测；visual memory 只有数秒；VJEPA-Policy 证明未来 predictor 对 OOD 有用，但接的是 flow | AR 动作 token 与未来 latent 之间没有原生接口；现有接口要么是 flow action head，要么是额外 encoder | 能：G0.5 AR 流 + VJEPA predictor；把 future 转成 AR token 或蒸馏 | 新机制 / 新证据 | 未来 latent 可能对短时 LIBERO 任务帮助有限 |
| G2 | VLA-JEPA、JEPA-WAM 都用 flow action head 或独立预测分支；WorldVLA 用 pixel token；没有工作把 V-JEPA future latent 作为 AR 动作流的第一类 token | 现有 latent WAM 研究默认 action head 是连续 flow；AR 离散动作的 token 化/监督没有被探索 | 能：G0.5 ActionCodec + 离散 future latent tokenizer | 新机制 | 可能被视为“WorldVLA + V-JEPA tokenizer” |
| G3 | VJEPA predictor 双向、含 future queries；G0.5 AR 因果；没有工作把双向未来 predictor 蒸馏进因果 AR policy | 训练时可看未来、推理时不能；现有 JEPA-WAM 共享 predictor 但下游为 flow；Fast-WAM 证明推理时可移除未来，但没有 AR 蒸馏 | 能：冻结 VJEPA teacher + G0.5 causal student；训练-only 表征 | 新训练机制 / 分析 | 与 JEPA-WAM 的共享 predictor 设定相近，需要强对照 |
| G4 | VJEPA 动作是连续 7D/29D flow；G0.5 是 27D 五部件离散 codec；两者没有共享动作接口 | 动作空间/训练目标不同；直接接 flow 会违背 AR-only；直接比绝对成功率不公平 | 能：只取 VJEPA 的视觉未来，不用其 action expert；动作始终是 G0.5 AR | 新接口 / 负结果 | 动作空间不可比，必须用同 backbone/数据/预算的 AR 对照 |
| G5 | LIBERO 接近饱和（G0.5 98.9、VJEPA-Policy 98.7）；G0.5 官方未报告 LIBERO-Plus；本地 AR-only 只有 400 集短训 | 需要 OOD / long-horizon / 低数据 / 真机证据；否则提升不可信 | 能：LIBERO-Plus、LIBERO-Long、低数据子集、真机 | 新证据 | 实验周期长；真机资源不确定 |

> 缺口必须是「有证据的 open problem / contradiction / missing evaluation / assumption failure / benchmark gap」，不是「没人做过这个组合」。G1/G2 是主缺口；G3 是方法学缺口；G4/G5 是评估与接口约束。

### 2.5 Gap → 机会

| 缺口 | 机会 / 研究问题 | 需要的资产 | 2 周探针 | 对应方案 |
| --- | --- | --- | --- | --- |
| G1 | AR VLA 能否用未来 latent token 提升动作生成？ | G0.5 AR 流；VJEPA predictor；LIBERO future frames | 1 个 suite，1k steps，AR-only vs AR+8 latent tokens | P1、P2、P3 |
| G2 | V-JEPA future latent 能否成为 AR 动作流的第一类 token？ | 离散 latent tokenizer；G0.5 token registry/template | latent token CE 是否高于随机；动作 CE 是否改善 | P1 |
| G3 | 双向未来 predictor 如何蒸馏进因果 AR？“训练时有未来、推理时没有”是否成立？ | 冻结 VJEPA teacher；G0.5 future query tokens | teacher 有没有 future query 的对照；推理零开销 | P2、P3 |
| G4 | 不用 flow action expert，能否保留 VJEPA 的未来知识？ | 只有 VJEPA predictor；G0.5 AR codec | 只加未来监督，动作头不改，是否涨点 | P1、P2 |
| G5 | 提升是否发生在 OOD / long-horizon / 低数据，而不是 LIBERO 饱和点？ | LIBERO-Plus / LIBERO-Long / 低数据划分 | 1 个扰动轴 + LIBERO-Long 子集 | 全部；P4 |

### 2.6 调研结论

- **最值得攻的缺口**：G1 + G2。AR VLA 缺未来建模；现有 latent WAM 的动作出口是 flow，不是 AR token。把 future latent 变成 AR token 是两者之间的空位。
- **最危险的最近邻**：JEPA-WAM（V-JEPA2.1 + future transition + 动作）和 VLA-JEPA（V-JEPA + latent world model + flow）。P1 必须在同一数据/预算下打败“辅助 MSE / future prefix”而不是只打败 AR-only。
- **不建议碰的缺口**：单纯“把 V-JEPA embedding 加到 G0.5 输入”（JEPA-VLA 已做）、单纯“换成 V-JEPA 视觉塔”（会丢 Qwen 语义/CoT）、单纯“复现 VJEPA-Policy 的 flow 头”（与 AR-only 冲突）。
- **调研置信度**：高（核心近邻已读方法/实验）；**未覆盖**：OpenReview 会议版、非 arXiv 的 concurrent work、真机论文的补充材料。
- **如果只能记住一句**：**未来建模的收益已经被证明；这篇论文的贡献应该是“如何把未来建模变成 AR 动作 token 的一部分”，而不是“我们也加了一个未来预测 loss”。**

## 3. 候选创新点

> 至少 3 个方案；每个都必须先挂到 §2 的 `Gx`，再有可证伪假设、近邻工作、审稿人反方、最小实验和 kill 条件。排序按“审稿人价值 × 可行性”，不是按工作量。

### 方案 1：LFT（Latent Future Tokens）——把 V-JEPA 未来 latent 变成 G0.5 的 AR token 模态

#### 1. 一句话主张

让 G0.5 在动作 token 之前，先自回归生成一小段 V-JEPA future latent token；这些 token 与 ActionCodec 动作 token 共享同一条因果流和 next-token CE，从而把 world model 变成 AR 动作生成的一部分，而不是外挂的 flow 动作头。

#### 2. 研究问题

- **问题**：AR VLA 能否通过显式预测未来 latent token，提高动作 token 的似然、长时任务成功率和 OOD 泛化？
- **为什么现在重要**：G0.5 已经是 AR VLA 的强基线，但 visual memory 只回看数秒；VJEPA-Policy 证明未来 latent 对 LIBERO-Plus 很重要，但它的动作出口是 flow。两者之间缺一个 AR-native 的未来接口。
- **为什么不是增量**：不是“再加一个辅助 loss”，而是把未来 latent 变成 **第一类 token 模态**；动作 token 在同一个因果流里条件于未来 token，模型在推理时也真的“先想未来，再动”。
- **假设（必须可证伪）**：
  - H1：在相同 G0.5 AR-only 预算下，加入 future latent tokens 能提升 LIBERO-Long / LIBERO-Plus 的成功率，且超过种子噪声。
  - H2：future latent tokens 被因果使用——替换为随机/打乱 token 会掉点；attention/ablation 能看出动作 token 对未来 token 的依赖。
  - H3：在相同 token/计算预算下，**token-level future CE** 优于连续辅助 MSE（方案 2）和 inference-time prefix（方案 3）。
  - H4（可选）：future latent token 的预测精度与动作成功率正相关；teacher 的预测器预训练（方案 4）进一步提升它。

#### 3. 调研缺口

- **对应缺口**：G1、G2。
- **为什么这个缺口值得填**：既有 2B 级 AR VLA 证明这条路线可以很强，但没有显式未来；VJEPA-Policy / VLA-JEPA / JEPA-WAM 证明未来 latent 有用，但都需要 flow 动作头或额外分支。**没有工作把 V-JEPA future latent 作为 AR 动作流里的 token 模态**——这是 G1/G2 的交点。
- **我们的资产为什么能回答**：本仓库的 AR VLA 已有 AR 动作 token 流、ActionCodec、CoT 模板、可扩展 token registry；VJEPA-Policy 已有 future predictor、V-JEPA 2.1 latent、predictor pretraining。两边都现成，缺的只是“离散未来 token + 同一 CE”的接口。

#### 4. 核心想法

**输入 → 机制 → 输出**：

```mermaid
flowchart LR
    A[当前多视角图像 + 指令 + 状态] --> B[G0.5 VLM]
    T[冻结 VJEPA-Policy future predictor<br/>训练时作为 teacher] -. future latent target .-> L[未来 latent tokenizer]
    L --> C[G0.5 生成 future latent tokens]
    B --> C
    C --> D[G0.5 生成 action tokens]
    D --> E[ActionCodec 解码]
```

- **训练时**：冻结 VJEPA-Policy 的 future predictor（V-JEPA 2.1 encoder + 24 层 predictor），在当前观测 + 指令 + 状态 + future queries 上输出未来 latent；用一个轻量 future-latent tokenizer（VQ/resampler）把它压成 `K` 个离散 token（初始 `K=8–16`，codebook 1024/4096）。G0.5 只看当前观测、指令、状态，不输入未来帧；它要自回归预测这 `K` 个 future token，然后预测 action tokens。
- **训练目标**：`L = L_action_CE + λ L_future_CE`。两者都是 next-token CE；不引入 flow-matching、不训练 VJEPA action expert。可加一个小的 feature alignment（G0.5 future hidden ↔ teacher future latent），但主目标必须是后续 token 的 CE。
- **推理时**：G0.5 先自回归生成 `K` 个 future latent token，再生成 action tokens；**不需要 VJEPA encoder/predictor**，不需要 flow 去噪。future tokens 是模型内部的“latent CoT”。
- **新的科学主张**：**future latent 可以被“语言化”为 VLA 自己的离散 token，并与动作 token 共享同一个因果生成过程；世界模型的收益可以完全通过 AR 动作接口获得，而不需要连续 flow 动作头。**
- **与来源的关系**：

| 组件 | 来源（仓库 / 论文） | 使用方式（原样 / 改造 / 新设计） | 许可与作者 | 说明 |
| --- | --- | --- | --- | --- |
| Qwen3.5 VLM + AR 动作 token 流 | G0.5 | 原样 | G0.5 Community License / Galaxea | 保持 AR-only 动作出口 |
| ActionCodec / 27D 五部件 | G0.5 | 原样 | 同上 | 不引入 VJEPA 7D/29D 动作 |
| V-JEPA 2.1 encoder + future predictor | VJEPA-Policy | 冻结 teacher；改造为训练目标生成器 | MIT / 原作者 | 训练时用，推理时不用 |
| future-latent tokenizer | 本文新设计 | 新设计 | 本文 | 小 VQ/resampler；只学未来 latent → 离散 token |
| future token 模板 / 特殊 token | 本文新设计 | 新设计 | 本文 | 扩展 G0.5 token registry 与 AR label mask |

#### 5. 为什么不是拼盘

- **减法测试**：去掉 future tokens，G0.5 仍是强 AR-only 基线；去掉 action tokens，模型退化为未来预测器。**两者都在，才有“future token 条件化动作 token”的贡献**；如果只加 future tokens 但不影响动作，H2 会失败。
- **朴素 A+B 基线**：把 VJEPA future latent 作为额外 prefix（方案 3）或辅助 MSE（方案 2）。P1 必须证明“离散 future token + 同一 CE”比这两种接口更好，而不是只比 AR-only 好。
- **交互/张力**：future tokens 在动作 token 之前，动作 token 的 CE 会反过来塑造 future token 的表示——这是单流联合训练才有的交互；单独训一个 world model 再外挂，不会有这个效果。
- **审稿人一句话**：`This is WorldVLA with V-JEPA tokens.` 回应：WorldVLA 用 VQ-GAN **像素** token、7D 动作、Chameleon；我们用的是 **V-JEPA 预测性 latent** token、G0.5 27D 五部件 ActionCodec、同一 VLM actor，且不生成像素；关键对照是 pixel-token vs latent-token、flow vs AR、JEPA-WAM vs 我们的 token 级未来。
- **最近邻工作**：JEPA-WAM（V-JEPA2.1 + future transition + flow）、VLA-JEPA（latent action token + flow）、WorldVLA（pixel future token + AR）、JEPA-VLA（V-JEPA embedding fusion）。P1 的差异必须在这四者上逐条说清。

#### 6. 新颖性审计

| 最近邻工作 | 它已经做了什么 | 与我们的重叠 | 我们的增量 | 链接 / 日期 |
| --- | --- | --- | --- | --- |
| G0.5 | AR VLA + native CoT + 27D codec | 同一个 AR 底座 | 加 future latent token；不改动作头；有未来预测 | [arXiv 2608.11739](https://arxiv.org/abs/2608.11739) / 2026-08 |
| VJEPA-Policy | 冻结 V-JEPA2.1 + future predictor + flow action expert | 同一个 future predictor / latent 空间 | 不用 flow action expert；把 future latent 变成离散 AR token；推理不需要 VJEPA | [arXiv 2609.37250](https://arxiv.org/abs/2609.37250) / 2026-09 |
| VLA-JEPA | V-JEPA2 + latent action token + world model + flow head | 同样用 V-JEPA + 未来监督 | 不是 latent action token；不是 flow；future 是 AR token；动作是 G0.5 discrete token | [arXiv 2602.10098](https://arxiv.org/abs/2602.10098) / 2026-02 |
| JEPA-WAM | V-JEPA2.1 + joint current-future target + shared predictor + flow | 同样用 future latent 监督动作 | 不是连续 target/共享 predictor/flow；是 AR token 级 future；动作 token 与 future token 同一 CE | [arXiv 2608.09381](https://arxiv.org/abs/2608.09381) / 2026-08 |
| WorldVLA | AR 图像 token + 动作 token；world model 与 action model 共训 | 同样是 AR future token | 不是 pixel token；是 V-JEPA latent token；不是 7D action；不是 Chameleon | [arXiv 2506.21539](https://arxiv.org/abs/2506.21539) / 2025-06 |
| Fast-WAM | 训练时未来、推理时移除未来 | 同样支持“训练时未来” | 我们不是视频生成；是 future latent token；推理时仍用未来 token（学生自己生成） | [arXiv 2603.16666](https://arxiv.org/abs/2603.16666) / 2026-03 |

- **贡献类型**：新机制 + 新证据。
- **检索日期**：2026-12-20。
- **检索式**：`V-JEPA Policy world-action model`、`VLA-JEPA latent world model`、`JEPA-WAM joint-embedding world modeling`、`WorldVLA autoregressive action world model`、`G0.5 autoregressive VLA`。
- **结论**：**通过，但需要强对照**。单独“V-JEPA + G0.5”不够；必须证明 token-level future 比 auxiliary/prefix 更好，并做出 AR 特有的机制分析。

#### 7. 审稿人反方

- **R1 新颖性**：`WorldVLA + V-JEPA` / `JEPA-WAM applied to G0.5`。回应证据：pixel vs latent token、flow vs AR、独立 world branch vs same stream；必须做 **pixel-token / auxiliary-MSE / future-prefix** 三组对照。
- **R2 实证**：增益可能来自额外 token / 额外 teacher / 更多计算。回应证据：同 G0.5 AR-only 参数/数据/训练步数；同 token 预算；同 teacher 预算；≥3 seeds；teacher target 预计算；report latency。
- **R3 理论/假设**：future latent 可能和动作无关；学生可能学会忽略 future tokens。回应证据：随机/打乱 future token 对照、attention 可视化、future token 探测（linear probe）、H1-H3；如果 H2 不成立，说明 future token 只是装饰，应 kill。
- **R4 清晰/可复现/伦理**：VJEPA encoder/predictor 权重、future 帧、tokenizer 训练细节、隐私/许可。回应证据：公开 V-JEPA 2.1 / VJEPA-Policy 资产；训练/推理分离；不输入未来帧；G0.5 许可证与来源声明。
- **预演 Meta-review**：如果被拒，理由会是：`The paper combines an AR VLA with a V-JEPA latent predictor and a future tokenizer; the novelty over world-model pretraining is unclear; gains on LIBERO are marginal.` 修复：把主张锁在“AR 动作流中的 future token”与“因果策略内化双向 world model”上；主证据放 LIBERO-Plus / long-horizon / 低数据；做三种接口的受控对比。
- **10 分制审稿评分**：见 `#### 12. 顶会审稿评分（10 分制）`；这里不重复打分，只列反方与缺失证据。
- **缺失证据清单**：future token CE vs 随机；future token CE vs copy-current-latent；P1 vs P2/P3；LIBERO-Plus；latent tokenizer 的 codebook 使用率；teacher-forced vs 自回归推理的暴露偏差；同 token 预算基线；推理延迟；teacher 质量分析。

#### 8. 最小可行实验

| 假设 | 实验 | 数据 | 基线 | 指标 | 预期结果 | Kill 条件 | 成本 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| H1 | G0.5 AR-only vs +8 future tokens | LIBERO-Long（或 1 suite） | AR-only；相同 1k/2k steps | action CE / token acc / 闭环 success | future tokens 提升 long-horizon / OOD | 无提升或只在噪声内 | 1×4090，1–2 天 |
| H2 | 随机/打乱 future token；attention/ablation | 同上 | 同 H1 | success 下降；attention 依赖 | 随机/打乱明显掉点 | future token 无因果作用 | 同上 |
| H3 | P1 vs P2（aux MSE）vs P3（prefix） | 同上 | 三种接口同 token/计算预算 | success / CE / latency | P1 在 OOD 上更好或相当 | P1 不优于 P3/P2 | 1×4090，2–3 天 |
| H4（可选） | DROID predictor 初始化 vs 从零 | LIBERO-Plus 子集 | 同 H1 | LIBERO-Plus 成功率 | 预训练 teacher 提升 | 无差异 | 4–6 周 |

- **2 周探针**：第 1 周确认 VJEPA encoder/predictor 权重与 future 帧 data loader；在 1 个 suite 上预计算 teacher future latents；训练 VQ tokenizer（K=8/16）并检查 codebook 使用率。第 2 周：G0.5 AR-only vs +future tokens，1k steps，看 action CE + 100 集闭环；同时跑随机 token 消融。
- **6–8 周主实验**：LIBERO 4 suite、LIBERO-Plus 七扰动轴、LIBERO-Long、低数据子集；3 seeds；P1 vs P2/P3/P4；token budget / teacher quality / attention analysis；可选真机。
- **必跑基线**：G0.5 AR-only；G0.5 + text CoT；G0.5 + auxiliary MSE；G0.5 + future-informed prefix；WorldVLA-like pixel future token（至少 1 个 suite）；copy-current-latent / 常量 target；同 token 预算的 extra-token 基线；VJEPA-Policy 作为外部参照（注明动作空间不同）。
- **必跑消融**：future token 数量 `K`；codebook size；随机/打乱 future token；teacher 有无 future queries；teacher 预训练 vs 从零；future token 放在 action 前 vs 后（后者违反因果，作对照）；action token CE 权重。
- **统计**：≥3 seeds；均值 ± 标准差；配对检验/效应量；LIBERO 400/2,000 集；LIBERO-Plus 按扰动轴报告。
- **算力估计**：2 周探针 1×4090（G0.5 AR-only 5k 约 2h38m；future tokens 增加少量 token）；主实验 8×H20；teacher target 预计算可离线缓存。
- **明确不做**：VJEPA flow action expert；G0.5 FM head；VJEPA T5-XXL；替换 G0.5 视觉塔。

#### 9. 可行性与风险

- **代码改动**：新增 `VJEPATeacher` 包装（冻结 encoder + predictor；输出 future latents）；新增 `FutureLatentTokenizer`；在 G0.5 `TokenRegistry` 注册 `<future_i>` token（`src/g05/tokenizer/token_registry.py:17`）；新增 `FutureSamplesBuilder` / 模板；在 AR label mask 中加入 future token；扩展 `InputPreprocessor` 的 decode/stop 逻辑；训练配置新增 `future` 分支。**不需要改 ActionCodec，不需要跑 FM 分支。**
- **算力**：teacher 0.9B（0.3B encoder + 0.5B predictor）；G0.5 2.86B；teacher target 可预计算；推理只跑 G0.5 + K 个 token。主要风险是训练显存（teacher 与 G0.5 同时前向）；可以先离线缓存 teacher 输出，训练时只加载缓存。
- **数据/许可**：LIBERO LeRobot 有视频帧；future frames 可从视频采样。V-JEPA 2.1 / VJEPA-Policy 代码 MIT；G0.5 Community License。需要确认 VJEPA encoder/predictor 权重路径与 license；本仓库未包含这些权重。
- **工程风险**：G0.5 的 AR 模板/序列很长（2 相机 × 256；ActionCodec 21 tokens；future tokens 8–16）；token 总数增加会影响吞吐；未来 token 的 stop/生成顺序需要和现有 `ARHelper` 对齐。
- **时间线**：2 周探针 → 6–8 周主实验 → 写作/投稿。
- **Go/No-go**：future token CE 显著高于随机且高于 copy-current-latent；动作 CE/成功率有提升；P1 不差于 P2/P3；推理延迟可接受。否则转 P2。

#### 10. 论文包装

- **标题候选**：1) **Latent Future Tokens: Distilling World Models into Autoregressive Action Tokens**；2) *Think in Latents, Act in Tokens: Future-Latent CoT for Autoregressive VLA*；3) *From Future Latents to Action Tokens: A Unified Autoregressive World-Action Model*。
- **摘要草稿（5 句）**：`Autoregressive VLA models such as G0.5 act through discrete action tokens but do not explicitly predict how the scene will evolve. We introduce Latent Future Tokens, which distill a frozen V-JEPA future-latent predictor into a small set of discrete tokens that the AR VLA generates before its action tokens. Both future tokens and action tokens are trained with the same next-token cross-entropy, so the world model becomes part of the causal action stream rather than a separate flow-matching head. On LIBERO-Plus and long-horizon LIBERO, latent future tokens improve over AR-only and auxiliary-latent baselines at matched compute. The future tokens are causally used and can be removed at no inference cost, providing a compact latent plan for AR VLA.`
- **贡献（3 条，每条带证据）**：
  1. 提出 **Latent Future Tokens**：V-JEPA future latent 通过 VQ/resampler 变成 AR token，与动作 token 同一 CE；推理时不需要 VJEPA/flow。
  2. 证明 **token-level future CE** 优于连续辅助 MSE 和 inference-time prefix（同数据/预算），并分析 future token 的因果作用。
  3. 给出 **AR-specific 分析**：future token 数量/位置/teacher 质量/注意力依赖；在 LIBERO-Plus / long-horizon / 低数据上验证。
- **Figure 1**：左边 G0.5 AR-only 序列；右边我们的序列 `[future_0]...[future_K-1] [Action: <EOV>] [action tokens]`；下面显示 teacher 只在训练时出现。**不要只画 pipeline，要画“future tokens 作为 latent plan”的现象/概念。**
- **Table 1**：LIBERO / LIBERO-Plus / long-horizon 主结果；标 seeds、训练步数、参数量、推理成本。
- **Claims–evidence 矩阵**：

| 主张 | 证据 | 实验/图表 | 反方问题 |
| --- | --- | --- | --- |
| future latent 可变成 AR token | future token CE 显著高于随机与 copy-current；codebook 使用率 | token accuracy / codebook 图 | token 是否只是额外监督 |
| future token 改善动作生成 | 闭环成功率 / OOD | LIBERO-Plus / Long 表 | 是否只是更多参数/计算 |
| future token 被因果使用 | 随机/打乱掉点；attention 依赖 | 消融 / 可视化 | 是否只是正则化 |
| P1 优于 P2/P3 | 同预算三接口对比 | ablation 表 | 为什么 token 级更好 |

- **Related work 定位**：G0.5（AR 底座）、VJEPA-Policy（future predictor + flow）、VLA-JEPA（latent action + flow）、JEPA-WAM（shared predictor + flow）、JEPA-VLA（V-JEPA embedding fusion）、WorldVLA（pixel AR future token）、Fast-WAM（training-time future）、V-JEPA 2.1（latent space）。**逐一写 delta，不藏。**
- **Limitations / 伦理**：teacher 只在训练使用；future token 依赖 teacher 质量；不输入未来帧；G0.5 / VJEPA 许可；推理延迟与 rollout 稳定性；LIBERO 饱和，不能只报 LIBERO。

#### 11. 裁缝痕迹评分

| 维度 | 分数（0–5） | 依据 |
| --- | --- | --- |
| 问题重合度（越高越像来源原问题） | 1 | 把“AR VLA 缺未来”定义成问题；不是 G0.5 原题 |
| 机制重合度（越高越像直接搬模块） | 2 | 用了 VJEPA predictor，但接口从 flow/action 改为 AR future token；新增 tokenizer/模板/CE |
| 组合可预测性（越高越像 A+B） | 2 | “G0.5 + VJEPA”本身可预测；但 token-level future 是新的组合方式 |
| 贡献依赖度（越高越依赖来源模块） | 1 | 去掉 VJEPA teacher 会退化为 AR VLA，但论文的 token 机制仍可分析；不依赖 VJEPA action expert |
| 消融隔离难度（越高越难隔离新贡献） | 2 | 需要 P1 vs P2/P3 的强对照；future token 的可解释性可做消融 |

**总分：1.7 / 5**（越低越好；≤2 可冲主会，2–3 需重构，≥4 建议 kill / workshop）

**改造动作**（若 >2）：把“G0.5 + VJEPA”改成“AR 动作流中的 future latent token”问题；用 P1 vs P2/P3 的受控对比把增量锁在 token 级未来；如果这些对照不成立，转 P2（CFLD）或 P3（FIP），或做负结果分析。

#### 12. 顶会审稿评分（10 分制）

**审稿总分：6.0 / 10**（证据等级 E0；置信度 中；阶段封顶 7.5 未触发）

| 维度 | 权重 | 分数（0–10） | 证据与评分理由（含「为什么不是更高」） |
| --- | --- | --- | --- |
| D1 新颖性与近邻差异 | 25% | 5.5 | 把 V-JEPA future latent 离散成 AR token、与 G0.5 动作 token 共享一条因果流和 next-token CE（§3.P1.4）是有价值的接口；但 WorldVLA 已做“AR 未来 token + 动作 token”，JEPA-WAM / VLA-JEPA 已做 V-JEPA latent 未来监督，JEPA-WAM 还可实例化到预训练 VLA。我们的 delta 主要是“latent 替 pixel + AR 替 flow + 同 CE”，偏接口层；审稿人仍可概括为 “WorldVLA + V-JEPA tokenizer”。不是 7+：缺少“token 级未来优于连续辅助”的现有证据。 |
| D2 重要性与影响 | 15% | 6.5 | AR VLA 缺显式未来、训练时未来 latent 能否被内化，是重要问题；若成立可降低推理时世界模型/flow 成本，并服务长时与 OOD。不是 7+：主要证据仍围绕接近饱和的 LIBERO（G0.5 98.9），真机/部署影响未验证，LIBERO-Plus 也只是计划。 |
| D3 机制洞见与反拼盘 | 20% | 5.5 | “future token 在 action token 之前、动作 CE 反向塑造 future 表示”的交互假设 H2 可证伪（§3.P1.2/H2、§3.P1.5），比单纯加 aux loss 更强。不是 6+：没有解释为什么离散 future token 应优于连续 latent；减法测试只说明“两者都在”，未证明动作头不能忽略 future token；一句话测试仍可能被压缩为 A+B。 |
| D4 严谨性与证据 | 20% | 6.0 | 计划里有 AR-only、aux MSE、future prefix、WorldVLA-like pixel token、≥3 seeds、compute-matched、随机/打乱 token、attention/probe 与 kill 条件（§3.P1.8），在提案中较完整。不是 7+：没有 pilot（E0）；缺 copy-current-latent / 常量 / 线性外推 target 基线（future latent 与当前 latent 高度相关，“CE 高于随机”门槛太弱）；缺 teacher-forced 训练 vs 自回归推理的暴露偏差分析/oracle future token 上界；“同 token/计算预算”如何给基线同容量也未具体化。 |
| D5 可行性与资源 | 10% | 6.5 | 1×4090 探针、teacher 可离线缓存、VJEPA predictor 0.9B、G0.5 AR-only 5k 已有 2h38m 基线（§3.P1.8–9）；资产基本现成。不是 7+：VJEPA 权重/许可能否本地取得未确认；tokenizer、模板、AR label mask、stop 逻辑都要改，序列会变长；teacher+tokenizer 的 2 周工程量偏乐观。 |
| D6 清晰度与定位 | 10% | 7.0 | 结构清楚，delta 表、三接口对照、kill 条件、Figure 1 与 claims–evidence 矩阵基本齐全；读者能在 5 分钟内复述“future latent → AR token → action token”。不是 8+：摘要说 future tokens “can be removed at no inference cost”，而方法要求推理时先生成 K 个 future token；这里的 removed 实际指 teacher，表述会误导；另外 “world model / predictor” 混用，个别结论强于现有证据。 |

- **分项加权**：6.0 / 10（= 0.25×5.5 + 0.15×6.5 + 0.20×5.5 + 0.20×6.0 + 0.10×6.5 + 0.10×7.0）
- **硬性封顶**：未触发（E0 ≤ 7.5；裁缝 1.7 ≤ 2；完备性/严谨性门槛均有计划覆盖；计划含 LIBERO-Plus/Long/低数据，不只是单一饱和 benchmark）
- **最敏感假设**：H2（future token 被动作头因果使用）；若不成立，预计降到 4.5 / 10。
- **上行/下行**：若 H1–H3 成立，并补齐 copy-current / 暴露偏差 / 同 token 预算对照，可到 7.0–7.5；若 copy-current-latent 追平或 future token 被忽略，降到 4.5–5.0。
- **审稿结论**：边缘（borderline）6.0/10；值得做 2 周探针，当前不能按“主会候选”直接投入 6–8 周主实验。
- **说明**：内部审稿评分，不是录用概率；当前证据等级 E0，不代表实验已成立。

#### 13. 决策

- **建议**：**先做 2 周探针（当前 6.0/10，边缘）**；若 H1–H3 成立再升级为主会候选。
- **理由**：它直接击中 G1/G2；不需要 flow；推理只保留 G0.5；能用 G0.5 现有 AR-only 路径做控制变量；最容易讲出“AR 动作流 + future token”的新故事。但当前没有 pilot，且与 WorldVLA/JEPA-WAM 的边界要靠受控对照才能立住。
- **下一步（2 周内）**：确认 VJEPA encoder/predictor 资产与 future frames 采样；在 LIBERO-Long 上做 AR-only vs +8 future tokens 的 1k-step 探针；同时训练 VQ tokenizer 并检查 codebook 使用率；补齐 copy-current-latent 与曝光偏差两个关键对照。

### 方案 2：CFLD（Causal Future-Latent Distillation）——把双向 VJEPA 预测器蒸馏进因果 AR 学生

#### 1. 一句话主张

用冻结的 VJEPA-Policy 双向 future predictor 做教师，让 G0.5 的因果 hidden state 去预测教师未来 latent；训练时学生可以“看见未来”，推理时只保留 G0.5，不需要 VJEPA，也没有 flow。

#### 2. 研究问题

- **问题**：因果 AR VLA 能否从双向未来预测器中蒸馏出 future-aware 表征，从而改善动作生成，而不增加推理成本？
- **为什么现在重要**：VJEPA predictor 是双向的、有 future queries；AR 策略是因果的、推理时没有未来。这个 train/inference gap 是 latent WAM 落地的核心矛盾。Fast-WAM 证明推理时未来想象可以移除，但还没有“AR 因果学生”的蒸馏。
- **为什么不是增量**：不是加一个辅助 MSE，而是把“双向 teacher 的未来感知”蒸馏到“因果学生的动作生成 hidden”；关键是 teacher 的 future queries 是否提供了 AR 学生从当前观测得不到的信息。
- **假设**：
  - H1：CFLD 在 LIBERO-Plus / long-horizon 上优于 AR-only，且在同预算下优于“无 future query 的 teacher”。
  - H2：teacher 的 future queries 是必要的——去掉它们，蒸馏增益显著下降。
  - H3：推理时移除 head 后，G0.5 的推理成本/结构不变；动作 token 仍能受益。
  - H4：CFLD 与 LFT（方案 1）相比，token-level future 是否更好？两者共享 teacher，可做接口对比。

#### 3. 调研缺口

- **对应缺口**：G3（双向 predictor → 因果 AR student 的蒸馏）；次要 G1。
- **为什么这个缺口值得填**：现有 JEPA-WAM 是 shared predictor + flow；VLA-JEPA 是 latent action token + flow；Fast-WAM 证明训练时未来有用但推理可去掉；**没有工作把双向 VJEPA predictor 蒸馏进因果 AR VLA，并明确拆除推理时未来分支**。
- **我们的资产为什么能回答**：VJEPA predictor 可以冻结当 teacher；本仓库的 causal VLM 与 AR 动作头；其 AR-only 训练入口可以作为学生。

#### 4. 核心想法

- **输入 → 机制 → 输出**：G0.5 输入当前观测/指令/状态 + `K` 个可学习 future query token（`<fq_0>...<fq_K>`）；这些 token 的 hidden state 经过一个轻量 head 预测教师 future latent（余弦/L1）。动作 token 仍由 G0.5 AR 生成。推理时去掉 head，只保留 query tokens（或按消融去掉），**不运行 VJEPA**。
- **训练目标**：`L = L_action_CE + λ L_distill`；`L_distill` 可以是 cosine + L1；teacher 是冻结 VJEPA-Policy predictor（或 EMA）。**不训练 VJEPA action expert，不跑 FM。**
- **新的科学主张**：**非因果世界模型可以通过因果蒸馏进入 AR 策略；未来感知表征不需要在推理时保留未来输入。**
- **与来源的关系**：G0.5（学生 AR 流）原样；VJEPA predictor（教师）冻结；新增 query tokens + head；动作头不变；不引入 action expert。

#### 5. 为什么不是拼盘

- **减法测试**：去掉 `L_distill` 就是 AR-only；去掉 future queries 就是“普通辅助 MSE”。两个都在，才是“双向教师 → 因果学生”的蒸馏。
- **朴素 A+B 基线**：VJEPA predictor 输出直接作为额外 prefix（方案 3）或在 G0.5 hidden 上加 MSE（普通蒸馏）。CFLD 必须证明“teacher 的 future queries / 双向注意力”提供的信息有用，而不是任何额外监督都行。
- **交互/张力**：teacher 看未来（future queries），学生只能看当前；蒸馏的正是这个 gap。若 teacher 没有 future queries、或学生没有因果约束，这个题目就不成立。
- **审稿人一句话**：`This is an auxiliary loss / JEPA-WAM applied to G0.5.` 回应：JEPA-WAM 是 shared predictor + joint target + flow；CFLD 是“冻结双向 teacher → 因果 AR student”，并在推理时移除 teacher；关键对照是 teacher 有无 future query、学生有无因果 mask、以及 P1 token-level vs P2 continuous。
- **最近邻**：JEPA-WAM、VLA-JEPA、Fast-WAM、VJEPA-Policy。

#### 6. 新颖性审计

| 最近邻工作 | 它已经做了什么 | 与我们的重叠 | 我们的增量 | 链接 / 日期 |
| --- | --- | --- | --- | --- |
| JEPA-WAM | joint current-future target + shared predictor + flow | 未来监督塑造动作 backbone | 冻结双向 teacher → 因果 AR 学生；无 action expert；推理移除 | [2608.09381](https://arxiv.org/abs/2608.09381) |
| VLA-JEPA | latent action token + world model + flow | latent 未来监督 | 蒸馏 teacher future latent 到 G0.5 hidden；动作是 AR token | [2602.10098](https://arxiv.org/abs/2602.10098) |
| Fast-WAM | 训练时未来、推理时去掉未来 | “训练时未来” | 不是视频/flow；是双向 predictor → 因果 AR 的蒸馏 | [2603.16666](https://arxiv.org/abs/2603.16666) |
| VJEPA-Policy | future predictor + flow | 同一个 predictor | 不用 flow action expert；蒸馏到 AR；teacher 可冻结 | [2609.37250](https://arxiv.org/abs/2609.37250) |

- **贡献类型**：新训练机制 + 分析。
- **检索日期**：2026-12-20。
- **检索式**：`JEPA-WAM shared predictor`、`VLA-JEPA latent world model`、`Fast-WAM test-time future imagination`、`causal distillation future latent VLA`。
- **结论**：**通过，但与 JEPA-WAM 的边界必须讲清**；如果讲不清，会被认为只是 JEPA-WAM 的 AR 版。

#### 7. 审稿人反方

- **R1**：与 JEPA-WAM 太近。回应：teacher/student 结构不同、动作头不同、推理移除方式不同；做 JEPA-WAM-style shared predictor 基线。
- **R2**：增益来自额外 query tokens/参数。回应：同 token 数、同参数量、同训练步数；query tokens 也可在推理移除，测动作 CE 变化。
- **R3**：future latent 与动作无关。回应：teacher 有无 future query 对照；future latent 线性探测；失败分析。
- **R4**：训练成本高（teacher 需要未来帧）。回应：teacher 只在训练时；可离线缓存；推理零额外成本。
- **预演 Meta-review**：`Auxiliary future-latent distillation is not new; JEPA-WAM already does this with a shared predictor.` 修复：把“双向 teacher / 因果学生”作为核心，给出 teacher 有无 future query 的强对照，并证明推理时移除 teacher 不影响动作。
- **10 分制审稿评分**：见 `#### 12. 顶会审稿评分（10 分制）`；这里不重复打分，只列反方与缺失证据。
- **缺失证据**：JEPA-WAM-style baseline；teacher future query 消融；query token 推理移除；copy-current-latent / oracle-future 上界；P1 vs P2。

#### 8. 最小可行实验

| 假设 | 实验 | 数据 | 基线 | 指标 | 预期结果 | Kill 条件 | 成本 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| H1 | AR-only vs CFLD | LIBERO-Long / 1 suite | AR-only；同 steps | success / action CE | CFLD 提升 OOD/long | 无提升 | 1×4090，1–2 天 |
| H2 | teacher 有/无 future query | 同上 | 两个 teacher | success | 有 future query 更好 | 无差异 | 1×4090，1–2 天 |
| H3 | 推理移除 head / query | 同上 | 完整 CFLD | 推理延迟 / success | 成本不增、性能保持 | 移除后崩 | 同上 |
| H4 | CFLD vs LFT | 同上 | 两种接口 | success / CE | 看 token-level 是否更好 | 没差异 | 2–3 天 |

- **2 周探针**：1 个 suite；16 个 future query tokens；teacher 用冻结 VJEPA predictor；比较 AR-only、普通 MSE、CFLD；看 action CE + 100 集闭环。
- **6–8 周**：LIBERO-Plus / long-horizon / 低数据；3 seeds；JEPA-WAM-style baseline；teacher/学生因果分析。
- **必跑基线**：AR-only；aux MSE；CFLD；LFT；JEPA-WAM-style shared predictor；copy-current-latent；同参数量/同 token 预算对照。
- **消融**：future query 数量；teacher 有无 future queries；student query 推理移除；teacher 预训练 vs 从零。
- **统计/算力**：≥3 seeds；1×4090 探针；8×H20 主实验；teacher 可缓存。

#### 9. 可行性与风险

- **代码改动**：在 G0.5 输入模板加 `<fq_i>`；`FutureHead`；teacher 包装；训练 loss；推理移除 head；不需要 VJEPA 推理。
- **风险**：JEPA-WAM 重叠；额外 query tokens 可能成为新的“可学习 token”而引入参数；teacher 质量；G0.5 训练显存。
- **数据/许可**：同 P1；teacher 未来帧；VJEPA 权重。
- **Go/No-go**：H1/H2 成立；推理移除 head 后不崩；否则转 P1 或 P3。
- **时间线**：2 周探针 → 6–8 周主实验。

#### 10. 论文包装

- **标题候选**：1) **Causal Distillation of Bidirectional Latent World Models for Autoregressive VLA**；2) *Learning to See the Future Without Seeing It: Causal Future-Latent Distillation for AR VLA*。
- **摘要草稿**：`Autoregressive VLA policies are causal at inference, but future-aware world models are often bidirectional and non-causal. We study how to distill a frozen bidirectional V-JEPA future predictor into a causal autoregressive VLA. A small set of future-query tokens in the student predicts the teacher's future latents during training; at inference the teacher and prediction head are removed. On LIBERO-Plus and long-horizon tasks, the distilled policy improves over AR-only and auxiliary-latent baselines, and ablations show that the teacher's future queries are essential.`
- **贡献**：双向 teacher → 因果 student；推理零 VJEPA 成本；受控分析 teacher future query 的必要性。
- **Figure 1**：training 时 teacher（future queries）→ latent target；student 只当前观测 + future query token；inference 移除 teacher/head。
- **Table 1**：LIBERO-Long / LIBERO-Plus；AR-only vs aux MSE vs CFLD vs JEPA-WAM-style。
- **Claims–evidence**：见上。
- **Related work**：JEPA-WAM / VLA-JEPA / Fast-WAM / VJEPA-Policy。
- **Limitations**：teacher 质量；query token 可能只是额外容量；与 JEPA-WAM 的边界。

#### 11. 裁缝痕迹评分

| 维度 | 分数（0–5） | 依据 |
| --- | --- | --- |
| 问题重合度（越高越像来源原问题） | 1 | 把 causal-bidirectional gap 定义成问题 |
| 机制重合度（越高越像直接搬模块） | 2 | 用 VJEPA predictor，但改为 teacher；新增 query/head；动作头不变 |
| 组合可预测性（越高越像 A+B） | 2 | “VJEPA + G0.5”可预测；但双向→因果蒸馏是新的 |
| 贡献依赖度（越高越依赖来源模块） | 1 | 推理不需要 VJEPA；贡献是蒸馏机制 |
| 消融隔离难度（越高越难隔离新贡献） | 2 | 需要 teacher future query / JEPA-WAM-style 对照 |

**总分：1.9 / 5**

**改造动作**：如果审稿人认为与 JEPA-WAM 太近，就把论文重心移到“双向 teacher 的因果蒸馏”和“推理时移除 teacher”的分析；若仍不够，转 P1。

#### 12. 顶会审稿评分（10 分制）

**审稿总分：5.9 / 10**（证据等级 E0；置信度 中；阶段封顶 7.5 未触发）

| 维度 | 权重 | 分数（0–10） | 证据与评分理由（含「为什么不是更高」） |
| --- | --- | --- | --- |
| D1 新颖性与近邻差异 | 25% | 5.0 | “冻结双向 VJEPA teacher → 因果 AR student、推理移除 teacher”（§3.P2.4）比单纯加 aux loss 更具体；但 JEPA-WAM 已用 shared predictor 做未来监督并明确可实例化到预训练 VLA，Fast-WAM 已证明训练时未来、推理时可去掉；VLA-JEPA 也用 latent 未来。我们的增量是“teacher 双向/future query + AR 学生 + 移除”，但很容易被看成 “JEPA-WAM 的 AR 版”。不是 6+：与 JEPA-WAM 的机制边界尚未用结果证明。 |
| D2 重要性与影响 | 15% | 6.5 | train/inference gap 是 latent WAM 落地的真问题；推理零 VJEPA、零 flow 有部署价值。不是 7+：主要收益仍押在 LIBERO-Plus/Long，真机与跨本体未验证；如果只是“训练时多一个蒸馏 loss”，影响会收窄。 |
| D3 机制洞见与反拼盘 | 20% | 6.0 | H2“teacher 的 future query 是否提供了 AR 学生从当前观测得不到的信息”是清晰、可证伪的机制问题（§3.P2.2）；双向→因果的张力讲得通。不是 7+：蒸馏本身是标准工具，没有新机制；如果 teacher future query 无影响，方案退化为普通 aux MSE；减法/交互测试主要靠 H2 单点。 |
| D4 严谨性与证据 | 20% | 5.5 | 计划里有 AR-only、aux MSE、JEPA-WAM-style shared predictor、teacher 有/无 future query、推理移除、≥3 seeds、同 token/参数量/步数（§3.P2.8），方向正确。不是 6+：没有 pilot（E0）；“推理时保留 query tokens 还是移除”没有定死，保留会增加成本、移除会造成 train/test 输入不一致；缺 copy-current-latent 与 oracle-future 上界；teacher 蒸馏与普通 MSE 的容量对齐不够具体。 |
| D5 可行性与资源 | 10% | 6.5 | 不需要 future-latent tokenizer，比 P1 少一个组件；teacher 可缓存，query/head 轻量；1×4090 探针可行（§3.P2.8–9）。不是 7+：VJEPA 权重/许可未确认；query tokens 作为新输入会改变模板与 AR mask；teacher 质量与显存仍是风险。 |
| D6 清晰度与定位 | 10% | 7.0 | 主张清楚：双向 teacher → 因果学生、推理移除；delta 表、JEPA-WAM 对照、失败后的退路都写了。不是 8+： “推理时只保留 G0.5”与“只保留 query tokens（或按消融去掉）”有歧义；如果 query 是输入的一部分，移除它就不是同一个学生；需要把推理接口写死。 |

- **分项加权**：5.9 / 10（= 0.25×5.0 + 0.15×6.5 + 0.20×6.0 + 0.20×5.5 + 0.10×6.5 + 0.10×7.0）
- **硬性封顶**：未触发（E0 ≤ 7.5；裁缝 1.9 ≤ 2；完备性/严谨性门槛计划覆盖）
- **最敏感假设**：H2（teacher 的 future queries 是必要的）；若 teacher 有/无 future query 无差异，预计降到 4.3 / 10。
- **上行/下行**：若 pilot 证明 teacher future query 必要、且 JEPA-WAM 边界清楚，可到 6.8–7.2；若只是普通蒸馏，降到 4.2–4.5。
- **审稿结论**：弱拒边缘（5.9/10）；作为 P1 失败后的备选，当前不是独立主推；先做 teacher future query 对照。
- **说明**：内部审稿评分，不是录用概率；当前证据等级 E0，不代表实验已成立。

#### 13. 决策

- **建议**：**备选（5.9/10，弱拒边缘）**；P1 失败或太复杂时再做。
- **理由**：推理零额外开销；实现比 P1 简单；能直接讲清 train/inference gap；但 novelty 边界比 P1 窄，且与 JEPA-WAM 的差异要靠 teacher future query 对照才能立住。
- **下一步**：先做 teacher 有无 future query 的 1k-step 对照；如果 teacher future query 无影响，直接放弃 CFLD，转 P1 或 P3。

### 方案 3：FIP（Future-Informed Prefix）——把 VJEPA 的 future-informed K/V 压成 AR 软 prefix

#### 1. 一句话主张

把 VJEPA-Policy 预测器每层的 future-informed context K/V 压成一小段软 prefix，接到 G0.5 的输入前；G0.5 仍用 AR 动作 token，不接 flow action expert。

#### 2. 研究问题

- **问题**：AR VLA 能否通过一个 future-informed prefix 读取 VJEPA 的世界状态，而不改动作头/不加新 token 模态？
- **为什么现在重要**：VJEPA-Policy 的 predictor K/V 已被证明能条件化 flow action expert；把它变成 AR 的 prefix，是最直接的世界模型接口。
- **为什么不是增量**：它不是把 V-JEPA embedding 直接 concat（JEPA-VLA），而是用 predictor 的 **future-informed** K/V（context states 与 future queries 交互后的表示）作为 prefix；需要证明 future query 的贡献。
- **假设**：
  - H1：future-informed K/V prefix 优于 raw V-JEPA context prefix（没有 future query）。
  - H2：在 OOD/long-horizon 上优于 AR-only。
  - H3：推理延迟可接受；prefix token 数量可压缩。
  - H4：prefix 与 P1/P2 结合可能更好（可做 hybrid）。

#### 3. 调研缺口

- **对应缺口**：G1、G3。
- **为什么这个缺口值得填**：VJEPA predictor 的 K/V 是 future-informed 的；VJEPA-Policy 只把它给 flow action expert。**没有工作把它作为 AR 动作头的 prefix，并验证“future query 是否必要”。**
- **我们的资产**：VJEPA predictor K/V；AR VLA 输入可加软 prefix；AR-only 训练入口。

#### 4. 核心想法

- **输入 → 机制 → 输出**：当前观测/指令/状态 → 冻结 VJEPA encoder + predictor → 24 层 context K/V（392 token/层）→ `PrefixResampler`（cross-attention/perceiver）压到 8–16 个 soft tokens → 投影到 G0.5 hidden 2048 → 作为 prefix 接到 G0.5 输入 → G0.5 AR 动作 token。
- **训练**：冻结 VJEPA encoder/predictor；训练 resampler + G0.5（或 LoRA）；`L = L_action_CE`。
- **推理**：一次 VJEPA predictor 前向 + prefix；G0.5 AR；仍有 VJEPA 分支。
- **新的科学主张**：future-informed K/V 可以作为一个轻量 prefix 条件，让 AR VLA 读取世界模型，而不需要 flow action expert。
- **来源关系**：G0.5（AR 动作）原样；VJEPA predictor（K/V）冻结；新增 resampler/prefix；VJEPA action expert 不用。

#### 5. 为什么不是拼盘

- **减法测试**：去掉 future queries，K/V 变成普通 V-JEPA context；如果性能一样，说明“future”没贡献，FIP 退化为 JEPA-VLA-like fusion。
- **朴素 A+B**：JEPA-VLA 的 gated cross-attention、VJEPA-Policy 的 flow K/V。FIP 必须证明 AR prefix 更好/更便宜，或者至少是强基线。
- **审稿人一句话**：`JEPA-VLA already fuses V-JEPA2 into VLAs; this is just a prefix instead of cross-attention.` 回应：future-informed K/V（有 future queries）vs static embeddings；AR action tokens vs continuous；但 novelty 确实较弱。
- **最近邻**：JEPA-VLA、VJEPA-Policy、JEPA-WAM。

#### 6. 新颖性审计

| 最近邻工作 | 它已经做了什么 | 与我们的重叠 | 我们的增量 | 链接 / 日期 |
| --- | --- | --- | --- | --- |
| JEPA-VLA | V-JEPA2 embedding + gated cross-attn | V-JEPA 条件化 VLA | 用 future-informed K/V + AR prefix | [2602.11832](https://arxiv.org/abs/2602.11832) |
| VJEPA-Policy | predictor K/V → flow action expert | 同样的 K/V | 接 AR action head；不接 flow | [2609.37250](https://arxiv.org/abs/2609.37250) |
| JEPA-WAM | shared predictor + flow | 未来表征条件动作 | prefix 接口 + AR action | [2608.09381](https://arxiv.org/abs/2608.09381) |

- **贡献类型**：新接口/系统；novelty 较弱。
- **结论**：**需要重构**；作为 P1 的基线与消融，不作为独立旗舰。

#### 7. 审稿人反方

- **R1**：JEPA-VLA 已做 V-JEPA 融合；只是换 prefix。
- **R2**：VJEPA 推理成本高；prefix 可能被忽略。
- **R3**：future query 的贡献未必能通过 prefix 体现。
- **R4**：prefix token 数量/位置引入新超参。
- **预演**：`This is a straightforward combination of JEPA-VLA and VJEPA-Policy.` 修复：聚焦“future-informed K/V vs raw context”的机制分析，作为 P1/P2 的对照；不要单独投。

#### 8. 最小可行实验

- H1：future-informed prefix vs raw context prefix；1 suite，1k steps。
- H2：prefix vs AR-only；LIBERO-Long/Plus。
- H3：prefix token 数/延迟。
- Kill：future-informed 与 raw 无差异；prefix 无提升；延迟不可接受。

#### 9. 可行性与风险

- 代码：`VJEPAPrefixEncoder` + `PrefixResampler` + G0.5 软 prefix；VJEPA 推理 wrapper。
- 风险：推理成本、JEPA-VLA 重叠、prefix 被忽略。
- Go/No-go：H1/H2 成立才继续。

#### 10. 论文包装

- 标题：*Future-Informed Prefixes for Autoregressive Vision-Language-Action Models*。
- 贡献：future-informed K/V prefix；AR action head；future query ablation。
- 定位：P1/P2 的强基线；如果单独写，需要更多机制分析。

#### 11. 裁缝痕迹评分

| 维度 | 分数（0–5） | 依据 |
| --- | --- | --- |
| 问题重合度（越高越像来源原问题） | 2 | 仍以 G0.5 AR 为底座 |
| 机制重合度（越高越像直接搬模块） | 3 | 直接复用 VJEPA K/V + prefix |
| 组合可预测性（越高越像 A+B） | 3 | 容易看成 JEPA-VLA + VJEPA-Policy |
| 贡献依赖度（越高越依赖来源模块） | 2 | 依赖 VJEPA 推理 |
| 消融隔离难度（越高越难隔离新贡献） | 2 | 需要 future query/raw context 对照 |

**总分：2.3 / 5**

**改造动作**：不要单独投；作为 P1 的“连续 prefix 基线”和 P2 的“future query 对照”。若单独写，必须增加“future-informed vs raw”的强机制分析。

#### 12. 顶会审稿评分（10 分制）

**审稿总分：5.0 / 10**（证据等级 E0；置信度 中；阶段封顶 7.5 未触发；裁缝 2.3 触发 ≤6.5）

| 维度 | 权重 | 分数（0–10） | 证据与评分理由（含「为什么不是更高」） |
| --- | --- | --- | --- |
| D1 新颖性与近邻差异 | 25% | 4.0 | “future-informed context K/V 压成 AR soft prefix”（§3.P3.4）是工程上顺的接口，但 JEPA-VLA 已做 V-JEPA embedding + gated cross-attention，VJEPA-Policy 已把同一组 K/V 给 flow action expert；本文主要是把接口换成 prefix。不是 5+：doc 自己也承认 novelty 较弱（§3.P3.6），审稿人容易概括为 “JEPA-VLA + prefix”。 |
| D2 重要性与影响 | 15% | 6.0 | 让 AR VLA 读取冻结世界模型的 future-informed 表示，有部署/分析价值；能作为 P1/P2 的强基线。不是 7+：推理时必须跑 0.9B VJEPA，部署收益有限；影响主要在一个接口选择。 |
| D3 机制洞见与反拼盘 | 20% | 4.5 | H1“future-informed K/V vs raw context prefix”是唯一能区分“future”与普通 V-JEPA 融合的机制点（§3.P3.2），可证伪。不是 5+：如果 future query 的贡献不能通过 prefix 体现，方案退化为 JEPA-VLA-like fusion；机制新意主要是接口，不是新解释。 |
| D4 严谨性与证据 | 20% | 5.0 | 有 H1–H3、prefix vs AR-only、future-informed vs raw、token 数/延迟、kill 条件（§3.P3.8）。不是 6+：没有 pilot（E0）；计划只有 3 条，缺 ≥3 seeds、compute-matched、强基线、不同数据规模和统计检验；作为独立论文证据链太薄。 |
| D5 可行性与资源 | 10% | 5.0 | 代码改动清晰：VJEPAPrefixEncoder + PrefixResampler + G0.5 软 prefix（§3.P3.9）；无需改动作头。不是 6+：推理时 VJEPA encoder/predictor + G0.5 同时跑，延迟/显存高；prefix 可能被忽略；资产/许可未确认。 |
| D6 清晰度与定位 | 10% | 7.0 | 主张、输入输出、H1–H3、与 JEPA-VLA 的差异写得清楚；明确“不单独投”的定位是诚实的。不是 8+：章节较短，缺具体 baseline/数据协议/统计计划；如果作为独立论文，需要补大量实验叙述。 |

- **分项加权**：5.0 / 10（= 0.25×4.0 + 0.15×6.0 + 0.20×4.5 + 0.20×5.0 + 0.10×5.0 + 0.10×7.0）
- **硬性封顶**：裁缝 2.3 > 2 → ≤ 6.5（未进一步降低）；E0 ≤ 7.5；无其他封顶。
- **最敏感假设**：H1（future-informed prefix 优于 raw context prefix）；若无差异，预计降到 3.8 / 10。
- **上行/下行**：若 future-informed 明显优于 raw，且能证明 prefix 被使用，可到 5.8–6.2；若只是 JEPA-VLA 的 prefix 版，降到 3.5–4.0。
- **审稿结论**：拒/弱拒（5.0/10）；只作为 P1/P2 的基线/消融，不作为独立旗舰。
- **说明**：内部审稿评分，不是录用概率；当前证据等级 E0，不代表实验已成立。

#### 13. 决策

- **建议**：**作为基线/消融**，不作为旗舰（5.0/10）。
- **理由**：实现简单、可解释；但 novelty 与 JEPA-VLA/JEPA-WAM 重叠；推理成本高。
- **下一步**：在 P1 的 2 周探针中同时跑 future-informed prefix vs raw prefix；如果 future-informed 明显更好，再考虑单独写。

### 方案 4：AF-WM（Action-Free World-Model Pretraining for AR VLA）——无动作视频预训练能否迁移到 AR 动作 token

#### 1. 一句话主张

先在 DROID 视频-指令对上预训练 VJEPA future predictor（无动作标签），再把它的未来建模知识迁移到 G0.5 的 AR 动作 token 上；检验 action-free future pretraining 是否对离散 AR VLA 同样有效。

#### 2. 研究问题

- **问题**：VJEPA-Policy 的 predictor-only pretraining 对 flow 策略有效；它对 **AR 动作 token** 是否也有效？迁移的是视觉未来知识，还是 flow 动作头的归纳偏置？
- **为什么现在重要**：VJEPA-Policy 的 91.5 LIBERO-Plus 来自 pretrained predictor；如果 AR 也能吃到这个收益，AR VLA 可以用大规模无动作视频；如果吃不到，说明 AR 动作 token 需要不同的预训练/接口。
- **为什么不是增量**：不是“再做一次 predictor pretraining”，而是把它作为 AR 动作 token 的**下游迁移实验**，并分离“视觉未来知识”与“flow action head”的贡献。
- **假设**：
  - H1：VJEPA predictor 预训练能提升 G0.5 AR 的 LIBERO-Plus / 低数据表现，且优于从零。
  - H2：收益依赖接口（P1/P2）；直接把 predictor 当 prefix 可能收益较小。
  - H3：AR 与 flow 的迁移曲线不同（例如 AR 更依赖 future token 的离散接口）。
  - H4：预训练数据规模/质量与 OOD 收益相关。

#### 3. 调研缺口

- **对应缺口**：G1、G5。
- **为什么这个缺口值得填**：VJEPA-Policy 已经证明 predictor pretraining 对 flow 有效；没有工作验证它对 AR VLA 的迁移，也没有分离 action head 的影响。
- **我们的资产**：VJEPA predictor pretraining 脚本/配方；本仓库 AR-only；如果 P1/P2 成立，可以直接接。

#### 4. 核心想法

- **两阶段**：Stage 1：VJEPA predictor-only pretraining（DROID 视频-指令；无动作）；Stage 2：G0.5 AR-only，接入 P1（future token）或 P2（distillation），用 Stage 1 predictor 初始化/冻结 teacher。
- **对照**：从零 predictor vs DROID 预训练；AR vs flow 下游；P1 vs P2 接口。
- **新的科学主张**：**action-free future pretraining 是否是可迁移到离散 AR 动作 token 的通用知识，而不是 flow 动作头的专属收益。**
- **来源**：VJEPA predictor pretraining 原样；G0.5 AR；P1/P2 接口。

#### 5. 为什么不是拼盘

- **减法测试**：没有预训练就是 P1/P2 从零；没有 AR 就是 VJEPA-Policy 的 flow 结果。两个都在，才是“action-free pretraining → AR”的迁移问题。
- **朴素 A+B**：把 VJEPA-Policy 的 predictor 预训练权重直接塞给 G0.5；但接口不同，需要 P1/P2 的适配。
- **审稿人一句话**：`VJEPA-Policy already shows predictor pretraining works; this is just another downstream.` 回应：下游动作头不同（AR vs flow），需要证明迁移不是 action-head-specific；做 AR vs flow 的对照和接口消融。

#### 6. 新颖性审计

| 最近邻工作 | 它已经做了什么 | 与我们的重叠 | 我们的增量 | 链接 / 日期 |
| --- | --- | --- | --- | --- |
| VJEPA-Policy | DROID predictor pretraining + flow | 同样的 pretraining | 下游换成 G0.5 AR；分离 action head | [2609.37250](https://arxiv.org/abs/2609.37250) |
| VLA-JEPA | JEPA 预训练 + flow | 预训练 + 动作 | AR 动作 token + 接口 | [2602.10098](https://arxiv.org/abs/2602.10098) |
| JEPA-WAM | V-JEPA2.1 + flow | latent future | AR 下游 | [2608.09381](https://arxiv.org/abs/2608.09381) |

- **贡献类型**：新证据/训练配方；novelty 依赖结果。
- **结论**：**作为第二篇/后续**；先看 P1/P2 是否成立。

#### 7. 审稿人反方

- **R1**：VJEPA-Policy 已做；只是换下游。
- **R2**：DROID 预训练算力/数据成本高；增益可能来自更多数据而非 AR。
- **R3**：AR 与 flow 的迁移差异可能不显著。
- **R4**：两阶段复杂度；许可/数据。
- **预演**：`The paper is an empirical study of predictor pretraining on another downstream; the contribution is incremental.` 修复：把问题变成“AR vs flow 的迁移差异”，并给出机制解释；否则不要单独投。

#### 8. 最小可行实验

- 需要 DROID 数据和 predictor 预训练；先确认资产。
- H1：DROID predictor init vs 从零；G0.5 AR-only + P1/P2；1 suite / 低数据子集。
- H2：AR vs flow 下游（flow 用 VJEPA-Policy 的 action expert，仅作参照，不作为我们的方法）。
- Kill：预训练无收益；收益只在 flow；算力不可行。
- 时间：4–6 周（比 P1/P2 长）。

#### 9. 可行性与风险

- 代码：复用 `scripts/pretrain_droid_predictor.py`；G0.5 P1/P2 接口；数据/权重路径。
- 风险：DROID 数据/算力；与 VJEPA-Policy 重叠；迁移不成立。
- Go/No-go：先确认资产与预训练 checkpoint；如果 2 周内无法拿到，推迟。

#### 10. 论文包装

- 标题：*Action-Free World-Model Pretraining for Autoregressive Vision-Language-Action Policies*。
- 贡献：AR vs flow 迁移；action-free predictor pretraining 的新证据；接口分析。
- 定位：第二篇/后续；不作为首篇。

#### 11. 裁缝痕迹评分

| 维度 | 分数（0–5） | 依据 |
| --- | --- | --- |
| 问题重合度（越高越像来源原问题） | 2 | 仍是 predictor pretraining |
| 机制重合度（越高越像直接搬模块） | 2 | 复用 VJEPA pretraining；下游换 AR |
| 组合可预测性（越高越像 A+B） | 2 | “VJEPA pretrain + G0.5 AR”可预测 |
| 贡献依赖度（越高越依赖来源模块） | 2 | 依赖 VJEPA predictor/权重 |
| 消融隔离难度（越高越难隔离新贡献） | 2 | 需要 AR vs flow / 接口对照 |

**总分：2.2 / 5**

**改造动作**：把问题从“再做一个下游”改成“action-free future knowledge 是否是 action-head-agnostic”；如果结果支持，再单独写。否则并入 P1/P2 的预训练消融。

#### 12. 顶会审稿评分（10 分制）

**审稿总分：5.3 / 10**（证据等级 E0；置信度 中；阶段封顶 7.5 未触发）

| 维度 | 权重 | 分数（0–10） | 证据与评分理由（含「为什么不是更高」） |
| --- | --- | --- | --- |
| D1 新颖性与近邻差异 | 25% | 5.0 | 问题“action-free future pretraining 能否迁移到 AR 动作 token”比“再做一个下游”更有边界意识（§3.P4.2–4）；VJEPA-Policy 已做 DROID predictor pretraining，但下游是 flow。不是 6+：机制与训练配方基本复用，只换下游/接口；审稿人容易说“another downstream”。 |
| D2 重要性与影响 | 15% | 6.5 | 如果 AR VLA 也能吃到大规模无动作视频的收益，会改变 AR VLA 的预训练路线；DROID 规模有现实意义。不是 7+：收益完全依赖实验结果，当前没有 pilot；对 flow vs AR 的差异也缺先验证据。 |
| D3 机制洞见与反拼盘 | 20% | 5.0 | “视觉未来知识是否 action-head-agnostic”是一个可证伪的迁移问题（§3.P4.5）；AR vs flow 的曲线对比能提供新证据。不是 6+：没有新机制；如果只报告“预训练后 AR 也涨点”，贡献偏增量/训练配方；减法测试只剩“再做一个下游”。 |
| D4 严谨性与证据 | 20% | 5.0 | 有 H1–H4、DROID init vs 从零、AR vs flow、kill 条件（§3.P4.8），方向清楚。不是 6+：没有 pilot（E0）；4–6 周且先要 DROID/预训练 checkpoint；缺 ≥3 seeds、compute-matched、接口对照的详细计划；与 P1/P2 的预训练消融边界未定。 |
| D5 可行性与资源 | 10% | 4.0 | 复用 `scripts/pretrain_droid_predictor.py`，但需要 DROID 数据与 predictor 预训练算力（§3.P4.9）；本地没有 VJEPA 权重。不是 5+：资产未确认、周期 4–6 周、算力前置，2 周内很难给出决定性信号；如果 2 周拿不到 checkpoint，方案会停摆。 |
| D6 清晰度与定位 | 10% | 6.5 | 问题、两阶段、对照、第二篇定位写得清楚；没有夸大独立投稿价值。不是 7+：章节明显比其他方案短，缺具体数据协议、算力估计和基线细节；读者需要回填才能判断可行性。 |

- **分项加权**：5.3 / 10（= 0.25×5.0 + 0.15×6.5 + 0.20×5.0 + 0.20×5.0 + 0.10×4.0 + 0.10×6.5）
- **硬性封顶**：未触发（E0 ≤ 7.5；裁缝 2.2 > 2 → ≤ 6.5，但当前 5.3 更低）
- **最敏感假设**：H1（DROID predictor 预训练能提升 AR VLA）；若无收益，预计降到 4.2 / 10。
- **上行/下行**：若 AR/flow 迁移差异清楚且接口对照成立，可到 6.0–6.3；若收益只在 flow，降到 4.0–4.3。
- **审稿结论**：弱拒（5.3/10）；第二篇/后续，不作为首篇；先确认 DROID 与 checkpoint。
- **说明**：内部审稿评分，不是录用概率；当前证据等级 E0，不代表实验已成立。

#### 13. 决策

- **建议**：**第二篇/后续**；不作为首篇（5.3/10）。
- **理由**：算力/数据前置；与 VJEPA-Policy 重叠；需要强结果才能独立。
- **下一步**：先确认 DROID 数据与 predictor checkpoint；如果没有，先不做。

## 4. 新颖性与裁缝审计总表

| 方案 | 对应缺口 | 贡献类型 | 最近邻工作 | 最大新颖性风险 | 裁缝风险 | 审稿评分（0–10） | 证据等级 | 最大可行性风险 | 结论 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| P1 LFT | G1、G2 | 新机制 + 新证据 | JEPA-WAM、VLA-JEPA、WorldVLA | 被视为 WorldVLA + V-JEPA tokenizer | 1.7 | 6.0 | E0 | teacher/tokenizer/训练成本 | 首选探针；6.0 边缘，不是主会候选 |
| P2 CFLD | G3 | 新训练机制 | JEPA-WAM | 被视为 JEPA-WAM 的 AR 版 | 1.9 | 5.9 | E0 | teacher future query 是否必要 | 备选；P1 失败后再做 |
| P3 FIP | G1、G3 | 新接口 | JEPA-VLA、VJEPA-Policy | 被视为 JEPA-VLA + prefix | 2.3 | 5.0 | E0 | 推理成本/prefix 被忽略 | 基线/消融，不单独投 |
| P4 AF-WM | G1、G5 | 新证据/训练配方 | VJEPA-Policy | 被视为“换下游” | 2.2 | 5.3 | E0 | DROID 数据/算力 | 第二篇/后续 |

## 5. 推荐路线

### 5.1 首选方案与理由

**首选 P1（LFT）**。**审稿评分 6.0/10（E0，边缘）：选它是因为 gap 匹配与 2 周可证伪，不是因为它已经够主会。** 原因：

1. 它同时命中 G1（AR VLA 缺未来）和 G2（V-JEPA future 不是 AR token）。
2. 它保留了 G0.5 的 AR 动作头和 ActionCodec，不引入 flow；推理时只保留 G0.5，符合用户约束。
3. 它有一个清楚、可证伪的核心问题：future latent token 是否真的被动作 token 使用，是否比 auxiliary/prefix 更好。
4. 如果 P1 失败，P2（CFLD）是最自然的退路；P3（FIP）是必要的基线。
5. **门槛**：先做 2 周探针；在补齐 copy-current-latent、暴露偏差、同 token 预算三个关键对照前，不按“主会候选”投入 6–8 周主实验。

### 5.2 2 周探针计划

| 时间 | 动作 | 产出 | Go/No-go |
| --- | --- | --- | --- |
| 第 1 周 | 确认 VJEPA encoder/predictor 权重、LIBERO future frames、G0.5 AR-only 权重；预计算 teacher future latents；训练 VQ tokenizer（K=8/16） | teacher target cache；tokenizer；codebook 使用率 | tokenizer 不塌缩；future token CE 显著高于随机且高于 copy-current |
| 第 2 周 | LIBERO-Long 或 1 suite：G0.5 AR-only vs +future tokens（1k steps）；随机 token 消融；P2/P3 初步对照；copy-current-latent 基线；teacher-forced vs 自回归 future token | action CE / 100 集闭环 / 消融 / copy-current 对照 / 暴露偏差 | 动作 CE 或闭环有提升；future tokens 被因果使用；future token 预测明显优于 copy-current |

### 5.3 6–8 周主实验路径

- 数据：LIBERO 4 suites + LIBERO-Plus 七扰动轴 + LIBERO-Long + 低数据子集；可选真机。
- 模型：G0.5 AR-only（2.86B）+ VJEPA teacher；3 seeds；同参数/数据/步数。
- 对照：AR-only；text CoT；aux MSE（P2）；future prefix（P3）；pixel future token（WorldVLA-like）；VJEPA-Policy（外部参照，注明动作空间）。
- 分析：future token 数量/位置/codebook；随机/打乱；attention/linear probe；teacher 质量；推理延迟。
- 写作：Figure 1 用“latent plan”概念；Table 1 用 LIBERO-Plus/Long；主贡献锁在 token-level future。

### 5.4 备选与止损

- **如果 P1 失败**：转 P2（CFLD）；如果 CFLD 的 teacher future query 也不起作用，转 P3（FIP）做机制分析，或做负结果。
- **如果最近邻已覆盖**：VLA-JEPA/JEPA-WAM 若已有 AR 版本，立即重做检索并 pivot 到“AR 动作 token 的 future token 接口/分析”。
- **如果算力不够**：只做 LIBERO-Long/Plus 子集 + 1 个 suite；不要用 400 集短训结果冒充官方 98.9。
- **如果数据/权重不可得**：先做 P1 的 latent tokenizer + 离线 teacher target 可行性；不要在没有 teacher 的情况下硬做。
- **明确不做**：VJEPA flow action expert；G0.5 FM head；VJEPA T5-XXL；直接替换 G0.5 视觉塔；双塔 gated fusion 作为旗舰。

## 6. 参考文献与检索日志

### 6.1 文献 / 仓库

| ID | 文献或仓库 | 链接 | 日期 | 用途 | 核验状态 |
| --- | --- | --- | --- | --- | --- |
| W1 | G0.5 | [arXiv 2608.11739](https://arxiv.org/abs/2608.11739) / [GitHub](https://github.com/OpenGalaxea/GalaxeaVLA) | 2026-08 | AR 底座、CoT、ActionCodec、数字 | 已打开 |
| W2 | V-JEPA Policy | [arXiv 2609.37250](https://arxiv.org/abs/2609.37250) / [GitHub](https://github.com/breez3young/VJEPA-Policy) | 2026-09 | future predictor、flow、predictor pretraining | 已打开 |
| W3 | VLA-JEPA | [arXiv 2602.10098](https://arxiv.org/abs/2602.10098) / [GitHub](https://github.com/ginwind/VLA-JEPA) | 2026-02 | 最近邻 latent WAM | 已打开 |
| W4 | JEPA-WAM | [arXiv 2608.09381](https://arxiv.org/abs/2608.09381) | 2026-08 | 最近邻 shared predictor | 已打开 |
| W5 | JEPA-VLA | [arXiv 2602.11832](https://arxiv.org/abs/2602.11832) | 2026-02 | V-JEPA embedding fusion | 已打开 |
| W6 | WorldVLA | [arXiv 2506.21539](https://arxiv.org/abs/2506.21539) / [GitHub](https://github.com/alibaba-damo-academy/WorldVLA) | 2025-06 | AR future token 最近邻 | 已打开 |
| W7 | Fast-WAM | [arXiv 2603.16666](https://arxiv.org/abs/2603.16666) / [project](https://yuantianyuan01.github.io/FastWAM/) | 2026-03 | training-time future 证据 | 已打开 |
| W8 | V-JEPA 2.1 | [arXiv 2603.14482](https://arxiv.org/abs/2603.14482) / [GitHub](https://github.com/facebookresearch/vjepa2) | 2026-03 | 视觉 latent 空间 | 已打开 |
| W9 | V-JEPA 2 | [arXiv 2506.09985](https://arxiv.org/abs/2506.09985) | 2025-06 | 背景 | 已打开 |

### 6.2 检索日志

| 日期 | 检索式 | 来源 | 命中 | 决策 |
| --- | --- | --- | --- | --- |
| 2026-12-20 | `"V-JEPA Policy" world-action model predictive visual latents` | web/ar5iv | VJEPA-Policy、VLA-JEPA、WorldVLA | 保留 W2/W3/W6 |
| 2026-12-20 | `"G0.5" "One Autoregressive Stream for Robot Reasoning and Action"` | web/arXiv | G0.5 | 保留 W1 |
| 2026-12-20 | `VLA-JEPA latent world model vision-language-action 2026` | web/ar5iv | VLA-JEPA、JEPA-VLA | 保留 W3/W5 |
| 2026-12-20 | `JEPA-WAM learning vision-language-action policies joint-embedding world modeling` | web/ar5iv | JEPA-WAM | 保留 W4 |
| 2026-12-20 | `autoregressive vision-language-action model future latent prediction world model` | web | WorldVLA、Fast-WAM | 保留 W6/W7 |
| 2026-12-20 | `V-JEPA 2.1 unlocking dense features video self-supervised learning arXiv` | web/ar5iv | V-JEPA 2.1 | 保留 W8 |
| 2026-12-20 | `JEPA-VLA video predictive embedding is needed for VLA models` | web/ar5iv | JEPA-VLA | 保留 W5 |
| 2026-12-20 | `G0.5 autoregressive VLA LIBERO-Plus robustness` | web | 未找到 G0.5 的 LIBERO-Plus 结果 | 记为 G5 证据缺口 |

> 未联网/未检索的项必须写「未检索」；本次未系统检索 OpenReview，因此会议版/concurrent work 可能漏；投稿前重做最近 6 个月检索。

### 6.3 本地证据

| 文件 | 用途 |
| --- | --- |
| [`docs/reports/g05-libero-ar-finetune_2026-12-20.md`](../reports/g05-libero-ar-finetune_2026-12-20.md) | G0.5 AR-only 5k / 400 集 95.75% 基线 |
| [`docs/architecture/g05_model_structure_2026-12-20.md`](../architecture/g05_model_structure_2026-12-20.md) | G0.5 AR/FM 结构、ActionCodec、AR 代码路径 |
| [`docs/g05-autoregressive-vla_2026-12-16.md`](../g05-autoregressive-vla_2026-12-16.md) | G0.5 论文通俗解读 |
| `configs/task/libero_g05_ar_bs8_8bit_4090.yaml` | AR-only 配置 |
| `src/g05/models/g05/g05_model_qwen35.py` | AR-only 跳过 FM 的本地补丁 |
| `src/g05/models/g05/helpers/ar_helper.py` | AR CE / 动作 token range |
| `src/g05/tokenizer/token_registry.py` | 新 token 注册 / embedding resize |
| `src/vjepa_policy/models/wm_predictor.py` | VJEPA future predictor / K/V |
| `src/vjepa_policy/models/predictor_pretraining.py` | predictor-only pretraining |

## 7. 限制、合规与未决问题

- **许可 / 作者权限**：G0.5 是 G0.5 Community License；VJEPA-Policy 代码 MIT；V-JEPA 2.1 权重/代码来自 Meta，需遵守其许可。论文引用两者；不把 VJEPA action expert 或 V-JEPA 权重说成自己的。
- **来源披露**：P1/P2/P3/P4 都在 Related work 里点名 G0.5、VJEPA-Policy、VLA-JEPA、JEPA-WAM、JEPA-VLA、WorldVLA、Fast-WAM、V-JEPA 2.1；不隐藏来源。
- **数据与隐私**：LIBERO/DROID 为公开数据；future frames 来自数据集视频；真机数据需遵守原有许可/隐私要求。
- **实验伦理**：不输入未来帧给推理学生；teacher 只在训练时；不伪造结果；LIBERO 饱和，不能只报 LIBERO；负结果也如实报告。
- **调研偏差 / 覆盖不足**：未系统检索 OpenReview/Semantic Scholar 会议版；未覆盖所有 2026-09 之后的 concurrent work；未读 VJEPA-Policy 附录所有实验；未验证真机资产。
- **未验证事项**：VJEPA encoder/predictor 权重是否在本地可用；DROID 数据/预训练 checkpoint 是否可用；G0.5 的 token registry/template 是否能无缝加 `<future>` token；训练显存；LIBERO-Plus 评测环境。
- **如果只能保留一个风险**：**P1 可能被审稿人视为“WorldVLA + V-JEPA tokenizer / JEPA-WAM applied to G0.5”**。降低方法：P1 的贡献锁在“future latent 作为 AR 动作流的第一类 token” + 与 P2/P3/P4 的受控对比；否则转 P2（CFLD）做“双向 teacher → 因果 student”的机制分析。
