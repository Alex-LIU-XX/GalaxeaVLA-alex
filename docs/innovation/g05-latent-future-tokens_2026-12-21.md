---
title: "G05 × V-JEPA Policy：Latent Future Tokens（LFT）——把未来 latent 变成 AR 动作流的离散 token"
date: 2026-12-21
status: draft
author: alex
category: innovation
doc_type: proposal
repos: [GalaxeaVLA, VJEPA-Policy-alex]
target_venue: "NeurIPS / ICLR / ICML"
tags: [G05, V-JEPA, LFT, latent-future-tokens, autoregressive, world-model, action-token]
---

# G05 × V-JEPA Policy：Latent Future Tokens（LFT）

> **一句话结论**：把冻结的 V-JEPA 2.1 encoder + LIBERO future predictor 预测出的未来 latent，通过 resampler + VQ 蒸馏成 `K` 个离散 token，放在 G05 的 AR 动作 token 之前，与动作 token 共享同一条因果流和 next-token CE；训练时用 teacher，推理时只保留 G05，不再运行 V-JEPA encoder/predictor，也不需要 flow-matching action expert。
>
> **研究问题**：AR VLA 能否通过显式预测未来 latent token，提高动作 token 的似然、长时任务成功率和 OOD 泛化？
>
> **范围**：只做 AR-only 路径（`discrete_action=true`、`continuous_action=false`、`fm.fm_weight=0`）。VJEPA-Policy 的 flow action expert 明确排除；VJEPA 只作为离线 teacher，不进入推理图。
>
> **当前状态（2026-12-21 晚）**：G05 侧 LFT 代码、配置、离线 tokenizer/cache 工具与测试已完成；真实 V-JEPA 2.1 encoder + LIBERO predictor 通路已跑通并完成协议校验（predictor 输出与真实未来帧 encoder latent 的平均 cosine 为 **0.9087**）；全量 277,713 条真实 latent 的离线提取正在进行，真实 code cache 的 5,000 步重跑尚未完成。此前 `lft_full_5000_20261221` 使用的是 **synthetic random future tokens**，只能作为工程负对照，不能作为 H1 证据。
>
> **与旧提案的关系**：本文是 `docs/innovation/g05-vjepa-policy-ar-fusion_2026-12-20.md` 中方案 1（LFT）的独立展开，并把背景、动机、创新点、方法、实验设计、当前实现证据拆开写清楚。

**阅读路线**：§0 一页结论 → §1 背景（已知什么）→ §2 动机（卡在哪里）→ §3 创新点（新在哪里）→ §4 方法（怎么实现）→ §5 实验设计（怎么证明）→ §6 当前实现与证据 → §7 风险与审稿定位 → §8 结论与下一步。
>
> **配套 PPT**：`docs/innovation/g05-lft-latent-future-tokens_2026-12-21.pptx`（16 页中文科研汇报，含模型结构图、状态页与讲稿备注）。

## 0. 摘要

| 项目 | 结论 |
| --- | --- |
| 切入缺口 | G1（AR VLA 缺显式未来预测）+ G2（V-JEPA future latent 没有 AR token 原生接口） |
| 核心机制 | V-JEPA future latent → `FutureLatentTokenizer`（resampler + VQ）→ `K` 个 `<future_i>` token → 与动作 token 同一个 causal decoder、同一个 next-token CE |
| 最重要的接口选择 | **future token 是 first-class token modality，不是辅助 MSE loss，也不是外挂 prefix** |
| 训练/推理分离 | 训练：离线 teacher 生成 code cache；G05 只消费 code indices。推理：G05 自己生成 future tokens，再生成动作；**不加载 V-JEPA** |
| 当前证据等级 | 工程实现 + 真实 teacher 协议验证 + synthetic 负对照；真实 cache 的 5,000 步重跑进行中，H1–H3 尚未被验证 |
| 审稿定位 | 提案阶段内部评分 **6.0 / 10（E0）**；真实 cache 结果出来前不改变“边缘、值得做 2 周探针”的判断 |

**三个关键判断**：

1. **G05 缺的是“未来”这一层**：G05 已有 AR 动作 token、ActionCodec、CoT 和可扩词表，visual memory 只回看数秒；它缺的是显式的未来预测。
2. **VJEPA-Policy 最可迁移的资产是 predictor，不是 action expert**：其 action expert 是 flow-matching 连续动作，与 G05 的 27D 五部件离散 ActionCodec 不匹配；只取 future predictor。
3. **LFT 的增量必须被锁在“token 级未来”上**：只做“G05 + V-JEPA embedding”像是工程基线；只做辅助 MSE/prefix 又容易变成普通正则。LFT 必须证明：future token 在动作之前、动作 CE 反向塑造 future 表示，并且 token 级未来优于连续辅助/prefix。

## 1. 背景

### 1.1 G05：AR 动作 token 已经很强，但没有显式未来

G05 把动作表示为 27D 五部件 ActionCodec 的离散 token，在 Qwen3.5 2B VLM 的单一因果流里生成。这个接口有三个优点：

- 动作与语言/推理共享同一个 next-token CE；
- 推理只需要一个 VLM，不需要独立的 flow/diffusion action expert；
- 动作空间可跨本体扩展。

但它没有显式的未来预测：模型只根据当前图像、指令和 state 生成动作 token；visual memory 只提供数秒历史，不是“未来会变成什么”的预测。这个“未来空白”不是工程细节，而是 AR VLA 与 world model 之间的结构性差异。

### 1.2 V-JEPA Policy：预测未来 latent，但动作出口是 flow

VJEPA-Policy 冻结 V-JEPA 2.1 visual encoder，训练一个 instruction-conditioned future-latent predictor，再用 predictor 的 context K/V 条件化 flow-matching action expert。外部结果显示，它的 future predictor 对 LIBERO-Plus / OOD 很有价值，但它的动作是连续 flow，不是 G05 的离散 AR 动作 token。

这带来一个明确的机会：**future predictor 的知识是否可以只保留“未来 latent”，把动作出口换回 AR？** 如果可以，LFT 就能在不引入 flow 去噪的情况下，把 VJEPA 的未来建模能力接入 G05。

### 1.3 外部与本地基线

| 系统 / 设置 | 结果 | 说明 |
| --- | --- | --- |
| G05 官方 AR 主结果 | LIBERO 98.9% | AR VLA 的强基线 |
| VJEPA-Policy Pretrained Predictor | LIBERO 98.70% / LIBERO-Plus 91.50% | 未来 predictor + flow action expert |
| 本地 G05 AR-only 5k 微调 | 400 集闭环 383/400 = 95.75% | 不同预算/评测口径，仅作为本地 AR 路径可用的证据 |

LIBERO 本身已接近饱和（G05 98.9、VJEPA-Policy 98.7），因此 LFT 不能只靠“在 LIBERO 上多 0.1”证明价值。真正需要回答的是：**future token 是否被动作头因果使用，并且在同预算下比 auxiliary MSE / future prefix 更好？** 主证据应放在 LIBERO-Plus、长时、低数据或真机设定上。

### 1.4 术语与边界

| 术语 | 本文含义 |
| --- | --- |
| teacher | 冻结的 V-JEPA 2.1 encoder + LIBERO future predictor；只在离线生成 latent/code 时使用 |
| future latent | predictor 输出的未来 tubelet 表征；本文取 4 个 future tubelets × 2 views，空间 mean-pool 成 8×1024 |
| future token | 词表中新增的 `<future_0>...<future_{C-1}>`，由 future latent 经 tokenizer/VQ 得到 |
| LFT | 让 G05 在动作 token 之前自回归生成 future token，并与动作共享 next-token CE |
| teacher-free inference | 推理不加载 V-JEPA；但 G05 仍要生成 `K` 个 future token，因此不是“零 token 成本” |

## 2. 动机

### 2.1 缺口：future latent 与 AR 动作流之间没有原生接口

现有两条路线各自解决了一半问题：

- G05 证明了 AR 动作 token 可以很强，但没有显式的未来建模；
- VJEPA-Policy 证明了 instruction-conditioned future latent 有价值，但动作出口是 flow。

所以缺口不是“我们缺一个未来预测器”，而是：**V-JEPA future latent 如何成为 AR 动作流里的 first-class token，而不是外挂的 loss 或 prefix？** 对应 G1/G2：AR VLA 缺未来；现有 latent WAM 的动作出口是 flow 或独立分支；WorldVLA 用像素 token。

### 2.2 为什么不是“再加一个辅助 loss”

| 接口 | 做法 | 推理时行为 | 主要风险 |
| --- | --- | --- | --- |
| Auxiliary MSE | 把 teacher latent 作为 hidden state 的回归目标 | 动作 head 可以不使用未来分支 | 学成旁路监督，动作不依赖未来 |
| Future prefix | 把 teacher 的 future latent/KV 作为额外 prefix | 需要额外 encoder / 预知未来 | 不是 G05 自己生成未来 |
| LFT | future 变成 G05 词表中的 `K` 个 token，放在动作之前 | G05 先生成 future tokens，再生成动作 | 需要证明 future token 被因果使用 |

LFT 与以上两者的根本区别是：**future 在同一个 causal stream 里，动作 token 在因果上条件于 future token，且两者共享 same next-token CE**。训练时 G05 必须为 future token 分配概率质量；推理时 G05 自己生成它们。这使“未来预测”成为动作生成的一部分，而不是旁路。

### 2.3 研究问题与可证伪假设

- **G1**：AR VLA 没有显式未来；现有 VJEPA-Policy 证明未来 predictor 有价值，但接口是 flow。
- **G2**：VLA-JEPA / JEPA-WAM 等 latent WAM 都依赖 flow 或独立分支；WorldVLA 用像素 token。没有工作把 V-JEPA future latent 当作 AR 动作流的 first-class token。
- **H1**：在相同 G05 AR-only 数据/步数/seed 预算下，加入 `K` 个 future tokens 能提升 LIBERO-Long / LIBERO-Plus 成功率。
- **H2**：future tokens 被因果使用：替换为随机/打乱 token 会掉点；动作 attention 对未来 token 有可测依赖。
- **H3**：同 token/计算预算下，token-level future CE 优于连续辅助 MSE 和 inference-time future prefix。
- **H4（可选）**：future token 预测精度与动作成功率正相关；teacher 质量/predictor pretraining 会进一步影响动作结果。

> 当前最敏感的是 **H2**：如果动作头学会忽略 future tokens，LFT 就退化成“额外监督”，审稿评分会显著下降。后续实验设计必须优先回答 H2。

### 2.4 为什么现在做

- G05 的 AR-only 训练路径已经打通，LFT 可以复用同一训练入口，只多一个 future token 模态；
- V-JEPA 2.1 encoder、LIBERO predictor、T5-XXL 和 VJEPA-Policy 的 predictor 配方已经可获得；
- teacher 可以离线预计算，G05 训练时只读 code cache，不需要把 0.9B teacher 放进训练图；
- 2 周内可以在 1 个 suite、5k 步内做“AR-only vs +8 future tokens”的受控探针，属于高可证伪、低工程风险的探索。

## 3. 创新点

### 3.1 一句话主张

让 G05 在动作 token 之前，先自回归生成一小段 V-JEPA future latent token；这些 token 与 ActionCodec 动作 token 共享同一条因果流和 next-token CE，从而把 world model 变成 AR 动作生成的一部分，而不是外挂的 flow 动作头。

### 3.2 与最近邻的差异

| 工作 | 它做了什么 | 与 LFT 的差异 |
| --- | --- | --- |
| G05 | AR 动作 token、27D ActionCodec、CoT、可扩词表 | LFT 增加 future latent token 模态，动作出口不变 |
| VJEPA-Policy | 冻结 V-JEPA 2.1 + future predictor + flow action expert | LFT 不用 flow action expert；future 变成离散 AR token；推理移除 teacher |
| WorldVLA | AR 像素 future token + 动作 token | LFT 用 V-JEPA predictive latent token，不是像素；动作是 27D 离散 token |
| JEPA-WAM | V-JEPA2.1 joint current-future target、shared predictor、flow | LFT 用离线 teacher 只产 code；future 是 AR token；动作是 G05 AR token |
| VLA-JEPA | V-JEPA2 + latent action token + world model + flow | LFT 不是 latent action token；future 是 AR token；不保留 flow |
| Fast-WAM | 训练时未来建模，推理时移除未来想象 | LFT 推理仍由 G05 生成 future token；移除的是 teacher，不是 future token |
| JEPA-VLA | V-JEPA2 embedding 的 gated cross-attention | LFT 不是视觉特征融合；future 是独立的 token 模态和 CE |

### 3.3 论文目标贡献

1. **提出 LFT**：把 V-JEPA future latent 变成 G05 AR 动作流的 first-class token；训练时使用冻结 teacher，推理时 teacher-free。
2. **证明 token-level future CE 优于连续辅助 MSE / future prefix**：要求同数据、同 token/计算预算、同 seeds，不能只打 AR-only。
3. **给出 AR-specific 机制分析**：future token 数量/位置/teacher 质量、是否被动作头因果使用、code 分布是否退化、推理延迟/显存。

> 贡献 2/3 目前还是**目标**，不是已完成的论文结论；真实 cache 5k 和 H1–H3 尚未验证。当前只能确认“方法与工程接口可运行、真实 teacher 协议已验证”。

### 3.4 为什么不是 A+B

- **减法测试**：去掉 future tokens，G05 仍是强 AR-only 基线；去掉 action tokens，模型退化为未来预测器。两者都在，才有“future 条件化动作”的贡献。
- **朴素 A+B**：把 VJEPA future latent 当额外 prefix 或辅助 MSE。LFT 必须证明“离散 future token + 同 CE”比这两种接口更好。
- **交互/张力**：future tokens 在动作前，动作 CE 会反过来塑造 future 表示；这是单流联合训练才有的交互，不是独立 world model 外挂。
- **审稿人一句话**：`This is WorldVLA with V-JEPA tokens.` 回应：WorldVLA 用像素 token、7D action；LFT 用 V-JEPA latent token、G05 27D 五部件 ActionCodec、同一个 Qwen3.5 causal VLM，且 teacher 在推理时移除；关键对照是 pixel token vs latent token、flow vs AR、JEPA-WAM vs token 级未来。

### 3.5 论文定位

- **标题候选**：
  1. *Latent Future Tokens: Distilling World Models into Autoregressive Action Tokens*
  2. *Think in Latents, Act in Tokens: Future-Latent CoT for Autoregressive VLA*
  3. *From Future Latents to Action Tokens: A Unified Autoregressive World-Action Model*
- **Figure 1 设想**：左侧 G05 AR-only；右侧 LFT 的 `[future_0]...[future_7]` 在动作 token 之前的单一因果序列；虚线标出 teacher 只存在于训练前。
- **Table 1 设想**：LIBERO / LIBERO-Plus / LIBERO-Long 主结果；标 seeds、训练步数、参数量、推理延迟、是否加载 teacher。

## 4. 方法

### 4.1 总体设计原则

1. **AR-only**：动作出口始终是 G05 的离散动作 token；不引入 VJEPA flow action expert，不引入连续 action head。
2. **teacher 离线**：V-JEPA 2.1 encoder + LIBERO predictor 只在训练前生成 latent；G05 训练只加载 code cache，不加载 teacher。
3. **future tokens 是词表成员**：在现有词表末尾追加连续 `<future_0>...<future_{C-1}>`；`C=1024`、`K=8` 为首版配置。
4. **teacher-free inference**：推理时 G05 自己先采样 `K` 个 future tokens，再生成动作；V-JEPA 完全移除。注意：**移除的是 teacher，不是 future token 本身**；推理仍支付 `K` 个 token 的生成成本。
5. **默认关闭**：`model.model_arch.future.enabled=false` 时，词表、模板、损失、推理顺序与旧 AR 路径完全一致。
6. **缓存失败要显式报错**：miss 的 sample `idx`、长度不等于 `K`、code 越界都直接失败，不静默回退到旧 batch。

### 4.2 模型结构总览

```mermaid
flowchart TB
    subgraph TEACHER["离线 teacher：V-JEPA Policy（仅训练前运行）"]
        FR["G05 LIBERO 帧<br/>2 views × 224×224"]
        INSTR["40 条 LIBERO 指令"]
        ST["8D observation.state"]

        FR --> ENC["V-JEPA 2.1 ViT-L encoder<br/>frozen, 1024d"]
        INSTR --> T5["T5-v1.1-XXL<br/>128 × 4096"]
        ST --> PROP["q01/q99 归一化<br/>48D padding + 48D mask = 96D"]

        ENC --> CTX["context latent<br/>392 tokens"]
        ENC --> PRED["LIBERO predictor<br/>24L × 1024d, 16 heads"]
        T5 --> PRED
        PROP --> PRED

        PRED --> FUT["future latent<br/>4 future tubelets × 2 views × 14×14<br/>mean-pool → 8 × 1024"]
        FUT --> CENTER["per-position centering<br/>去掉共享均值"]
        CENTER --> TOK["FutureLatentTokenizer<br/>resampler + VQ<br/>K=8, C=1024, hidden=256"]
        TOK --> CACHE["[N, 8] future code cache"]
    end

    subgraph STUDENT["G05 LFT 学生（训练与推理）"]
        OBS["当前 2 视角图像<br/>+ 指令 + state"] --> VLM["Qwen3.5 2B VLM<br/>causal decoder"]
        CACHE -.-> CACHELOAD["FutureTokenCache<br/>按 sample idx 读取"]
        CACHELOAD --> TEMPLATE["模板注入<br/>&lt;EOV&gt;&lt;EOC&gt; + K future tokens + action tokens"]
        ACTION["ActionCodecV2<br/>27D × 32 action chunk"] --> TEMPLATE
        TEMPLATE --> VLM
        VLM --> HEAD["共享 LM head<br/>原词表 + 1024 future tokens"]
        HEAD --> LOSS["L = L_non_future + λ_f · L_future"]
    end
```

图中的关键箭头是 **teacher 的离线箭头**：`future code cache` 是唯一进入 G05 的 teacher 信息；推理时这条虚线完全消失，G05 只依赖自己的 VLM、词表和 ActionCodec。

### 4.3 真实 V-JEPA teacher 协议

本仓库的 LFT 不包含 V-JEPA 权重；真实 teacher 由外部脚本按下面的协议生成，再导入 `src/g05/future/tokenizer.py`。

| 项 | 首版配置 | 说明 |
| --- | --- | --- |
| 视觉 encoder | V-JEPA 2.1 ViT-L，`ema_encoder` | 冻结；224×224，10 帧，tubelet=2 |
| 视觉输入 | 2 路相机：`observation.images.image`、`observation.images.wrist_image` | 顺序与 VJEPA LIBERO predictor 的 camera keys 一致 |
| 时间输入 | `[past@t-4, current@t] + current×8` | 与 VJEPA Policy serving 协议一致；context mask 只选第一个 tubelet |
| future 预测 | 4 个未来 tubelets；2 views × 14×14 spatial | predictor 输出 1,568 个 token；每个 (step, view) 做 spatial mean-pool → 8×1024 |
| 语言条件 | T5-v1.1-XXL，40 条 LIBERO 指令，`t5_len=128` | prompt：`A video recorded from a robot's point of view executing the following instruction: {task}` |
| 本体条件 | 8D state；LIBERO V-JEPA `dataset_stats.json` q01/q99 | 归一化后 pad 到 48D，再拼 48D validity mask → 96D |
| 目标 checkpoint | LIBERO pretrained predictor，step 021360 | 与 G05 LIBERO 数据同域；不用 DROID predictor |
| 校验 | predictor 输出 vs 真实未来帧 encoder latent | 16 个样本：mean cosine 0.9087，median 0.9362，p10 0.8136 |

**协议校验的含义**：预测器输出与“真实未来帧经过同一个 encoder + layer norm”得到的 latent 高度对齐，说明视图顺序、T5 条件、state packing、context/future mask 与 VJEPA 训练协议一致；这不是“随机 teacher cache”。

### 4.4 future latent → 离散 token

`FutureLatentTokenizer` 是轻量 resampler + VQ：

- 输入：`[B, L, D]`，首版 `L=8, D=1024`；
- `latent_proj: D → 256`；
- `K=8` 个可学习 queries 对 `L=8` 个 future latents 做 cross-attention；
- 输出 `[B, 8, 256]` 经 VQ codebook（`C=1024`）量化，得到 `[B, 8]` code indices；
- 训练损失：reconstruction MSE + commitment/codebook loss；`train_future_tokenizer.py` 训练后保存 `{state_dict, config}`；
- `precompute_future_tokens.py` 用同一 tokenizer 生成 `[N, K]` int64 cache。

**一个必要的工程发现**：直接对 V-JEPA predictor 的 raw latent 做 VQ 会塌缩。raw latent 的共享均值分量（global mean norm ≈18）远大于样本间残差（≈8），早期 8k 子集上 raw latent 训练 30 epochs 只用到 3 个 code。对每个位置减掉数据集均值（per-position centering）后，codebook 使用率明显改善：

| 设置 | 数据 | 训练 | unique code | 平均 code usage entropy | recon loss |
| --- | --- | --- | --- | --- | --- |
| raw latent | 8k 子集 | 30 epochs | 3 | 0.69 | 0.037 |
| per-position centered | 8k 子集 | 100 epochs | 90 | 4.35 | 0.0086 |
| per-position centered | 43k real-T5 子集 | 40 epochs | 120 | 4.62 | 0.0108 |

因此正式 tokenizer 训练使用 **per-position centered latents**，并在报告中同时报告 `future_accuracy`、code usage entropy 和 per-position unique codes；只看 `future_accuracy` 会被 code 分布塌缩误导。全部 277,713 条的逐位置均值保存在 `libero_future_latents_centered.npy.mean.npy`，训练使用 centered 版本。

### 4.5 G05 的序列、模型内部与损失

**训练序列**：

```text
<chat_user_prefix> <images> <bos> Embodiment: ...; Task: ...; State: <proprio>;
<chat_user_suffix> <chat_assistant_prefix>
Action: <EOV> <EOC> <future_0> ... <future_7> <action_token_0> ... <action_token_T> <eos>
                           └──── K 个未来 token ────┘ └──── 27D 动作 chunk ────┘
```

**模型内部结构**：

```mermaid
flowchart LR
    subgraph INPUT["输入构造（训练/推理共用）"]
        IMG["2×RGB 224×224"] --> VISION["Qwen3.5 vision tower"] --> IMGTOK["image tokens"]
        TEXT["指令 + state 文本/状态 token"] --> TEXTTYPE["token embedding"]
        FUTID["&lt;future_i&gt; token IDs"] --> EMB["共享 token embedding<br/>词表末尾追加 1024 行"]
        ACTID["ActionCodec token IDs"] --> EMB
    end

    IMGTOK --> SEQ["拼接 + causal attention mask"]
    TEXTTYPE --> SEQ
    EMB --> SEQ

    SEQ --> DEC["Qwen3.5 2B causal decoder<br/>共享层、共享 LM head"]
    DEC --> LOGITS["logits over extended vocab"]
    LOGITS --> FLOSS["future 位置：L_future"]
    LOGITS --> ALOSS["动作 位置：L_action"]
    FLOSS --> TOTAL["L = L_non_future + λ_f · L_future"]
    ALOSS --> TOTAL
```

实现上的几个关键点：

- **词表**：`InputPreprocessor` 在现有词表末尾注册连续 `<future_0>...<future_{C-1}>`，并记录 `future_token_range=[begin,end)`；`future.enabled=false` 时完全不注册。
- **token 类别**：future token 在 `ARHelper` 中映射到 `COT_TOKEN_INDEX`，作为“latent CoT”使用因果 attention 位置段；不是动作 token，不进入 `action_accuracy`。
- **标签与损失**：`L_future` 只在 future 标签位置计算；`L_non_future` 包括动作 token（以及启用时的 CoT）位置。默认 `future.ce_weight=1.0`。若 batch 中没有 future 标签，走旧 `token_loss.mean()` 兼容路径。
- **future accuracy**：单独统计，不混入 `cot_accuracy`；训练日志 `train/future_accuracy`，teacher-forcing 日志 `teacher_forcing/ar_future_acc`。
- **模板**：`FutureLatentSamplesBuilder` 要求训练样本有 `future_tokens`；eval 侧 `eval_required_fields=()`，因为推理不需要 teacher codes。

### 4.6 推理路径

```mermaid
sequenceDiagram
    participant C as 客户端
    participant P as G05Policy
    participant V as Qwen3.5 VLM
    participant A as ActionCodecV2
    C->>P: 图像 + 指令 + state
    P->>V: prefill
    opt 启用 CoT
        P->>V: 生成 CoT 文本
    end
    loop K=8 步
        P->>V: 只允许 future 词表采样
    end
    V-->>P: future_ids [K]
    P->>V: 以 CoT+future 为前缀生成动作 token
    V-->>P: action token ids
    P->>P: decode 前剔除 future token ids
    P->>A: decode action tokens
    A-->>C: 32 × 27 动作 chunk
```

推理顺序是 **prefill →（可选 CoT）→ future(K) → action**：

- `G05Policy.generate_future` 只允许 `<future_0>...<future_{C-1}>`，因此不会采样到文本/EOS/动作 token；
- `state.future_ids` 保存 `K` 个 future tokens，`state.generated_ids` 保留 CoT+future 完整前缀；
- `InputPreprocessor.decode_ar` 在动作字符串解码前用 `_strip_future_token_ids` 剔除 future token，动作解码逻辑不变；
- 推理删除的是 teacher，不是 future token；**不要**在论文里写“future tokens 零推理成本”，准确表述是“teacher-free inference, at the cost of K extra tokens”。

### 4.7 张量与产物

| 产物 | 形状 / 大小 | 说明 |
| --- | --- | --- |
| 帧缓存 | `[277713, 2, 3, 224, 224]` uint8，约 78 GiB | G05 LIBERO 全量两视角、224×224 预缩放 |
| T5 指令缓存 | `[40, 128, 4096]` float32 | 40 条 LIBERO 指令，VJEPA prompt 模板 |
| future latents | `[277713, 8, 1024]` float32 | 4 future steps × 2 views，spatial mean-pool |
| centered latents | `[277713, 8, 1024]` float32 | 每位置减数据集均值；tokenizer 训练输入 |
| tokenizer | `FutureLatentTokenizer`，`K=8, C=1024, hidden=256` | 约 1.32M 参数级轻量模块 |
| future code cache | `[277713, 8]` int64 | 由 `precompute_future_tokens.py` 生成；训练按 `idx` 读取 |

## 5. 实验设计

### 5.1 假设映射

§2.3 的 H1–H4 在本节落成可执行实验：

| 假设 | 实验 | 基线 / 对照 | 主指标 | Kill 条件 |
| --- | --- | --- | --- | --- |
| H1 | AR-only vs +`K` future tokens，同数据/步数/seed | G05 AR-only（同 5k/10k 预算） | action CE、future acc、闭环 success | 无提升或只在噪声内 |
| H2 | future token 替换为随机/打乱；attention/probe | 同 H1 | success 掉点、动作对 future 的依赖 | future 无因果作用 |
| H3 | LFT vs auxiliary MSE vs future prefix | 同 token/计算预算 | success / CE / latency | LFT 不优于 P2/P3 |
| H4（可选） | LIBERO vs DROID predictor；code entropy | 同 H1 | future acc / success | teacher 质量无影响 |
| 机制诊断 | code usage entropy、per-position unique codes、future CE vs copy-current/常量 | 真实 teacher cache | code 使用率、future token 预测 | code 全部塌缩/退化为常量 |

### 5.2 2 周探针

目标不是立刻刷榜，而是先回答 H1/H2/H3 中最便宜、最决定性的部分：

1. **真实 cache**：完成真实 latent 提取、tokenizer 训练与 `[N,K]` code cache；检查 code usage 不塌缩。
2. **同预算 AR-only**：同数据、同 5,000 步、同 seed；不能拿不同步数的官方 98.9% 作为唯一基线。
3. **synthetic/random future cache**：现有 `lft_full_5000_20261221` 可作负对照，但必须说明它是 random cache。
4. **copy-current-latent / 常量 future target**：future latent 与当前 latent 高度相关，仅“future CE 高于随机”门槛太弱。
5. **auxiliary MSE / future prefix**：同 token/计算预算，证明 LFT 的 token 级接口不是普通 future 监督。
6. **teacher-forced vs free-running future tokens**：暴露偏差与推理稳定性；检查 `K` 变化的影响。
7. **code usage diagnostics**：`future_accuracy` 必须和 entropy/unique codes 一起报告。

### 5.3 6–8 周主实验

- **数据**：LIBERO 4 suite、LIBERO-Plus 7 扰动轴、LIBERO-Long、低数据子集；至少 3 seeds。
- **主对比**：G05 AR-only、G05 + LFT、auxiliary MSE、future prefix、WorldVLA-like pixel future tokens、copy-current/constant target、同 token 预算 extra-token 基线。
- **消融**：`K`（4/8/16）、codebook size（512/1024/4096）、future token 放在 action 前/后（后置违反因果，作对照）、teacher 质量（DROID/LIBERO predictor）、code centering vs raw、future CE 权重。
- **评测**：LIBERO-Long / LIBERO-Plus 主结果；LIBERO 仅作 sanity check；报告推理延迟（teacher 移除，但 future token 有成本）、峰值显存、tokens/s。
- **机制分析**：future token attention/线性探测、随机/打乱 future token 消融、future token 预测精度与动作成功率相关性、失败案例。
- **统计**：≥3 seeds；均值 ± 标准差；配对检验/效应量；LIBERO 400/2,000 集；LIBERO-Plus 按扰动轴报告。

### 5.4 Go / No-go

**Go**：

- 真实 cache 的 future CE 显著高于 random/copy-current；
- code usage 不塌缩（entropy/unique codes 可报告）；
- 同预算下动作 CE/成功率有可复现提升；
- 随机/打乱 future token 会掉点，证明 action 确实使用未来 token；
- LFT 不差于 auxiliary MSE/prefix，且推理 teacher 移除后延迟可接受。

**No-go / 转向**：

- future token 被动作头忽略，或随机/打乱无影响；
- 真实 cache 与 synthetic/random 结果无差别；
- codebook 退化到少数 code，future accuracy 高但信息量低；
- 只在小规模 5k 训练中有效，无法在 LIBERO-Plus/Long 复现。

若 LFT 的 token 级接口不能优于 auxiliary/prefix，应转向 CFLD（连续 future-latent distillation）或 FIP（future-informed prefix），而不是继续加 token。

## 6. 当前实现与证据

### 6.1 代码实现

当前实现位于 GalaxeaVLA 的 OpenSpec change `add-latent-future-tokens`，默认关闭，不改旧 AR 路径。

| 文件 | 作用 |
| --- | --- |
| `src/g05/future/tokenizer.py` | `FutureLatentTokenizer`：resampler + VQ + decoder |
| `src/g05/future/cache.py` | `FutureTokenCache`、`attach_future_tokens`：按 `idx`/dict key 读取 code cache |
| `src/g05/future/teacher.py` | 外部 teacher 的最小 Protocol；不绑定 V-JEPA 实现 |
| `scripts/train_future_tokenizer.py` | `[N,L,D]` latents → tokenizer checkpoint |
| `scripts/precompute_future_tokens.py` | latents + tokenizer → `[N,K]` code cache |
| `src/g05/models/g05/io/input_preprocessor.py` | 注册 future 词表、future token range、`BuiltinFutureProcessor`、decode 时剔除 future ids |
| `src/g05/models/g05/helpers/ar_helper.py` | future token 类别映射、`L_non_future + λ_f L_future`、`future_accuracy`、推理 allowed-token mask |
| `src/g05/models/g05/g05_policy.py` | `generate_future`、`future_ids`、推理顺序、future accuracy 汇总 |
| `src/g05/data_processor/processor/samples_builder.py` | `FutureLatentSamplesBuilder` 与 LFT 模板 |
| `src/g05/data_processor/processor/galaxea_cot_processor.py` | 从 `G05_FUTURE_TOKEN_CACHE` 注入 `future_tokens` |
| `configs/task/libero_g05_ar_lft_bs8_8bit_4090.yaml` | LFT LIBERO single-4090 入口 |
| `tests/test_latent_future_tokens.py` | 13 个 CPU 契约测试 |
| `tests/test_latent_future_tokens_gpu.py` | GPU smoke：future labels、loss、future accuracy、生成形状 |

**LFT 配置的关键部分**：

```yaml
model:
  model_arch:
    future:
      enabled: true
      num_tokens: 8
      codebook_size: 1024
      ce_weight: 1.0
      do_sample: false
  processor:
    future_token_cache_path: ${oc.env:G05_FUTURE_TOKEN_CACHE,null}
    future_num_tokens: 8
    samples_builder:
      _target_: g05.data_processor.processor.samples_builder.FutureLatentSamplesBuilder
```

**离线命令**：

```bash
# 1) 真实 teacher latents → tokenizer（正式训练使用 centered latents）
.venv/bin/python scripts/train_future_tokenizer.py \
  --latents /mnt/shared/lft_teacher/libero_future_latents_centered.npy \
  --output /mnt/shared/lft_teacher/future_tokenizer_real.pt \
  --num-tokens 8 --codebook-size 1024 --hidden-dim 256 \
  --epochs 100 --batch-size 256 --device cuda

# 2) 生成真实 [N,K] code cache
.venv/bin/python scripts/precompute_future_tokens.py \
  --latents /mnt/shared/lft_teacher/libero_future_latents_centered.npy \
  --tokenizer /mnt/shared/lft_teacher/future_tokenizer_real.pt \
  --output /mnt/shared/lft_teacher/libero_future_tokens.pt

# 3) 用同一 5000 步配置重跑
G05_FUTURE_TOKEN_CACHE=/mnt/shared/lft_teacher/libero_future_tokens.pt \
G05_OUTPUT_DIR=/mnt/shared/smoke/GalaxeaVLA__training-outputs \
EXP_NAME=lft_real_5000_20261221 G05_OPEN_LOOP=0 \
bash scripts/run/finetune.sh 1 libero_g05_ar_lft_bs8_8bit_4090
```

**契约测试**：CPU 13 个 LFT 测试通过；现有 10 个 AR/backend 回归测试通过；GPU smoke 通过（随机权重/真实 checkpoint 的 future labels、有限 loss、`future_ids=(1,K)`、action shape `(1,32,27)`）。

### 6.2 真实 teacher 权重与校验

| 资产 | 路径 | SHA256 / 大小 |
| --- | --- | --- |
| V-JEPA 2.1 ViT-L encoder（`ema_encoder`） | `/mnt/shared/models/VJEPA2.1/vjepa2_1_vitl_dist_vitG_384.pt` | `7ea9b7...82838c6`；5,151,198,524 B |
| LIBERO pretrained predictor（step 021360） | `/mnt/shared/models/VJEPA2.1/libero_predictor_step021360.pt` | `a99cee...93494620`；2,408,918,053 B（与 HF fixed revision LFS hash 一致） |
| T5 v1.1 XXL | `/mnt/shared/models/t5-v1_1-xxl/pytorch_model.bin` | `c8407a...6f7181db8`；44,541,587,809 B |

- encoder 来源：`https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitl_dist_vitG_384.pt`；
- predictor：`breezeyoung/V-JEPA-Policy` fixed revision `66cea1027013beeea1d4b1db74d8c24bc4e61657`；
- T5：`google/t5-v1_1-xxl`，本地 T5 cache 为 40 条 LIBERO 指令的 `[40,128,4096]`。

**真实 teacher 校验**：

- 数据集：G05 LIBERO 4 个 suite，1,712 episodes / 277,713 frames / 40 tasks。
- 帧缓存：`/mnt/shared/lft_teacher/frames_224.npy`，277,713 × 2 views × 224²。
- T5 cache：`/mnt/shared/lft_teacher/libero_t5_len128.pt`，`[40,128,4096]`。
- 校验方式：取 16 个样本，将 predictor 输出与“真实未来帧（offsets -4,0,4,...,32）的 encoder + layer norm”比较：

| 指标 | 数值 |
| --- | --- |
| mean cosine | **0.9087** |
| median cosine | 0.9362 |
| p10 cosine | 0.8136 |
| predictor 平均 norm | 30.006 |
| target layer-norm norm | 32.000 |
| 逐 future step mean cosine | `[0.9143, 0.9109, 0.9047, 0.9050]` |

这说明我们的 context clip、future mask、T5 prompt、state normalization 与 VJEPA LIBERO predictor 的训练/服务协议一致，得到的 teacher latent 不是随机信号。

### 6.3 当前证据状态与负对照

**真实 cache 状态**：

- 运行计划：`lft_real_5000_20261221`，与 `lft_full_5000_20261221` 使用同一 task 配置、同一 5,000 步、同一 seed/数据集；
- 唯一差异：`G05_FUTURE_TOKEN_CACHE` 指向真实 code cache，而不是 synthetic cache；
- 当前状态（2026-12-21）：真实 teacher 全量 latent 提取在后台运行；tokenizer 训练、`[N,8]` cache 生成和 5,000 步重跑按流水线继续。**在真实 cache 结果出来前，本文不给出真实 cache 的 loss/future accuracy/动作成功率。**

**工程负对照：synthetic 5,000 步**。在真实 cache 完成之前，已有一次 `lft_full_5000_20261221` 运行，使用 `300000×8` 的 **synthetic random** code cache：

| 指标 | 数值 |
| --- | --- |
| 完成步数 | 5,000 / 5,000 |
| 最终 loss | 10.0042 |
| final `train/future_accuracy` | 0.00156（≈ random 1/1024） |
| action_token_acc | 0.2498 |
| overall_acc | 0.2333 |
| 吞吐 / 峰值显存 | 3.34 samples/s / 37.99 GiB |
| 运行时间 | 3h21m55s |

这是一次 **pipeline 负对照**：future token 的 CE 路径可以正常训练、日志与推理接口正常；但 random future code 不可预测，`future_accuracy` 接近随机。它不证明 H1/H2/H3，也不能替代真实 cache 结果。

### 6.4 目前不能下的结论

- 不能从 synthetic 5k 得出“LFT 有效”或“LFT 无效”的结论；它只证明 code 路径和训练/推理接口通。
- 真实 teacher 协议校验（cosine 0.9087）证明 teacher 信号非随机，但不等于 G05 能利用该信号。
- 真实 cache 的 5k 结果出来前，H1/H2/H3 仍未验证；真实 cache 出来后也需要同预算 AR-only 对照，而不是只看自身 loss。
- codebook 使用率尚未在全量数据上确定；必须在正式 tokenizer 训练后报告 entropy/unique codes。

## 7. 风险、限制与审稿定位

### 7.1 风险与缓解

| 风险 | 说明 | 缓解 |
| --- | --- | --- |
| future tokens 被忽略 | 动作头可能只学会 copy 当前分布，future token 只是装饰 | 随机/打乱/替换 token 消融；attention/linear probe；动作 CE 对 future token 的因果依赖 |
| codebook 塌缩 | raw V-JEPA latent 共享均值大，VQ 容易只用少量 code | per-position centering；报告 entropy/unique codes；不同 codebook/K 对照 |
| teacher 质量 | teacher 预测未来 latent 与真实未来帧仍有差距（mean cosine ~0.91） | 真实未来帧 target vs predictor output 对照；DROID/LIBERO predictor 对照 |
| 数据泄漏 | future token 很可能是当前帧/动作的强代理 | 不输入未来帧；随机/打乱 target；copy-current/constant 基线；检查 future token 是否只是当前 latent 压缩 |
| 训练成本 | 全量 teacher 提取 + tokenizer 训练需要离线算力；G05 序列增加 K 个 token | 离线缓存只做一次；报告吞吐/显存；teacher 不进入推理 |
| 评测饱和 | LIBERO 接近饱和，小提升难证明 | 主证据放 LIBERO-Plus/Long/低数据/真机；至少 3 seeds；同时报告动作 CE 与成功率 |
| 许可 | V-JEPA 2.1 / VJEPA-Policy / T5 权重许可需确认 | 只用于研究；最终发布前核对许可证和权重来源 |

### 7.2 审稿人攻击与回答

**审稿人一句话**：`This is WorldVLA with V-JEPA tokens`。

**回应**：

- WorldVLA 用 **pixel VQ token** + 7D action + Chameleon；LFT 用 **V-JEPA predictive latent token** + G05 27D 五部件 ActionCodec + 同一个 Qwen3.5 causal VLM。
- JEPA-WAM / VLA-JEPA 用 **flow action head / shared predictor**；LFT 的 future 是 **AR token**，动作是 **discrete AR token**，且 teacher 在推理时完全移除。
- 关键实验不是只打 AR-only，而是 **LFT vs auxiliary MSE vs future prefix**；否则 LFT 只是一个更贵的辅助监督。

### 7.3 提案阶段评分与定位

**提案阶段内部审稿评分**：**6.0 / 10（E0，边缘）**。真实 cache 5,000 步结果 + 同预算对照出来前，不按主会主实验投入；如果真实 cache 结果成立，下一步的证据重点是 LIBERO-Plus/Long、3 seeds 和 H2/H3 机制消融。

**What would upgrade**：真实 cache 的 future CE 明显高于 random/copy-current；code usage 健康；随机/打乱会掉点；LFT 不差于 auxiliary MSE/prefix；同预算下动作 CE/成功率可复现提升。

**What would kill**：action 忽略 future tokens；真实 cache 与 synthetic 无差别；codebook 塌缩到常数；只在 5k 有效。

## 8. 结论与下一步

LFT 的核心价值是把“未来建模”从外挂的 flow 动作头，变成 AR 动作流内部的 token 级未来：G05 先预测 `K` 个 future latent token，再生成动作；两者共享同一条因果流与 next-token CE；推理时不需要 V-JEPA，也不需要 flow 去噪。当前代码实现和真实 teacher 协议已经跑通，真实 cache 的 5,000 步重跑正在进行；下一步最重要的不是再堆模块，而是用同预算对照证明 **future token 被动作头因果使用，且 token 级 future 优于连续辅助/prefix**。

**最近 1–2 周动作**：

1. 完成真实 latent 提取、tokenizer 训练与真实 `[N,K]` code cache；报告 code usage。
2. 用同一 5,000 步配置跑真实 cache；与 synthetic 负对照、同预算 AR-only 对齐。
3. 补 H2 的随机/打乱 future token 消融；如果动作头忽略 future，立即转向 CFLD/FIP 或做负结果分析。
4. 真实 cache 结果成立后，再进入 LIBERO-Plus/Long、3 seeds 和 H3 的 auxiliary/prefix 对照。

如果这些证据成立，LFT 是一个干净、可复现、可扩展到 LIBERO-Plus/长时/低数据的 AR VLA 创新点；如果不成立，就应尽早止损，而不是继续加 token。

## 9. 参考

- G0.5: [arXiv 2608.11739](https://arxiv.org/abs/2608.11739)
- VJEPA-Policy: [arXiv 2609.37250](https://arxiv.org/abs/2609.37250)
- V-JEPA 2.1: [arXiv 2603.14482](https://arxiv.org/abs/2603.14482)
- VLA-JEPA: [arXiv 2602.10098](https://arxiv.org/abs/2602.10098)
- JEPA-WAM: [arXiv 2608.09381](https://arxiv.org/abs/2608.09381)
- JEPA-VLA: [arXiv 2602.11832](https://arxiv.org/abs/2602.11832)
- WorldVLA: [arXiv 2506.21539](https://arxiv.org/abs/2506.21539)
- Fast-WAM: [arXiv 2603.16666](https://arxiv.org/abs/2603.16666)
- LFT 代码接入说明：[`docs/latent-future-tokens.md`](../latent-future-tokens.md)
- 真实 teacher 流水线与资产记录：`/mnt/shared/lft_teacher/README.md`
