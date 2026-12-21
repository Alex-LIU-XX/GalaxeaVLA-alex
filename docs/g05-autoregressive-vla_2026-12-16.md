---
title: "《G0.5: One Autoregressive Stream for Robot Reasoning and Action》通俗解读"
paper_title: "G0.5: One Autoregressive Stream for Robot Reasoning and Action"
paper_type: system
reading_depth: understand
source: "https://arxiv.org/abs/2608.11739"
venue: "arXiv 预印本 v1（2026-08-12）；未见会议/期刊信息"
year: 2026
source_language: en
date: 2026-12-16
status: draft
author: alex
category: survey
doc_type: knowledge
tags: [VLA, autoregressive, action-tokenizer, chain-of-thought, robot-foundation-model]
---

# 《G0.5: One Autoregressive Stream for Robot Reasoning and Action》通俗解读

> 一句话结论：G0.5 用一个 2B 自回归 VLM 把“推理 token”和“动作 token”放进同一条流里，不做独立动作专家，在 7 类评测中拿到 SOTA（LIBERO 98.9%、RoboTwin 2.0 93.3%、真实机器人微调 76.7%）。

## 1. 30 秒速览

- **解决什么问题**：现在主流 VLA 把一个预训练 VLM 和单独训练的 flow-matching / diffusion 动作专家拼在一起。VLM 不再负责“出动作”，只当条件编码器；CoT 推理、in-context learning、prompt 直接控制动作这些 VLM 原生能力，只能通过一个压缩过的条件瓶颈间接起作用。早期自回归（AR）VLA 虽然让 VLM 自己出动作，但逐维、逐时间步的动作 token 太多，高频/高维控制太慢。
- **核心做法**：把 VLM 本身当成 actor。用 Qwen3.5 2B 做基座，只加三个东西：① 跨本体**结构化动作 codec**：把 27 维统一动作空间按运动部件拆开，用 RVQ（残差向量量化）学成离散码，只给当前活跃的部件发 token；② **原生 CoT**：Subtask / BBox / Trace / ActionHint 四类中间推理与动作码共享同一个词表和同一次 next-token 预测；③ **视觉记忆**：在 ViT 每 4 层插时空分离注意力，注入多秒历史。
- **关键结果**：7 个评测场景都拿到作者声称的 SOTA —— 真机微调 R1-Lite/R1-Pro 平均成功率 **76.7%**（π0.5 为 53.3%，GR00T-N1.7 为 24.4%）；BEHAVIOR 2025 长时家居任务 Task Success Score **31.36%**（单 checkpoint，4 epochs；π0.5 26.26%，挑战赛第一名 26.05% 但用了 4 个 checkpoint）；DROID 后训练后在未见环境/物体上 **82.5%**（π0.5-DROID 57.5%，MolmoAct2-DROID 52.0%）；LIBERO **98.9%**、RoboTwin 2.0 **93.3%**、SimplerEnv-Bridge **87.3%**；语言遵循测试 PP Bench 在 50H 后训练下 84.4% 语言遵循率 / 75.0% 成功率。
- **为什么重要**：它把“自回归 VLA”这条路重新推到基础模型规模，并用同一套权重统一感知、推理和动作；动作 token 有精确 log-probability，可以直接接 GRPO 一类的 RL（论文图 12 里 AR 策略比 FM 策略收敛更快、最终更高、方差更小）；prompt 直接控制动作的接口也保留了（但论文只给了定性观察）。
- **值不值得读**：做 VLA 架构、动作 tokenizer、机器人基础模型后训练的读者很值得读；但要注意：预训练数据规模/算力/大部分超参没有报告，长时任务的 CoT 增益只来自每组 n=5 的小规模探针，prompt steering 只是定性观察，且论文还是 arXiv 预印本（截至 2026-12-16 未见正式会议/期刊信息）。

## 2. 这篇论文要解决什么问题

**背景**：VLA 的架构分成两派：
1. **VLM-as-encoder**：VLM 输出 hidden states 或 KV 给单独训练的 diffusion/flow-matching 动作专家（π0、π0.5、GR00T-N1、SmolVLA 等）。动作更顺，但 VLM 被降级成条件编码器；而且动作专家梯度回传到 VLM 时会带来“遗忘”问题，常见补救（Knowledge Insulation）是冻结梯度再重新加回 AR 动作监督——作者认为这反而说明 AR 监督才是保护 VLM 能力的关键。
2. **VLM-as-actor（自回归）**：RT-2、OpenVLA、π0-FAST 等把动作离散成 token 让 VLM 自己预测。问题是动作 tokenization 太啰嗦：维度和时间步一多，token 数暴涨，高频控制又慢又贵。

**作者的提问**：怎么把自回归路线扩展到基础模型规模，超越单一低频本体和闭集任务？论文的答案是两个抓手：尊重机器人形态结构的动作 tokenizer（Sec. 2.2/3.1），以及把推理真正 grounding 到动作的 in-stream CoT（Sec. 2.3/3.2）。

**核心主张**：不要让 VLM 只当条件编码器，而是保留它“自回归推理器”的身份，让它同时也去 act、remember、in-context adapt；这条路线上的 action token 还有精确似然，天然适合 RL。

## 3. 核心想法与方法

**先用一句大白话讲直觉**：把动作写成 VLM 的“方言”——每个活跃的关节组每一轮用 8 个离散码表示；模型像说一句话那样，先（可选）说“我要做哪个子任务 / 目标框在哪 / 夹爪轨迹大概怎么走 / 这步夹爪该怎么动”，再吐动作码。推理和动作是同一次前向、同一个交叉熵。

**方法主线（输入 → 处理 → 输出）**

| 环节 | 具体做什么 | 论文依据 |
| --- | --- | --- |
| 基座 | 从 Qwen3.5 2B（预训练 VLM）初始化；主策略是纯自回归 VLM。另有一个可选的 flow-matching head（参考 π0.5 结构，读 AR 主干 hidden states），只用于对比和可选部署 | Sec. 3；§5.6 |
| 条件段（user，不算 loss） | 多视角 RGB（K 个相机）+ 本体标识（如 `r1pro`、`r1lite`）+ 任务指令（截断到 200 tokens）+ 本体状态（关节位置/夹爪）+ CoT 前缀 prompt + `<EOC>` | 图 2（token 序列模板） |
| 生成段（assistant，算 CE loss） | 可选的 CoT 段（Subtask / BBox / Trace / ActionHint，四个可独立选，按固定顺序）+ `Action:` + `<EOV>` + 动作码 + `<eos>` | 图 2；公式 1 |
| 动作码结构 | 动作码 = `R` 个残差轮次 × {当前活跃 DoF 组} × 8 个动作码；组标记 `<left_control_r>` / `<right_control_r>` / 可选 `<lower_body_control_r>` 总是发出，**只给活跃组发码**，空闲部件完全不占 token | Fig. 2、Fig. 3、Sec. 3.1 |
| 统一动作空间 | 27 维，分 5 段：`<left_control>(9)｜<left_gripper>(1)｜<right_control>(9)｜<right_gripper>(1)｜<lower_body>(7)`；某本体没有的槽在合并时用 noop 填；归一化/滤波按数据源各自设置（z-score + 尾裁剪，或 q01/q99） | Sec. 4 |
| 动作 codec | 按 FASTer 的部件分组 + ActionCodec 的训练配方；对分组动作做残差向量量化（RVQ）；加时序对比损失提高相邻时刻动作码一致性；冻结的单一 codec，新本体不需要加 tokenizer/action head 参数 | Sec. 3.1；Fig. 3 |
| 原生 CoT | 四个自描述目标：Subtask（原子子任务文本）、BBox（关键物体框）、Trace（2D 夹爪落点轨迹）、ActionHint（帧级夹爪提示）；训练时每个样本从 8 种组合（含 no-CoT）按权重随机抽一种；subtask 文本权重更高；推理时可切换 CoT 模式，不需要重训 | Sec. 3.2；Sec. 4 |
| 视觉记忆 | 参考 π0.7 / MEM：在 ViT 每 4 层插 factorized spatial + temporal attention；最后层丢掉所有历史 token；训练时随机丢弃所有历史帧（§5.3 提到 30% 概率）；用连续状态 embedding 同步本体状态与对应视觉帧 | Sec. 3.3；§5.3 |
| 训练目标 | 单一 next-token 交叉熵，只在生成段算 loss（公式 1）；没有辅助回归或专家蒸馏；CoT 和动作共享同一个 loss、同一个解码器 | Sec. 3；公式 1 |
| 预训练数据 | Robot 数据覆盖 14 个本体；DROID 不在预训练混合中（只用于 §5.1 后训练）；和 web VQA、具身 VQA、自建标注联合训练，动作样本比重更高；自动标注：规则时序分段 + Gemini 3 / Doubao Seed 2.0 Pro 生成 action hints/原子任务/指令、SAM3 跟踪生成框和 mask、前向运动学把双臂末端轨迹投到头部相机平面 | Sec. 4 |
| 优化 | AdamW，warmup → 常数 → 余弦衰减；视觉塔全程不冻结；训练到收敛 | Sec. 4 末 |

**关键工程参数集中核对**

| 项 | 论文报告的值 |
| --- | --- |
| 基础模型 / 总参数 | Qwen3.5 2B（2B 参数）；总模型参数量未单独报告；可选 FM head 用于对比，主策略用 AR |
| 动作 tokenizer | 27 维统一动作空间、5 个部件、每活跃组每轮 8 个动作码、R 轮残差（图 3 画了 4 级 RVQ）；codec 冻结；词表大小/R 的文字数值未报告 |
| 预训练数据 | 14 个本体；DROID 排除；web+具身 VQA+自建标注；具体小时数/条数未报告 |
| 预训练算力/超参 | 未报告 GPU 数、训练时长、batch size、学习率、epoch；只说明 AdamW 调度与视觉塔不冻结 |
| 微调设置 | DROID：后训练步数/LR 未报告（只给评估协议）；Bridge：80K steps，LR 3×10⁻⁵，state-free；RoboTwin 2.0：4 epochs，LR 4×10⁻⁵，global batch 1024，2,500 clean + 25,000 随机化示范；LIBERO：100K steps，LR 1×10⁻⁵，weight decay 1×10⁻²；BEHAVIOR：单帧后训练，10,000 条示范联合训练 |
| 真机微调算力 | 每个模型 16 张 H20，相同墙钟时间（4–10 小时，视任务复杂度），相同的观测/动作/推理/低层控制设置 |
| 评测规模 | DROID 10 任务×10 试次；真机 4 任务 6 个 setting×15 试次；BEHAVIOR 50 任务×10 实例、2 次评估；PP Bench 每模型 64 次真机试次；LIBERO 50 trials/task；RoboTwin 100 trials/task |

**没报告不等于没做**：预训练数据小时数、预训练算力、总参数量、codec 词表/round 数值都是「论文未报告」，不能据此判断作者没做。

## 4. 关键公式与图表

### 公式 1：单一交叉熵目标（原文 Eq. (1)）

`L(θ) = − Σ_{i∈G} log p_θ(x_i | x_<i)`

- **直觉**：把图像、指令、本体状态、推理和动作码全排成一个序列；模型只学“给前面的 token，预测下一个 token”。`G` 是生成段 token 的下标集合，user 段（图像/指令/状态）不算 loss。
- **意义**：CoT 和动作共享同一个 loss、同一个解码器，没有单独的回归损失或动作专家。这是论文“统一自回归”的根。

### 图 2：token 序列模板（Sec. 3，Fig. 2）

- **看什么**：上半部分是 user 条件段（`<images>`、embodiment、Task、State、CoT 前缀、`<EOC>`）；下半部分是 assistant 生成段（可选 CoT 段 → `Action: <EOV>` → 动作码 → `<eos>`）。虚线方框表示 CoT 的四个目标可以独立选、按 Subtask→BBox→Trace→ActionHint 顺序输出。
- **结论**：所有模态都被压进一条自回归序列；动作码被显式拆成部件 marker + 8 码 × R 轮。
- **注意**：这是模板示意，不是实际长序列的逐 token 截图；具体 tokenizer 词表大小未给。

### 图 3：结构化动作 tokenization（Sec. 3.1，Fig. 3）

- **看什么**：左侧是不同形态机器人（full-body / bimanual / single-arm）在 6 个部件上的 active / not available / tokenization output；中间是动作块编码器 + 时序对比损失 + RVQ 的 4 个残差层级；右侧是解码出的左右臂、夹爪重构。
- **结论**：动作先按语义部件拆开，再学离散码；不活跃的组不出 token（比如只动一条手臂时另一条手臂的 token 组直接消失，不 padding）。这让不同自由度/频率/形态的本体共享一个动作词表。
- **注意**：图表是示意；具体 codebook 大小、R 的实际数值正文没有文字给出（图 3 画了 Level 0–3 四级）。

### 图 1 + 图 12：为什么选 AR 而不是 FM

- **图 1（teaser）**：左上给出一条闭环 rollout（开抽屉→倒核桃→关抽屉）以及三种 prompt steering 示例（语言改写动作、BBox grounding、子任务推理）；右上对比预训练/微调、RL 兼容性、零样本泛化与延迟。延迟标注：FM 190 ms、AR+CoT* 192 ms、AR 无 CoT* 130 ms（`*with FlashRT`；只是图 1 标注，正文没有单独的延迟基准协议，谨慎引用）。
- **图 12（GRPO 微调 AR vs FM）**：四个 LIBERO 任务、每任务仅 1 条示范，用 GRPO 继续训练；作者的 AR 策略收敛更快、最终成功率更高、种子间方差更小；FM 需要给去噪过程加 SDE、离散化去噪轨迹和噪声表，作者认为这带来更大优化敏感性与梯度方差。**这是作者的解释假说，没有直接机制验证**。

### 表 1–5：主要结果表（详见 §5）

- **表 1**：Bridge-SimplerEnv 四任务平均成功率（G0.5 87.3% 最高；基线数字来自既往研究，不是作者重跑）。
- **表 2**：RoboTwin 2.0 clean/randomized/平均（G0.5 93.7/92.8/93.3）。
- **表 3**：LIBERO 四个 suite 平均（G0.5 98.9）。
- **表 4**：BEHAVIOR 2025 Task Success Score（G0.5 1 epoch 0.2904 / 4 epochs 0.3136；π0.5 0.2626；RLC 0.2605）。
- **表 5**：PP Bench 增加 referring context 的消融（name-only / +box coord / +target visual）。
- **附录表 6/7**：BEHAVIOR 50 个任务逐项分数、RoboTwin 2.0 50 个任务逐项成功率。

## 5. 结果与证据强度

### 5.1 七个评测场景的主结果

| 评测场景 | 设置与规模 | G0.5 | 最强对比/说明 | 出处 |
| --- | --- | --- | --- | --- |
| 真机微调（R1-Lite / R1-Pro） | 4 个任务 6 个 setting；每 setting 15 个真机 episode；每模型 16 张 H20、相同墙钟 4–10 小时；相同观测/动作/推理/低层控制 | 平均成功率 **76.7%**；平均 process score 129.2；R1-Pro 75.6/124.5，R1-Lite 77.8/133.8 | π0.5 53.3%/105.2；GR00T-N1.7 24.4%/68.9；G0.5 在 5/6 setting 最高 | §5.4.2、图 8 |
| BEHAVIOR 2025（50 个长时家居任务） | 每任务 10 实例；Task Success Score 是部分完成度排名指标；G0.5 和 π0.5 都是单 checkpoint（2 次评估平均），RLC 第一名用 4 个 checkpoint | 1 epoch **0.2904**；4 epochs **0.3136**（摘要写 31.4%） | π0.5（4 epochs）0.2626（26.3%）；RLC 第一名 0.2605（26.1%）；Comet 0.1830 | §5.3、表 4 |
| DROID 后训练 → 未见环境/物体 | DROID Franka，10 个任务×10 试次；后训练数据排除评估场景与物体实例 | **82.5%** | π0.5-DROID 57.5%；MolmoAct2-DROID 52.0%；注意是环境/物体级 zero-shot，不是数据集级 zero-shot | §5.1.2、图 6 |
| Pick-and-Place（PP Bench） | R1-Lite，50 小时桌面数据构造 1H/10H/50H 嵌套子集；每模型 64 次真机试次；同布局配对评估 | 零样本：语言遵循 65.6% / 成功 59.4%；50H 后训练：**84.4% / 75.0%** | π0.5 零样本 0/0；50H 后 68.8%/65.6%（G0.5 高出 +15.6pp / +9.4pp） | §5.5、图 10 |
| LIBERO | 四 suite 共 40 任务，每任务 50 试次；100K steps | 平均 **98.9%**（Spatial 98.4 / Object 100.0 / Goal 98.6 / Long 98.6） | 表中对比 Xiaomi-Robotics-0 98.7、LingBot-VA 98.5、Cosmos Policy 98.5 | §5.2.3、表 3 |
| RoboTwin 2.0 | 50+ 任务，clean/randomized 各 100 试次/任务；4 epochs，batch 1024 | clean 93.7 / rand 92.8 / 平均 **93.3%** | LingBot-VA 92.2、Fast-WAM 91.8、π0.5 79.8 | §5.2.2、表 2 |
| SimplerEnv-Bridge | 4 个 Bridge 任务；BridgeData V2 后训练 80K steps；state-free（不给本体状态） | 平均 **87.3%**（97.5 / 75.0 / 83.3 / 93.3） | Xiaomi-Robotics-0 79.2、EO-1 72.7、MemoryVLA 71.9；基线数字来自既往论文 | §5.2.1、表 1 |

**关键细节补充**：

- 真机微调：G0.5 唯一输掉的 setting 是 R1-Pro 的“箱子搬运堆叠”，π0.5 成功率 93.3% vs G0.5 80.0%；但 G0.5 process score 142.5 vs 148.0，差距不大，且仍好于 GR00T-N1.7。两个共享任务（折毛巾、折纸盒）在两种本体上的 4 个 setting 平均：G0.5 75.0% vs π0.5 43.3% vs GR00T-N1.7 13.3%。
- DROID：在没有橙色高对比标记时，G0.5-DROID 在“毛巾塞抽屉”任务上只有 60%，而 π0.5-DROID 90%、MolmoAct2-DROID 80%；加上标记后 G0.5 升到 100%。说明它对半透明抽屉的低对比表面定位较弱（作者也承认）。
- BEHAVIOR：G0.5 4 epochs 在 50 个任务中 29 个领先（58%），π0.5 在 15 个任务领先（30%），6 个相当。π0.5 在容器交互类（如微波炉爆米花 0.95 vs 0.55）更强，作者归因于预训练数据里容器交互少；但 G0.5 在导航/长时任务（搬箱入库、捡垃圾、装车）更强。
- PP Bench：增加参考上下文（表 5）name-only→+box coord→+target visual：语言遵循率 84.4→85.9→98.4；成功率 75.0→76.6→84.4。说明视觉裁剪比坐标 token 有效；作者猜测坐标 token 造成指令格式偏移。
- 零样本 CoT/解码器探针（§5.6，单 checkpoint 只切换推理配置）：
  - PP Bench 单阶段任务上 CoT 几乎没有影响（AR 65.6→67.2，FM 59.4→60.9；64 rollouts，至多 ~1.6pp）。
  - 两个没见过的五阶段家居任务（Air Fryer / Bacon，每格 n=5）上 CoT 提升明显：AR 进度分 2.4→3.8 / 1.5→3.4；FM 2.1→2.7 / 1.2→2.0；匹配 CoT 时 AR 的语言遵循率 72/64 vs FM 48/44。
  - CoT 正确性人工打分：PP Bench ~90%、Air Fryer ~85%、Bacon ~80%，AR/FM 无明显差异。
  - 观察到 prompt 措辞（副词/空间词/近义动词）会改变 rollout 成败，但**只是定性观察，没有系统实验**。

### 5.2 证据强度怎么判

**可以支持的判断（我的判断）**：

- 评测面很全：7 个场景覆盖真机微调、长时移动操作、DROID 跨环境/物体、语言遵循、3 个标准仿真；LIBERO/RoboTwin 每任务 50–100 试次，附录给了逐任务结果；真机对比有相同算力预算（16×H20 同墙钟）、相同观测/动作/控制设置和交错评估，证据比只比峰值数字更扎实。
- 消融组合有信息量：CoT × 解码器（AR vs FM）在同一 checkpoint 上切换；PP Bench 数据规模 1H/10H/50H 与 additional context 的消融；RL 对比在相同初始成功率与单条示范下比较 AR/FM。
- 方法本身有可迁移性：结构化动作词表 + active-part tokenization + 原生 CoT + 视觉记忆，都是可复用到其他本体/数据的具体设计。

**不能直接当定论的（我的判断）**：

- 论文是 2026-08-12 的 arXiv v1，没有会议/期刊信息，尚未经同行评审；预训练数据规模（小时/条数）、总参数量、预训练算力、batch/LR/epoch、codec 词表大小与 R 数值均未报告，**预训练部分无法完整复现或成本估算**。
- 主结果中的 CoT 贡献需要分开看：§4 说**评测使用固定的 no-CoT 格式**，主 benchmark 分数不是开着 CoT 得到的；CoT 增益只在 §5.6 的探针里验证，五阶段长任务每组只有 n=5，样本很小，prompt steering 只有定性观察。
- SimplerEnv-Bridge 的多个基线数字是“从既往工作汇编”，不是作者在统一条件下重跑；BEHAVIOR 的 Task Success Score 是带部分分的进度指标，不是二值成功率；真机每 setting 只有 15 个 episode（总共 6 settings），统计区间没给。
- 零样本/泛化边界：DROID 是“环境/物体级 zero-shot”，且对抽屉高对比标记敏感；BEHAVIOR 容器交互弱于 π0.5；prompt steering 和 lower-body 控制都没有系统评测。
- 视觉记忆只有数秒；作者也承认长时记忆仍未解决。

## 6. 术语小抄

| 术语（英文） | 中文 | 一句话解释 | 在本文中的意思 |
| --- | --- | --- | --- |
| VLM-as-encoder | VLM 作条件编码器 | VLM 只提供特征/KV，动作由另一个专家模块生成 | 作者反对的主流 VLA 架构 |
| VLM-as-actor | VLM 作动作生成器 | VLM 自己直接预测动作 token | G0.5 采用的路线 |
| ActionCodec / RVQ | 动作编解码器 / 残差向量量化 | 用多级码本把连续动作量化成离散码 | 把 27 维动作块压成动作 token，冻结使用 |
| DoF group | 自由度分组 | 按部件划分的关节组（左臂/右臂/下 body 等） | 只给活跃组发 token，实现稀疏预测 |
| Native CoT | 原生思维链 | 推理 token 和动作 token 在同一解码器、同一 loss 下联合生成 | Subtask / BBox / Trace / ActionHint 四类 |
| ActionHint | 动作提示 | 帧级夹爪动作的文本提示 | CoT 四类之一 |
| Visual memory | 视觉记忆 | 通过时空注意力把多帧历史注入视觉编码器 | 每 4 层插入，时长只有数秒 |
| Flow-matching head (FM) | 流匹配动作头 | 参考 π0.5 的扩散/流匹配动作专家 | 仅作对比与可选推理，主策略是 AR |
| Task Success Score | 任务成功分数 | BEHAVIOR 用来奖励部分完成的 BDDL 目标满足度 | 不是二值成功率 |
| PP Bench | Pick-and-Place Benchmark | 分离语言遵循率与任务成功率的桌面抓放基准 | 作者自建，用于测语言 grounding |

## 7. 局限、边界与判断

- **作者自己承认的局限（结论 §6）**：
  - **抽屉插入与半透明柜子仍弱**：DROID 无高对比标记时 G0.5 60% vs π0.5 90%；标记后 100%，说明感知/定位有短板，不是 AR 本身能自动解决的。
  - **视觉记忆只有几秒**，长时记忆仍需研究。
  - **下肢/底盘动作**虽然在统一动作空间里，但本文没有单独评测。
  - **prompt 级控制**只给了定性探针，需要系统研究。
  - 另外 §5.5 还观察到：长尾、遮挡或视觉歧义物体容易语言遵循失败；坐标 token 反而没有帮助。
- **我的质疑/补充（明确为我的判断）**：
  - 复现信息不完整：预训练数据规模、算力、总参数量、codec 细节都缺失；论文给的附录只有 BEHAVIOR 逐任务表和 RoboTwin 逐任务表，正文提到的“真机阶段评分细则附录”在 PDF 里没有找到。
  - CoT 在长时任务上的增益看起来有意思，但 n=5 太小，且主 benchmark 是 no-CoT 格式；要确认 CoT 的真正贡献，需要更大规模的系统评测和 same-compute 消融。
  - 真机微调虽然有 6 个 setting 和 matched compute，但每 setting 15 episodes、样本量有限；未报告种子数或置信区间。
  - 论文宣称“prompt 可以直接 steering 物理行为”目前只是定性 hook，不能当作已证实的可靠能力。
  - 公平性上，BEHAVIOR 中 G0.5 用 10,000 条示范联合训练 4 epochs，π0.5 是公开结果（4 epochs），RLC 第一名是 4 个 checkpoint；论文自己说明对比口径，但读者仍要注意“单策略 vs 多策略/数据量”差异。SimplerEnv 基线来自二手整理。
- **值得借鉴的点**：① 动作按语义部件分解 + RVQ + active-part tokenization，是给 VLM 减负的实用设计；② CoT 的四个自描述目标（尤其是 BBox/Trace/ActionHint）可以直接复用到其它机器人数据；③ 用同一个 next-token loss 联合训 CoT 与动作，并通过 prompt 模板切换 CoT 组合；④ 真机对比协议（相同墙钟/算力、交错评估）值得参考。

## 8. 延伸学习与自测

**自测三问**

1. 为什么作者说 G0.5 里的 VLM 不再是“条件编码器”？请从训练目标和动作 token 生成方式解释。
2. 结构化动作 tokenization 中，active DoF group 和 RVQ 分别解决什么问题？如果只用扁平动作向量会怎样？
3. §5.6 的 CoT 增益和 §5.1 的主结果之间有什么关系？为什么不能把 Benchmarks 提升都归因于 CoT？

**前置概念**：VLA、VLM、自回归 next-token 预测、向量量化/RVQ、chain-of-thought、flow-matching/diffusion 动作头、GRPO、ViT 注意力、BEHAVIOR/LIBERO/RoboTwin/SimplerEnv。

**延伸材料**

- 论文：[arXiv:2608.11739](https://arxiv.org/abs/2608.11739)（v1，2026-08-12；本笔记主要来源，PDF 文本 + 附录表 6/7）
- 项目页：[https://opengalaxea.github.io/G05/](https://opengalaxea.github.io/G05/)（论文给出的链接；2026-12-16 仅确认页面标题可访问，未逐项核验资源内容）
- 相关工作（论文里最常对比的）：π0 / π0.5（flow-matching VLA）、FAST（动作 tokenization）、VLA-0、CoT-VLA、ECoT、TraceVLA；完整列表见论文 References。

## 9. 出处与阅读范围

| 关键结论 | 原文位置 |
| --- | --- |
| 基座 Qwen3.5 2B；主策略 AR；可选 FM head | Sec. 3；§5.6；图 1 |
| 27 维统一动作空间、5 个部件、每活跃组每轮 8 个动作码、R 轮 | Sec. 3.1；图 2；图 3；Sec. 4 |
| 四类 CoT（Subtask/BBox/Trace/ActionHint）、8 种组合、Subtask 权重更高、评测用 no-CoT | Sec. 3.2；Sec. 4；公式 1 |
| 视觉记忆：ViT 每 4 层插时空注意力、最后层丢历史 token、30% 随机丢历史帧 | Sec. 3.3；§5.3；图 2 说明 |
| 数据：14 个本体、DROID 不参与预训练、自动标注、web/具身 VQA 联合训练 | Sec. 4；图 4 |
| 真机微调 76.7% vs 53.3% / 24.4%；6 settings×15 episodes；16×H20 同墙钟 | §5.4.2；图 8 |
| BEHAVIOR 0.3136 vs 0.2626 / 0.2605；单 checkpoint/4 checkpoints | §5.3；表 4；表 6 |
| DROID 82.5% vs 57.5% / 52.0%；无标记抽屉 60% vs 90% / 80% | §5.1.2；图 6；文本 p.12 |
| PP Bench 84.4/75.0 vs 68.8/65.6；数据规模与 referring context 消融 | §5.5；图 10；表 5 |
| LIBERO 98.9；RoboTwin 93.3；SimplerEnv-Bridge 87.3 | §5.2；表 1–3；表 7 |
| CoT/解码器探针（PP Bench ≤1.6pp；Air Fryer/Bacon 进度分；n=5） | §5.6；图 11 |
| GRPO 微调 AR vs FM：收敛更快、最终更高、方差更小 | §5.7；图 12 |
| 抽屉/半透明柜子、长时记忆、下肢未评、prompt steering 未系统研究 | §6 Conclusion；§5.1.2 |

- **论文信息**：Galaxea Team；arXiv:2608.11739 v1（2026-08-12，cs.RO / cs.AI）；PDF 标题为 "Galaxea G0.5: One Autoregressive Stream for Robot Reasoning and Action"；项目页链接来自论文。
- **阅读范围**：通读论文 PDF 全文（2015 行 pdftotext 文本，含正文、参考文献、附录表 6/7）；图表数值以正文/表格/图注为准，图 4 的概念分布图未逐柱读取；未访问项目页内容（只确认链接 200 和标题）；未查看代码/权重（论文未给代码仓库链接）。
- **未读或未核实**：预训练数据规模/算力/超参（论文未报告）；codec 词表大小与 R 的实际数值（正文未报告）；正文提到“真机阶段评分细则在附录”但 PDF 附录未找到该节；项目页内容/权重可用性未核实；未找到正式会议/期刊信息（arXiv v1）。
- **外部补充**：无（仅项目页链接来自论文，未引入外部结论）。
