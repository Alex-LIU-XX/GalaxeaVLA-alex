# G0.5（GalaxeaVLA）模型结构分析

> G0.5 是一个以 Qwen3.5 2B VLM 为视觉语言主干、可选 24 层连续动作专家（Action Expert）的视觉-语言-动作模型：多视角图像、任务文本与本体状态拼成同一条 token 序列，先由 VLM 做 prefill，再由 AR 动作 token 或 FM 连续动作头生成动作 chunk。

| 项目 | 内容 |
| --- | --- |
| 项目 | GalaxeaVLA / `g05`（G0.5 模型） |
| 代码版本 | `main` @ `89f2322`（2026-08-13）；工作区有未提交文档改动，另有新增的本导览与分析文档 |
| 分析范围 | G0.5 模型代码：`G05PolicyQwen35` → `G05ModelQwen35` → `MixtureQwen35` / `Qwen3_5VisionModel` / `ActionCodecV2`，以及 `G05Policy` / `ARHelper` / `FMHelper` / `InputPreprocessor` / `SamplesBuilder` 的前向与推理链路；对照 `configs/model/g05.yaml` 与 `checkpoints/g05-base`、`checkpoints/g05-libero` 的 `.hydra/config.yaml`。未逐行展开数据集、LIBERO/RoboTwin 评测脚本与 ROS2 客户端 |
| 读者 | 需要理解 G0.5 模型结构、准备改模型/推理/动作头，或排查训练-推理一致性的工程师 |
| 最近核对 | 2026-12-20 |
| 文档状态 | complete |
| 阅读提示 | 先读 §1、§4、§7；配置差异见 §3，训练与推理的差异见 §7，风险与未验证项见 §11 |

## 1. 30 秒概览

**30 秒版本**：G0.5 用 Qwen3.5 2B（24 层、18 层 GatedDeltaNet 线性注意力 + 6 层全注意力）做 VLM 主干，额外挂一个 24 层、1024 维的 Action Expert。训练时，VLM 既做文本/动作 token 的交叉熵，Action Expert 也在 VLM 的 prefix KV 上做 Flow Matching；推理时先 prefill 图像/文本/状态，再按配置走 AR 动作 token、FM 连续动作，或两者都走。`g05-base` 的具体配置是 27 维动作、3 相机 × 6 帧视觉记忆、AR+FM 双路、CoT 打开；`g05-libero` 则是 20 维、单帧、FM-only。

**如果只记住三件事**：

1. **VLM 本身是 actor**：动作 token 直接放进 VLM 的词表和自回归序列，与 CoT/文本共用同一个 VLM 词表与输出头。
2. **动作有两条出口**：AR 离散 token（ActionCodec 解码）和 FM 连续动作（Action Expert 从 VLM prefix KV 条件化）；两条可以同时打开，最终 `action` 键优先取 FM 结果，AR 结果在 `ar_action`。
3. **视觉记忆发生在 ViT 内部**：g05-base 的 6 帧历史在 Qwen3.5 Vision 的 6 个 T+S 层里融合，第 24 层后丢弃历史 token，只把当前帧的 3 组图像 token 交给 VLM；训练时还有 30% 概率整段丢弃历史帧。

**主链路图**：

```mermaid
flowchart LR
    A[3 相机 × K 帧 + 指令 + 本体状态] --> B[Processor / SamplesBuilder<br/>归一化、合并零件、填模板]
    B --> C[InputPreprocessor<br/>TOKEN_INDEX mask + token ids]
    C --> D[Qwen3.5 Vision<br/>24 层，MEM T+S，token drop]
    D --> E[Qwen3.5 VLM<br/>24 层混合注意力]
    E --> F[AR：VLM lm_head 生成动作 token]
    E --> G[FM：Action Expert 读取 prefix KV]
    F --> H[ActionCodec 解码]
    G --> I[连续动作]
    H --> J[Postprocess<br/>反归一化、拆分零件]
    I --> J
    J --> K[Action chunk：32 步 × 27 维]
```

**按你的目标找章节**：

| 你现在的目标 | 建议先看 |
| --- | --- |
| 30 秒知道 G0.5 是什么 | §1、§2 |
| 找模型创建链与配置差异 | §3 |
| 理解组件和权重归属 | §4 |
| 理解张量、mask 与 action 空间 | §5 |
| 理解训练前向与 loss | §6 |
| 理解 prefill / AR / FM 推理 | §7 |
| 查 Attention、MEM、MRoPE、ActionCodec | §8 |
| 查输入输出、后处理与 serving | §9 |
| 查显存、精度与并行 | §10 |
| 查风险、未验证项与源码证据 | §11、§12 |

## 2. 模型定位与边界

**它解决什么问题**：把“看多视角图像、读指令、感知关节状态”直接映射成“未来一段动作”。G0.5 的主线是让 VLM 自己成为策略：用同一个 next-token 目标生成推理内容与动作 token；同时保留一个 Flow Matching 动作头，用连续空间建模动作分布，供不同 checkpoint/任务选择。

**模型形态**：**Decoder-only 视觉语言模型 + 可选 Flow Matching Action Expert**。不是 encoder-decoder，也不是纯扩散模型；视觉编码器只负责把图像压成 token，动作生成由 VLM 的 AR 头或独立的 Action Expert 完成。

**谁在用它**：

- 训练/后训练 G0.5 的工程师；
- 用 `g05-base` 做真机微调或零样本部署的团队；
- 在 LIBERO / RoboTwin 做闭环评测的开发者；
- 需要分析 AR 与 FM 两条动作路径差异的研究者。

**它负责什么**：

- 把多相机、多帧图像、文本指令、本体状态编码成统一 token 序列。
- 提供 Qwen3.5 混合注意力 VLM、视觉记忆编码器、可选 Action Expert。
- 支持 AR 离散动作 token、FM 连续动作，以及 CoT 文本/动作推理。
- 提供训练前向（CE + FM loss）与三段式推理（prefill / 文本生成 / 动作生成）。

**它不负责什么**：

- 不负责机器人底层控制、ROS2 驱动与真机执行；
- 不负责数据集构建、LeRobot 转换与归一化统计量计算；
- 不包含动作 tokenizer 的训练入口（只有 tokenizer 实现与加载逻辑）；
- 不负责仿真器本身（LIBERO/RoboTwin 在外部环境）。

**关键术语**：

| 术语 | 大白话 | 代码位置 |
| --- | --- | --- |
| VLM | 视觉语言模型；G0.5 中它同时是文本/动作的生成器 | `src/g05/models/g05/qwen35/mixture_qwen35.py` |
| Action Expert | 独立于 VLM 的连续动作去噪网络，读取 VLM prefix KV 做 Flow Matching | `src/g05/models/g05/g05_model_qwen35.py` |
| AR | 自回归：VLM 在词表上逐个生成动作 token | `src/g05/models/g05/helpers/ar_helper.py` |
| FM | Flow Matching：在连续动作空间做 10 步 Euler 去噪 | `src/g05/models/g05/helpers/fm_helper.py` |
| ActionCodec | 动作 tokenizer：把 27 维动作 chunk 量化成离散 token，再反解回连续动作 | `src/g05/tokenizer/interface/vq_base.py` |
| CoT | 动作前的推理文本（Subtask / BBox / Trace / ActionHint 等） | `src/g05/data_processor/processor/samples_builder.py` |
| MEM | 视觉记忆：在 ViT 中跨帧做 T+S 注意力，最后丢弃历史 token | `src/g05/models/g05/qwen35/vision.py` |
| MRoPE | Qwen3.5 的多模态旋转位置编码，位置 id 是 3D `[T,H,W]` | `src/g05/models/g05/helpers/mask_helper.py` |

## 3. 入口与配置：模型如何被创建

**一句话结论**：训练/推理入口读 Hydra 配置（或 checkpoint 的 `.hydra/config.yaml`），构造 `G05PolicyQwen35`，它在 `G05ModelQwen35` 里按配置创建 `Qwen3_5VisionModel`、两个 `MixtureQwen35`（VLM 与 Action Expert）、可选的 `ProprioEmbedder` 与三个 Helper；`InputPreprocessor` 负责动态注册动作/控制 token 并调用模型 resize embedding。

**创建链**：

```text
scripts/finetune.py / scripts/serve_policy.py / scripts/eval_open_loop.py
  -> load config（Hydra 组合或 checkpoint 的 .hydra/config.yaml）
  -> instantiate(cfg.model.model_arch)
     -> G05PolicyQwen35
        -> G05ModelQwen35
           -> vision_tower: Qwen3_5VisionModel
           -> vlm: MixtureQwen35（input_proj=Embedding，output_proj=lm_head）
           -> action_expert: MixtureQwen35（input_proj=Linear，output_proj=Linear，adaLN）
           -> proprio_embedder: ProprioEmbedder（proprio_encoder=mlp 时）
           -> ar_helper: ARHelper / fm_helper: FMHelper / mask_helper: MaskHelperQwen35
        -> InputPreprocessor（HF tokenizer + VQActionTokenizer）
           -> 注册动作 token、group marker、<EOV>、<state> 等
           -> resize_embedding（必要时扩展 VLM 词表）
  -> 权重：load_model_from_checkpoint（meta 初始化 + 部分 shape 加载）或 from_pretrained
```

**配置来源**：

| 配置/文件 | 控制什么 | 何时生效/优先级 | 证据 |
| --- | --- | --- | --- |
| `configs/model/g05.yaml` | VLM / Action Expert / Vision / AR / FM 的结构默认值 | 新建训练或未指定 task 时作为默认 | `configs/model/g05.yaml` |
| `configs/task/<task>.yaml` | 任务超参、动作头开关、tokenizer 差异 | 训练时由 `scripts/run/finetune.sh` 选择 | `configs/task/r1lite.yaml` 等 |
| `configs/tokenizer/actioncodec.yaml` | ActionCodec 的 parts/codebook/RVQ 配置 | 由 task 的 `tokenizer` 覆盖 | `configs/tokenizer/actioncodec.yaml` |
| checkpoint 的 `.hydra/config.yaml` | 训练时的完整配置 | **eval / serve 优先读取它**；命令行 override 再覆盖 | `src/g05/utils/checkpoint/ckpt_utils.py` |
| `dataset_stats.json` | 动作/状态归一化统计量 | 训练/推理都必须匹配 | `src/g05/utils/data/normalizer.py` |

**三个配置视角（本文反复引用）**：

| 配置 | 动作维 | 视觉输入 | 时间帧 | 动作头 | 其他 |
| --- | --- | --- | --- | --- | --- |
| 仓库默认 `configs/model/g05.yaml` | 20 | 3 相机占位 | `temporal_freq=0`（无 MEM） | AR + FM 都开 | `predict_cot=false`，`ar.block_wise_autoregressive=true` |
| 官方 `g05-base` checkpoint | 27（含 `lower_body(7)`） | 3 相机，256×256 | `obs_size=6`、`obs_stride_second=1.0`、`temporal_freq=4`、`mem_frame_drop_prob=0.3` | AR + FM 都开 | `predict_cot=true`，`ar.block_wise_autoregressive=false` |
| 官方 `g05-libero` checkpoint | 20 | 2 相机，256×256 | `obs_size=1`、`temporal_freq=0` | 仅 FM | `predict_cot=false`，`num_flow_samples=8`，`joint_training=true` |

**g05-base 关键字段**：

| 字段 | 当前值 | 作用 |
| --- | --- | --- |
| `model.model_arch._target_` | `g05.models.g05.g05_policy_qwen35.G05PolicyQwen35` | Policy 类 |
| `vlm.num_hidden_layers` | 24（18 层 linear + 6 层 full，full 在第 4/8/12/16/20/24 层） | VLM 主干层数与混合注意力排布 |
| `vlm.hidden_size / num_attention_heads / num_key_value_heads / head_dim` | 2048 / 8 / 2 / 256 | VLM 宽度与 GQA 形状 |
| `action_expert.num_hidden_layers / hidden_size / intermediate_size` | 24 / 1024 / 4096 | Action Expert 规模 |
| `action_expert.layer_types` | 24 层全部 `full_attention` | g05-base 的 Action Expert 全注意力 |
| `vision.depth / hidden_size / num_heads` | 24 / 1024 / 16 | 视觉编码器规模 |
| `vision.patch_size / spatial_merge_size / temporal_patch_size` | 16 / 2 / 2 | 每 256×256 图经 merge 后 8×8=64 token |
| `vision.out_hidden_size` | 2048 | 视觉输出投影到 VLM 宽度 |
| `model.processor.num_obs_steps / num_output_cameras / num_input_cameras` | 6 / 18 / 3 | 6 帧 × 3 相机；模板有 3 个相机占位 |
| `model.model_arch.action_dim / proprio_dim` | 27 / 27 | 动作与本体状态维度 |
| `model.model_arch.horizon_steps` | 32 | 动作 chunk 长度 |
| `model.tokenizer.vq_config.parts_meta` | left_control 9, left_gripper 1, right_control 9, right_gripper 1, lower_body 7 | 27 维分组动作空间 |
| `model.tokenizer.vq_config` | codebook 4096；`num_residuals=2`；`n_codebooks=4`；`horizon=32`；block DCT 8 | ActionCodec 配置 |
| `model.model_arch.ae_vlm_condition_mode` | `cross_attn_only` | Action Expert 只通过 prefix KV 条件化，不传 GDN 递推状态 |
| `model.model_arch.fm` | `pi_convention`、`flow_sampling=beta`、`num_inference_steps=10`、`num_flow_samples=4`、`joint_training=false` | 训练/推理 Flow Matching 设定 |

**权重加载**：

- `G05Policy` 用 `G05PolicyQwen35.model_cls` 创建模型；若 `pretrained_model_path` 存在，调用 `G05ModelQwen35.from_pretrained` 加载视觉与 VLM 权重，**Action Expert 随机初始化**（见 `g05_model_qwen35.py` 的加载日志）。
- 训练从 `g05-base` checkpoint 初始化时走 `load_model_from_checkpoint`：先用 meta device 建模型，再加载 G05 权重；对动作维度/词表长度不一致的 key 有部分加载逻辑（`checkpoint_utils.py`）。
- `InputPreprocessor` 在模型创建后注册动作/控制 token，并调用 `TokenRegistry.resize_model` 扩展 VLM 的 `input_proj` / `output_proj`；`G05PolicyQwen35._fix_action_token_offset` 修正 Qwen3.5 词表布局下的动作 token 起点。

> 注意：eval/serve 默认从 checkpoint 的 `.hydra/config.yaml` 恢复配置，而不是仓库里当前的 task YAML。分析某个 checkpoint 时，优先看它的 `.hydra/config.yaml`。

## 4. 组件地图与职责

**组件图**：

```mermaid
flowchart LR
    subgraph Inputs
        IMG[多相机多帧图像]
        TXT[指令 / CoT 文本]
        PROP[本体状态]
    end
    IMG --> VISION[Qwen3.5 Vision<br/>24 层 ViT + PatchMerger]
    TXT --> TOK[文本 token / embedding]
    PROP --> PM[ProprioEmbedder<br/>MLP, fp32, zero-init]
    VISION --> MERGE[图像 token 拼进 VLM 序列]
    TOK --> MERGE
    PM --> MERGE
    MERGE --> VLM[MixtureQwen35 (VLM)<br/>18 GDN + 6 full, MRoPE]
    VLM --> LM[lm_head<br/>文本/CoT/动作 token]
    VLM --> KV[prefix KV cache]
    KV --> AE[MixtureQwen35 (Action Expert)<br/>24 层 full, AdaLN]
    AE --> FM[FM velocity → 连续动作]
    LM --> AR[AR 采样 → ActionCodec 解码]
```

**角色表**：

| 组件 | 它负责什么（人话） | 输入 → 输出 | 对应代码 |
| --- | --- | --- | --- |
| `G05PolicyQwen35` / `G05Policy` | 组装模型与 processor，编排训练/推理，管理 ActionCodec 与 flags | `samples` + `pixel_values` → loss 或 action | `src/g05/models/g05/g05_policy.py:109`、`g05_policy_qwen35.py:24` |
| `G05ModelQwen35` | 视觉 + VLM + Action Expert 的组装；prefill、训练 forward、prefix KV 切片 | token/图像/状态 → hidden、KV、loss | `src/g05/models/g05/g05_model_qwen35.py:30` |
| `Qwen3_5VisionModel` | 多帧图像编码、T+S 时空注意、token drop、PatchMerger | `[B,K,C,H,W]` → `[B,3×64,2048]`（g05-base） | `src/g05/models/g05/qwen35/vision.py:539` |
| `MixtureQwen35` | 两种配置复用的 Transformer：VLM（embedding→lm_head）与 Action Expert（linear→linear + AdaLN） | embeddings → hidden / logits / velocity | `src/g05/models/g05/qwen35/mixture_qwen35.py:360` |
| `Qwen3_5GatedDeltaNet` | 18 层线性注意力；训练/预填充用 chunk 形式，解码用递推状态 | hidden + recurrent state → hidden | `src/g05/models/g05/qwen35/gated_deltanet.py:271` |
| `ARHelper` | 交叉熵、自回归采样、stop token、action token 区间统计 | VLM hidden / KV → loss 或 generated ids | `src/g05/models/g05/helpers/ar_helper.py:32` |
| `FMHelper` | 时间采样、Flow Matching 速度 loss、10 步 Euler 推理 | prefix KV + action → fm_loss 或连续动作 | `src/g05/models/g05/helpers/fm_helper.py:24` |
| `MaskHelperQwen35` | 构造 causal mask、3D MRoPE position_ids、Action Expert mask | TOKEN_INDEX 序列 → mask / position_ids | `src/g05/models/g05/helpers/mask_helper.py:433` |
| `InputPreprocessor` | 模板解析、TOKEN_INDEX 构造、动作编码/解码、token 注册 | samples → input_ids/labels/mask；generated ids → text/action | `src/g05/models/g05/io/input_preprocessor.py:142` |
| `VQActionTokenizer` / `ActionCodecV2` | 分组动作 token 编解码、RVQ、group marker、rule-based gripper | `[H,D]` ↔ action token ids | `src/g05/tokenizer/interface/vq_base.py:54` |
| `ProprioEmbedder` | 把 27 维状态映射到 2048 维；每个时间步一个 `<state>` 占位 token | `[B,T,27]` → `[B,T,2048]` | `src/g05/models/g05/helpers/proprio_helper.py:20` |

**权重与共享**：

- VLM 的 `input_proj` 是 `Embedding`，`output_proj` 是 `lm_head`；`tie_word_embeddings` 未显式关闭时两者共享权重（Qwen3.5 2B 的默认行为）。
- 动作专家有独立的 `input_proj` / `output_proj`、时间嵌入与 AdaLN；`output_proj` 用 DiT 风格零初始化，初始速度预测为 0。
- `ProprioEmbedder` 最后一个 Linear 零初始化，初始时不扰动预训练 VLM。
- 视觉塔、VLM、Action Expert 的权重彼此独立；动作 token 的 embedding 属于 VLM 词表扩展的一部分。
- `VQActionTokenizer` 权重从 `action_tokenizer.pt` 加载，训练脚本不会更新它。

**扩展点**：

- `model.model_arch._target_`、`vision.name`、`vlm.name`、`action_expert.name` 都是配置驱动的类路径。
- `G05Policy` 通过类属性 `model_cls`、`mask_helper_cls` 等适配不同 backbone；`G05PolicyQwen35` 只覆盖了 Qwen3.5 的词表/processor/偏移修正。
- 动作空间、部件布局、group marker、rule-based 规则都在 tokenizer/data 配置里；换机器人主要改 `parts_meta` 与 `shape_meta`。
- 输入模板与 CoT 组合由 `SamplesBuilder` 的 `_target_` 选择；`MixedSamplesBuilder` 在训练时按权重随机选模板、推理时用 `eval_builder`。

## 5. 张量与数据契约

**记号**：`B` batch，`S` token 序列长度，`K` 每相机历史帧数，`N_cam` 相机数，`P` 每图 token 数（g05-base 为 64），`H` 动作 chunk 长度（32），`D` 动作维度（27），`d_vlm=2048`，`d_ae=1024`。

**外部输入**：

| 输入 | shape / 形式 | dtype | 语义/范围 | 来源 |
| --- | --- | --- | --- | --- |
| 图像 | 每相机 `[B,K,C,256,256]`；g05-base 3 相机 × 6 帧 | float（归一化后） | RGB；每张图经 Qwen3.5 image processor 变成 `BOI + 64×image_pad + EOI` | 真机/数据集 → `pixel_values` |
| 指令 | 字符串 → token ids | long | 任务文本；模板用 `<command_text_!_200>` 限制最多 200 token（`max_text_tokens=160` 主要用于长度/FLOPs 估算） | `samples["command"]` |
| 本体状态 | `[B,K,D]`，g05-base 为 `[B,6,27]` | float32 | 关节/夹爪/下本体状态；`proprio_encoder=mlp` 时每个时间步发一个 `<state>` 占位 token | dataset → processor → `build_proprio_batch` |
| 动作目标 | `[B,32,27]` | float | 归一化后的动作 chunk；AR 路径再离散成 token，FM 路径直接做连续回归 | dataset → processor |
| embodiment | 字符串 | str | 选择 processor、归一化统计量和动作空间 | `samples["embodiment"]` |
| 动作/状态统计量 | `dataset_stats.json` | JSON | 按 embodiment 存 min/max、分位数、z-score 参数 | 训练产出或 checkpoint sidecar |

**内部关键张量（g05-base 典型值）**：

| 阶段 | 张量 | shape | 说明 |
| --- | --- | --- | --- |
| 模板编码 | `input_ids` / `labels` / `attention_mask` | `[B,S]` | `attention_mask` 存 `TOKEN_INDEX` 值，不是 0/1 |
| 视觉编码 | `image_features` | `[B,3×64,2048]` | 3 个相机 token 组；MEM 已丢弃历史帧；每组 64 token |
| 嵌入 | `inputs_embeds` | `[B,S,2048]` | 文本 embedding + 图像特征 scatter + 状态特征 scatter |
| VLM 输出 | `vlm_hidden` | `[B,S,2048]` | 24 层混合注意力后的 hidden |
| 全注意力 KV | `key_cache` / `value_cache` | 6 层 × `[B,2,S,256]` | 只在第 4/8/12/16/20/24 层存在 |
| 线性注意力状态 | `conv_states` / `recurrent_states` | 18 层 | GatedDeltaNet 的卷积/递推状态；不产生 KV |
| AR logits | `lm_head(vlm_hidden)` | `[B,S,V]` | 词表为 Qwen 基础词表 + 动作/控制 token |
| FM 输入 | `psi_t` / `t` | `[B,32,27]` / `[B]` | 训练是 `(1-t)*action + t*noise`；推理从噪声开始 |
| FM 输出 | `velocity` / `action` | `[B,32,27]` | Action Expert 预测速度；Euler 积分回动作 |
| 动作 token | `generated_ids` | `[B,L_ar]` | AR 生成的动作/CoT token；`decode_ar` 后变成 `[B,32,27]` |

**Mask、位置与标签**：

- **`TOKEN_INDEX`**：`0=PADDING`、`1=IMAGE`、`2=PROPRIO`、`3=ACTION`、`4=TEXT`、`5=COT`、`6=PRED_TEXT`。VLM 的 causal mask、图像 token 的注意力、Action Expert 的 prefix/action 拼接都依赖它。
- **Qwen3.5 视觉 token**：图像 token 也走因果注意力（不是早期 PaliGemma 的双向图像注意力）；`MaskHelperQwen35.build_vlm_mask` 对非 padding token 构造因果 mask。
- **MRoPE**：`position_ids` 是 `[3,B,S]` 的 `(T,H,W)` 三维位置；配置 `mrope_section=[11,11,10]`、`partial_rotary_factor=0.25`、`mrope_interleaved=true`。图像段用 grid 的 2D 空间位置，文本/动作段沿时间轴推进。
- **Action Expert mask**：动作 token 可以看全部 VLM 非 pad token + 全部动作 token（`action_causal=false`）；动作位置从 VLM prefix 的最大位置继续编号。
- **labels**：图像、proprio、静态条件文本通常是 `-100`；CoT 目标与动作 token 参与 CE。`pred_eov=true` 时 `<EOV>` 也作为可学习目标。
- **输出契约**：`action` 是 FM 连续动作（`[B,32,27]`）；`ar_action` 是 AR 解码后的连续动作（同 shape）；`cot_text` 是可选推理文本；`generated_ids` 是 AR token 序列。

**模板与 token 计数**：

- 模板不是“18 张图各一个占位”，而是 **3 个相机占位**（`num_input_cameras=3`）；18 是视觉输入的总帧数（3 相机 × 6 帧），MEM 在 ViT 内部融合后每个相机只保留当前帧的一组 64 token。
- 每张 256×256 图像：`patch_size=16`、`spatial_merge_size=2` → `(16/2)×(16/2)=64` 个 image token；模板里每个 `<image>` 占位会展开成 `BOI + 64×image_pad + EOI`。
- `max_chunk_token_length=1024`；`InputPreprocessor._truncate` 在超长时保留 prefix 头部 + **完整 suffix**，截掉 prefix 尾部。改模板或加历史帧时要检查是否把文本/状态截掉。

## 6. 训练前向路径

**一句话结论**：训练时同一条序列同时做两件事——VLM 在完整序列上做 next-token 交叉熵（CoT + 动作 token），Action Expert 在 prefix KV 上对连续动作做 Flow Matching；两条 loss 相加。

1. **数据 → 样本**：数据集给出 `samples`、`pixel_values`、`action`、`proprio` 等；`processor.preprocess` 完成归一化、图像 resize、动作滤波/部件合并，`SamplesBuilder` 填模板。g05-base 使用 `MixedSamplesBuilder`，训练时随机从多种 CoT 模板中选一个。
2. **序列编码**：`G05Policy.forward_train` 调 `InputPreprocessor.encode_train`。它分别取 `<EOV>` 前缀与后缀，拼成 `input_ids / labels / attention_mask`，返回 `split_index`（prefix 长度）；超长时按上面的规则截断。
3. **VLM prefill**：`G05ModelQwen35.vlm_prefill` 先把文本/图像/状态 embed，再按 `attention_mask` 建 3D MRoPE 位置和 causal mask；VLM 走 24 层（18 层 GatedDeltaNet + 6 层全注意力），返回 `vlm_hidden [B,S,2048]`、`SparseKVCache`（6 层 KV + 18 层线性状态）和 `position_ids`。
4. **AR 损失**：`ARHelper.train_step` 用 `vlm_hidden` 和 `labels` 计算交叉熵；`use_fused_ce=true` 时走 Liger 融合 CE，避免物化 `[N,V]` logits。动作 token 区间单独统计 `action_accuracy`，其余 CoT 统计 `cot_accuracy`。
5. **FM 损失**：`G05ModelQwen35.forward` 用 `_build_prefix_action_kv` 从 VLM cache 取 prefix（g05-base 的 `ae_vlm_condition_mode=cross_attn_only`，只取 6 个全注意力层的 prefix KV，不传 GDN 状态）；`FMHelper.train_step` 采样噪声与时间，走 Action Expert 24 层（AdaLN 条件化）预测速度，做 MSE。
6. **Loss 合流**：`G05Policy.forward_train` 把 `fm_loss` 和 `ce_loss` 相加；`ce_loss` 可乘 `language_loss_weight`，`fm_loss` 已乘 `fm_weight`。

**Loss 组成**：

| loss | 含义 | g05-base 配置 | 作用范围 |
| --- | --- | --- | --- |
| `ce_loss` | VLM 对 CoT/动作 token 的 next-token 交叉熵 | `ce_weight=1.0`，`use_fused_ce=true` | `labels != -100` 的 token |
| `fm_loss` | Action Expert 预测 Flow Matching 速度的 MSE | `fm_weight=1.0`，`num_flow_samples=4` | 动作 chunk `[H,D]`，按 padding 权重加权 |
| `action_accuracy` / `cot_accuracy` | 动作/CoT token 的预测准确率（指标，不进 loss） | 按 token 区间统计 | 训练监控 |

**训练细节与边界**：

- **两条头是否真的跳过计算**：上游 `G05ModelQwen35.forward` 即使 `continuous_action=false` 也会调用 `FMHelper.train_step`，然后把 `fm_loss` 乘 0；`skip_ce_loss` 只在 `continuous_action=true && discrete_action=false && predict_cot=false` 时为真。**本地工作树已打 AR-only 优化补丁**（`g05_model.py` / `g05_model_qwen35.py`）：`continuous_action=false` 时直接跳过 FM/action-expert 前向并返回零 loss；本目录的 LIBERO AR 微调使用该补丁，见 `libero_g05_ar_bs8_8bit_4090.yaml` 与后续 AR 训练报告。
- **VLM 条件化**：g05-base `joint_training=false`，`FMHelper` 会对 VLM KV 做 detach，FM 梯度不回传 VLM；`g05-libero` 的 `joint_training=true` 则允许梯度通过 KV 回流。
- **Memory 训练**：g05-base `mem_frame_drop_prob=0.3`，训练时 30% 概率丢弃所有历史帧（只保留当前帧），并把历史 `<state>` token mask 成 padding；其余 70% 走 6 帧 T+S 视觉编码。
- **梯度检查点**：g05-base 打开 `checkpoint_vision` 与 `checkpoint_action_expert`，VLM 不开；`MixtureQwen35` 对全注意力层手动 checkpoint，GatedDeltaNet 不 checkpoint。
- **配置不一致**：g05-base 的 `model_arch.cond_steps=1`，但 `processor.num_obs_steps=6`、`pixel_values` 实际是 6 帧；`cond_steps` 主要出现在日志/FLOPs 估算里，**实际时间帧数由 processor 与数据决定**。

## 7. 推理与解码路径

**一句话结论**：推理先做一次 VLM prefill，产出 hidden 与 `SparseKVCache`；若 `predict_cot` 打开，先用 VLM 自回归生成推理文本直到 `<EOV>`；然后按配置执行 FM（连续动作，10 步 Euler）和/或 AR（VLM 生成动作 token，ActionCodec 解码）。

```mermaid
sequenceDiagram
    participant P as G05Policy
    participant I as InputPreprocessor
    participant M as G05ModelQwen35
    participant A as ARHelper
    participant F as FMHelper

    P->>I: encode_inference(samples, mode="ar")
    P->>M: vlm_prefill(input_ids, mask, pixel_values, proprio)
    M-->>P: vlm_hidden, SparseKVCache, position_ids
    alt predict_cot
        P->>A: infer(stop=EOV)
        A-->>P: generated CoT ids + 更新的 KV
    end
    alt continuous_action
        P->>F: infer(prefix KV, position_ids)
        F-->>P: action [B,H,D]（10 步 Euler）
    end
    alt discrete_action
        P->>A: infer(stop=EOS 或 "|")
        A-->>P: action token ids
        P->>I: decode_ar -> ActionCodec -> ar_action
    end
    P-->>P: 合并结果（双路时 action=FM, ar_action=AR）
```

**阶段 1：prefill（`G05Policy.prefill`）**

- `encode_inference(mode="ar")` 使用 `context_only`：保留 `<EOC>` 之前的上下文；若模板中 `<EOV>` 在 `<EOC>` 之前（例如无 CoT 的 `BaseSamplesBuilder`），则保留 `<EOV>`。
- `pixel_values` 若为 `[B,n_img,C,H,W]`，`process_pixel_values` 会拆成每个图像一个 `n_k=1` 的相机字典；若已经是 `{camera: [B,n_k,C,H,W]}`，则直接按相机送入视觉塔。
- `G05ModelQwen35.vlm_prefill` 产出 `InferenceState`：`kv_cache`、`attention_mask`、`position_ids`、`last_hidden`（最后一个位置的 hidden）、`pixel_values`、`input_ids`。

**阶段 2：CoT 文本生成（可选）**

- `predict_cot=true` 时，`generate_text` 调 `model.inference_ar`，以 `<EOV>` 为目标停止 token，最多生成 `ar.max_new_tokens=300` 个 token。
- 生成过程中同步扩展 `attention_mask`、`position_ids`、`kv_cache`、`last_hidden`，并更新 `position_ids` 的 MRoPE 状态。`generated_texts` 由 `decode_text` 去掉 EOV/EOS/PAD 得到。

**阶段 3：动作生成（`G05Policy.generate_action`）**

- **FM 连续路径**：用 `state.attention_mask`、`state.kv_cache`、`state.position_ids` 构造 Action Expert 输入；`FMHelper.infer` 从纯噪声开始，循环 `num_inference_steps=10` 次 Euler 积分（`pi_convention` 下 `t=1→0`，`action -= dt * velocity`），输出 `action [B,32,27]`。
- **AR 离散路径**：用 `state.last_hidden` 生成第一个 token，然后以 KV cache 逐 token 解码；g05-base 关闭 BAR（`block_wise_autoregressive=false`）且 `ar.do_sample=false`（默认贪心），按标准 token-by-token 解码；停止条件是 EOS 或动作分隔符 `|`，动作生成 token 预算至少为 `max(300, action_token_len+16)`。`processor.decode_ar` 把动作 token 转成连续动作，得到 `ar_action`。
- **双路**：当 `continuous_action=true` 且 `discrete_action=true` 时，先算 FM，再算 AR；**`action` 键是 FM 结果，`ar_action` 保存 AR 结果**。如果只开 AR，则 `action` 回退为 `ar_action`。
- **输出**：`forward_inference` 返回可选 `cot_text`、`generated_ids`、`action`、`ar_action`、`_timing`。

**训练 vs 推理差异**：

| 维度 | 训练 | 推理 | 证据 |
| --- | --- | --- | --- |
| 序列 | 完整 prefix + suffix，含 CoT/动作目标 | 只取 context（prefill），后续 token 自回归生成 | `InputPreprocessor.encode_train / encode_inference` |
| 标签 | 有 `labels`，CE 只算目标 token | 无 labels，只采样 | `G05Policy.forward_train / forward_inference` |
| 缓存 | `SparseKVCache` 在 VLM 前向中写入，供 FM prefix 切片 | prefill 写入；AR 解码继续追加 | `SparseKVCache`、`G05ModelQwen35.vlm_prefill` |
| Dropout | `model.train()`，视觉/动作 expert 梯度检查点 | `model.eval()`，无 dropout | `G05Policy.forward` 推理前切换 |
| FM | 训练时间采样 + 多 step MSE | 10 步 Euler，从噪声积分 | `FMHelper.train_step / infer` |
| AR | 教师强制（label 已知） | 贪心/采样，按 stop token 停 | `ARHelper.train_step / infer` |

## 8. 关键机制与实现细节

| 机制 | 当前实现 | 为什么这样设计 | 代码位置 |
| --- | --- | --- | --- |
| VLM 混合注意力 | 24 层中 18 层 GatedDeltaNet + 6 层全注意力；全注意力在 4/8/12/16/20/24 层；GDN 配置 `linear_attn_backend=fla`，代码保留纯 PyTorch fallback | 线性注意力降低长序列/多帧成本，保留少量全注意力做全局交互 | `qwen35/mixture_qwen35.py:135`、`gated_deltanet.py:271` |
| 全注意力形状 | 8 个 query 头、2 个 KV 头、`head_dim=256`；`q_proj` 输出 query+gate 两倍宽；QK RMSNorm；partial RoPE 0.25；输出乘 sigmoid gate | 与 Qwen3.5 预训练权重保持一致；GQA 降低 KV 内存 | `qwen35/mixture_qwen35.py:83` |
| MRoPE | `position_ids [3,B,S]`，sections `[11,11,10]`，interleaved；推理 decode 从 prefill 的 T 游标继续 | 图像是 2D 网格、文本/动作是 1D，3D 位置让三者对齐 | `helpers/mask_helper.py:433`、`qwen35/mixture_qwen35.py:531` |
| 视觉记忆 MEM | 24 层 ViT；`temporal_freq=4` 时在第 3/7/11/15/19/23 层（0-based）做 T+S；第 24 层后 token drop 保留当前帧；时间 PE 是正弦；训练有 30% 历史帧丢弃 | 用少量额外层获得数秒历史，同时保持 VLM 输入 token 数不变 | `qwen35/vision.py:539`、`g05_model_qwen35.py:183` |
| T+S 融合方式 | `factorized`：一次 QKV，先跨帧混 V→V'，再用原始 Q/K + V' 做空间注意力，最后只做一次 out_proj | 避免 cascaded 方式重复投影 QKV，保持与单帧路径一致 | `qwen35/vision.py:359` |
| 视觉 token 数 | 256×256、patch 16、merge 2 → 64 token/相机；3 相机 → 192 token；每个占位展开成 BOI + 64 + EOI | 控制长序列成本 | `qwen35/vision.py`、`io/input_preprocessor.py:1399` |
| Action Expert | 24 层全注意力，hidden 1024，attention 8×256=2048，AdaLN 时间条件，input/output Linear | 读取 VLM prefix KV 做连续动作去噪；与 VLM 的 KV 头/维度对齐 | `g05_model_qwen35.py`、`qwen35/mixture_qwen35.py:360` |
| Action Expert 条件化 | `ae_vlm_condition_mode=cross_attn_only`：只取 VLM 全注意力层的 prefix KV；`recurrent_only`/`both` 可切 | 控制哪些 VLM 信息进动作专家；g05-base 选择 prefix KV | `g05_model_qwen35.py:543` |
| Action Expert 跨层对应 | Action Expert 按 layer_idx 直接查找 VLM cache；g05-base VLM 只有 6 层 KV，因此只有相同序号的全注意力层读到 prefix KV | 依赖 VLM/AE 层号一致；换层型时要同步 | `g05_model_qwen35.py:543`、`mixture_qwen35.py:531` |
| ActionCodec | 分组 `parts_meta`；gripper 走 rule-based，其余走 RVQ；codebook 4096；g05-base `num_residuals=2`（模型配置有 4 个 codebook）；group marker；block DCT 8 | 把 27 维动作 chunk 压成离散 token，同时保留部件语义 | `tokenizer/interface/vq_base.py:210`、`tokenizer/models/actioncodec2_v2/` |
| Proprio 编码 | `proprio_encoder=mlp`：每个时间步发一个 `<state>` 占位 token，`ProprioEmbedder` 把 `[B,T,27]` 投到 2048 维；最终层零初始化 | 让状态像图像 token 一样进入序列，同时不破坏预训练 VLM | `io/input_preprocessor.py:1465`、`helpers/proprio_helper.py:20` |
| 精度策略 | g05-base 训练 bf16 autocast；视觉 embedding、norm、QK norm、GDN norm/decay、Action Expert I/O/time、proprio 强制 fp32 | 保证数值敏感层的稳定性 | `g05_policy_qwen35.py:39` |
| Action 位置 | 动作 token 位置从 VLM prefix 最大位置 + 1 开始；动作内部默认全互看（`action_causal=false`） | 让 32 步动作块在训练/推理中输入输出对齐 | `helpers/mask_helper.py:236` |

**最容易混淆的一点**：`discrete_action` / `continuous_action` 不是“训练模式/推理模式”，而是**两条并列动作出口**。g05-base 两者都开，训练时 CE 和 FM 都会算（FM loss 在 `continuous_action=false` 时会被乘 0 但仍执行前向）；推理时两者都跑，`action` 取 FM、`ar_action` 取 AR。分析 checkpoint 时先看它的 `.hydra/config.yaml`，不要按 README 的主叙事假设它一定走 AR。

## 9. 输入输出与后处理

**预处理**：

- 数据层：LeRobot 读入 → `MixtureLerobotDataset` 按 `embodiment_type` 路由 → `GalaxeaCoTProcessor` 做图像 transform、动作/状态归一化、动作滤波、`action_state_merger` 合并/补齐。
- 模板层：`SamplesBuilder` 生成 `samples`，包含 `template`、`command`、`proprio`、`action`、`embodiment` 等字段；模板用 `<..._!>` 标记 masked 条件段，用 `<..._N>` 限制 token 数。
- token 化：`InputPreprocessor` 按 `TOKEN_INDEX` 生成 `input_ids / labels / attention_mask`；动作侧在 `batchify_action=true` 时由 `VQActionTokenizer` 编码成 token IDs。
- 归一化：动作/状态由 `LinearNormalizer` 处理；g05-base 使用 `norm_default_mode=z-score-tail`，夹爪等用 `q01/q99`；统计量来自 `dataset_stats.json`。

**后处理**：

- `ActionProcessor.postprocess` 按 `action_state_merger.backward` 拆回部件，按 `normalizer.backward` 反归一化，按 `action_state_transforms` 反向变换，再切掉 `num_obs_steps - 1` 之前的步。
- 兼容路径支持 `action_fm` / `action_ar` 两个键，最终 `action` 取 `action_fm` 优先；但当前 **serve 侧的 `PolicyInferencer._postprocess_single` 只传 `batch["action"]`**，而模型返回的 AR 键是 `ar_action`。这意味着双路模型在 policy server 里实际被后处理/发送的是 FM 的 `action`；AR 结果留在 `ar_action`，不会自动进入 `postprocess`。详见 §11。
- 真机协议由 `scripts/serve_policy.py` 的 `build_obs_dict` 把 raw obs 转成 processor 输入；`ChunkedPolicyWrapper` 把动作 chunk 缓存为 `action_steps` 步，逐帧返回给客户端，收到 `__reset__` 清空。

**错误与边界**：

- 客户端缺图像 key、状态维度不对、Mixture 模式缺 `embodiment_type` 会被 `serve_policy.py` 的参数检查拒绝。
- 动作维与 `max_action_shape_meta` 不一致会在 `validate_train_config` 报错；模板缺字段会在 `InputPreprocessor` 抛 `KeyError`；图像 token 数与视觉输出不匹配会在 `_forward_embed` 报错。
- `max_chunk_token_length` 超长时只保留 prefix 头部和完整 suffix；如果历史帧/文本被截断，模型看到的上下文会变短。

## 10. 性能、显存与并行

**参数量与规模**：

- 架构规模：VLM 24 层 / hidden 2048 / 8 头；Vision 24 层 / hidden 1024 / 16 头；Action Expert 24 层 / hidden 1024 / attention 8×256；总参数量本次**未实测**，README 将基座描述为 Qwen3.5 2B，`g05-base` checkpoint 约 11 GB。
- 视觉 token 数：g05-base 3 相机 × 64 = 192 个图像 token；模板还有 3 个 BOI/EOI 包装。`g05-libero` 2 相机 × 64 = 128。
- 动作 token 数：由 `VQActionTokenizer` 的 `action_token_len` 决定；g05-base `num_residuals=2`、codebook 4096、27D 分组，具体长度以 tokenizer 运行时为准（本次未加载 tokenizer 实测）。

**显存与吞吐**：

- 本次**没有实测**显存峰值/延迟；g05-base 训练使用 bf16 autocast、`checkpoint_vision=true`、`checkpoint_action_expert=true`、`checkpoint_vlm=false`，推理 `use_torch_compile=false`、`attn_implementation=eager`。
- 视觉记忆的 token drop 让 VLM 输入保持 192 个图像 token，而不是 18×64=1152；这是 MEM 能控制推理成本的关键。
- `use_fused_ce=true` 时使用 Liger 融合交叉熵，避免 `[N,V]` logits 物化，降低 CE 的显存峰值。

**精度与并行**：

- 训练：`Accelerator` + DDP；g05-base `enable_bf16_training=true`、`model_weights_to_bf16=false`，`use_8bit_optimizer=false`。
- 精度：`G05PolicyQwen35.fp32_param_patterns` 强制视觉 embedding、norm、QK norm、GDN norm/decay、Action Expert I/O/time、proprio 等参数为 fp32；其余权重在 bf16 autocast 下计算。
- 并行：仓库当前多卡走 DDP（每卡一份模型副本），`use_fsdp` 字段在 `configs/task` 中仍存在但 `scripts/finetune.py` 未读取（见 §11）；`load_model_from_checkpoint` 用 meta device 降低加载峰值。
- **未测**：多卡吞吐、FM 与 AR 的对比延迟、`torch.compile` 加速；`g05-base` 配置下 `ar.block_wise_autoregressive=false`，Action Expert 与 VLM 都未用 `torch.compile`。
- **2026-12-20 单卡补测**：AR-only LIBERO 微调（bs8、8bit AdamW、`checkpoint_vision/vlm`）峰值显存约 41.5 GiB；AR 推理 batch1 约 0.46 s/请求，评测动态批处理（≤10）平均约 1.82 s/batch；详见 [AR 微调报告](../reports/g05-libero-ar-finetune_2026-12-20.md)。

## 11. 已知风险与未验证

**容易踩的坑**：

- **动作头开关不是统一的**：仓库默认 `g05.yaml` 是 AR+FM、20D、无 MEM；`g05-base` 是 AR+FM、27D、6 帧、`predict_cot=true`；`g05-libero` 是 FM-only、20D、单帧。看配置时必须看 checkpoint 的 `.hydra/config.yaml`。
- **`ae_vlm_condition_mode` 默认 `cross_attn_only`**：VLM 的 GDN 递推状态不会传给 Action Expert；若换到 `recurrent_only`/`both`，Action Expert 的 GDN 行为会变，`g05_mem` 的 Action Expert 是 hybrid 层型，不要与 `g05-base` 的全 full 层型混用。
- **Action Expert 与 VLM 的层号对齐**：Action Expert 按 `layer_idx` 读 VLM cache；g05-base 只有 6 个 VLM full 层有 KV，因此只有相同序号的 6 个 AE 层会读到 VLM prefix。改 `layer_types` 时两边要一起改。
- **`ar_action` 与 `action_ar` 键名不一致**：模型 `G05Policy.generate_action` 返回 `ar_action`；`ActionProcessor.postprocess` 和 `eval_open_loop.py` 消费的是 `action_ar`/`action_fm`；serve 侧 `PolicyInferencer` 只传 `batch["action"]`。因此双路模型在 policy server 里最终后处理/发送的是 FM 的 `action`，AR 结果可能只被记录、不被消费。
- **`return_continuous_action` 未被消费**：配置里有该字段，`G05Policy` 只把它写到日志，没有用它决定返回内容；真正决定输出的是 `continuous_action` / `discrete_action`。
- **`g05-base` 的 `cond_steps` 与数据帧数不一致**：`model_arch.cond_steps=1`，但 `processor.num_obs_steps=6`、`num_output_cameras=18`、`data.obs_size=6`；实际视觉输入是 3 相机 × 6 帧。不要让 `cond_steps` 误导你判断历史帧数。
- **`g05-base` 的 `eval_builder` 是 `BaseSamplesBuilder`**：训练用 `MixedSamplesBuilder` 混合多种 CoT 模板，但 eval builder 是无 CoT 的基础模板，同时 `predict_cot=true`。部署时 `generate_text` 是否会生成 CoT、是否会先消耗动作 token，取决于模板与 stop token；本次未运行验证，需确认。
- **`g05_mem` 配置的 `pretrained_ckpt` 是内部绝对路径**：使用 `configs/model/g05_mem.yaml` 前要改成自己的 checkpoint 路径。
- **`use_fsdp` 字段不生效**：`configs/task/r1lite.yaml` 等仍保留 FSDP 字段，但当前 `scripts/finetune.py` 只走 DDP；不要以为打开这些字段就能省显存。

**文档与代码不一致的地方**：

| 文档/注释里怎么说 | 代码实际怎么做 | 影响 |
| --- | --- | --- |
| README 强调 G0.5 是「one autoregressive stream」 | 代码保留 FM 连续头，且 `g05-base` / 默认 `g05.yaml` 同时打开 AR+FM，`g05-libero` 默认 FM-only | 只看 README 会误判动作头与推理路径 |
| `docs/architecture/g05_architecture.md` 部分例子仍写 18 层、PaliGemma 风格 | 当前 `configs/model/g05.yaml` 和 `g05-base` 是 Qwen3.5：VLM 24 层、vision 24 层、Action Expert 24 层 | 旧文档适合看分层思想，不能当当前层数/词表依据 |
| `docs/architecture/g05_io.md` 说双头「AR 写 `ar_action`，FM 写 `action`」 | 模型确实如此；但 `ActionProcessor.postprocess`/`eval_open_loop` 读 `action_ar`/`action_fm`，serve 只传 `action` | 双路结果在 serving/评测中的消费链路需要确认 |
| 注释/代码里提到 `train_vq.py` | 当前源码树没有该脚本 | 动作 tokenizer 训练入口缺失，只能使用已有 `action_tokenizer.pt` |
| `g05_mem` 注释说 Action Expert 是每 4 层一个 full 的 hybrid | `configs/model/g05_mem.yaml` 确实覆盖了该层型；`g05-base` 的 AE 则是 24 层全 full | 加载不同 checkpoint 时不能混用层型，否则 missing/unexpected key |

**本次没有验证**：

- 没有加载 11 GB 级权重，也没有做真实 `prefill` / `generate_action` / `generate_text` 前向；没有测显存、延迟、吞吐。
- 没有跑 `g05-base` 的 AR/CoT 推理，也没有验证 `eval_builder=BaseSamplesBuilder` + `predict_cot=true` 的实际行为。
- 没有跑训练 step、没有验证 `checkpoint_vision` / `checkpoint_action_expert` 的实际显存。
- 没有跑 `tests/test_train_eval_serve_consistency.py`、`tests/test_serve_vs_dataset.py`；`tests/test_serve_policy_dynamic_batching.py` 的合成单测在之前的工作区运行失败（变长假 batch 不能 stack），与本次模型结构阅读无直接关系，但说明服务侧测试不是全绿。
- 没有验证 `g05_mem` / `g05-libero` 的 checkpoint 加载与推理。

**需要维护者确认**：

1. `g05-base` 的 `eval_builder=BaseSamplesBuilder` 与 `predict_cot=true` 是否预期？如果部署时不想生成 CoT，是否应显式覆盖 `predict_cot=false` 或换 eval builder？
2. 双路模型在 policy server / 评测里应该消费 FM 还是 AR？当前 `action` 取 FM、`ar_action` 只在模型返回里，但 `postprocess`/`eval_open_loop` 期待 `action_ar`/`action_fm`；接口键名是否计划统一？
3. `g05-base` 的 `model_arch.cond_steps=1` 与 `processor.num_obs_steps=6`、`data.obs_size=6` 哪个是权威？日志/FLOPs 估算是否需要修正？
4. `g05_mem` 的 `ae_vlm_condition_mode` 是否应该与 hybrid Action Expert 配合成 `both` 或 `recurrent_only`？当前继承 `cross_attn_only`，线性层是否完全不接收 VLM 状态需要确认。
5. 动作 tokenizer 的训练入口 `train_vq.py` 在哪里？如果没有，新动作空间/新 embodiment 如何重训 ActionCodec？

## 12. 证据与阅读路线

**关键文件**：

- `src/g05/models/g05/g05_policy.py` — Policy 编排：训练前向、prefill、CoT、AR/FM 动作生成。
- `src/g05/models/g05/g05_policy_qwen35.py` — Qwen3.5 变体：词表/processor/动作 token 偏移。
- `src/g05/models/g05/g05_model.py` / `g05_model_qwen35.py` — 视觉 + VLM + Action Expert 组装、prefill、训练 forward、prefix KV 切片。
- `src/g05/models/g05/qwen35/mixture_qwen35.py` — 混合注意力 Transformer、MRoPE、SparseKVCache 读写。
- `src/g05/models/g05/qwen35/vision.py` — Qwen3.5 视觉塔、MEM T+S、token drop、PatchMerger。
- `src/g05/models/g05/qwen35/gated_deltanet.py` — 线性注意力 chunk/recurrent 路径。
- `src/g05/models/g05/helpers/ar_helper.py` / `fm_helper.py` — 交叉熵/采样与 Flow Matching。
- `src/g05/models/g05/helpers/mask_helper.py` — TOKEN_INDEX mask、3D MRoPE、Action Expert mask。
- `src/g05/models/g05/io/input_preprocessor.py` — 模板 → token / labels / mask；动作解码。
- `src/g05/data_processor/processor/samples_builder.py` — CoT/基础模板与 MixedSamplesBuilder。
- `src/g05/tokenizer/interface/vq_base.py` / `src/g05/tokenizer/models/actioncodec2_v2/` — ActionCodec。
- `src/g05/utils/checkpoint/checkpoint_utils.py` — meta-device 加载与部分 shape 加载。
- `configs/model/g05.yaml`、`configs/tokenizer/actioncodec.yaml`、`configs/data/r1lite.yaml`、`configs/task/r1lite.yaml` — 默认配置与 27D task 示例。
- `checkpoints/g05-base/.hydra/config.yaml`、`checkpoints/g05-libero/.hydra/config.yaml` — 官方 checkpoint 的实际配置。

**实际执行过的命令**：

| 命令 | 结果 |
| --- | --- |
| `git status --short --branch`（仓库根） | `## main...origin/main`；存在未提交 docs 文档改动 |
| `git log -1 --format='%h %ad %s' --date=short` | `89f2322 2026-08-13 docs (readme): cite G0.5 arXiv paper` |
| `.venv/bin/python tools/resolve_config.py r1lite --key model.model_arch` | 通过；解析出 `G05PolicyQwen35`、`action_dim: 27`、`discrete_action: true`、`continuous_action: true`、`predict_cot: false` 等字段 |
| `PYTHONPATH=src .venv/bin/python -c "import torch, g05; print(torch.__version__, torch.cuda.is_available())"` | `2.7.1+cu128 True`；`g05` 指向 `src/g05/__init__.py` |
| 用 `model-architecture-analysis` 扫描器扫描本仓（跳过 `.venv`/`vendor`） | 193 个 Python 文件、82 个候选模型类、36 个配置候选、37 个入口候选、0 个解析错误；`G05Model`、`G05ModelQwen35`、`MixtureDecoderLayerQwen35`、`Qwen3_5VisionAttention`、`ActionCodecV2Model` 等均被列出 |
| 用 OmegaConf 读取 `configs/model/g05.yaml`、`g05-base`/`g05-libero` 的 `.hydra/config.yaml` 统计 `layer_types` 与开关 | VLM 24 层 = 18 linear + 6 full（full 在第 4/8/12/16/20/24 层）；g05-base AE 24 层全 full；`g05-base` 27D/6 帧/AR+FM/CoT 开；`g05-libero` 20D/1 帧/FM-only |
| `.venv/bin/python -m pytest tests/test_serve_policy_dynamic_batching.py -q`（前述代码库导览核对时） | 失败 1 项：变长假 batch 在 `collate_fn_pad_sequences` 中 stack 尺寸不一致；本次未重跑 |

**推荐阅读顺序**：

1. **15 分钟**：读本文件 §1、§3、§4、§7；对照 `configs/model/g05.yaml` 与 `checkpoints/g05-base/.hydra/config.yaml` 看结构差异；再看 `G05Policy.generate_action` 的 AR/FM 分支。
2. **1 小时**：按 `G05Policy` → `G05ModelQwen35` → `MixtureQwen35` → `Qwen3_5VisionModel` → `ARHelper`/`FMHelper` → `InputPreprocessor`/`SamplesBuilder` → `VQActionTokenizer` 顺序读；每读完一个模块回看本文件 §5–§8 的对应表。
3. **带着任务查**：改动作空间看 §5、§8、§11 与 `parts_meta`；改推理看 §7、§9；改层型/并行看 §8、§10；排查双路结果看 §9、§11 的 `ar_action`/`action_ar` 说明。

**参考链接**：

- 项目仓库：<https://github.com/OpenGalaxea/GalaxeaVLA>
- G0.5 论文：<https://arxiv.org/abs/2608.11739>（访问日期 2026-12-20）
- 模型权重：<https://huggingface.co/OpenGalaxea/G05>
- 仓库内设计资料：[G05 架构设计](g05_architecture.md)、[G05 Config 设计](g05_config.md)、[G05 I/O 格式](g05_io.md)、[Qwen3.5 设计](qwen35_design.md)、[Qwen3.5 MEM 概述](qwen_mem_overview.md)、[Action Tokenizer](tokenizer.md)
- 复现与数据：[复现报告](../reproduction-report.md)、[Config 速查](../../configs/QUICK_START.md)

**更新记录**：

| 日期 | 版本 | 变更 |
| --- | --- | --- |
| 2026-12-20 | `89f2322` | 首次创建：基于源码与 `g05-base`/`g05-libero` checkpoint 配置，梳理 G0.5 的组件、张量契约、训练前向、prefill/AR/FM 推理与风险 |
