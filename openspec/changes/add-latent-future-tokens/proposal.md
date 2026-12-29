# Proposal: add-latent-future-tokens

## Why

**Goal:** 在 G05 AR-only 训练与推理中新增可选的 LFT（Latent Future Tokens）能力：启用后模型在动作 token 前自回归生成 K 个 `<future_i>` token，并与动作 token 共享 next-token CE；未启用时旧 AR 路径、配置与输出保持不变。

当前 G05 的 AR 动作流只包含 CoT 与动作 token，没有显式的未来 latent 模态；而 LFT 创新点需要把离线 teacher 产生的未来 latent 压缩成离散 token，并在同一 causal stream 中先预测未来再预测动作。仓库中没有未来 token 词表、数据目标、CE 分支与推理阶段，因此无法直接做 LFT 的 2 周探针。本 change 实现 G05 侧的完整训练/推理接口和离线目标转换工具，使未来 token 目标可由预计算缓存注入，默认关闭。

## What Changes

- 新增可选的 future token 词表与 `<future_future>` 模态：启用后注册 `<future_0>...<future_{C-1}>`，将缓存的 code index 映射为词表 token；未启用时不注册、不改变默认词表与 AR 模板。
- 新增 `FutureLatentSamplesBuilder` 与未来 token 缓存加载：训练模板在 `<EOC>` 后、动作 token 前插入 K 个 future token；缓存按样本 `idx` 提供 code indices。
- 扩展 AR 训练目标：future token 与动作/文本 token 共享 next-token CE，支持单独的 future CE 权重和 future token accuracy；默认权重/关闭时行为不变。
- 新增两段式 AR 推理：启用后先生成 K 个 future token（只允许 future token 范围），再生成动作 token；未来 token 从动作解码字符串中剔除，不改变既有动作解码。
- 新增离线 `FutureLatentTokenizer`（resampler + VQ）与 latent→code 缓存工具，支持把 teacher 未来 latent 转成 K 个 code index；不包含 V-JEPA 模型/权重本身。
- 新增 LIBERO LFT 任务配置与相关单元测试。

## Capabilities

### New Capabilities

- `g05-latent-future-tokens`: 可选地注册 future token 词表、编码未来 token 模板、用缓存 code indices 训练 AR 未来 token CE，并在推理时先采样未来 token 再生成动作。

### Modified Capabilities

（无。现有 `g05-policy-inference` 与 `g05-model-backbones` 的默认行为保持不变。）

## Impact

- 代码：`src/g05/models/g05/io/input_preprocessor.py`、`src/g05/data_processor/processor/samples_builder.py`、`src/g05/data_processor/processor/galaxea_cot_processor.py`、`src/g05/models/g05/helpers/ar_helper.py`、`src/g05/models/g05/g05_model.py`、`src/g05/models/g05/g05_model_qwen35.py`、`src/g05/models/g05/g05_policy.py`、新增 `src/g05/future/`。
- 配置：`configs/model/g05.yaml`（新增默认关闭的 `future` 段）、新增 `configs/task/libero_g05_ar_lft_bs8_8bit_4090.yaml`。
- 工具：新增 `scripts/train_future_tokenizer.py`、`scripts/precompute_future_tokens.py`（只消费预计算 latent，不训练 V-JEPA）。
- 测试：新增 `tests/test_latent_future_tokens.py`；运行现有 `tests/test_qwen35_08b_backbone.py` 与 `tests/test_serve_policy_dynamic_batching.py` 做回归。
- 兼容性：默认 `future.enabled=false`；不选择 LFT 模板/配置时，词表、token 序列、AR 损失与推理路径不变。
- 非目标：不训练 V-JEPA encoder/predictor，不下载或附带 V-JEPA 权重，不做 DROID predictor pretraining，不运行 2 周探针/大规模训练。
