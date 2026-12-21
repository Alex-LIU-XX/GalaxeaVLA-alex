# g05-model-backbones Specification

## Purpose

为 GalaxeaVLA 提供可选择的 Qwen3.5-0.8B 模型骨干配置：在不复制 G05 模型代码、不改变默认 2B 配置的前提下，按 Qwen3.5-0.8B 的 VLM/Vision 维度装配既有 `G05PolicyQwen35`、`G05ModelQwen35` 与 `Qwen3_5VisionModel`，并复用共享的词表、processor 与动作专家契约。

## Requirements

### Requirement: 可通过 model 组选择 Qwen3.5-0.8B 骨干

系统 SHALL 在 `configs/model/` 提供 `g05_qwen35_0_8b` 模型配置；训练入口使用 `model=g05_qwen35_0_8b` 时，解析出的 `model.model_arch` SHALL 使用 Qwen3.5-0.8B 的 VLM/Vision 维度，同时继续使用 `G05PolicyQwen35`、Qwen3.5 processor 与既有动作专家配置。

#### Scenario: 解析 0.8B 配置得到正确维度

- **WHEN** 以 `task=libero_ar` 和 `model=g05_qwen35_0_8b` 组合 Hydra 配置
- **THEN** `model.model_arch.vlm.hidden_size == 1024`、`intermediate_size == 3584`、`num_hidden_layers == 24`
- **AND** `model.model_arch.vision.depth == 12`、`hidden_size == 768`、`num_heads == 12`、`intermediate_size == 3072`、`out_hidden_size == 1024`
- **AND** `model.model_arch.action_expert.hidden_size == 1024`、`num_hidden_layers == 24`、`intermediate_size == 4096`
- **AND** `model.model_arch._target_` 仍指向 `G05PolicyQwen35`

#### Scenario: 沿用 Qwen3.5 共享词表与处理器

- **WHEN** 解析 `model=g05_qwen35_0_8b` 后的 `model.model_arch`
- **THEN** `hf_processor_class` 仍为 `Qwen35ProcessorWrapper`
- **AND** `base_vocab_size == 248044`、`padded_vocab_size == 248320`、`vocab_size == 248320`、`image_token_index == 248056`

#### Scenario: 默认 2B 配置保持不变

- **WHEN** 不指定 `model` override 解析 `task=libero_ar`
- **THEN** `model.model_arch.vlm.hidden_size == 2048`、`vision.depth == 24`、`vision.out_hidden_size == 2048`
- **AND** `model.model_arch.pretrained_model_path` 仍为 `null`

### Requirement: 解析 Qwen3.5-0.8B 的 Hugging Face 仓库别名

系统 SHALL 将 Qwen3.5-0.8B 的 Hugging Face 仓库别名映射到规范 repo id，并保持既有 2B 别名行为不变。

#### Scenario: 归一化 0.8B 别名

- **WHEN** 调用 `normalize_hf_model_id("qwen/qwen3.5-0.8b")` 或 `normalize_hf_model_id("Qwen/Qwen3.5-0.8B-Base")`
- **THEN** 返回 `Qwen/Qwen3.5-0.8B` 或 `Qwen/Qwen3.5-0.8B-Base`

#### Scenario: 既有 2B 别名不变

- **WHEN** 调用 `normalize_hf_model_id("qwen/qwen3.5-2b-base")`
- **THEN** 仍返回 `Qwen/Qwen3.5-2B-Base`

### Requirement: 0.8B 结构可按配置装配

系统 SHALL 能在 meta 设备上按 0.8B 配置装配完整的 `G05ModelQwen35`，其 embedding、视觉层、VLM 层与动作专家层形状与 0.8B 配置一致，不需要复制新的模型类。

#### Scenario: meta 设备装配完整 0.8B 模型

- **WHEN** 使用解析后的 0.8B `model_arch` 在 meta 设备上构造 `G05ModelQwen35`
- **THEN** `vlm.input_proj.weight.shape == (248320, 1024)`
- **AND** 视觉块数量为 12、视觉隐藏维度为 768、输出投影到 1024
- **AND** 动作专家 24 层、隐藏维度 1024
