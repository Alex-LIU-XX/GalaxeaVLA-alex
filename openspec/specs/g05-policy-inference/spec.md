# g05-policy-inference Specification

## Purpose

确保 `PolicyInferencer` 在动态批处理场景下，将不同长度的预处理样本拼成一个 batch 后，每个样本得到的动作与逐条调用 `infer_one` 的结果一致，同时保持等长批和既有训练 collate 的默认行为不变。

## Requirements

### Requirement: 变长推理样本批处理与逐条推理结果一致

当 `PolicyInferencer.infer` 接收的多个观测样本具有不同 token 序列长度时，系统 SHALL 在默认 collate 之前只对批内长度不一致的一维 token 字段（`input_ids`、`labels`、`attention_mask`）补齐到批内最大长度，并使用对应字段的 padding 值，使批处理得到的每个动作与逐条调用 `infer_one` 得到的动作逐元素一致。

#### Scenario: 不同长度的输入得到相同动作

- **WHEN** 用三条 `input_ids` 长度分别为 3、5、7 的观测调用 `PolicyInferencer.infer`
- **THEN** 返回的动作张量列表与依次对每条观测调用 `infer_one` 得到的动作张量逐元素相等

#### Scenario: 等长批保持旧行为

- **WHEN** 用 token 长度相同的样本调用 `PolicyInferencer.infer`
- **THEN** 不插入任何额外 padding，collate 结果与修改前一致
