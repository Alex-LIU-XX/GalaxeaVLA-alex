# Proposal: fix-policy-inferencer-variable-length-collate

## Why

**Goal:** 在 PolicyInferencer.infer 接收不同 token 长度的多条观测时，批处理结果与逐条 infer_one 逐元素一致；等长批与默认 collate 行为保持不变。

动态批处理 server 会把多个客户端请求合成一个 batch，而每个请求的文本/动作模板长度可能不同。当前 `PolicyInferencer._collate` 在检测到 token 字段后直接调用 `collate_fn_pad_sequences`，后者内部使用 `default_collate`，遇到不同长度的一维 `input_ids` / `labels` / `attention_mask` 会抛 `RuntimeError`，导致基线测试 `tests/test_serve_policy_dynamic_batching.py` 失败，动态批处理也无法处理变长请求。

## What Changes

- 为 `g05.utils.data.data_utils.collate_fn_pad_sequences` 增加默认关闭的可选参数 `pad_variable_length`，默认路径不改变现有训练/评测 collate 行为。
- 开启该参数时，只对批内长度不一致的一维 token 字段补齐到最大长度：`input_ids` 用 `padding_input_id`，`labels` 用 `-100`，`attention_mask` 用 `0`。
- `PolicyInferencer._collate` 在 token 字段路径启用 `pad_variable_length=True`，使动态批处理结果与逐条推理一致。
- 更新相关函数的 docstring 与测试。

## Capabilities

- `g05-policy-inference`：新增变长推理样本的批处理契约。

## Impact

- 代码：`src/g05/utils/data/data_utils.py`、`src/g05/models/g05/inferencer.py`。
- 测试：`tests/test_serve_policy_dynamic_batching.py`（既有失败用例）、新增等长批回归用例。
- 兼容性：默认参数为 `False`，训练、离线评测及既有调用方行为不变；仅 `PolicyInferencer` 显式开启。
- 非目标：不修改模型前向、动作解码、动态批处理调度器或图像张量 collate；不改变等长序列的 padding 行为。
