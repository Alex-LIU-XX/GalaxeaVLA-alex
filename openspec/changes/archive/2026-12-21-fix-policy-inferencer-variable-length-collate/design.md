# Design: fix-policy-inferencer-variable-length-collate

## Context

`PolicyInferencer._prepare` 对每条观测调用 sub-processor 的 `preprocess`，得到的 token 序列长度可能不同。`_collate` 在存在 `input_ids` / `labels` / `attention_mask` 时调用 `collate_fn_pad_sequences`。该函数虽然名为 pad，但当前实现只是把 `samples` 取出后调用 `default_collate`；`default_collate` 无法堆叠长度不同的一维张量，因此动态批处理在变长请求上失败。训练/评测路径传入的是 `samples` 列表，序列长度已在 `InputPreprocessor` 内部对齐，不依赖这里的变长 padding。

## Goals / Non-Goals

- Goals：变长 token 批能成功 collate，且 `infer` 与逐条 `infer_one` 输出一致；等长批与默认调用行为不变。
- Non-Goals：不修改模型前向、动作解码、图像/多模态字段 collate 或动态批处理调度逻辑；不改变训练批的既有 padding 语义。

## Decisions

- 选择在 `collate_fn_pad_sequences` 上增加可选参数 `pad_variable_length: bool = False`，而不是直接改默认行为。默认 `False` 保持旧契约；仅 `PolicyInferencer._collate` 显式传 `True`，符合“扩展点默认等价旧行为”的继承纪律。
- 只补齐 `input_ids`、`labels`、`attention_mask` 三个一维 token 字段：`input_ids` 用 `padding_input_id`，`labels` 用 `-100`（忽略 loss），`attention_mask` 用 `0`（padding token index）。只在批内长度确实不一致时补齐；等长批走原路径，不复制、不插入 padding。
- 图像/本体张量仍交给 `default_collate`；动态批处理协议要求同一 batch 内这些字段形状一致，本次不扩大范围。

## Risks / Trade-offs

- 如果某调用方本来依赖 collate 对长度不一致直接报错来暴露上游 bug，开启该参数会把错误变成静默 padding。缓解：参数默认关闭，仅推理入口开启，且 padding 值使用与 `InputPreprocessor` 一致的 `-100` / `0` 语义。
- 右侧 padding 与 `InputPreprocessor` 对 prefix 的左对齐约定不同；本次只覆盖直接返回 token 张量的推理 processor 路径（测试与轻量自定义 processor）。真实 `GalaxeaCoTProcessor` 仍在 `encode_inference` 内完成对齐，不受影响。

## Compatibility / Migration

- 默认调用 `collate_fn_pad_sequences(batch, padding_input_id)` 行为完全不变，无迁移要求。
- `PolicyInferencer` 内部启用新参数后，等长批与旧行为一致；变长批从抛错变为正确 padding，属于向后兼容的缺陷修复。

## 回滚

- 关闭开关：将 `PolicyInferencer._collate` 的 `pad_variable_length=True` 改回默认 `False` 即可回到旧行为；或 `git revert` 本次增量。
- 兼容兜底：旧 `collate_fn_pad_sequences` 调用方无需改动。

## 非目标

不新增动态批处理功能、不修改服务协议、不调整训练数据 collate。

## 风险

见上节 Risks / Trade-offs。
