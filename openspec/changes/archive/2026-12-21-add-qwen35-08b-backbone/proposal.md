# Proposal: add-qwen35-08b-backbone

## Why

**Goal:** 通过新增 configs/model/g05_qwen35_0_8b.yaml（继承 g05，仅覆盖 Qwen3.5-0.8B 的 VLM/Vision 维度）支持选择 Qwen3.5-0.8B 骨干；默认 g05（2B）配置、词表、处理器与动作专家契约保持不变。

当前 G0.5 只有 Qwen3.5-2B 模型配置（`configs/model/g05.yaml`）。`MixtureQwen35`、`Qwen3_5VisionModel`、`G05ModelQwen35` 与 `G05PolicyQwen35` 已经按配置维度装配，但缺少 0.8B 的配置入口，导致训练/评测无法选择 Qwen3.5-0.8B 骨干；HF 别名表也只覆盖 2B 仓库。需要在不复制模型代码的前提下补齐 0.8B 配置、权重路径解析与验证。

## What Changes

- 新增 `configs/model/g05_qwen35_0_8b.yaml`：通过 Hydra `defaults: [g05, _self_]` 继承既有 2B 配置，只覆盖 0.8B 有差异的字段：
  - VLM：`hidden_size=1024`、`intermediate_size=3584`（24 层、8 头、2 KV 头、head_dim 256 与 2B 相同）。
  - Vision：`depth=12`、`hidden_size=768`、`num_heads=12`、`intermediate_size=3072`、`out_hidden_size=1024`。
  - `pretrained_ckpt: null`（不存在 0.8B 的 G05-base checkpoint），`pretrained_model_path` 指向 Qwen3.5-0.8B 权重目录。
  - 复用 Qwen3.5 共享 processor 路径与词表常量（248044 / 248320 / image token 248056）。
- 在 `src/g05/utils/hf.py` 注册 `Qwen/Qwen3.5-0.8B` 与 `Qwen/Qwen3.5-0.8B-Base` 两个仓库别名。
- 新增 `tests/test_qwen35_08b_backbone.py`：覆盖 0.8B 配置解析、默认 2B 配置回归、HF 别名解析、meta 设备下完整 0.8B 结构装配。
- 在 `configs/QUICK_START.md` / `configs/QUICK_START_zh.md` 记录如何选择 0.8B 骨干及权重路径覆盖方式。

## Capabilities

- `g05-model-backbones`：新增 Qwen3.5-0.8B 模型骨干配置能力。

## Impact

- 代码：`src/g05/utils/hf.py`、`configs/model/g05_qwen35_0_8b.yaml`。
- 测试：新增 `tests/test_qwen35_08b_backbone.py`；保持 `tests/test_serve_policy_dynamic_batching.py` 通过。
- 兼容性：不修改 `configs/model/g05.yaml`、`G05PolicyQwen35`、`G05ModelQwen35` 或 `MixtureQwen35` 的默认行为；不选择新配置时行为完全不变。
- 非目标：不新增 0.8B 训练任务配置、不调整 action expert 结构、不改变 processor/词表布局、不附带 0.8B checkpoint。
