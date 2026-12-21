# Design: add-qwen35-08b-backbone

## Context

G05 的模型结构由 Hydra `configs/model/g05.yaml` 驱动：`G05PolicyQwen35` 固定词表/processor/动作 token 偏移，`G05ModelQwen35`、`MixtureQwen35` 与 `Qwen3_5VisionModel` 的所有层数、隐藏维度、头数均从配置读取。仓库目前只有 2B 配置。Qwen3.5-0.8B 与 2B 共享词表、special token、MRoPE 与混合注意力层型；差异只有 VLM 的 `hidden_size`/`intermediate_size` 与 Vision 的 `depth`/`hidden_size`/`num_heads`/`intermediate_size`/`out_hidden_size`。因此本功能是**配置级扩展**，不应新增模型子类或复制前向代码。

## Goals / Non-Goals

- Goals：用新模型配置选择 Qwen3.5-0.8B 骨干；默认 2B 配置零变化；可加载 Qwen3.5-0.8B 权重；提供自动化测试与文档。
- Non-Goals（非目标）：不新增训练任务 YAML、不调整 action expert 结构、不修改 processor/tokenizer、不新增 G05-base-0.8B checkpoint、不修改现有模型类默认行为。

## Decisions

- **继承而非复制**：`g05_qwen35_0_8b.yaml` 使用 Hydra `defaults: [g05, _self_]`，只覆盖差异字段。复用 `G05PolicyQwen35` / `G05ModelQwen35` / `MixtureQwen35` / `Qwen3_5VisionModel` 的既有契约，不新增模型类；这符合“扩展既有配置契约、默认值等于旧行为”的继承纪律。
- **processor 复用共享 Qwen3.5 base processor**：Qwen3.5 各尺寸使用同一词表与 special token 布局；`checkpoints/qwen3_5_2b_base_processor` 的 `eos=<|endoftext|>` 与 2B 配置和 `model_arch.eos_token_id=248044` 对齐，避免误用 instruct tokenizer 的 `<|im_end|>` 导致停止符不一致。若用户需要独立 0.8B base processor，可通过 `model.model_arch.hf_processor_path` 覆盖。
- **动作专家保持不变**：0.8B VLM `hidden_size=1024` 恰好等于现有 action expert 的 `hidden_size=1024`，跨注意力条件无需投影；保留 24 层/4096 动作头容量，只将骨干缩小，符合“新增骨干、保持动作头契约”。
- **权重初始化**：不存在 0.8B 的 G05 checkpoint，因此将继承的 `pretrained_ckpt` 置为 `null`，通过 `model_arch.pretrained_model_path` 从 Qwen3.5-0.8B 权重加载视觉与 VLM（action expert 仍随机初始化），复用 `G05ModelQwen35.from_pretrained` 的现有 key 映射。
- **HF 别名解析复用**：在 `src/g05/utils/hf.py` 的 `_MODEL_REPO_ALIASES` 注册 0.8B/0.8B-Base 别名，复用 `resolve_hf_model_path`，不改解析逻辑。

## Risks / Trade-offs

- 本地 `pretrained_model_path` 若写成机器绝对路径会影响可移植性；缓解：配置注释写明可用 `model.model_arch.pretrained_model_path=...` 或 HF repo id 覆盖，文档记录同一命令。
- 0.8B 与 2B 只差配置维度，若未来 0.8B 权重 key 布局变化（例如 untied lm_head），现有 `_load_pretrained_weights` 可能需要扩展；本次测试覆盖 meta 装配与配置，实际权重加载另做手工 smoke 验证并在交付报告记录。
- 复用 2B processor 名称可能让人误解为只支持 2B；缓解：注释与文档说明 Qwen3.5 词表跨尺寸共享，且 `hf_processor_path` 可覆盖。
- 0.8B 视觉 12 层、VLM 24 层，显存与 FLOPs 低于 2B；不改变 `position_ids_type`、`attn_implementation` 等既有默认值。

## Compatibility / Migration

- 兼容策略：新增配置与别名，不改默认值；不传 `model=g05_qwen35_0_8b` 时所有配置与行为与旧版本一致。
- 迁移步骤：现有 2B 用户无需迁移；需要使用 0.8B 时在命令或 task 配置中选择 `model=g05_qwen35_0_8b` 并准备 Qwen3.5-0.8B 权重目录。
- 开关生命周期：本功能不是运行时 feature flag，而是配置选择；无默认关闭的兼容分支需要清理，旧 2B 配置长期保留。

## Increment Boundaries（增量边界）

1. 锁旧行为：补默认 2B 配置解析测试与 HF 2B 别名回归测试。
2. 新增实现（配置级）：新增 `g05_qwen35_0_8b.yaml` 与 HF 0.8B 别名；补配置解析与 meta 装配测试。
3. 验证与文档：运行目标测试与完整 pytest；更新 QUICK_START 文档说明选择方式。

## Rollback（回滚）

- 关闭开关：不选择 `model=g05_qwen35_0_8b` 即回到旧 2B 配置；删除新配置文件或 revert 本 change 的提交即可完全移除。
- 回退增量：配置与别名改动独立，可整组 `git revert`；默认 2B 配置未被修改，无需数据迁移。
- 兼容兜底：旧 `g05.yaml`、`G05PolicyQwen35`、`G05ModelQwen35` 全部保留。

## 风险

见上节 Risks / Trade-offs；核心风险是外部 0.8B checkpoint 路径与权重 key 布局，测试中以 meta 装配与配置解析覆盖，权重加载另行 smoke 验证。
