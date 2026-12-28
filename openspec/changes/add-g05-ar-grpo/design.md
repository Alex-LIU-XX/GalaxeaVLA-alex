# Design: add-g05-ar-grpo

## Context

- 既有 G05 AR 策略：`G05PolicyQwen35`（2.86B）+ `InputPreprocessor` + `DataProcessor`；`policy.prefill()`/`generate_action()` 负责推理，`store` 无 RL。
- 本地已有 AR-only 20k 检查点及 sidecar 配置；本地 4090 上 1 个 prompt 采样约 0.45 s，teacher-forced forward 约 0.06 s。
- vla-wm 有 task9 v3.3 世界模型 + 官方 V-JEPA 2-AC 编码器，可对 7D OSC 动作块预测过程分 delta。
- 观测来自 LIBERO-Goal task9（base order task 7 `turn on the stove`）的官方 init state，按 demo 动作推进到若干阶段状态，双相机 + state 供 G0.5 使用。

## Goals

- 不改动既有 G05 训练/推理默认路径；RL 代码以新模块组合复用 `setup`/`prefill`/`decode_ar`/processor。
- 用 LoRA 冻结底座（base 11.6 GB）以在单卡 4090 留出显存做组采样与反向；reference 通过关闭同一 adapter 输出得到，无需第二份权重。
- GRPO 数学可单测：组内标准化、零方差组过滤、ratio clip、KL（k3/k1）、token 级损失聚合。
- 本地 GPU 端到端：真实 G05 AR 模型 + LIBERO 观测 + WM reward，采样 G=4、8 步训练，产物可复现、报告明确只验证链路与优化信号，不声称闭环成功率提升。

## Decisions

- **LoRA 原生实现**：`LoRALinear` 包装 `nn.Linear`，B 零初始化保证初始前向与控制组等价；只训练 adapter 参数。禁用上下文使当前模型瞬间回到参考策略（reference logprob），避免额外权重副本。
- **logprob 计算**：采样用与 `ARHelper._infer_batched` 相同的 KV-cache decode 循环并记录 token；训练/old/ref 的逐 token logprob 统一用 teacher-forcing 前向（prompt + action tokens 一次 `vlm_prefill`）计算，保证同实现、ratio 初始为 1；采样与 teacher-forcing 的数值差异仅作为诊断记录。只对有效动作 token（排除 `|`/EOS 停止符与 padding）计 loss。
- **奖励**：固定 task9 v3.3 世界模型（`ACValuePredictorV31` + 官方 VJEPA encoder）；对每个候选 chunk 取前 `L_e=10` 步 LIBERO 7D 原始动作，`R = p(ẑ_{t+L}) − p(z_t)`；组内标准化得优势，零方差组丢弃。奖励模型不参与梯度。
- **安全/契约**：RL 入口独立；不修改现有 `G05Policy`/`ARHelper`/`finetune.py` 默认行为；无 `--config`/未启用时既有命令不变。
- **配置/存储**：YAML 唯一真源，CLI 仅允许 debug override 并在生效快照记录来源；smoke 产物写 `/mnt/shared/smoke/GalaxeaVLA__g05_ar_grpo__<timestamp>/`，兼容 `docs/storage.md`。
- **测试分层**：CPU 单测（GRPO 数学 + LoRA 零初始化/冻结/禁用等价）→ 真实模型短链路 smoke（模型加载、采样、teacher-forcing logprob 对齐、reward、一次前反向与参数更新、adapter 保存与加载）。

## Risks

- 采样/teacher-forcing 的 bf16 与 mask 路径存在数值差异 → 统一用 teacher-forcing 计算 old/current/ref，并记录诊断。
- Liberty 观测仅来自单个 task9 init state 的 4 个阶段状态，样本少 → 只作为本地链路测试，不当作泛化结论。
- WM reward 可能与真实任务成功不一致 → 报告明确边界，不宣称闭环成功率。
- 单卡显存：LoRA + 冻结底座 + 梯度检查点，batch=G=4，必要时降 prompt/group；监控峰值显存。

## Extension Map / Contract Preservation / Rollback

- Extension point: 新模块只读/调用现有 `G05Policy.prefill/decode_ar`、processor、`load_config_from_run_dir`/`setup`；不修改其签名/默认值。
- 新增能力全部通过新 CLI 显式调用；旧训练/推理入口文件不改，所以默认行为保持不变。
- 回滚：删除 `src/g05/rl/`、`scripts/grpo_g05_ar.py`、配置/启动器/测试/OpenSpec change 即可；smoke 产物独立在 smoke 目录，可单独清理。


## Non-Goals

- 不重写/替换既有 SFT 训练入口、推理服务或 G05Policy/ARHelper 默认行为。
- 不做多卡 FSDP、不训练完整 10K/100K GRPO、不宣称 E5 成功率提升。
- 不实现 PPO critic、不修改世界模型/不训练新奖励头。
- 不训练或评估 Object/LIBERO-Plus 的分布外策略泛化；本次本地 smoke 仅覆盖 task9 固定提示集。
