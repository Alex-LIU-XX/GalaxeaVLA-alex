# g05-ar-grpo Specification

## Purpose

为 G05 AR 策略提供默认关闭的 LoRA-GRPO 强化学习能力：对同一观测组采样 G 条动作 token 序列，以固定世界模型奖励计算组内相对优势，并以带 KL 与 ratio clip 的 token 级目标更新 LoRA adapter；不启用时既有推理/训练默认行为不变。

## ADDED Requirements

### Requirement: 组相对优势与零方差过滤

当一组 G 个候选奖励进入 GRPO 计算时，系统 SHALL 对每个组做组内标准化 `A_i = (R_i - mean(R_g)) / (std(R_g) + eps)`；当某组标准差低于阈值时系统 SHALL 丢弃该组（优势置零且不计入 loss 统计）。

#### Scenario: 普通组标准化

- **WHEN** 一组奖励为 `[0, 1, 2, 3]`、eps 很小时
- **THEN** 优势均值约 0、标准差约 1，且顺序与奖励一致

#### Scenario: 零方差组被过滤

- **WHEN** 一组奖励完全相同（标准差低于阈值）
- **THEN** 该组 `valid=False` 且优势为 0，不产生 NaN

### Requirement: 带 KL 的 clipped GRPO 更新

系统 SHALL 用旧策略与当前策略逐 token logprob 计算 ratio，使用上下 `clip_ratio` 裁剪的优势目标，并对参考策略加入可配置 KL 惩罚（k3 或 k1）；padding 与停止符 token SHALL 被 mask 掉，不参与 loss。

#### Scenario: 初始 ratio 为 1

- **WHEN** 当前策略 logprob 等于旧策略 logprob
- **THEN** ratio 全为 1、clip 比例为 0，loss 由 `-advantage + kl_beta * KL` 给出

#### Scenario: mask 生效

- **WHEN** 部分 token 被标记为无效
- **THEN** 改变这些 token 的 logprob 不改变 loss 与梯度

### Requirement: LoRA adapter 零初始化与参考策略等价

系统 SHALL 用零初始化 B 矩阵的 LoRA 包装目标 Linear 层并冻结底座参数；启用时初始输出应等于底座输出，禁用 adapter 时的输出必须等于底座输出且只有 adapter 参数可训练。

#### Scenario: 初始零扰动与禁用等价

- **WHEN** 注入 LoRA 后立即前向，再在 adapter 禁用上下文前向
- **THEN** 两次输出均与原始线性层输出在浮点容差内一致，且底座参数 `requires_grad` 为 False

### Requirement: G05 AR token 采样、logprob 与本地 smoke 契约

系统 SHALL 通过独立入口加载 G05 AR 检查点，对 LIBERO 观测采样动作 token 并解码动作，计算世界模型奖励执行 GRPO 步，保存生效配置、逐步日志、LoRA adapter 与最终报告；不修改既有 `finetune.py`/`serve_policy.py`/AR 默认路径。

#### Scenario: 本地 GPU smoke 完成

- **WHEN** 在本地 RTX 4090 上运行 smoke 配置
- **THEN** 训练步数完成、日志包含有限 loss/KL/ratio/clip 统计、adapter 文件落盘且可回读，报告明确记录数据/参数/结果与仅链路验证的边界
