# Proposal: G0.5 AR LoRA-GRPO 10k 训练与闭环推理测试

## Why
上一阶段只完成了 8 步 smoke 与 200 步稳定性测试。需要用 task9 v3.3 best@23k 世界模型奖励对 G0.5 AR 20k 策略做真正的 10k LoRA 强化学习，并以 held-out init states 的 LIBERO 闭环成功率/步数验证是否提升，而不是只停在固定提示 WM 打分。

## What Changes
- 训练定义：每个 optimizer step 取 1 个 task9 训练提示，采样 **G=8 条 32 步 AR 动作轨迹 chunk**，世界模型用前 L_e=10 步可执行 OSC 动作打分（`p(ẑ_10) - p(z_0)`），组内标准化优势 + clipped GRPO + k3 KL。
- 数据：训练提示来自 init states 0–3 的 demo 回放阶段 [10,25,40,55]（16 个）；验证提示来自 init state 4（4 个）；闭环评测用未见 init states 20–39（20 trials）。
- 稳定性：lr=1e-5 + cosine，自适应 KL 目标 0.05（beta 0.05–5.0），每 1000 步验证并保存 `lora_best.pt`。
- 性能：缓存冻结视觉/文本/proprio 的 prompt embedding，采样与 teacher-forced logprob 复用；单次 on-policy 更新 `old_logp = detach(current_logp)`；关闭 VLM 梯度 checkpointing。要求与原 batch1 路径数值一致（greedy 校验）并记录差异。
- 闭环：新增 LoRA-aware WebSocket policy server 与闭环评测 wrapper（10 步 chunk、10 步 warmup、LIBERO-Goal task9），对比 base AR20k / RL final / RL best，并输出逐 trial 成功与步数。
- 产物：10k 配置、训练运行目录、闭环结果目录、曲线图、报告与 README 索引。

## Non-Goals
- 不做多卡 / 多 seed / 全量 LIBERO 2,000 集或跨任务泛化实验。
- 不训练像素 decoder，也不声称世界模型奖励等同于真实环境成功。
- 不改变既有 SFT / 服务默认入口行为；新逻辑仍隔离在 RL 模块与脚本中。

## Capabilities
- New capability `g05-ar-grpo-10k`: G=8 trajectory-candidate GRPO training, cached prompt fast path, adaptive KL stability, periodic validation/best adapter, LoRA-aware closed-loop evaluation.

## Impact
- Adds a new training YAML, RL fast-path helpers, adaptive-KL options, LoRA policy server, closed-loop eval wrapper, and report figures/docs.
- Existing SFT/serving defaults and non-RL configs are unchanged; only new scripts/configs and explicit `optimization.*` / `grpo.adaptive_kl` options are added.
