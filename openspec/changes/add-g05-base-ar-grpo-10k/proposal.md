# Proposal: G0.5 base 世界模型 LoRA-GRPO 10k + GPU 利用率优化 + 闭环评测

## Why
用户要求使用未微调的 G0.5 base 从世界模型奖励学习 task9，并提高训练 GPU 利用率。之前 10k 训练使用 AR20k 权重且步时偏高（base fp32 + 无约束 36–39 token 采样约 1.88 s/step，GPU mean util ~51%），需要把 base 训练跑通、加速并验证闭环效果。

## What Changes
- 新增 base AR-only LIBERO 任务配置 `configs/task/libero_g05_base_ar_rl_bf16.yaml`：`model_weights_to_bf16: true`、27D b1k 分组布局、predict_cot=false、`ar.constrain_action_keys: [right_control]`。
- 新增 base RL 配置 `configs/grpo/libero_g05_base_ar_lora_grpo_task9_10k_4090.yaml`：10,000 步、G=8、16 训练/4 验证提示、lr 5e-5 cosine、adaptive KL target 0.05、LoRA rank16/alpha32、约束动作空间、cache prompt embeddings、reuse current as old、disable VLM checkpointing、gc freeze。
- 约束动作语法：`build_action_grammar` + 固定 marker/codebook 采样与 teacher-forced logprob（只训练 right_control 16 code tokens，固定 2 个 marker 位置 logprob=0 且 loss_mask 排除）；`G05Policy.generate_action` 支持同一语法的 greedy 推理，保证闭环恢复一致。
- 性能观测：trainer 增加分阶段计时（prefill/sample/decode/wm/tf/backward/opt）与可选 torch profiler trace；按 gpu-profiling / train-perf-tuning 做基线、单变量和稳态 GPU 采样对比，输出优化报告。
- 训练后跑 held-out init states 20–39 的 base vs RL final/best 闭环对比，并输出 base 训练/闭环报告。

## Capabilities
- `g05-base-ar-grpo-10k`: base policy RL training, constrained action-space decoding, bf16 fast path, GPU profiling/optimization evidence, closed-loop evaluation.

## Impact
- Adds new task/RL configs, constrained grammar helpers, profiling hooks, and reports; existing AR20k/other task configs default to unconstrained/fp32 paths unchanged.
- Base task config opts into bf16 + constrained grammar; rollback = remove those two keys (scripts/trainer fall back to prior paths).
