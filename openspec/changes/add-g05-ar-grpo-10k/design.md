# Design: G0.5 AR LoRA-GRPO 10k + closed-loop eval

## Training Contract
- `configs/grpo/libero_g05_ar_lora_grpo_task9_10k_4090.yaml` 为唯一真源：10,000 steps、G=8、1 prompt/step、LoRA rank16/alpha32、lr 1e-5（cosine min 0.1）、adaptive KL target 0.05、save_every 2000、eval_every 1000。
- 奖励与上一阶段一致：冻结 task9 v3.3 best@23k（VJEPA 2-AC encoder + ACValuePredictorV31），候选 chunk 前 10 步 7D OSC action，`R = p1 - p0`；同组标准化；零方差组忽略。
- 一次采样组只做一次 optimizer step：`old_logp = current_logp.detach()` 是精确的 on-policy old logprob，ratio=1；clip 分支由 CPU 单测与未来多 epoch 支持覆盖。

## Fast Path Contract
- 仅 VLM 层含 LoRA；视觉塔、输入 token embed、proprio、input scatter 均冻结。`build_prompt_cache` 一次性计算每个提示的 `[1,P,2048]` frozen embedding；训练 10k 步复用，不再重跑图像编码。
- `prefill_group_cached` 用缓存 embedding 复制 G 行做 VLM prompt prefill；`teacher_forced_logprobs_cached` 拼接缓存 prompt embedding 与 action token embedding，梯度仍穿过所有 VLM LoRA 层。
- 数值约束：cached G=1 teacher-forced logprob 与原路径 diff=0.0；cached batch greedy 与原 batch1 greedy 一致；batch>1 的 bf16 kernel 数值差通过同口径 old/current/ref（均走 cached 路径）保持一致，并在日志记录 `sampling_vs_tf_logp_mae`。
- 注意：Qwen3.5 VLM prefill 对 batch size 存在小幅 bf16 数值差（greedy 相同）；RL 训练内部自洽，闭环评测用标准 serving（batch 由 server 决定）。

## Stability Contract
- 初始 5e-5 lr、固定 beta 0.02 在 75 步 KL >2 后中止并保留为负结果。
- 自适应 KL：每步根据 k3 KL 与 target=0.05 比较，按 gain=1.5 增/减 beta，clamp [0.05, 5.0]；每步日志记录 `kl_beta`。
- 训练 200 步稳定性验证通过（KL 稳定在 0.03–0.075；固定验证 WM reward 0.1122→0.1156），再启动 10k。

## Closed-loop Contract
- `scripts/serve_g05_lora_policy.py`：加载 G0.5 AR 底座 + 可选 adapter（从 metadata 读取 rank/alpha/targets），复用 `scripts/serve_policy_batched.py` 的 chunk 协议与动态 batching。
- `scripts/eval_g05_closed_loop.py`：启动 server，调用 `experiments/libero/eval_libero_parallel.py --init_state_start 20 --num_trials 20 --task_id 7 --task_suite_name libero_goal`，写 `closed_loop_summary.json` 与逐 trial 成功/步数。
- 评测协议：action_steps=10、warmup=10、max_steps=300、env_resolution=256、num_parallel=8；同一 held-out init states 20–39 对 base 与 RL adapter 各跑一次。

## Verification
- CPU 单测回归（含 GRPO/LoRA 9 项 + 既有 23 项）。
- cached 路径 GPU 等价/速度冒烟；4 步 10k 配置 debug 冒烟（1.06s/step，25.4GB）；200 步稳定性测试。
- 10k 训练：valid=1/1、KL 有界、周期验证历史、adapter 保存回读校验、9 节最终报告校验。
- 闭环：baseline 1 trial + debug adapter 1 trial 冒烟；最终 base vs RL held-out 20 trials 闭环结果与逐 trial 记录。

## Compatibility & Rollback
- Default `optimization.cache_prompt_embeds=false`, `reuse_current_as_old=false`, `adaptive_kl=false` preserve previous code paths; the 10k YAML opts in explicitly.
- `eval_libero_parallel.py` new `--init_state_start` defaults to 0 and `trials` is an additive JSON field, so prior evaluation behavior stays compatible.
- Rollback: delete the new 10k YAML/scripts and revert the additive trainer/mask changes; trained adapters are standalone files and can be ignored by base serving.

## Risks & Trade-offs
- Fixed task9 world-model reward can diverge from closed-loop success (reward hacking / distribution shift); held-out init-state closed-loop success and steps are the arbiter.
- Cached prompt embedding assumes vision/text/proprio remain frozen (true for LoRA-only VLM training); changing LoRA targets to vision would invalidate the cache.
- Training uses one on-policy update per rollout group (ratio=1); clip-ratio behavior is only exercised in multi-epoch/offline reuse and CPU unit tests.
- Batch>1 bf16 kernels differ slightly from batch1 (greedy identical); closed-loop evaluation uses serving batch behavior, so small train/serve numerical gap remains a risk.

## Non-Goals
- No multi-GPU/FSDP, multi-seed study, full LIBERO 2,000-episode evaluation, cross-task transfer/forgetting study, or pixel decoder training.
- No change to existing SFT/serving default paths.
