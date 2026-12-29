# Tasks: G0.5 base LoRA-GRPO 10k + GPU optimization

- [x] 1.1 新增 base AR-only 任务配置（bf16 + 约束语法）与 base 10k RL 配置（验证：2 步 debug 成功、action_lengths 恒为 18、模型可加载）
- [x] 1.2 实现约束语法采样/teacher-forced logprob/训练 loss_mask，并接入 G05Policy 闭环 greedy 语法（验证：5 步训练 loss 有限、闭环 1 trial 成功、adapter 374 keys finite）
- [x] 1.3 增加分阶段计时/可选 profiler trace 与优化开关（bf16/gc freeze/缓存），完成 baseline vs optimized GPU 采样与 25 步稳态对比（验证：step 1.525→0.82s、util P90 +9.8pp）
- [x] 1.4 完成 200 步 base 稳定性测试与 10,000 步 base LoRA-GRPO 训练，保存 final/best adapter 与 9 节最终报告（验证：10000/10000 步、KL 有界、adapter 回读、check_final_report 通过）
- [x] 2.1 held-out init states 20–39 完成 base vs RL final/best 闭环评测（验证：3 个 closed_loop_summary.json 含逐 trial 成功/步数）
- [x] 3.1 输出 GPU 优化报告（train-perf-tuning 10 节模板）与 base 训练/闭环报告，更新 docs 索引（验证：报告/图/索引存在、链接有效）
- [x] 3.2 回归测试与 OpenSpec verify 通过（验证：pytest 通过、check_change --stage verify 返回 0）
