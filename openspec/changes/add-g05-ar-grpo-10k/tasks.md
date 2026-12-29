# Tasks: G0.5 AR LoRA-GRPO 10k + closed-loop

## 1. Fast path & trainer
- [x] 1.1 实现缓存 prompt embedding + cached prefill/teacher-forced logprob，并在 GPU 校验与原路径等价、测速（验证：G=1 TF maxdiff=0、greedy 匹配 batch1、记录 prefill/TF 耗时）
- [x] 1.2 扩展 trainer：多 init 提示集、独立验证提示、G=8、单次 on-policy old=detach(current)、自适应 KL、cosine lr、周期验证与 best adapter、通用最终报告（验证：4 步 debug 运行成功、报告结构校验通过）
- [x] 1.3 新增 10k YAML；4 步 debug 冒烟通过（验证：step≈1.1s、显存<30GB、adapter 回读 374 keys finite、check_final_report 通过）
- [x] 1.4 先做 200 步稳定性测试（KL 有界），再完成 10,000 步训练并保存 adapter/best/报告（验证：200 步 KL 在目标附近；10k 完成 10000/10000 步、KL 有界、summary/检查点/报告存在）

## 2. Closed-loop eval
- [x] 2.1 新增 LoRA-aware policy server、闭环 wrapper，并给 eval_libero_parallel 增加 init_state_start 与逐 trial 步数记录（验证：1 trial base 与 debug adapter 各跑通并产生 closed_loop_summary.json）
- [x] 2.2 base 与 RL 1 trial 冒烟通过（验证：success=1、infer_calls≈8、server 日志加载 adapter）
- [x] 2.3 held-out init states 20–39（20 trials）完成 base / RL final（/ RL best）闭环评测（验证：closed_loop_summary.json 成功/步数/trials 完整）

## 3. Reporting
- [x] 3.1 生成训练曲线、闭环对比图、10k 实验报告，更新 README/docs 索引（验证：图/报告存在、索引链接有效）
- [x] 3.2 回归测试通过；OpenSpec check_change --stage verify 通过（验证：pytest 通过、check_change 返回 0）
