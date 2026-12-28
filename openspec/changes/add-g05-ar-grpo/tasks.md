# Tasks

## 1. 基线：锁定旧行为

- [x] 1.1 运行现有测试并记录基线：`.venv/bin/python -m pytest -q tests/test_qwen35_08b_backbone.py tests/test_serve_policy_dynamic_batching.py tests/test_latent_future_tokens.py`（实际 23 passed）
- [x] 1.2 确认现有训练/推理入口文件不修改（`finetune.py`/`serve_policy.py`/`g05_policy.py`/`ar_helper.py`），新代码隔离在 `src/g05/rl/` 与 `scripts/grpo_g05_ar.py`

## 2. 扩展点与纯逻辑（CPU 单测先过）

- [x] 2.1 实现 `src/g05/rl/grpo.py`（组内优势/过滤、token 级 GRPO clipped+KL loss、诊断 stats），写 `tests/test_g05_ar_grpo.py` 并运行通过
- [x] 2.2 实现 `src/g05/rl/lora.py`（零初始化 LoRA、冻结底座、adapter 保存/加载、禁用等价），测试覆盖零初始化输出等价、只训练 LoRA、禁用输出等于 base

## 3. G05 AR 采样/logprob 与奖励

- [x] 3.1 实现 `src/g05/rl/ar_policy.py`：prompt 预处理、批量 prefill、带 logprob 的 AR 采样、teacher-forced logprob、decode/postprocess/7D action 转换；本地 GPU 探针校验形状与 logprob 一致性
- [x] 3.2 实现 `src/g05/rl/prompts.py`：LIBERO task9 观测采集（双相机 + state + gripper command）
- [x] 3.3 实现 `src/g05/rl/wm_reward.py`：加载 task9 v3.3 WM + VJEPA，返回候选动作的进度 delta 奖励

## 4. 训练入口、配置与本地 GPU 测试

- [x] 4.1 实现 `scripts/grpo_g05_ar.py` + `configs/grpo/libero_g05_ar_lora_grpo_smoke_4090.yaml` + `scripts/run/grpo_g05_ar.sh`（DRY_RUN 校验、effective config、日志、adapter、固定最终报告）
- [x] 4.2 运行 CPU 单元测试与既有测试回归全部通过
- [x] 4.3 在本地 RTX 4090 上（tmux）运行真实 G05 AR + LIBERO + WM reward 短 GRPO smoke：step 增长、reward 组方差、KL/ratio/clip 有限、adapter 落盘并加载验证，输出报告与证据
- [x] 4.4 生成 `docs/` 报告并按 report-spec 更新索引；运行 storage 校验/记录边界

## 5. 交付

- [x] 5.1 OpenSpec `check_change.py --no-openspec --stage verify` 通过；汇总本地 GPU 测试结果、限制与回滚方式
