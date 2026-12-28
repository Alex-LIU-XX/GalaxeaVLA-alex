# Proposal: add-g05-ar-grpo

## Why

**Goal:** 在 G05 AR 策略上新增默认关闭的 LoRA-GRPO 强化学习入口：可在本地 GPU 用 LIBERO 观测 + 固定世界模型奖励采样 G 组动作 token、计算组相对优势与带 KL 的 clipped 更新，并保存 adapter 与本地测试报告；未启用 RL 时既有训练/推理/默认行为不变。

G0.5 的自回归动作流拥有精确 token log-probability，但目前仓库只有 SFT 微调与推理服务，缺少基于似然的强化学习代码；vla-wm 已有 task9 v3.3 世界模型进度打分器，可作为固定奖励模型。用户要求完成 G0.5 AR GRPO 开发并在本地 4090 GPU 完成测试。本 change 直接按用户指令推进（无需再等一轮确认），但保留默认关闭/不修改旧入口的契约。

## What Changes

- 新增 `src/g05/rl/`：LoRA 注入/保存、GRPO 组相对优势与 clipped/KL loss、G05 AR token 采样与 teacher-forcing logprob、LIBERO prompt 观测采集、固定世界模型奖励。
- 新增 `scripts/grpo_g05_ar.py` CLI 与 `configs/grpo/libero_g05_ar_lora_grpo_smoke_4090.yaml`、`scripts/run/grpo_g05_ar.sh` 启动器（YAML 唯一真源、DRY_RUN/SMOKE、run 产物与最终报告）。
- 新增 CPU 单元测试 `tests/test_g05_ar_grpo.py`；在本地 RTX 4090 上跑真实 G05 AR 检查点 + LIBERO 观测 + task9 v3.3 WM 奖励的短 GRPO smoke，落盘 adapter、日志、生效配置与报告。
- 不修改 `G05Policy`/`G05Model`/`ARHelper`/`finetune.py`/`serve_policy.py` 的既有默认路径；所有 RL 逻辑在新模块中组合调用现有接口。

## Capabilities

### New Capabilities

- `g05-ar-grpo`: 默认关闭的 LoRA-GRPO 训练入口与产物契约，包括组相对优势、clipped/KL 更新、旧行为保持与本地测试边界。

### Modified Capabilities

（无。既有 `g05-policy-inference`、`g05-model-backbones` 的默认行为保持不变。）

## Impact

- 新增文件：`src/g05/rl/*`、`scripts/grpo_g05_ar.py`、`configs/grpo/libero_g05_ar_lora_grpo_smoke_4090.yaml`、`scripts/run/grpo_g05_ar.sh`、`tests/test_g05_ar_grpo.py`、本地 smoke 产物（位于 `/mnt/shared/smoke/`）。
- 依赖复用已有 `.venv`（torch 2.7.1、transformers 4.57.1、peft 可用但本实现用轻量原生 LoRA；无新增依赖）。
- 非目标：不做全量 E5 成功率提升证明、不改 G0.5 主干权重、不替换既有 SFT/推理入口、不做多卡 FSDP。
