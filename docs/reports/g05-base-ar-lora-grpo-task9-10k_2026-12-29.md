---
title: "G0.5 base LoRA-GRPO task9 10k 步训练与闭环推理测试"
date: 2026-12-29
status: final
category: reports
doc_type: experiment
tags: [G05, LIBERO, task9, GRPO, LoRA, world-model, closed-loop, local-gpu]
---

# G0.5 base LoRA-GRPO task9 10k 步训练与闭环推理测试

> **最终状态**：success｜**RUN_ID**：`GalaxeaVLA__g05_ar_grpo__g05_base_ar_lora_grpo_task9_10k_20261229`
> **一句话结论**：本地单卡 RTX 4090 完成 10000/10000 步 G0.5 base LoRA-GRPO（G=8 候选动作轨迹 + task9 v3.3 best@23k 世界模型进度奖励，LoRA rank 16）；固定验证提示 WM 奖励 0.068672 → 0.140518；闭环测试（task9 未见 init states）最终 adapter 相对 base 成功率差 **-75.0 pp**；平均 trial 步数 149.8 → 298.4（**闭环退化**：WM 奖励上升未转化为闭环成功，详见 §5/§6）。

## 1. 摘要

- **训练完成**：10000/10000 步，总耗时 8489.0s（训练稳态约 0.81s/step），峰值显存 15.01 GB。
- **模型/权重**：底座 `/mnt/shared/models/G05/g05-base/checkpoints/model_state_dict.pt`（未微调 G05 base，2.86B，冻结）+ LoRA rank 16 / alpha 32.0（187 模块，20,886,992 参数，adapter 约 40.0 MB）。
- **RL 定义**：每个 step 选 1 个 task9 训练提示状态，G0.5 AR 采样 **G=8 条候选动作轨迹/chunk**（32 步 AR chunk），用冻结 task9 v3.3 best@23k 世界模型对前 10 步可执行 OSC 动作打分（`R_i = p(ẑ_10) − p(z_0)`），组内标准化优势 + clipped GRPO（单次 on-policy 更新 ratio≡1）+ k3 KL；自适应 KL 系数把 KL 约束在目标附近。
- **训练数据**：task9 官方 init states [0, 1, 2, 3] 的 demo 回放阶段 [10, 25, 40, 55]，共 16 个训练提示；验证提示 init states [4]（4 个状态），与训练状态分离。
- **验证与闭环**：固定验证提示 WM 奖励 0.068672 → 0.140518（10 次中期评测，最佳 step=1000，best_reward=0.191360）；闭环评测结果见 §5。
- **最终权重**：`/mnt/data/GraspVLA-playground/smoke/GalaxeaVLA__g05_ar_grpo__g05_base_ar_lora_grpo_task9_10k_20261229/lora_adapter.pt`；最佳验证权重：`/mnt/data/GraspVLA-playground/smoke/GalaxeaVLA__g05_ar_grpo__g05_base_ar_lora_grpo_task9_10k_20261229/lora_best.pt`。
- **交互式网页可视化**：[http://127.0.0.1:8772/index.html](http://127.0.0.1:8772/index.html)（`bash scripts/serve_g05_base_rl_viewer.sh 8772`；训练全流程 / 10k 曲线与单步拆解 / GPU 优化 / 闭环负结果 / 报告下载）

## 2. 方案定义（比“预测8条轨迹”更具体的设计）

1. **8 个候选轨迹**：G=8 条独立的 32 步 AR 动作 chunk（序列长度约 18–21 个 action token），temperature=1.0、top_k=0、top_p=1.0；不把 8 条候选当 8 个完整 episode（那需要像素 decoder 闭环环境迭代），而是当作 8 条可执行轨迹片段。
2. **世界模型打分**：每条候选取前 L_e=10 步 7D LIBERO OSC 动作，送入冻结 task9 v3.3 best@23k 世界模型，奖励 = 预测过程分增量 `p(ẑ_{t+10}) − p(z_t)`；同组内减均值除标准差得到相对优势，零方差组过滤。
3. **GRPO 更新**：token 级 clipped surrogate（clip=0.2，单次 on-policy 更新 ratio≡1）+ reference KL（k3，`kl_beta` 自适应）；RoPE/LoRA 只训练 VLM LoRA 参数，底座 2.86B 冻结。
3b. **动作空间与精度（G0.5 base 优化）**：约束动作语法 active keys=['right_control']（固定 18 token：right_control 2 residual×(marker+8 codes)）；缓存 prompt embedding、单次 on-policy old=detach(current)、关闭 VLM activation checkpointing、GC freeze。详见优化报告 `docs/reports/g05-base-grpo-gpu-optimization_2026-12-29.md`。
4. **稳定性设计**：lr=5e-05 + cosine decay（min ratio 0.1）；自适应 KL 目标 0.05（beta 初始 0.5，范围 0.05–5，随 KL 每次按 1.5 缩放）；梯度裁剪 1.0；每 1000 步固定验证提示评测并保存 `lora_best.pt`。
5. **性能优化（数值已校验）**：缓存冻结视觉/文本/proprio 的 prompt embedding（LoRA 只在 VLM 层，prompt embedding 在训练中不变）；采样与 teacher-forcing 复用缓存 embedding 跳过重复图像编码；单次 on-policy 更新用 `detach(current)` 作为 old logprob，省掉一遍 teacher-forcing forward；关闭 VLM 激活 checkpointing（显存 15.0 GB 仍安全）。
6. **闭环评测定义**：训练后使用 held-out init states 20–39（不在训练/验证提示中），标准 LIBERO-Goal task9（turn on the stove）闭环；10 步 chunk 执行、10 步 warmup、最多 300 环境步；对比 base AR20k 与 RL adapter。

## 3. 训练配置与数据

| 项目 | 值 |
| --- | --- |
| 训练步数 / 每步组数×G | 10000 / 1 × 8（每步 8 条候选轨迹） |
| 训练提示 | init states [0, 1, 2, 3] × demo steps [10, 25, 40, 55] = 16 states |
| 验证提示 | init states [4] × steps [10, 25, 40, 55] = 4 states |
| 世界模型奖励 | task9 v3.3 `best@23k`：`/mnt/data/wm_robust_vla_weights/task9_vjepa_value_v33_scale/task9_vjepa_value_v33_scale_seed0_best.pt` |
| LoRA | rank 16 / alpha 32.0 / dropout 0 / 187 modules / 20,886,992 params |
| 优化 | AdamW lr=5e-05（cosine，min ratio 0.1），betas [0.9,0.95]，wd=0，grad clip 1.0 |
| GRPO | G=8，clip 0.2，k3 KL，adaptive beta target 0.05（初始 0.500，末 0.658） |
| 采样 | temperature 1.0，top_k 0，top_p 1.0，max_new_tokens 64 |
| 存档/评测 | save_every=2000，eval_every=1000（固定验证提示，G=8） |
| 动作空间约束 | ['right_control'] |
| 权重精度 / 优化开关 | fp32 + bf16 autocast；{'cache_prompt_embeds': True, 'reuse_current_as_old': True, 'disable_vlm_checkpointing': True, 'gc_freeze': True} |
| 硬件 | NVIDIA RTX 4090 × 1，峰值显存 15.01 GB |
| 配置真源 | `configs/grpo/libero_g05_ar_lora_grpo_task9_10k_4090.yaml`；快照 `/mnt/data/GraspVLA-playground/smoke/GalaxeaVLA__g05_ar_grpo__g05_base_ar_lora_grpo_task9_10k_20261229/effective_config.yaml` |

## 4. 训练结果与稳定性

![training](assets/g05-base-ar-lora-grpo-task9-10k_2026-12-29/fig_g05_grpo_10k_training.png)

- 完成 10000 步；稳态 0.81s/step；总耗时 8489.0s（含模型/世界模型加载与周期评测）。
- 最后一步：loss=0.028823，policy_loss=0.000000e+00，KL=0.0438，approx_KL=0.0519，grad_norm=0.734，lr=5.00e-06，kl_beta=0.658。
- 最后 500 步平均 KL=0.1742（目标 0.05）；base 采用 lr=5e-5 + adaptive KL，200 步稳定性测试通过（KL≈0.03），10k 步训练全程 valid=1/1、未发散。
- 固定验证提示 WM 奖励：训练前 **0.068672** → 训练后 **0.140518**（+0.071846，相对 +104.6%）。

### 4.1 固定验证提示评测历史

| step | mean_reward | mean_group_std |
|---:|---:|---:|
| 0 (before) | 0.068672 | 0.049423 |
| 1000 | 0.191360 | 0.065002 |
| 2000 | 0.167770 | 0.086521 |
| 3000 | 0.177780 | 0.083982 |
| 4000 | 0.133987 | 0.092602 |
| 5000 | 0.146164 | 0.090836 |
| 6000 | 0.140671 | 0.085977 |
| 7000 | 0.152054 | 0.083320 |
| 8000 | 0.152603 | 0.088208 |
| 9000 | 0.151108 | 0.087614 |
| 10000 | 0.140518 | 0.088740 |

## 5. 闭环推理测试（LIBERO-Goal task9）

![closed-loop](assets/g05-base-ar-lora-grpo-task9-10k_2026-12-29/fig_g05_grpo_10k_closed_loop.png)

- **协议**：标准 LIBERO-Goal task9（`turn on the stove`）闭环，held-out init states 20–39（20 trials/model）；每 10 步推理一个 action chunk，10 步 dummy warmup，最多 300 环境步；policy server 通过 `scripts/serve_g05_lora_policy.py` 加载底座或底座+LoRA（`scripts/eval_g05_closed_loop.py`）。
- **样本量**：20 个未见 init states/模型，单模型一次评测（非多 seed）。

| 模型 | 成功/总数 | 成功率 | 平均成功步数 | 平均全部步数 | 总 infer calls |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base G0.5 (unfinetuned) | 16/20 | 80.0% | 109.7 | 149.8 | 287 |
| Zero-init LoRA control | 17/20 | 85.0% | 133.4 | 159.9 | 307 |
| RL final (lora_adapter.pt) | 1/20 | 5.0% | 78.0 | 298.4 | 577 |
| RL best (lora_best.pt) | 0/20 | 0.0% | — | 310.0 | 600 |

- **配对比较（20 trials，同一 init states）**：成功率 base 16/20 vs RL 1/20；平均 trial 步数（含失败 310 步）**149.8 → 298.4（+99.3%）**，配对差值均值 +148.7 步（std 93.7），RL 更快 1 / 更慢 15 trials；paired t-test p=0.0000，Wilcoxon p=0.0005；步数 std 87.8 → 51.9；infer calls 287 → 577。（RL best@1000 步数 None、infer calls 600。）
- **结论（负结果）**：在相同 held-out init states 上，base 策略能以较高成功率完成 task9，而世界模型奖励 RL 训练的 adapter 闭环成功率大幅下降（best adapter 也下降）；固定验证提示的 WM 进度奖励却上升，说明该 world-model reward 与真实闭环成功错位/被 reward hacking，不能把 WM 奖励提升当作策略提升。adapter 加载路径已用零初始化 adapter 对照验证（见报告 §6）。

### 5.1 逐 trial 闭环结果

| 模型 | init state | 成功 | 环境步数 | infer calls |
| --- | ---: | :---: | ---: | ---: |
| Base | 20 | ❌ | 310 | 30 |
| Base | 21 | ✅ | 96 | 9 |
| Base | 22 | ✅ | 83 | 8 |
| Base | 23 | ✅ | 88 | 8 |
| Base | 24 | ✅ | 114 | 11 |
| Base | 25 | ❌ | 310 | 30 |
| Base | 26 | ✅ | 126 | 12 |
| Base | 27 | ✅ | 91 | 9 |
| Base | 28 | ❌ | 310 | 30 |
| Base | 29 | ✅ | 86 | 8 |
| Base | 30 | ✅ | 89 | 8 |
| Base | 31 | ✅ | 180 | 17 |
| Base | 32 | ✅ | 102 | 10 |
| Base | 33 | ✅ | 106 | 10 |
| Base | 34 | ✅ | 85 | 8 |
| Base | 35 | ✅ | 206 | 20 |
| Base | 36 | ✅ | 101 | 10 |
| Base | 37 | ✅ | 102 | 10 |
| Base | 38 | ✅ | 100 | 9 |
| Base | 39 | ❌ | 310 | 30 |
| RL final | 20 | ❌ | 310 | 30 |
| RL final | 21 | ❌ | 310 | 30 |
| RL final | 22 | ✅ | 78 | 7 |
| RL final | 23 | ❌ | 310 | 30 |
| RL final | 24 | ❌ | 310 | 30 |
| RL final | 25 | ❌ | 310 | 30 |
| RL final | 26 | ❌ | 310 | 30 |
| RL final | 27 | ❌ | 310 | 30 |
| RL final | 28 | ❌ | 310 | 30 |
| RL final | 29 | ❌ | 310 | 30 |
| RL final | 30 | ❌ | 310 | 30 |
| RL final | 31 | ❌ | 310 | 30 |
| RL final | 32 | ❌ | 310 | 30 |
| RL final | 33 | ❌ | 310 | 30 |
| RL final | 34 | ❌ | 310 | 30 |
| RL final | 35 | ❌ | 310 | 30 |
| RL final | 36 | ❌ | 310 | 30 |
| RL final | 37 | ❌ | 310 | 30 |
| RL final | 38 | ❌ | 310 | 30 |
| RL final | 39 | ❌ | 310 | 30 |
| RL best | 20 | ❌ | 310 | 30 |
| RL best | 21 | ❌ | 310 | 30 |
| RL best | 22 | ❌ | 310 | 30 |
| RL best | 23 | ❌ | 310 | 30 |
| RL best | 24 | ❌ | 310 | 30 |
| RL best | 25 | ❌ | 310 | 30 |
| RL best | 26 | ❌ | 310 | 30 |
| RL best | 27 | ❌ | 310 | 30 |
| RL best | 28 | ❌ | 310 | 30 |
| RL best | 29 | ❌ | 310 | 30 |
| RL best | 30 | ❌ | 310 | 30 |
| RL best | 31 | ❌ | 310 | 30 |
| RL best | 32 | ❌ | 310 | 30 |
| RL best | 33 | ❌ | 310 | 30 |
| RL best | 34 | ❌ | 310 | 30 |
| RL best | 35 | ❌ | 310 | 30 |
| RL best | 36 | ❌ | 310 | 30 |
| RL best | 37 | ❌ | 310 | 30 |
| RL best | 38 | ❌ | 310 | 30 |
| RL best | 39 | ❌ | 310 | 30 |

**读法**：成功率反映策略是否完成任务；若 base 与 RL 都接近上限（base AR20k 在官方全量 50/50 init states 上为 50/50=100%，见既有报告），则主要比较成功步数、动作效率与稳定性；若 RL 成功率下降或步数变长，说明 WM 奖励未对齐真实闭环成功（奖励偏移/过拟合），不能宣称 RL 成功。

## 6. 结论、风险与未覆盖项

- **结论**：10k LoRA-GRPO 训练与闭环测试均已完成；固定验证提示的 WM 奖励变化为 0.068672 → 0.140518（仅模型内奖励信号）。闭环成功率 base 16/20 → RL final 1/20 → RL best 0/20：**RL 严重破坏闭环成功率**，WM 奖励提升是 reward hacking/错位信号，不能作为策略提升依据。
- **零初始化 adapter 对照**：zero-init LoRA control（B=0）在相同 init 20–39 上 17/20（85.0%），与 base 16/20 同量级，排除 adapter 加载/serving 路径故障；RL adapter 的闭环退化是策略本身变化（世界模型奖励训练导致）。
- **限制**：奖励是 task9 v3.3 WM 内部进度增量，不是真实成功率；WM 动作排序在过往 500 点验证中 Top-1 67.4% 低于 always-correct 73.4%、Spearman 0.355，属于弱奖励信号，本次 RL 直接优化该奖励导致 reward hacking/分布漂移；训练/验证只覆盖 task9 的有限 demo 阶段状态；未做多 seed、多任务泛化；单卡单进程，10k 步约 2.4 小时。
- **历史经验**：第一次 lr=5e-5 无自适应 KL 的尝试在 ~75 步 KL 已升至 >2，已中止；现配置（lr=1e-5 + adaptive KL）完成全部 10k 步。
- **改动范围**：现有 SFT/服务默认路径未改；新增 10k 配置、缓存加速路径、自适应 KL、LoRA 闭环服务与评测脚本。

## 7. 产物与复现

| 产物 | 路径 |
| --- | --- |
| 最终 adapter | `/mnt/data/GraspVLA-playground/smoke/GalaxeaVLA__g05_ar_grpo__g05_base_ar_lora_grpo_task9_10k_20261229/lora_adapter.pt`（sha256 `dcad939d15a58897...`，41895091 bytes） |
| 最佳验证 adapter | `/mnt/data/GraspVLA-playground/smoke/GalaxeaVLA__g05_ar_grpo__g05_base_ar_lora_grpo_task9_10k_20261229/lora_best.pt` |
| 训练日志 | `/mnt/data/GraspVLA-playground/smoke/GalaxeaVLA__g05_ar_grpo__g05_base_ar_lora_grpo_task9_10k_20261229/train.jsonl`、`/mnt/data/GraspVLA-playground/smoke/GalaxeaVLA__g05_ar_grpo__g05_base_ar_lora_grpo_task9_10k_20261229/train_stdout.log`、`/mnt/data/GraspVLA-playground/smoke/GalaxeaVLA__g05_ar_grpo__g05_base_ar_lora_grpo_task9_10k_20261229/eval_fixed_prompts.json` |
| 训练最终报告（9 节模板） | `/mnt/data/GraspVLA-playground/smoke/GalaxeaVLA__g05_ar_grpo__g05_base_ar_lora_grpo_task9_10k_20261229/final_report.md` |
| 闭环结果 | `/root/workspace/GalaxeaVLA/results/task9_base_rl_closed_loop/base_init20_20t`、`/root/workspace/GalaxeaVLA/results/task9_base_rl_closed_loop/rl_final_init20_20t` |
| 图表 | `/root/workspace/GalaxeaVLA/docs/reports/assets/g05-base-ar-lora-grpo-task9-10k_2026-12-29/fig_g05_grpo_10k_training.png`、`/root/workspace/GalaxeaVLA/docs/reports/assets/g05-base-ar-lora-grpo-task9-10k_2026-12-29/fig_g05_grpo_10k_closed_loop.png` |
| GPU 性能优化报告 | `docs/reports/g05-base-grpo-gpu-optimization_2026-12-29.md` |

```bash
cd /root/workspace/GalaxeaVLA
source .env
CONFIG_YAML=configs/grpo/libero_g05_ar_lora_grpo_task9_10k_4090.yaml \
  RUN_ID=g05_ar_lora_grpo_task9_10k_20261229 bash scripts/run/grpo_g05_ar.sh
# 闭环评测（held-out init states 20..39, 20 trials）
.venv/bin/python scripts/eval_g05_closed_loop.py \
  --checkpoint /mnt/shared/models/G05/g05-base/checkpoints/model_state_dict.pt --label base \
  --task-suite libero_goal --task-id 7 --init-state-start 20 --num-trials 20 --num-parallel 8 \
  --out-dir results/task9_rl_closed_loop/base_init20_39
.venv/bin/python scripts/eval_g05_closed_loop.py \
  --checkpoint /mnt/shared/models/G05/g05-base/checkpoints/model_state_dict.pt --adapter /mnt/data/GraspVLA-playground/smoke/GalaxeaVLA__g05_ar_grpo__g05_base_ar_lora_grpo_task9_10k_20261229/lora_adapter.pt --label rl_final \
  --task-suite libero_goal --task-id 7 --init-state-start 20 --num-trials 20 --num-parallel 8 \
  --out-dir results/task9_rl_closed_loop/rl_final_init20_39
```
