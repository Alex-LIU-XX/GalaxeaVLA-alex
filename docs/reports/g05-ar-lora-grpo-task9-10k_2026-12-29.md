---
title: "G0.5 AR LoRA-GRPO task9 10k 步训练与闭环推理测试"
date: 2026-12-29
status: final
category: reports
doc_type: experiment
tags: [G05, LIBERO, task9, GRPO, LoRA, world-model, closed-loop, local-gpu]
---

# G0.5 AR LoRA-GRPO task9 10k 步训练与闭环推理测试

> **最终状态**：success｜**RUN_ID**：`GalaxeaVLA__g05_ar_grpo__g05_ar_lora_grpo_task9_10k_20261229`
> **一句话结论**：本地单卡 RTX 4090 完成 10000/10000 步 G0.5 AR LoRA-GRPO（G=8 候选动作轨迹 + task9 v3.3 best@23k 世界模型进度奖励，LoRA rank 16）；固定验证提示 WM 奖励 0.112228 → 0.114761；闭环测试（task9 未见 init states）最终 adapter 相对 base 成功率差 **+0.0 pp**；成功步数 90.7 → 84.6。

## 1. 摘要

- **训练完成**：10000/10000 步，总耗时 12388.0s（训练稳态约 1.14s/step），峰值显存 25.37 GB。
- **模型/权重**：底座 `/mnt/data/GraspVLA-playground/smoke/GalaxeaVLA__dlc_ar_8xh200/libero_g05_ar_20k_dlc_8xh200_bs32/libero_g05_ar_20k_bs32_20261221/last.pt`（G05 AR 20k，2.86B，冻结）+ LoRA rank 16 / alpha 32.0（187 模块，20,886,992 参数，adapter 约 79.8 MB）。
- **RL 定义**：每个 step 选 1 个 task9 训练提示状态，G0.5 AR 采样 **G=8 条候选动作轨迹/chunk**（32 步 AR chunk），用冻结 task9 v3.3 best@23k 世界模型对前 10 步可执行 OSC 动作打分（`R_i = p(ẑ_10) − p(z_0)`），组内标准化优势 + clipped GRPO（单次 on-policy 更新 ratio≡1）+ k3 KL；自适应 KL 系数把 KL 约束在目标附近。
- **训练数据**：task9 官方 init states [0, 1, 2, 3] 的 demo 回放阶段 [10, 25, 40, 55]，共 16 个训练提示；验证提示 init states [4]（4 个状态），与训练状态分离。
- **验证与闭环**：固定验证提示 WM 奖励 0.112228 → 0.114761（10 次中期评测，最佳 step=1000，best_reward=0.115891）；闭环评测结果见 §5。
- **最终权重**：`/mnt/data/GraspVLA-playground/smoke/GalaxeaVLA__g05_ar_grpo__g05_ar_lora_grpo_task9_10k_20261229/lora_adapter.pt`；最佳验证权重：`/mnt/data/GraspVLA-playground/smoke/GalaxeaVLA__g05_ar_grpo__g05_ar_lora_grpo_task9_10k_20261229/lora_best.pt`。

## 2. 方案定义（比“预测8条轨迹”更具体的设计）

1. **8 个候选轨迹**：G=8 条独立的 32 步 AR 动作 chunk（序列长度约 18–21 个 action token），temperature=1.0、top_k=0、top_p=1.0；不把 8 条候选当 8 个完整 episode（那需要像素 decoder 闭环环境迭代），而是当作 8 条可执行轨迹片段。
2. **世界模型打分**：每条候选取前 L_e=10 步 7D LIBERO OSC 动作，送入冻结 task9 v3.3 best@23k 世界模型，奖励 = 预测过程分增量 `p(ẑ_{t+10}) − p(z_t)`；同组内减均值除标准差得到相对优势，零方差组过滤。
3. **GRPO 更新**：token 级 clipped surrogate（clip=0.2，单次 on-policy 更新 ratio≡1）+ reference KL（k3，`kl_beta` 自适应）；RoPE/LoRA 只训练 VLM LoRA 参数，底座 2.86B 冻结。
4. **稳定性设计**：lr=1e-5 + cosine decay（min ratio 0.1）；自适应 KL 目标 0.05（beta 初始 0.5，范围 0.05–5，随 KL 每次按 1.5 缩放）；梯度裁剪 1.0；每 1000 步固定验证提示评测并保存 `lora_best.pt`。
5. **性能优化（数值已校验）**：缓存冻结视觉/文本/proprio 的 prompt embedding（LoRA 只在 VLM 层，prompt embedding 在训练中不变）；采样与 teacher-forcing 复用缓存 embedding 跳过重复图像编码；单次 on-policy 更新用 `detach(current)` 作为 old logprob，省掉一遍 teacher-forcing forward；关闭 VLM 激活 checkpointing（显存 25.4 GB 仍安全）。
6. **闭环评测定义**：训练后使用 held-out init states 20–39（不在训练/验证提示中），标准 LIBERO-Goal task9（turn on the stove）闭环；10 步 chunk 执行、10 步 warmup、最多 300 环境步；对比 base AR20k 与 RL adapter。

## 3. 训练配置与数据

| 项目 | 值 |
| --- | --- |
| 训练步数 / 每步组数×G | 10000 / 1 × 8（每步 8 条候选轨迹） |
| 训练提示 | init states [0, 1, 2, 3] × demo steps [10, 25, 40, 55] = 16 states |
| 验证提示 | init states [4] × steps [10, 25, 40, 55] = 4 states |
| 世界模型奖励 | task9 v3.3 `best@23k`：`/mnt/data/wm_robust_vla_weights/task9_vjepa_value_v33_scale/task9_vjepa_value_v33_scale_seed0_best.pt` |
| LoRA | rank 16 / alpha 32.0 / dropout 0 / 187 modules / 20,886,992 params |
| 优化 | AdamW lr=1e-5（cosine→1e-6），betas [0.9,0.95]，wd=0，grad clip 1.0 |
| GRPO | G=8，clip 0.2，k3 KL，adaptive beta target 0.05（0.500 → 2.222） |
| 采样 | temperature 1.0，top_k 0，top_p 1.0，max_new_tokens 64 |
| 存档/评测 | save_every=2000，eval_every=1000（固定验证提示，G=8） |
| 硬件 | NVIDIA RTX 4090 × 1，峰值显存 25.37 GB |
| 配置真源 | `configs/grpo/libero_g05_ar_lora_grpo_task9_10k_4090.yaml`；快照 `/mnt/data/GraspVLA-playground/smoke/GalaxeaVLA__g05_ar_grpo__g05_ar_lora_grpo_task9_10k_20261229/effective_config.yaml` |

## 4. 训练结果与稳定性

![training](assets/g05-ar-lora-grpo-task9-10k_2026-12-29/fig_g05_grpo_10k_training.png)

- 完成 10000 步；稳态 1.14s/step；总耗时 12388.0s（含模型/世界模型加载与周期评测）。
- 最后一步：loss=0.112697，policy_loss=0.000000e+00，KL=0.0507，approx_KL=0.0596，grad_norm=5.751，lr=1.00e-06，kl_beta=2.222。
- 最后 500 步平均 KL=0.0518（目标 0.05）；早期 5e-5 lr 配置曾出现 KL 快速上升（>2）被及时停止，改用 lr=1e-5 + 自适应 KL 后稳定完成。
- 固定验证提示 WM 奖励：训练前 **0.112228** → 训练后 **0.114761**（+0.002533，相对 +2.3%）。

### 4.1 固定验证提示评测历史

| step | mean_reward | mean_group_std |
|---:|---:|---:|
| 0 (before) | 0.112228 | 0.007575 |
| 1000 | 0.115891 | 0.005512 |
| 2000 | 0.113541 | 0.007806 |
| 3000 | 0.112015 | 0.008372 |
| 4000 | 0.110489 | 0.007016 |
| 5000 | 0.113632 | 0.008571 |
| 6000 | 0.114304 | 0.008704 |
| 7000 | 0.111923 | 0.008346 |
| 8000 | 0.112167 | 0.009154 |
| 9000 | 0.110947 | 0.008890 |
| 10000 | 0.114761 | 0.005896 |

## 5. 闭环推理测试（LIBERO-Goal task9）

![closed-loop](assets/g05-ar-lora-grpo-task9-10k_2026-12-29/fig_g05_grpo_10k_closed_loop.png)

- **协议**：标准 LIBERO-Goal task9（`turn on the stove`）闭环，held-out init states 20–39（20 trials/model）；每 10 步推理一个 action chunk，10 步 dummy warmup，最多 300 环境步；policy server 通过 `scripts/serve_g05_lora_policy.py` 加载底座或底座+LoRA（`scripts/eval_g05_closed_loop.py`）。
- **样本量**：20 个未见 init states/模型，单模型一次评测（非多 seed）。

| 模型 | 成功/总数 | 成功率 | 平均成功步数 | 平均全部步数 | 总 infer calls |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base AR20k | 20/20 | 100.0% | 90.7 | 90.7 | 170 |
| RL final (lora_adapter.pt) | 20/20 | 100.0% | 84.6 | 84.6 | 158 |
| RL best (lora_best.pt) | 20/20 | 100.0% | 84.65 | 84.65 | 156 |

- **配对比较（20 trials，同一 init states）**：成功率 base 20/20 vs RL 20/20；平均成功步数 **90.7 → 84.6（-6.7%）**，配对差值均值 -6.1 步（std 10.7），RL 更快 16 / 更慢 4 trials；paired t-test p=0.0195，Wilcoxon p=0.0066；步数 std 12.2 → 4.4；infer calls 170 → 158。（RL best@1000 步数 84.65、infer calls 156，与 final 接近。）

### 5.1 逐 trial 闭环结果

| 模型 | init state | 成功 | 环境步数 | infer calls |
| --- | ---: | :---: | ---: | ---: |
| Base | 20 | ✅ | 85 | 8 |
| Base | 21 | ✅ | 118 | 11 |
| Base | 22 | ✅ | 83 | 8 |
| Base | 23 | ✅ | 88 | 8 |
| Base | 24 | ✅ | 88 | 8 |
| Base | 25 | ✅ | 92 | 9 |
| Base | 26 | ✅ | 121 | 12 |
| Base | 27 | ✅ | 83 | 8 |
| Base | 28 | ✅ | 91 | 9 |
| Base | 29 | ✅ | 79 | 7 |
| Base | 30 | ✅ | 88 | 8 |
| Base | 31 | ✅ | 79 | 7 |
| Base | 32 | ✅ | 87 | 8 |
| Base | 33 | ✅ | 84 | 8 |
| Base | 34 | ✅ | 87 | 8 |
| Base | 35 | ✅ | 90 | 8 |
| Base | 36 | ✅ | 114 | 11 |
| Base | 37 | ✅ | 89 | 8 |
| Base | 38 | ✅ | 86 | 8 |
| Base | 39 | ✅ | 82 | 8 |
| RL final | 20 | ✅ | 88 | 8 |
| RL final | 21 | ✅ | 90 | 8 |
| RL final | 22 | ✅ | 79 | 7 |
| RL final | 23 | ✅ | 86 | 8 |
| RL final | 24 | ✅ | 96 | 9 |
| RL final | 25 | ✅ | 86 | 8 |
| RL final | 26 | ✅ | 87 | 8 |
| RL final | 27 | ✅ | 85 | 8 |
| RL final | 28 | ✅ | 86 | 8 |
| RL final | 29 | ✅ | 81 | 8 |
| RL final | 30 | ✅ | 81 | 8 |
| RL final | 31 | ✅ | 78 | 7 |
| RL final | 32 | ✅ | 83 | 8 |
| RL final | 33 | ✅ | 82 | 8 |
| RL final | 34 | ✅ | 84 | 8 |
| RL final | 35 | ✅ | 88 | 8 |
| RL final | 36 | ✅ | 88 | 8 |
| RL final | 37 | ✅ | 84 | 8 |
| RL final | 38 | ✅ | 82 | 8 |
| RL final | 39 | ✅ | 78 | 7 |
| RL best | 20 | ✅ | 89 | 8 |
| RL best | 21 | ✅ | 86 | 8 |
| RL best | 22 | ✅ | 81 | 8 |
| RL best | 23 | ✅ | 87 | 8 |
| RL best | 24 | ✅ | 87 | 8 |
| RL best | 25 | ✅ | 86 | 8 |
| RL best | 26 | ✅ | 89 | 8 |
| RL best | 27 | ✅ | 86 | 8 |
| RL best | 28 | ✅ | 88 | 8 |
| RL best | 29 | ✅ | 86 | 8 |
| RL best | 30 | ✅ | 86 | 8 |
| RL best | 31 | ✅ | 80 | 7 |
| RL best | 32 | ✅ | 85 | 8 |
| RL best | 33 | ✅ | 80 | 7 |
| RL best | 34 | ✅ | 86 | 8 |
| RL best | 35 | ✅ | 85 | 8 |
| RL best | 36 | ✅ | 89 | 8 |
| RL best | 37 | ✅ | 77 | 7 |
| RL best | 38 | ✅ | 81 | 8 |
| RL best | 39 | ✅ | 79 | 7 |

**读法**：成功率反映策略是否完成任务；若 base 与 RL 都接近上限（base AR20k 在官方全量 50/50 init states 上为 50/50=100%，见既有报告），则主要比较成功步数、动作效率与稳定性；若 RL 成功率下降或步数变长，说明 WM 奖励未对齐真实闭环成功（奖励偏移/过拟合），不能宣称 RL 成功。

## 6. 结论、风险与未覆盖项

- **结论**：10k LoRA-GRPO 训练与闭环测试均已完成；固定验证提示的 WM 奖励变化为 0.112228 → 0.114761（仅模型内奖励信号）；闭环结果为 base vs RL 见 §5，不把 WM 奖励提升直接当作闭环成功。
- **限制**：奖励是 task9 v3.3 WM 内部进度增量，不是真实成功率；训练/验证只覆盖 task9 的有限 demo 阶段状态；未做多 seed、多任务泛化、奖励攻击（reward hacking）专项审计；单卡单进程，10k 步约为 3 小时量级。
- **历史经验**：第一次 lr=5e-5 无自适应 KL 的尝试在 ~75 步 KL 已升至 >2，已中止；现配置（lr=1e-5 + adaptive KL）完成全部 10k 步。
- **改动范围**：现有 SFT/服务默认路径未改；新增 10k 配置、缓存加速路径、自适应 KL、LoRA 闭环服务与评测脚本。

## 7. 产物与复现

| 产物 | 路径 |
| --- | --- |
| 最终 adapter | `/mnt/data/GraspVLA-playground/smoke/GalaxeaVLA__g05_ar_grpo__g05_ar_lora_grpo_task9_10k_20261229/lora_adapter.pt`（sha256 `11b02ecc07b49f92...`，83669107 bytes） |
| 最佳验证 adapter | `/mnt/data/GraspVLA-playground/smoke/GalaxeaVLA__g05_ar_grpo__g05_ar_lora_grpo_task9_10k_20261229/lora_best.pt` |
| 训练日志 | `/mnt/data/GraspVLA-playground/smoke/GalaxeaVLA__g05_ar_grpo__g05_ar_lora_grpo_task9_10k_20261229/train.jsonl`、`/mnt/data/GraspVLA-playground/smoke/GalaxeaVLA__g05_ar_grpo__g05_ar_lora_grpo_task9_10k_20261229/train_stdout.log`、`/mnt/data/GraspVLA-playground/smoke/GalaxeaVLA__g05_ar_grpo__g05_ar_lora_grpo_task9_10k_20261229/eval_fixed_prompts.json` |
| 训练最终报告（9 节模板） | `/mnt/data/GraspVLA-playground/smoke/GalaxeaVLA__g05_ar_grpo__g05_ar_lora_grpo_task9_10k_20261229/final_report.md` |
| 闭环结果 | `/root/workspace/GalaxeaVLA/results/task9_rl_closed_loop/base_init20_20t`、`/root/workspace/GalaxeaVLA/results/task9_rl_closed_loop/rl_final_init20_20t` |
| 图表 | `/root/workspace/GalaxeaVLA/docs/reports/assets/g05-ar-lora-grpo-task9-10k_2026-12-29/fig_g05_grpo_10k_training.png`、`/root/workspace/GalaxeaVLA/docs/reports/assets/g05-ar-lora-grpo-task9-10k_2026-12-29/fig_g05_grpo_10k_closed_loop.png` |

```bash
cd /root/workspace/GalaxeaVLA
source .env
CONFIG_YAML=configs/grpo/libero_g05_ar_lora_grpo_task9_10k_4090.yaml \
  RUN_ID=g05_ar_lora_grpo_task9_10k_20261229 bash scripts/run/grpo_g05_ar.sh
# 闭环评测（held-out init states 20..39, 20 trials）
.venv/bin/python scripts/eval_g05_closed_loop.py \
  --checkpoint /mnt/data/GraspVLA-playground/smoke/GalaxeaVLA__dlc_ar_8xh200/libero_g05_ar_20k_dlc_8xh200_bs32/libero_g05_ar_20k_bs32_20261221/last.pt --label base \
  --task-suite libero_goal --task-id 7 --init-state-start 20 --num-trials 20 --num-parallel 8 \
  --out-dir results/task9_rl_closed_loop/base_init20_39
.venv/bin/python scripts/eval_g05_closed_loop.py \
  --checkpoint /mnt/data/GraspVLA-playground/smoke/GalaxeaVLA__dlc_ar_8xh200/libero_g05_ar_20k_dlc_8xh200_bs32/libero_g05_ar_20k_bs32_20261221/last.pt --adapter /mnt/data/GraspVLA-playground/smoke/GalaxeaVLA__g05_ar_grpo__g05_ar_lora_grpo_task9_10k_20261229/lora_adapter.pt --label rl_final \
  --task-suite libero_goal --task-id 7 --init-state-start 20 --num-trials 20 --num-parallel 8 \
  --out-dir results/task9_rl_closed_loop/rl_final_init20_39
```
