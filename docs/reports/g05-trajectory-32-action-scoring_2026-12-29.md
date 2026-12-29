---
title: "G0.5 预测轨迹 × task9 世界模型：32 步动作块逐轨迹打分可视化"
date: 2026-12-29
status: final
category: reports
doc_type: analysis
tags: [G05, base, trajectories, world-model, scoring, 32-action, R10, R32, LIBERO]
---

# G0.5 预测轨迹 × task9 世界模型：32 步动作块逐轨迹打分

> **网页**：http://127.0.0.1:8773/index.html （`bash scripts/serve_g05_traj_score_viewer.sh 8773`）

## 1. 问题与口径

用户要求：可视化 G0.5 预测的每条轨迹的打分，并用**动作块 32 个动作**来打分。

- **Prompt**：10k base RL 实验的 20 个 LIBERO-Goal task9 prompt：16 个训练 prompt（init states 0–3 × demo replay steps 10/25/40/55）+ 4 个 eval prompt（init 4 × 同 4 个 step）。
- **Policy**：未微调 `g05-base`（Base G0.5）与同一 base + 10k LoRA adapter（RL final）；两者都使用 `configs/task/libero_g05_base_ar_rl_bf16.yaml`（bf16、AR-only、`ar.constrain_action_keys: [right_control]`）。
- **采样**：每个 prompt G=8 条 32-step AR action chunk；temperature=1.0、top_k=0、top_p=1.0；约束语法 `<right_control_0> + 8 code + <right_control_1> + 8 code = 18 tokens`；同一 prompt 两模型用相同种子（`20261229 + idx*1000`，RL 模型 +17）。解码得到 `[8, 32, 7]` 7D OSC 动作；第 7 维 gripper 在约束语法下缺失，hold sentinel = -1（本批轨迹 gripper 恒为 -1）。
- **世界模型**：冻结 task9 v3.3 best@23k（seed0_best）+ VJEPA 2-AC ViT-g；`ACValuePredictorV31` 支持 action length L=10..32。对每条候选轨迹，把前 k 个动作（k=1..32）送入 `transition(z0, a_{1:k}, normalize(a_{1:k}), length=k)`，读 process head p̂_k：
  - `R_k = p̂_k - p̂_0`
  - **完整 32 步动作块打分 `R_32 = p̂_32 - p̂_0`**（本次可视化主指标）
  - 训练时实际使用的 `R_10 = p̂_10 - p̂_0`（对比用）

共 20 prompts × G=8 × 2 models = **320 条轨迹**；每条轨迹计算 k=1..32 完整前缀曲线（20×8×32×2 次 transition）。

## 2. 主要结果

| 模型 | R10 mean ± std（正分比例） | R32 mean ± std（正分比例） | R10↔R32 Pearson / Spearman | R10 top-1 与 R32 top-1 一致 |
| --- | --- | --- | --- | --- |
| Base G0.5（未微调） | 0.08196 ± 0.1081（71.3%） | **0.31623 ± 0.1633（95.0%）** | 0.3479 / 0.3622 | **3 / 20** |
| RL final（step 10000） | 0.17916 ± 0.1557（81.9%） | **0.32062 ± 0.1814（91.9%）** | 0.6139 / 0.6085 | **7 / 20** |

- **R32 均值 Base 0.3162 vs RL final 0.3206（+1.4%）几乎相同**；但 R10 均值从 0.0820 升到 0.1792（+118.6%）。继续把动作从 10 步滚动到 32 步后，RL 的 10 步优势基本消失，WM 潜空间进度分趋于饱和。
- **排序不一致**：Base 的 R10 与 R32 候选排序只有 ρ=0.362，top-1 仅 3/20 一致（17/20 个 prompt 用 R32 会选到不同首位候选）；RL final 也只有 7/20 top-1 一致。
- **动作幅度差异**：平均 mean|action| Base 0.2780 vs RL final 0.2969；最大 |Δz| Base 1.179 vs RL final 3.051；RL final 出现大幅负 Δz 动作，但 R32 仍接近 Base，说明潜空间 progress 分数无法识别闭环上破坏性的动作（与 Base 闭环 16/20、RL final 1/20 的负结果一致）。
- 两模型 per-prompt 平均 R32 的相关系数 r=0.961：虽然单条候选排序差异大，但每个 prompt 的平均 32 步分数很接近。

## 3. 可视化内容

`http://127.0.0.1:8773/index.html` 四个 Tab：
1. **总览对比**：R10/R32 分布箱线图、每条轨迹 R10–R32 散点、20 个 prompt 平均 R32/R10 对比、关键观察。
2. **逐轨迹查看**：20 个 prompt 缩略图选择器；Base / RL final 切换；8 张候选卡片（R32、R10、rank、Δ、峰值前缀）；8 候选 R32/R10 柱状图；逐动作前缀曲线 R_k(k=1..32，选中轨迹高亮，标出 k=10/32)；选中轨迹 32 步动作块曲线（Δx/Δy/Δz 与 Δrx/Δry/Δrz + gripper）；18-token 约束代码与候选明细表。
3. **全部轨迹表**：20 prompt 汇总表（Base/RL 的 mean R32/R10 与 top-1 一致性）+ 160 条单模型轨迹可排序明细。
4. **打分方法与说明**：公式、采样口径、观察与限制、复现命令、文件路径、报告链接。

## 4. 复现与产物

```bash
cd /root/workspace/GalaxeaVLA && source .env
.venv/bin/python tools/generate_g05_trajectory_scores.py   # ~169s: 采样+320x32 prefix scoring
python3 tools/build_g05_traj_score_viewer.py
bash scripts/serve_g05_traj_score_viewer.sh 8773
```

- 数据：`results/g05_traj_score/score_data.json`（1.52 MB，含 320 条轨迹的 32×7 动作、p_curve k=0..32、R10/R32、16 code IDs、prompt 元信息）；prompt 图像：`results/g05_traj_score/images/prompts/`。
- 生成器：`tools/generate_g05_trajectory_scores.py`；viewer 构建/模板：`tools/build_g05_traj_score_viewer.py`、`tools/g05_traj_score_viewer_template/`；启动脚本：`scripts/serve_g05_traj_score_viewer.sh`。
- 相关：G0.5 base RL 训练/闭环 viewer `http://127.0.0.1:8772/index.html`；负结果报告 `docs/reports/g05-base-ar-lora-grpo-task9-10k_2026-12-29.md`。

## 5. 限制

- 每个 prompt 仅 1 个采样 seed（G=8），温度 1.0；20 个固定 prompt 状态不是完整 LIBERO 测试集。
- 世界模型分数是潜空间预测进度，不是环境成功；32 步 R32 只是把同一 WM 的动作条件从 10 步延长到 32 步，不改变 WM 权重，也不代表闭环更优。
- 约束语法下 gripper 缺失（固定 -1），因此轨迹只覆盖 right_ee_pose 6D + 固定夹爪命令；动作块 32×7D 为 WM 输入口径。
