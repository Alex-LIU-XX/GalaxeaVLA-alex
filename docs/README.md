# G0.5 Documentation Index

## Quick Start

| Document | Contents |
|----------|----------|
| [QUICK_START.md](../configs/QUICK_START.md) | Config cheat sheet: where to change common settings, validation commands, and how to add your own dataset. |

## Architecture

| Document | Contents |
|----------|----------|
| [config.md](architecture/config.md) | Hydra four-layer composition, task inheritance, and mixture configuration. |
| [tokenizer.md](architecture/tokenizer.md) | Action tokenizer four-layer architecture, backend families, and embodiment-specific action spaces. |
| [parts_meta.md](architecture/parts_meta.md) | Full lifecycle of `parts_meta`: YAML structure, variant comparison, merger families, and checklist for adding new metadata. |

## G05 Model

- [G05 Architecture Design](architecture/g05_architecture.md): core architecture, homogeneous Mixture design, Policy/Model/Helper layering, precision policy, and end-to-end data flow.
- [G05 Config Design](architecture/g05_config.md): dual config modes, HF auto vs YAML override, Mixture initialization entries, G05Model assembly, and checkpoint weight mapping.
- [G05 I/O Format](architecture/g05_io.md): full Dataset-to-Model I/O path, exact component shapes, processor APIs, attention-mask `TOKEN_INDEX` encoding, and KV-cache communication across Mixtures.
- [Qwen3.5 Design](architecture/qwen35_design.md): Qwen3.5 backbone differences, including MRoPE, GatedDeltaNet, SparseKVCache, and Conv3D Vision.
- [Qwen3.5 MEM Overview](architecture/qwen_mem_overview.md): multi-frame memory mechanism and data flow.
- [G05 Model Structure Analysis](architecture/g05_model_structure_2026-12-20.md): code-derived model anatomy, tensor contracts, training forward, prefill/AR/FM inference, and known risks for G0.5.
- [LFT (Latent Future Tokens)](latent-future-tokens.md): optional future-latent token modality, offline latent→code cache, training CE, inference order, and rollback.

## Data

| Document | Contents |
|----------|----------|
| [schema.md](data/schema.md) | `shape_meta` definition and steps for adding a new embodiment. |
| [samples_builders.md](data/samples_builders.md) | SamplesBuilder catalog: field dependencies, templates, decision flowchart, and config examples. |
| [CoT Labels Visualization](architecture/cot_labels_visualization_2026-12-20.html) | Illustrative rendering of CoT annotation fields, template formatting, and label masks. |
| [G05-LIBERO-Dataset Analysis](reports/g05-libero_dataset_analysis.md) | Four-suite LeRobot v3.0 data audit: scale, episode lengths, observations, actions, videos, task labels, quality checks, and mixing caveats. |

## Deployment

| Document | Contents |
|----------|----------|
| [inference.md](deployment/inference.md) | Real-robot inference flow for R1LITE. |
| [serve_policy.md](deployment/serve_policy.md) | WebSocket inference service: startup, dynamic batching, client protocol, and torch.compile acceleration. |
| [serve_policy_mem.md](deployment/serve_policy_mem.md) | Multi-frame memory inference service. |
| [model_debug_logging.md](deployment/model_debug_logging.md) | Model debug logging system for torch.compile and distributed environments. |

## Reproduction

| Document | Contents |
|----------|----------|
| [reproduction-report.md](reproduction-report.md) | Environment/asset setup, smoke test, official LIBERO evaluation (2000 episodes), scaled fine-tune, pitfalls, and artifact paths for reproducing G0.5 on a single RTX 4090. |

## Training Reports

| Document | Contents |
|----------|----------|
| [g05-libero-ar-finetune_2026-12-20.md](reports/g05-libero-ar-finetune_2026-12-20.md) | AR-only LIBERO fine-tune from `g05-base` on a single RTX 4090: 5,000 steps, final AR closed-loop success rate 383/400 (95.75%), configs, logs, and reproduction commands. |
| [g05-2b-vs-08b-benchmark_2026-12-21.md](reports/g05-2b-vs-08b-benchmark_2026-12-21.md) | Qwen3.5-2B vs 0.8B backbone comparison: 5k AR fine-tune success (95.75% vs 6.00%), training throughput/VRAM, inference latency, and batch 1–32 sweeps. |
| [g05-ar-lora-grpo-local-gpu-smoke_2026-12-28.md](reports/g05-ar-lora-grpo-local-gpu-smoke_2026-12-28.md) | G0.5 AR LoRA-GRPO 代码与本地 RTX 4090 8 步 smoke：task9 4 提示 × G=4，WM 奖励 0.1474→0.1606（仅链路/优化信号），adapter 40MB 可回读；非闭环成功率。 |
| [g05-base-grpo-gpu-optimization_2026-12-29.md](reports/g05-base-grpo-gpu-optimization_2026-12-29.md) | G0.5 base + task9 WM LoRA-GRPO 的 GPU 利用率/吞吐优化：bf16 权重常驻 + LIBERO 动作组约束解码（36–39→18 token）+ GC freeze；步时 1.525→0.82 s（1.86×），采样 2.46×，P90 GPU util 70.8→80.6%，峰值显存 15.0 GB。 |
| [g05-base-ar-lora-grpo-task9-10k_2026-12-29.md](reports/g05-base-ar-lora-grpo-task9-10k_2026-12-29.md) | G0.5 base 未微调权重 + task9 v3.3 WM 奖励 10k LoRA-GRPO（bf16 + 约束 18 token，0.81 s/step）：固定验证 WM 奖励 0.0687→0.1405，但 held-out 闭环 base 16/20 (80%) / zero-init 17/20 / RL final 1/20 (5%) / RL best 0/20（**负结果：WM 奖励 hacking/错位**）；网页可视化：`http://127.0.0.1:8772/index.html`。 |
| [g05-trajectory-32-action-scoring_2026-12-29.md](reports/g05-trajectory-32-action-scoring_2026-12-29.md) | G0.5 预测轨迹 × task9 WM 32 步动作块逐轨迹打分（20 prompts × G=8 × 2 models）：Base R32 0.316 vs RL 0.321 几乎持平，R10 0.082→0.179；R10↔R32 ρ Base 0.36/RL 0.61，top-1 仅 3/20 vs 7/20；网页 8773。 |
| [g05-ar-lora-grpo-task9-10k_2026-12-29.md](reports/g05-ar-lora-grpo-task9-10k_2026-12-29.md) | G0.5 AR LoRA-GRPO task9 **10,000 步**（G=8 候选轨迹、16 训练 + 4 验证提示、自适应 KL、缓存 prompt embedding）；固定验证 WM 奖励 0.1122→0.1148（best 0.1159@1k）；闭环 held-out init 20–39：base 20/20（90.7 步）vs RL 20/20（84.6 步，−6.7%，p=0.0195）。 |

## Benchmark Reports

| Document | Contents |
|----------|----------|
| [g05-base-ar-vs-fm-controlled_2026-12-21.md](reports/g05-base-ar-vs-fm-controlled_2026-12-21.md) | 同权重 `g05-base` 单开关对照：AR 463.2 ms vs FM 265.6 ms，1.744×（95% CI 1.707–1.783，30 pairs）；差异落在动作路径，与部署对比 1.735× 一致。 |
| [g05-ar-vs-fm-inference-speed_2026-12-21.md](reports/g05-ar-vs-fm-inference-speed_2026-12-21.md) | AR-only LIBERO 5k checkpoint vs official FM-only LIBERO: batch=1 server-compute p50 453.5 vs 261.3 ms (1.735×, 95% CI 1.713–1.763), batch 1–32 scaling, stage breakdown, WebSocket cross-check, and deployment-vs-mechanism caveats. |

### Auto-generated final reports

| Document | Contents |
|----------|----------|
<!-- AUTO-FINAL-REPORTS:START -->
| [train-libero-g05-fm-bs8-8bit-4090_2026-12-23-04.md](reports/train-libero-g05-fm-bs8-8bit-4090_2026-12-23-04.md) | `onedemo_random_full39_fm_1000_seed7_lr1e6` / libero_g05_fm_bs8_8bit_4090 / 成功 / 开环：未执行（已跳过） |
| [train-libero-g05-fm-bs8-8bit-4090_2026-12-23-03.md](reports/train-libero-g05-fm-bs8-8bit-4090_2026-12-23-03.md) | `onedemo_random21_fm_500_seed9_lr1e6` / libero_g05_fm_bs8_8bit_4090 / 成功 / 开环：未执行（已跳过） |
| [train-libero-g05-fm-bs8-8bit-4090_2026-12-23-02.md](reports/train-libero-g05-fm-bs8-8bit-4090_2026-12-23-02.md) | `onedemo_random21_fm_500_seed8_lr1e6` / libero_g05_fm_bs8_8bit_4090 / 成功 / 开环：未执行（已跳过） |
| [train-libero-g05-fm-bs8-8bit-4090_2026-12-23.md](reports/train-libero-g05-fm-bs8-8bit-4090_2026-12-23.md) | `onedemo_random21_fm_500_seed7_lr1e6` / libero_g05_fm_bs8_8bit_4090 / 成功 / 开环：未执行（已跳过） |
| [train-libero-g05-fm-bs8-8bit-4090_2026-12-22-07.md](reports/train-libero-g05-fm-bs8-8bit-4090_2026-12-22-07.md) | `onedemo_random_all_fm_500_bs8_ckptae_lr1e6` / libero_g05_fm_bs8_8bit_4090 / 成功 / 开环：未执行（已跳过） |
| [train-libero-g05-fm-bs8-8bit-4090_2026-12-22-06.md](reports/train-libero-g05-fm-bs8-8bit-4090_2026-12-22-06.md) | `onedemo_stove_fm_500_bs8_ckptae_lr1e6` / libero_g05_fm_bs8_8bit_4090 / 成功 / 开环：未执行（已跳过） |
| [train-libero-g05-fm-bs8-8bit-4090_2026-12-22-05.md](reports/train-libero-g05-fm-bs8-8bit-4090_2026-12-22-05.md) | `onedemo_stove_fm_500_bs8_ckptae` / libero_g05_fm_bs8_8bit_4090 / 成功 / 开环：未执行（已跳过） |
| [train-libero-g05-fm-bs8-8bit-4090_2026-12-22-04.md](reports/train-libero-g05-fm-bs8-8bit-4090_2026-12-22-04.md) | `onedemo_random_all_fm_500_bs8_ckptae` / libero_g05_fm_bs8_8bit_4090 / 成功 / 开环：未执行（已跳过） |
| [train-libero-g05-fm-bs8-8bit-4090_2026-12-22-03.md](reports/train-libero-g05-fm-bs8-8bit-4090_2026-12-22-03.md) | `onedemo_random_all_fm_500_bs2ga4_nf4` / libero_g05_fm_bs8_8bit_4090 / 失败 / 开环：未执行（已跳过） |
| [train-libero-g05-fm-bs8-8bit-4090_2026-12-22-02.md](reports/train-libero-g05-fm-bs8-8bit-4090_2026-12-22-02.md) | `onedemo_random_all_fm_500_bs4ga2` / libero_g05_fm_bs8_8bit_4090 / 失败 / 开环：未执行（已跳过） |
| [train-libero-g05-fm-bs8-8bit-4090_2026-12-22.md](reports/train-libero-g05-fm-bs8-8bit-4090_2026-12-22.md) | `onedemo_random_all_fm_500` / libero_g05_fm_bs8_8bit_4090 / 失败 / 开环：未执行（已跳过） |
| [train-libero-g05-ar-bs8-8bit-4090_2026-12-22-06.md](reports/train-libero-g05-ar-bs8-8bit-4090_2026-12-22-06.md) | `onedemo_random_all_500` / libero_g05_ar_bs8_8bit_4090 / 成功 / 开环：未执行（已跳过） |
| [train-libero-g05-ar-bs8-8bit-4090_2026-12-22-05.md](reports/train-libero-g05-ar-bs8-8bit-4090_2026-12-22-05.md) | `onedemo_random_500` / libero_g05_ar_bs8_8bit_4090 / 中断 / 开环：未执行（已跳过） |
| [train-libero-g05-ar-bs8-8bit-4090_2026-12-22-04.md](reports/train-libero-g05-ar-bs8-8bit-4090_2026-12-22-04.md) | `onedemo_recovery_500` / libero_g05_ar_bs8_8bit_4090 / 成功 / 开环：未执行（已跳过） |
| [train-libero-g05-ar-bs8-8bit-4090_2026-12-22-03.md](reports/train-libero-g05-ar-bs8-8bit-4090_2026-12-22-03.md) | `onedemo_stove_500` / libero_g05_ar_bs8_8bit_4090 / 成功 / 开环：未执行（已跳过） |
| [train-libero-g05-ar-bs8-8bit-4090_2026-12-22-02.md](reports/train-libero-g05-ar-bs8-8bit-4090_2026-12-22-02.md) | `smoke_one_demo2` / libero_g05_ar_bs8_8bit_4090 / 成功 / 开环：未执行（已跳过） |
| [train-libero-g05-ar-bs8-8bit-4090_2026-12-22.md](reports/train-libero-g05-ar-bs8-8bit-4090_2026-12-22.md) | `smoke_one_demo` / libero_g05_ar_bs8_8bit_4090 / 失败 / 开环：未执行（已跳过） |
| [train-libero-g05-ar-lft-bs8-8bit-4090_2026-12-21-02.md](reports/train-libero-g05-ar-lft-bs8-8bit-4090_2026-12-21-02.md) | `lft_full_5000_20261221` / libero_g05_ar_lft_bs8_8bit_4090 / 成功 / 开环：未执行（已跳过） |
| [train-libero-g05-ar-lft-bs8-8bit-4090_2026-12-21.md](reports/train-libero-g05-ar-lft-bs8-8bit-4090_2026-12-21.md) | `lft_smoke_2step_20261221` / libero_g05_ar_lft_bs8_8bit_4090 / 成功 / 开环：未执行（已跳过） |
| [train-libero-g05-ar-20k-dlc-8xh200-bs32_2026-12-21.md](reports/train-libero-g05-ar-20k-dlc-8xh200-bs32_2026-12-21.md) | `smoke_2026-12-21_15-28-48` / libero_g05_ar_20k_dlc_8xh200_bs32 / 成功 / 开环：通过（执行成功） |
| [train-libero-g05-08b-ar-bs8-8bit-4090_2026-12-21-02.md](reports/train-libero-g05-08b-ar-bs8-8bit-4090_2026-12-21-02.md) | `smoke_2026-12-21_10-16-30` / libero_g05_08b_ar_bs8_8bit_4090 / 成功 / 开环：通过（执行成功） |
| [train-libero-g05-08b-ar-bs8-8bit-4090_2026-12-21.md](reports/train-libero-g05-08b-ar-bs8-8bit-4090_2026-12-21.md) | `smoke_2026-12-21_10-08-25` / libero_g05_08b_ar_bs8_8bit_4090 / 成功 / 开环：通过（执行成功） |
<!-- AUTO-FINAL-REPORTS:END -->

## Training Infrastructure

| Document | Contents |
|----------|----------|
| [train-infra-audit_2026-12-21.md](reports/train-infra-audit_2026-12-21.md) | Train-infra compliance audit: initial findings for storage, YAML/parameter source, weight loading, bash launcher, effective-config snapshot, final-report/open-loop hooks, and Step 0–5 acceptance gaps. |
| [train-infra-remediation_2026-12-21.md](reports/train-infra-remediation_2026-12-21.md) | Train-infra remediation and acceptance: launcher hardening, effective-config snapshots, strict weight loading, automatic final-report + open-loop hook, end-to-end smoke evidence, and remaining historical storage exceptions. |

## Research Proposals

| Document | Contents |
|----------|----------|
| [G0.5 × V-JEPA Policy AR Fusion](innovation/g05-vjepa-policy-ar-fusion_2026-12-20.md) | AR-only fusion proposals: LFT latent future tokens, CFLD causal distillation, FIP future-informed prefix, AF-WM action-free pretraining; survey, gap map, and reviewer audit. |

## Onboarding

| Document | Contents |
|----------|----------|
| [codebase-overview.md](codebase-overview.md) | Human-readable codebase tour: repository map, architecture, data flow, training/serving paths, reading routes, and known pitfalls. |
