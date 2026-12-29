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

## Benchmark Reports

| Document | Contents |
|----------|----------|
| [g05-base-ar-vs-fm-controlled_2026-12-21.md](reports/g05-base-ar-vs-fm-controlled_2026-12-21.md) | 同权重 `g05-base` 单开关对照：AR 463.2 ms vs FM 265.6 ms，1.744×（95% CI 1.707–1.783，30 pairs）；差异落在动作路径，与部署对比 1.735× 一致。 |
| [g05-ar-vs-fm-inference-speed_2026-12-21.md](reports/g05-ar-vs-fm-inference-speed_2026-12-21.md) | AR-only LIBERO 5k checkpoint vs official FM-only LIBERO: batch=1 server-compute p50 453.5 vs 261.3 ms (1.735×, 95% CI 1.713–1.763), batch 1–32 scaling, stage breakdown, WebSocket cross-check, and deployment-vs-mechanism caveats. |
| [libero-ar-vs-fm-20k-ood_2026-12-22.md](reports/libero-ar-vs-fm-20k-ood_2026-12-22.md) | 20k AR/FM 最终权重的本地单卡闭环推理：LIBERO clean 400 集 95.5% vs 97.0%，LIBERO-plus 700 集分层 OOD 子集 73.3% vs 75.6%；配对 bootstrap CI 均跨 0，附类别 breakdown、协议/限制与复现证据。 |
| [libero-ar-vs-fm-20k-dlc-full_2026-12-22.md](reports/libero-ar-vs-fm-20k-dlc-full_2026-12-22.md) | DLC 8×L20X RoboScope 官方全量：LIBERO 2,000 集/model（AR 95.80% vs FM 97.45%）、LIBERO-plus 10,030 任务/model（AR 71.36% vs FM 74.03%）；含配对统计、7 类 OOD breakdown、L20X 1.8× 纯推理测速、端到端吞吐、20k 训练吞吐（AR 0.916 vs FM 1.061 steps/s、显存对比）与 AR/FM 训练 loss 曲线。 |

### Auto-generated final reports

| Document | Contents |
|----------|----------|
<!-- AUTO-FINAL-REPORTS:START -->
| [train-robotwin-g05-fm-20k-dlc-8xh200-bs32_2026-12-21.md](reports/train-robotwin-g05-fm-20k-dlc-8xh200-bs32_2026-12-21.md) | `smoke_2026-12-21_20-10-25` / robotwin_g05_fm_20k_dlc_8xh200_bs32 / 成功 / 开环：通过（执行成功） |
| [train-libero-g05-fm-20k-dlc-8xh200-bs32_2026-12-21.md](reports/train-libero-g05-fm-20k-dlc-8xh200-bs32_2026-12-21.md) | `smoke_2026-12-21_20-05-57` / libero_g05_fm_20k_dlc_8xh200_bs32 / 成功 / 开环：通过（执行成功） |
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
