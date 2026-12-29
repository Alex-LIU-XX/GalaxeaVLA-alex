# G0.5 文档索引

## 快速上手

| 文档 | 内容 |
|------|------|
| [QUICK_START.md](../configs/QUICK_START.md) | Config 速查：想改 X → 改哪个文件、验证命令、接入自己的数据集 |

## 架构

| 文档 | 内容 |
|------|------|
| [config.md](architecture/config.md) | Hydra 4 层组合、Task 继承体系、Mixture 配置 |
| [tokenizer.md](architecture/tokenizer.md) | Action Tokenizer 4 层架构、后端家族、按 embodiment 配置的动作空间 |
| [parts_meta.md](architecture/parts_meta.md) | parts_meta 全生命周期：yaml 结构、变体对比、Merger 家族、新增 checklist |

## G05 模型

- [G05 架构设计](architecture/g05_architecture.md) — 核心架构：Mixture 同构设计、层次关系（Policy/Model/Helper）、精度策略、端到端数据流
- [G05 Config 设计](architecture/g05_config.md) — Config 双模式（HF auto / YAML override）、Mixture 初始化入口、G05Model 组装、checkpoint 权重映射
- [G05 I/O 格式](architecture/g05_io.md) — 全链路 I/O（Dataset → Model）：各组件精确 shape、Processor 三 API、Attention Mask TOKEN_INDEX 编码、KV Cache 跨 Mixture 通信
- [Qwen3.5 设计文档](architecture/qwen35_design.md) — Qwen3.5 backbone 架构差异（MRoPE、GatedDeltaNet、SparseKVCache、Conv3D Vision）
- [Qwen3.5 MEM 多帧概述](architecture/qwen_mem_overview.md) — 多帧记忆（MEM）机制与数据流
- [G05 模型结构分析](architecture/g05_model_structure_2026-12-20.md) — 源码还原的组件/张量契约、训练前向、prefill/AR/FM 推理与已知风险
- [LFT（Latent Future Tokens）](latent-future-tokens.md) — 可选 future-latent token 模态、离线 latent→code 缓存、训练 CE、推理顺序与回滚

## 数据

| 文档 | 内容 |
|------|------|
| [schema.md](data/schema.md) | shape_meta 定义、新增 embodiment 步骤 |
| [samples_builders.md](data/samples_builders.md) | SamplesBuilder 全家福：字段依赖、模板、决策流程图、Config 示例 |
| [CoT 标签可视化](architecture/cot_labels_visualization_2026-12-20.html) | CoT 标注字段、模板渲染与 label mask 的示意 |
| [G05-LIBERO-Dataset 数据集分析](reports/g05-libero_dataset_analysis.md) | 4 个 suite 的 LeRobot v3.0 数据体检：规模、episode 长度、观测、动作、视频、任务标签、质量对账与混训注意点 |

## 部署

| 文档 | 内容 |
|------|------|
| [inference.md](deployment/inference.md) | 真机推理流程（R1LITE） |
| [serve_policy.md](deployment/serve_policy.md) | WebSocket 推理服务：启动、动态批处理、Client 协议、torch.compile 加速 |
| [serve_policy_mem.md](deployment/serve_policy_mem.md) | 多帧记忆（MEM）推理服务 |
| [model_debug_logging.md](deployment/model_debug_logging.md) | torch.compile / 分布式环境下的模型调试日志系统 |

## 训练报告

| 文档 | 内容 |
|------|------|
| [g05-libero-ar-finetune_2026-12-20.md](reports/g05-libero-ar-finetune_2026-12-20.md) | 单卡 RTX 4090 从 `g05-base` 做 AR-only LIBERO 微调：5,000 步，AR 闭环成功率 383/400（95.75%），含配置、日志与复现命令 |
| [g05-2b-vs-08b-benchmark_2026-12-21.md](reports/g05-2b-vs-08b-benchmark_2026-12-21.md) | Qwen3.5-2B vs 0.8B 骨干对比：5k AR 微调成功率（95.75% vs 6.00%）、训练吞吐/显存、推理延迟与 batch 1–32 扫描 |

### 自动生成的最终报告

| 文档 | 内容 |
|------|------|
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

## 训练基础设施

| 文档 | 内容 |
|------|------|
| [train-infra-audit_2026-12-21.md](reports/train-infra-audit_2026-12-21.md) | train-infra 初检审计：存储规范、YAML/参数来源、权重加载、bash 启动器、effective config 快照、终报/开环 hook，以及 Step 0–5 验收缺口 |
| [train-infra-remediation_2026-12-21.md](reports/train-infra-remediation_2026-12-21.md) | train-infra 整改与验收：启动器加固、effective config、严格权重加载、自动终报 + 开环 hook、端到端 smoke 证据与剩余存储历史遗留 |

## 研究提案

| 文档 | 内容 |
|------|------|
| [G0.5 × V-JEPA Policy AR 融合](innovation/g05-vjepa-policy-ar-fusion_2026-12-20.md) | AR-only 融合创新点：LFT latent future tokens、CFLD 因果蒸馏、FIP future-informed prefix、AF-WM 无动作预训练；含调研、缺口与审稿人反方。 |

## 代码库导览

| 文档 | 内容 |
|------|------|
| [codebase-overview.md](codebase-overview.md) | 人类阅读版代码库导览：仓库地图、架构、数据流、训练/部署主路径、阅读路线与已知坑 |
