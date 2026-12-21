---
title: "GalaxeaVLA train-infra 整改与验收报告"
date: 2026-12-21
status: final
author: anqi.yang
category: reports
doc_type: testing
tags: [train-infra, remediation, compliance, GalaxeaVLA, smoke, open-loop]
---

# GalaxeaVLA train-infra 整改与验收报告

> **结论**：初检审计中的 **P0/P1 阻断项已修复**；P2 中与训练代码、本地输入和报告
> 链路有关的项也已处理。一次由启动器驱动的 `SMOKE=1` 端到端流程已经自动完成训练、
> effective config 落盘、固定终报、开环测试与文档索引更新。
>
> **唯一保留的机器校验阻断项**：共享存储顶层 `pear` 与 `models/` 顶层 7 个散放文件。
> 这些是 `docs/storage.md` 已登记的历史遗留，需要使用者确认后才能迁移/删除；本次未擅自处理。
>
> **初检报告**：[train-infra-audit_2026-12-21.md](train-infra-audit_2026-12-21.md)
> **端到端终报**：[train-libero-g05-08b-ar-bs8-8bit-4090_2026-12-21-02.md](train-libero-g05-08b-ar-bs8-8bit-4090_2026-12-21-02.md)

## 1. 修复清单

| 初检问题 | 修复动作 | 主要文件 |
|---|---|---|
| 缺失 `G05_OUTPUT_DIR` 时静默写成仓库根 `None/` | 自定义 `oc.env` resolver 改为必需变量缺失即报错；启动器在创建 run 前硬校验，并拒绝 repo 内输出根 | `src/g05/utils/config/config_resolvers.py`、`scripts/run/finetune.sh`、`scripts/finetune.py` |
| 没有自动终报与开环 hook | 启动器用 `trap` 在成功/失败/中断时调用终报生成器；生成器自动运行最小开环、写 9 节固定模板、更新 `docs/README.md` 索引 | `scripts/run/finetune.sh`、`scripts/utils/final_report.py` |
| effective config 未落盘 | 训练入口在模型初始化前和 sidecar 更新后各写一次 `effective_config.json` + `effective_config.yaml`；同时归档原始 task YAML、启动器、commit、完整 diff、调用参数 | `scripts/finetune.py`、`scripts/run/finetune.sh` |
| 启动器缺少健壮性/冒烟能力 | 增加 `set -euo pipefail`、`cd`、`.env` 自动加载、Python/GPU/配置/路径预检、禁止覆盖已有 run、日志 `tee`、`SMOKE=1`、run 归档 | `scripts/run/finetune.sh`、`scripts/utils/preflight_train.py` |
| `--dry-run` 实际加载模型并写盘 | 改为打印 preflight 关键值和最终 torchrun 命令后直接退出；不建 run dir、不加载模型、不占 GPU | `scripts/run/finetune.sh` |
| 权重 missing/unexpected 非 fail-fast | 增加 `strict_weight_loading`（默认 true），`load_model_from_checkpoint` 对 truly missing、unexpected、未处理 shape mismatch 直接报错 | `src/g05/utils/checkpoint/checkpoint_utils.py`、`configs/train.yaml` |
| 开环脚本无法使用新 effective snapshot | eval/serve 的 run-dir 配置读取优先使用 `effective_config.json`，旧 run 继续回退 `.hydra/config.yaml` | `src/g05/utils/checkpoint/ckpt_utils.py` |
| 开环指标在 AR-only 下不可用/误导 | 兼容 `ar_action`→`action_ar` 字段，AR L1 从实际 AR 预测计算；增加 `max_eval_batches` 限批；报告按配置只展示 AR 或 FM | `scripts/eval_open_loop.py`、`scripts/utils/final_report.py` |
| `.env` 默认输出指向历史 repro smoke | 本机 `.env` 改为独立训练输出根；启动器自动加载 `.env` 且显式环境变量优先 | `.env`、`.env.example`、`README.md`、`README_zh.md` |
| 本地统计量依赖历史 smoke 软链 | 复制 `libero_stats.json` 到 `datasets/G05-LIBERO-Dataset/`，`data/stats/libero_stats.json` 改指稳定副本（旧文件未删除） | `data/stats/libero_stats.json`、`docs/storage.md` |
| 存量 `libero_ar.yaml` 私有统计路径 | `datastatics_path` 改用仓库内本地统计路径 | `configs/task/libero_ar.yaml` |

## 2. 验收证据

### 2.1 启动器与失败保护

```bash
# 未设置输出根时快速失败，且不产生仓库根 None/
G05_LOAD_DOTENV=0 env -u G05_OUTPUT_DIR bash scripts/run/finetune.sh 1 libero_g05_08b_ar_bs8_8bit_4090
# => Error: G05_OUTPUT_DIR is required ... ; 未生成 None/

# 打印 preflight 值 + 最终命令后退出；不创建 run dir、不加载模型、不占 GPU
DRY_RUN=1 bash scripts/run/finetune.sh 1 libero_g05_08b_ar_bs8_8bit_4090
# => [dry-run] command = python -m torch.distributed.run ... scripts/finetune.py task=...
```

`bash -n scripts/run/finetune.sh` 通过。启动器现在会检查 Python 依赖、task YAML、
GPU 可见数量、本地权重/数据集路径、输出根和已有 run；`SMOKE=1` 自动切到 smoke tier、
生成独立 `smoke_<timestamp>` run id，默认 2 步（`SMOKE_STEPS` 可调）。

### 2.2 2B 严格权重加载

在 `g05-base` 2B 权重上以 `strict=True` 执行：

```text
STRICT_LOAD_OK G05PolicyQwen35
```

`strict` 下未出现缺失、额外或未处理 shape mismatch 模型 key；加载日志保留
`Loaded / Partial / Missing / Unexpected` 汇总。

### 2.3 端到端 SMOKE（启动器 → 训练 → 终报 → 开环）

```bash
SMOKE=1 bash scripts/run/finetune.sh 1 libero_g05_08b_ar_bs8_8bit_4090
```

- RUN_ID：`smoke_2026-12-21_10-16-30`
- 训练：2/2 步，exit_code 0，peak allocated 19.42 GiB
- 最终权重：`.../smoke_2026-12-21_10-16-30/checkpoints/step_2.pt`
- 自动终报：`docs/reports/train-libero-g05-08b-ar-bs8-8bit-4090_2026-12-21-02.md`
- 开环：`passed`，`max_datasets=1`、`eval_episodes_num=1`、`max_eval_batches=4`
  - `rollout/ar_action_l1=14.639341`
  - `rollout/ar_action_acc=0.050223`
  - `rollout/ar_action_token_acc=0.000000`
- 终报校验：`check_final_report.sh` 通过；文档索引自动新增行，`docs/README.md` 可达。
- 失败路径：以 `--status failed` 合成调用终报生成器，9 节结构校验通过并正确写出
  `开环未执行` 原因（测试输出在 `/tmp`，未污染 docs）。

> 本次为 2 步 smoke，开环指标只证明链路与加载/指标计算可用，不代表模型质量；
> 正式训练可通过 `OPEN_LOOP_MAX_BATCHES=0` 取消自动开环的 batch 上限。

### 2.4 剩余机器校验

```text
check_docs.py docs       -> 29 error / 31 warning（均为初检已有的历史文档问题）
check_storage.sh         -> FAIL：pear + models/ 顶层 7 个散放文件（历史遗留）
check_final_report.sh    -> 两份 auto smoke 终报均通过
```

`docs/storage.md` 的变更记录已补充本次稳定统计量副本。当前仓库已不在报告索引中引入
新的文档错误；初检已记录的 legacy docs 问题未在本次整改中扩大处理。

## 3. 重要文件

- 启动器：`scripts/run/finetune.sh`
- 预检：`scripts/utils/preflight_train.py`
- 终报生成：`scripts/utils/final_report.py`
- 训练入口：`scripts/finetune.py`
- 权重加载：`src/g05/utils/checkpoint/checkpoint_utils.py`
- eval 配置读取：`src/g05/utils/checkpoint/ckpt_utils.py`
- 开环评测：`scripts/eval_open_loop.py`
- 环境变量解析：`src/g05/utils/config/config_resolvers.py`
- 配置：`configs/train.yaml`、`configs/task/libero_ar.yaml`
- 文档：`README.md`、`README_zh.md`、`.env.example`、`docs/storage.md`、`docs/codebase-overview.md`

## 4. 仍待确认 / 未覆盖

1. **共享存储历史遗留**：`/mnt/shared/pear` 与 `/mnt/shared/models/` 顶层 7 个文件是团队
   历史数据，`docs/storage.md` 已登记。按 storage-planning 规则，需使用者确认后才能迁移/
   删除，避免影响其他项目；因此 `check_storage.sh` 仍不是 PASS。
2. **训练默认开环范围**：自动 hook 默认只跑 4 个 batch（可用
   `OPEN_LOOP_MAX_BATCHES` 调整，0 为全量）；这是为了避免每次训练后自动跑完整
   episode 导致小时级等待。终报会记录实际 batch 上限。
3. **既有 5k 实验报告**：`g05-libero-ar-finetune_2026-12-20.md` 与
   `g05-2b-vs-08b-benchmark_2026-12-21.md` 是历史手工报告；本次只对新的训练 run
   启用自动 hook，没有回写历史报告。
4. **legacy 文档校验**：`docs/architecture/`、`docs/data/` 等历史目录的 front matter、
   doc_type 与索引问题属于既有基线，不是本次训练 infra 变更引入的。

## 5. 复现

```bash
cd /root/workspace/GalaxeaVLA

# 启动器静态校验
bash -n scripts/run/finetune.sh

# dry-run
DRY_RUN=1 bash scripts/run/finetune.sh 1 libero_g05_08b_ar_bs8_8bit_4090

# 端到端最小闭环（smoke tier + 自动终报 + 开环）
SMOKE=1 bash scripts/run/finetune.sh 1 libero_g05_08b_ar_bs8_8bit_4090

# 结构与文档检查
bash /root/workspace/agent-skills/train-infra/scripts/check_final_report.sh \
  docs/reports/train-libero-g05-08b-ar-bs8-8bit-4090_2026-12-21-02.md
python3 /root/workspace/agent-skills/report-spec/check_docs.py docs
bash /root/workspace/agent-skills/storage-planning/scripts/check_storage.sh
```

## 6. 参考

- 初检审计：[train-infra-audit_2026-12-21.md](train-infra-audit_2026-12-21.md)
- 端到端自动终报：[train-libero-g05-08b-ar-bs8-8bit-4090_2026-12-21-02.md](train-libero-g05-08b-ar-bs8-8bit-4090_2026-12-21-02.md)
- 存储规范：[../storage.md](../storage.md)
- 训练最终报告模板：`/root/workspace/agent-skills/train-infra/templates/training-final-report-template.md`
