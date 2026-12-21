---
title: "GalaxeaVLA 训练基础设施合规审计（train-infra）"
date: 2026-12-21
status: final
author: anqi.yang
category: reports
doc_type: testing
tags: [train-infra, audit, compliance, GalaxeaVLA, training-infrastructure, G05]
---

# GalaxeaVLA 训练基础设施合规审计（train-infra）

> **修复后状态（2026-12-21）**：本文件保留为初检审计记录。P0/P1 修复、端到端 smoke 与
> 自动终报/开环证据见 [train-infra-remediation_2026-12-21.md](train-infra-remediation_2026-12-21.md)；
> 共享存储的 `pear` 与 `models/` 顶层散放文件仍为待使用者确认的历史遗留项，未擅自迁移。
>
> **初检结论**：**不完全符合（FAIL）**。训练与闭环评测链路本身可跑通，但按
> `train-infra` 的 8 条铁律与 Step 0–5 验收清单，当时仓库仍缺少**输出目录失败保护**、
> **effective config 快照**、**启动器必备的健壮性/冒烟能力**和**训练结束自动终报 hook**，
> 且 `check_storage.sh` 仍有历史遗留 FAIL。
>
> **审计对象**：`/root/workspace/GalaxeaVLA`，`main` @ `89f2322b4ad016e192437adc1a2c253b05bab246`
> （审计包含当前未提交工作树）。
>
> **审计依据**：`/root/workspace/agent-skills/train-infra/SKILL.md`、
> `docs/storage.md`、`/root/workspace/agent-skills/storage-planning/scripts/check_storage.sh`。
>
> **审计方式**：只读源码/YAML/日志检查；未修改训练代码、YAML、数据或权重。审计中一次缺少
> `G05_OUTPUT_DIR` 的 dry-run 测试在仓库根生成了 `None/`，已保留证据记录并删除该测试产物。

## 1. 结论摘要

### 1.1 分步结论

| 步骤 | 结论 | 主要原因 |
|---|---|---|
| Step 0 存储规范 | ❌ 不通过（已知历史遗留） | `docs/storage.md` 存在且可读，但 `check_storage.sh` 仍返回 `FAIL`：顶层 `pear` 与 `models/` 顶层 7 个散放文件。文档已记录为历史例外，但机器校验未通过。 |
| Step 1 参数入口 | ❌ 不通过 | 主要超参已 YAML 化，但输出根由 `G05_OUTPUT_DIR` 环境变量决定且缺失时静默写出 `None/`；`.hydra/config.yaml` 有 34 处未解析插值；完全解析后的 `cfg_json` 未落盘。 |
| Step 2 训练外壳 | ❌ 不通过 | 有 bash 启动器、`bash -n` 通过、支持 torchrun/多节点/参数覆盖；但缺少 `set -euo pipefail`、`cd`、前置检查、`SMOKE=1`、归档、终报 hook，且 `--dry-run` 实际会加载模型并写盘。 |
| Step 3 存储合规 | ❌ 不通过 | 已完成的两条 5k run 产物都在 smoke tier，这是合规的；但存在仓库根逃逸路径，`data/stats/libero_stats.json` 还软链到历史 repro 的 smoke 目录。 |
| Step 4 最终报告 | ❌ 不通过 | 没有任何启动器自动报告 hook；现有两份报告是手工生成。结构检查通过，但开环动作 L1/MAE 未执行，只做了闭环成功率。 |
| Step 5 验收交接 | ❌ 不通过 | 9 条验收清单中 7 条不通过、1 条部分通过、仅 1 条通过，尚不能交接给 `train-perf-tuning`。 |

### 1.2 阻断交付的四个问题

1. **P0｜缺少输出目录失败保护**：`G05_OUTPUT_DIR` 未设置时不会快速失败，实测落盘到
   `<repo>/None/libero/test/`，违反“产物不得散落在仓库根”的硬约束。
2. **P0｜没有自动最终报告与开环测试 hook**：`scripts/run/finetune.sh` 和
   `scripts/finetune.py` 均未调用报告生成器；`scripts/run/eval_open_loop.sh` 存在但训练
   结束后不会自动执行。现有人工报告不等于“自动终报”。
3. **P1｜启动器不具备可复现冒烟能力**：无 `set -euo pipefail`、无前置检查、无 `SMOKE=1`、
   无脚本/YAML/commit 归档；`--dry-run` 与它自己的注释“打印配置后退出”不一致。
4. **P1｜effective config 未真正留存**：从训练 run 只能看到带 34 处 `${...}` 的
   `.hydra/config.yaml`，以及只含 Python 文件 diff 的 `wandb/git_diff.patch`，不足以还原
   实际生效配置与代码版本。

### 1.3 已符合或部分符合的能力

- 2B 与 0.8B 两条 5,000 步 AR-only 训练均已实际完成，产物、日志与 AR 闭环结果保存在
  `/mnt/shared/smoke/` 下；2B 最终 AR 闭环成功率 **383/400 = 95.75%**，0.8B 为
  **24/400 = 6.00%**。这说明训练/评测主链路可用，但不代表 infra 合规。
- 模型结构、batch、LR、steps、seed、resume、精度开关等主要训练项来自 Hydra YAML；
  新配方 `libero_g05_ar_bs8_8bit_4090.yaml`、`libero_g05_08b_ar_bs8_8bit_4090.yaml`
  命名可自描述，符合 §2.5 的新增文件命名规则。
- 权重加载有可读的 `Loaded / Partial / Missing / Unexpected` 汇总框。2B 日志为
  `946/946`；0.8B 为 `320 keys mapped, 1 missing (expected for tied lm_head)`，action expert
  明确为 random init，与“没有 0.8B G05-base”的预期一致。
- 两份既有报告均通过 `check_final_report.sh` 的结构校验；现有
  `scripts/run/eval_open_loop.sh` 与 `scripts/eval_open_loop.py` 也具备 AR/FM 动作 L1
  开环评测能力，只是没有接入训练终报链路。
- `scripts/run/finetune.sh` 支持 torchrun、多节点环境变量、`--test`、`--max_datasets`、
  `--dataset`、`--mixture` 与 Hydra override，`bash -n` 通过。

## 2. 审计范围与方法

- 逐条对照 `train-infra` 的 8 条铁律与 Step 0–5 验收清单。
- 检查文件：`docs/storage.md`、`configs/train.yaml`、`configs/task/*.yaml`、
  `configs/model/*.yaml`、`scripts/run/finetune.sh`、`scripts/finetune.py`、
  `scripts/run/eval_open_loop.sh`、`scripts/eval_open_loop.py`、
  `src/g05/utils/checkpoint/checkpoint_utils.py`、`src/g05/utils/training/train_utils.py`。
- 检查两类真实 run：2B `ar_bs8_5000` 与 0.8B `ar_08b_bs8_5000` 的日志、权重加载框、
  `.hydra/config.yaml`、报告与 AR 闭环评测结果。
- 只读校验命令包括 `bash -n`、`check_storage.sh`、`check_final_report.sh` 与
  `report-spec/check_docs.py`。

## 3. 分步审计证据

### Step 0｜存储规范与机器校验

`docs/storage.md` 已存在且可读，根目录 `/mnt/shared`、tiers
`models,datasets,asset,smoke`、完整 extras 与 smoke 软链均有记录。最近两条训练 run 的
checkpoint、日志、数据集统计与评测结果都在 smoke tier。

但 `check_storage.sh` 当前仍为 `FAIL`：

```text
[FAIL] 顶层发现未归类目录: pear
[FAIL] models/config.json 不是目录
[FAIL] models/LICENSE 不是目录
[FAIL] models/model.safetensors.index.json 不是目录
[FAIL] models/tokenizer.json 不是目录
[FAIL] models/upload.log 不是目录
[FAIL] models/video_preprocessor_config.json 不是目录
[FAIL] models/vocab.json 不是目录
结果: FAIL  存储结构存在违规
```

这些项已在 `docs/storage.md` §5 记录为团队历史遗留/已知未决差异，不是本次训练新增；
但按 skill 的 Step 0，机器校验未通过就不能勾选“storage 已确认”。未在未获确认的情况下
迁移/删除任何数据。

### Step 1｜YAML 唯一真源、生效值与权重加载

#### 1.1 参数来源表

| 关键项 | 实际来源 | 审计判断 |
|---|---|---|
| 模型 / 骨干 / 预训练权重 | `configs/task/*.yaml` + `configs/model/*.yaml`，Hydra override | ✅ 主要项在 YAML |
| 数据根与数据配方 | `configs/task/*.yaml`、`configs/data/*.yaml`、`data/` 软链 | ⚠️ 本地 2B 配方依赖 `data/stats/libero_stats.json` 指向 smoke 历史 repro |
| 输出根 / run 目录 | `G05_OUTPUT_DIR` 环境变量 + `configs/train.yaml:56` 的 `hydra.run.dir` | ❌ 输出根没有 YAML 默认值，环境变量缺失时解析成 `None` |
| batch / 梯度累积 / 精度 | 任务 YAML、模型 YAML（如 `enable_bf16_training`） | ✅ |
| 优化器 / LR / scheduler | 任务 YAML（AdamW8bit、LR 1e-5、warmup 250 等） | ✅ |
| steps / checkpoint 间隔 / seed / resume | `configs/task/*.yaml` 与 `configs/train.yaml` | ✅ |
| 并行 / 卡数 | 启动器位置参数 `<num_gpus>` 或 `NPROC_PER_NODE` / `MLP_WORKER_GPU` | ⚠️ 不在 YAML，属于启动器/环境来源，未见来源记录 |
| 数据和评测 sidecar | 训练生成 `dataset_stats.json`；本地统计文件为历史 smoke 软链 | ⚠️ 可追溯，但稳定性依赖 smoke 目录 |

#### 1.2 输出目录逃逸（P0）

`configs/train.yaml` 的 `hydra.run.dir` 直接插值环境变量：

```yaml
dir: "${oc.env:G05_OUTPUT_DIR}/${hydra:runtime.choices.task}/${exp_name}"
```

启动器既不 `source .env`，也不在运行前检查该变量；`finetune.py` 同样没有对它做非空断言。
实测在 `source .env` 后 `unset G05_OUTPUT_DIR`，运行
`bash scripts/run/finetune.sh 1 libero --dry-run --max_datasets 1`，30 秒超时前已生成：

```text
None/libero/test/train.log
None/libero/test/.hydra/{config,overrides,hydra}.yaml
None/libero/test/logs/pretrain_log.txt
```

也就是说，缺少必要环境变量时不是快速失败，而是把训练产物写到仓库根。测试产物已删除。
此外，本地 `.env` 的默认值指向历史 repro 的 smoke checkpoints：

```text
G05_OUTPUT_DIR="/mnt/shared/smoke/GalaxeaVLA__repro__20261218-114817__setup/checkpoints"
```

因此“只给一份 YAML 清单即可复跑”也不成立：必须再带一份正确的 `.env` 或手工设置变量。

#### 1.3 Effective config 没有落盘（P1）

实际 run 目录保存的是 `.hydra/config.yaml`，其中 `grep -c '\${'` 为 **34**，仍含未解析项，例如：

```text
output_dir: ${hydra:runtime.output_dir}
task: ${hydra:runtime.choices.task}
experiment_name: ${split:${logger.task},-1}_${exp_name}
...
```

`scripts/finetune.py:528-529` 已经计算出完全解析的
`OmegaConf.to_container(cfg, resolve=True)` 并序列化到局部变量 `cfg_json`，但后续没有写文件，
该变量是死代码。训练目录也没有保存原始 task YAML、commit 或启动命令；`wandb/git_diff.patch`
仅覆盖 `*.py` 的未提交 diff，不能替代完整快照。

#### 1.4 权重加载

- 2B：`Loaded 946 / 946`，`Partial=0`，`Missing=0`，`Unexpected=0`。
- 0.8B：`320 keys mapped, 1 missing (expected for tied lm_head)`，日志明确
  `action_expert: random init`；这与 0.8B 没有 G05-base 预训练权重的事实一致。
- `load_model_from_checkpoint` 有较完整的加载日志与 `return_info` 信息；但 `finetune.py`
  的调用没有传入 `return_info`，也没有对通用的 missing/unexpected 做 fail-fast。当前仅在
  meta-device 参数残留时 `raise RuntimeError`。因此“当前两条 run 加载符合预期”有日志证据，
  但“任意错误权重都会启动失败”这一通用保障仍不完整。

#### 1.5 路径可移植性

- `configs/task/libero_ar.yaml` 仍含私有绝对路径
  `/efm-nas/efm-nas/group-jt/dataset_stats_0520_b1k.json`，预训练权重与 action tokenizer 仍用
  `OpenGalaxea/...` 远端标识；这些是存量配置，但在共享机之外不能直接复跑。
- 新增 0.8B 模型 YAML 使用 `/mnt/shared/models/Qwen3.5-0.8B` 绝对路径；该路径在
  `docs/storage.md` 的共享根下，本机可追溯，但跨机器仍需要重新配置。
- `data/stats/libero_stats.json` 实际软链到
  `/mnt/shared/smoke/GalaxeaVLA__repro__20261218-114817__setup/configs/stats/libero_stats.json`。

### Step 2｜训练 bash 启动器

已有 `scripts/run/finetune.sh`（不是“只有手敲命令”），但必备项不完整：

| 必备项 | 结果 | 证据 |
|---|---|---|
| shebang | ✅ | `#!/bin/bash` |
| `set -euo pipefail` + `cd` | ❌ | 脚本没有 `set -e`；计算了 `PROJECT_ROOT` 但没有 `cd`，从仓库外启动时相对路径 `scripts/finetune.py` 会失败 |
| YAML 参数真源 | ⚠️ | task YAML 是主来源，但输出根依赖 env，GPU 数在 CLI/env；没有“来源”打印 |
| 前置检查 | ❌ | 未检查 Python/venv/依赖、YAML 是否存在、权重、GPU、`G05_OUTPUT_DIR`、磁盘 |
| 设备选择 | ⚠️ | 支持 `<num_gpus>` 和 `NPROC_PER_NODE`/`MLP_WORKER_GPU`，但没有显式 GPU 空闲/数量预检 |
| 统一启动器 | ✅ | `python -m torch.distributed.run`，参数带引号，支持多节点 |
| `DRY_RUN=1` 打印最终命令 | ❌ | 只有 CLI `--dry-run`；其实现仅设置环境变量 `DRY_RUN=1`，不会打印后退出；`DRY_RUN=1` 单独设置也不会被 shell 识别为 print-only |
| 归档留痕 | ❌ | 没有把启动脚本/YAML/commit/关键环境写入 run 目录 |
| 日志 | ⚠️ | Hydra/Python 日志落在 run，但没有 `tee`、tmux/setsid 约束 |
| 退出与 hook | ❌ | 没有 `trap EXIT`、`TRAIN_RC` 或训后步骤；无终报 hook |
| 冒烟模式 | ❌ | 没有 `SMOKE=1`，没有 smoke 输出切换 |
| 审计友好 | ❌ | 不打印 effective config / run_id / 输出绝对路径 / GPU 列表 / 日志路径 |

`bash -n` 通过，且 `--test`、`--max_datasets`、`--dataset`、`--mixture`、`--overfit_batch`
等日常入口可用。需要特别指出：脚本头部注释把 `--dry-run` 描述为
“Print the resolved Hydra config and exit without training”，但实际代码只设置
`DRY_RUN=1` 后继续走完整 Python 入口。`scripts/finetune.py` 的语义则是
“Training 1 step + 1 eval step”，仍然会加载模型、初始化分布式并写日志；审计实测 30 秒内
未退出。这既不是 print-only，也不是不写盘的纯配置检查。

此外，在未 `source .env`/未激活 venv 的干净 shell 中，启动器会因系统 Python 缺少 `hydra`
直接报 `ModuleNotFoundError`。README 虽要求先 `source .env`，但启动器自身没有依赖/环境
预检，不满足“带前置检查、可复制”的要求。

### Step 3｜训练/YAML/报告产物落盘

- 最近两条 5k run 的权重、`dataset_stats.json`、日志、闭环评测与报告都在
  `/mnt/shared/smoke/...`，`docs/reports/` 下的报告也按 `docs/README.md` 可达；这部分符合。
- `training-status/` 已在 `docs/storage.md` 的 extras 登记。
- 但上面 §1.2 的 `None/` 逃逸路径已经实际发生；这属于启动器/YAML 共同造成的 P0 存储违规。
- 输入侧 `data/stats/libero_stats.json` 指向 smoke 历史 repro；smoke 目录若清理，本地 2B
  配方会失去统计量输入。这不应作为长期训练输入依赖。
- 现有 `libero_ar.yaml` 的 `/efm-nas/...` 私有路径与远端 `OpenGalaxea/...` 标识不满足
  “禁止个人绝对路径”的长期可移植性要求（存量配置文件，可记录豁免）。

### Step 4｜训练最终报告与开环测试

**没有自动 hook。** 在 `scripts/run/finetune.sh` 和 `scripts/finetune.py` 中没有
`FINAL_REPORT`、`final_report`、终报生成调用或 `trap EXIT`；`grep` 报告相关符号时只找到
`eval_open_loop` 脚本自身。训练成功/失败都不会自动产出模板报告。

现有两份报告是手工产物：

- `docs/reports/g05-libero-ar-finetune_2026-12-20.md`
- `docs/reports/g05-2b-vs-08b-benchmark_2026-12-21.md`

两者均通过 `check_final_report.sh` 的结构校验，均含权重、数据集、参数和 §7 开环/闭环章节；
但 §7 明确写了**开环动作 L1/MAE 未执行**，只以 AR 闭环成功率作为验收指标。按 skill §5.3，
未执行开环时要写原因与补测命令，且交付状态不能标成“完整通过”。报告当前写的是“最终状态：
成功/完成”，没有宣称完整通过，但开环必含项仍缺。0.8B 没有独立终报，其数据合并在对比报告中。

仓库已有 `scripts/run/eval_open_loop.sh` / `scripts/eval_open_loop.py`，可加载最终权重并计算
AR/FM 动作 L1，属于可复用的开环能力；但训练启动器没有调用它，也没有把结果写入终报模板。
`report-spec/check_docs.py docs` 全量校验仍为 **29 error / 31 warning**，主要是历史文档的
front matter、目录桶和未索引问题；本次审计只记录基线，没有把这些历史错误算作训练 infra
新增缺陷。

### Step 5｜验收清单

| # | skill 验收项 | 结果 |
|---|---|---|
| 1 | `<storage-doc>` 存在且 `check_storage.sh` 通过 | ❌ 文档存在，校验 FAIL（历史遗留） |
| 2 | 训练参数以 YAML 为唯一真源，CLI/env 只做覆盖且有来源记录 | ❌ 输出根/GPU 数依赖 env/CLI，无来源记录 |
| 3 | 新增 YAML 命名符合 §2.5，改名全仓同步 | ✅ 新增 2B/0.8B 配方符合；存量 `libero_ar.yaml` 豁免 |
| 4 | effective config 已落盘并与 YAML 对账 | ❌ 只有 34 处未解析插值的 `.hydra/config.yaml` |
| 5 | 权重路径/keys/shapes/参数/冻结验证，missing/unexpected 已处理 | ⚠️ 两条 run 有日志证据；通用 missing/unexpected 非 fail-fast |
| 6 | `<train-script>` 存在，`bash -n`/`DRY_RUN=1` 通过，含前置检查、设备选择、归档、日志、冒烟 | ❌ 仅 `bash -n` 通过；其余多缺 |
| 7 | 训练/冒烟产物、日志、报告路径合规，冒烟只进 smoke | ❌ 实际 run 合规，但存在 `None/` 仓库根逃逸 |
| 8 | 终报 hook 接入启动器，固定模板含开环，最小 run 验证 | ❌ 无 hook，手工报告且开环未执行 |
| 9 | 已交接给 `train-perf-tuning` 的清单（存储规范、YAML、启动器、effective config、冒烟产物、终报模板+hook、开环命令） | ❌ 缺少 effective config、自动终报/hook 与冒烟验收，不能交接 |

## 4. 整改建议（按优先级）

### P0：先补齐两个阻断项

1. **在启动器最前面做输出根和环境的硬校验**：
   - 增加 `set -euo pipefail`、`cd "$PROJECT_ROOT"`；
   - 在调用 Python 前检查 `G05_OUTPUT_DIR`（或统一改为 YAML/`OUT_ROOT`）非空、目录可写；
   - 检查 Python 环境/依赖、task YAML 存在、GPU 数量、预训练权重路径；
   - 任何缺失立即非零退出，禁止生成 `None/` 或仓库根输出。
2. **在启动器训练结束后无条件调用终报生成器**：
   - 捕获 `TRAIN_RC`，用统一退出路径/`trap` 处理成功、失败和中断；
   - 报告写入 `docs/reports/`（或规范指定目录），文件名带 run_id/timestamp，原子写；
   - 固定 9 节模板，包含权重、数据集、参数、训练结果、开环测试、失败原因；
   - 调用 `scripts/run/eval_open_loop.sh` 对最终 checkpoint 做开环 L1/MAE，并把命令、样本数、
     指标、耗时写入 §7；若确未执行，必须写“未执行 + 原因 + 补测命令”，状态不能标完整通过。

### P1：启动器与可追溯性

3. **修正 `--dry-run` 契约**：`DRY_RUN=1` 或 `--dry-run` 应打印最终 torchrun 命令和关键
   effective 值后立即 `exit 0`，不加载模型、不写日志、不占 GPU。另设 `SMOKE=1` 做 1–2 步
   最小训练，强制使用 smoke tier + 独立 run_id，不写正式权重。
4. **保存 effective config 与来源**：将 `finetune.py` 已经计算出的 `cfg_json` 写入
   `output_dir/effective_config.json`（或 `config.resolved.yaml`），同时归档原始 task YAML、
   Hydra overrides、`git rev-parse HEAD`、完整 `git diff`、启动脚本和最终命令；现有
   `wandb/git_diff.patch` 只覆盖 Python diff，不能替代这些。
5. **补齐启动器归档/日志**：把脚本、YAML、commit、环境与命令记录写入 run 目录；run 日志用
   `tee` 落盘；需长训时用 tmux/setsid，但不要用 `exec` 跳过训后 hook。
6. **修正 `.env` 默认值**：不要把新训练默认输出指向历史 repro 的 smoke checkpoints；改为
   新 run 的 smoke 根或强制调用方显式设置，并在 README/启动器中说明。

### P2：权重与存储卫生

7. **权重加载 fail-fast**：在 `finetune.py` 的加载路径记录并断言 `missing_keys` /
   `unexpected_keys`；只允许显式白名单（如 tied lm_head、按设计 random init 的 action expert），
   其余非空即失败。保留现有的加载汇总框作为证据。
8. **存储遗留项**：`check_storage.sh` 的 `pear` 与 `models/` 顶层散放文件需按
   storage-planning 流程与使用者确认后处理，不在本审计中擅自移动/删除。
9. **稳定 sidecar 路径**：把本地配方依赖的 `libero_stats.json` 从历史 smoke 路径移到
   `datasets/` 或项目稳定的 `data/stats/` 位置；避免 smoke 清理导致训练输入失效。
10. **存量私有路径**：`libero_ar.yaml` 的 `/efm-nas/...` 与远端 `OpenGalaxea/...` 作为存量
    配置至少要在文档中标注“需在本机替换/离线准备”，新增配方不要继续扩散个人绝对路径。
11. **文档一致性**：修正启动器 `--test` 注释中的 `MAX_EMBODIMENTS=17` 与代码实际值 5 的
    不一致，及 `--dry-run` 的注释语义；把 `data/stats` 依赖写入运行前置说明。

## 5. 复现审计命令

```bash
cd /root/workspace/GalaxeaVLA

# Step 0
bash /root/workspace/agent-skills/storage-planning/scripts/check_storage.sh

# Step 1/2 静态检查
bash -n scripts/run/finetune.sh
grep -n 'G05_OUTPUT_DIR' configs/train.yaml
grep -c '\${' /mnt/shared/smoke/GalaxeaVLA__libero_ar__20261220-160939__bs1-8bit-ar/checkpoints/libero_g05_ar_bs8_8bit_4090/ar_bs8_5000/.hydra/config.yaml
grep -n 'cfg_json' scripts/finetune.py
grep -n 'Loaded\|Missing\|Unexpected' \
  /mnt/shared/smoke/GalaxeaVLA__libero_ar__20261220-160939__bs1-8bit-ar/checkpoints/libero_g05_ar_bs8_8bit_4090/ar_bs8_5000/logs/pretrain_log.txt

# Step 4 报告结构
bash /root/workspace/agent-skills/train-infra/scripts/check_final_report.sh \
  docs/reports/g05-libero-ar-finetune_2026-12-20.md
bash /root/workspace/agent-skills/train-infra/scripts/check_final_report.sh \
  docs/reports/g05-2b-vs-08b-benchmark_2026-12-21.md

# 仓库文档基线（历史遗留，不等于本审计新增）
python3 /root/workspace/agent-skills/report-spec/check_docs.py docs
```

> 上面没有列出缺少 `G05_OUTPUT_DIR` 的破坏性 dry-run 复现命令；该测试会在仓库根生成
> `None/`，本次审计已执行、记录并清理，不应作为日常验收命令重复运行。

## 6. 限制说明

- 本审计只做合规分析，没有修复代码、YAML、存储或报告 hook；因此结论是“当前状态不符合”，
  不是“修复后状态”。
- 审计针对 `main` @ `89f2322` 加当前未提交工作树；工作树包含 AR-only、0.8B 和训练修复改动，
  报告里的训练/评测数字来自既有日志与报告，未在本次审计中重跑。
- `check_storage.sh` 的 FAIL 是 `docs/storage.md` 已登记的历史遗留，未擅自迁移；其存在仍会
  阻止严格验收。
- 未完成一次完整的 `SMOKE=1`/自动终报闭环，因此 Step 5 的“最小 run 验证报告已生成”无法
  勾选；这也正是需要补齐的 infra 工作。
