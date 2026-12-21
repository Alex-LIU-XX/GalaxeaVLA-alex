# GalaxeaVLA（G0.5）代码库导览

> 用一套自回归视觉-语言-动作模型，把机器人看到的多视角画面、听到的任务指令和当前本体状态，转换成可执行的关节 motion chunk；这份仓库同时包含训练、微调、评测和真机部署链路。

| 项目 | 内容 |
| --- | --- |
| 项目 | GalaxeaVLA（Python 包名 `g05`）；单仓包含核心库、Hydra 配置、训练/评测/部署脚本以及各机器人/仿真的实验入口 |
| 代码版本 | `main` @ `89f2322`（2026-08-13）；核对时工作区有未提交改动：`docs/README.md` 已修改，另有 2 个核对前已存在的未跟踪文档；本导览为新增文件 |
| 覆盖范围 | 全仓（`src/g05`、`configs`、`scripts`、`tools`、`tests` 与 `experiments` 入口）；`experiments` 内部客户端只读到入口与协议层，未逐行展开；外部模拟器、子模块仓库和私有客户端不在本次覆盖内 |
| 读者 | 刚加入团队、需要理解 VLA 训练/部署链路的工程师，以及准备做第一次改动的维护者 |
| 最近核对 | 2026-12-20 |
| 文档状态 | complete |
| 阅读提示 | 先读 §1，再按「按你的目标找章节」跳转；关键文件与本次实际执行过的命令见 §12 |

## 1. 先读这里

**30 秒版本**：GalaxeaVLA 是 Galaxea 的 G0.5 模型仓库。它把多视角图像、文字指令和机器人状态拼成一条 token 序列，交给 Qwen3.5 2B 基座（以及可选的连续动作头）预测动作 chunk。训练数据是 LeRobot 格式；部署时 GPU 侧跑 WebSocket policy server，机器人侧只负责采集观测、发送观测和执行动作。新人第一步：先看 `configs/task/r1lite.yaml` 了解一次任务如何组装，再看 `scripts/serve_policy.py` 了解模型如何被调用。

**如果只记住三件事**：

1. 这个项目的核心不是「一个网络直接猜关节角」，而是一套约定：**数据模板 → token 序列 → 动作 token / 连续动作 → 反归一化动作**。换机器人主要改数据配置和模板，不是重写模型。
2. 代码里并存两条动作路径：**AR 离散 token（ActionCodec）** 和 **FM 连续动作头（action expert）**；不同 task 的开关不同，必须以 checkpoint 的 `.hydra/config.yaml` 为准。
3. 训练、评测、部署共用同一套 `processor.preprocess` 和 `samples` 结构。模板、归一化统计量、`parts_meta` 任意一处不一致，都会表现成「模型能跑，但动作尺度或部件对不上」。

**一张图看懂**：

```mermaid
flowchart LR
    A[机器人或数据集<br/>图像 + 指令 + 状态] --> B[Processor<br/>归一化、合并部件、填模板]
    B --> C[InputPreprocessor<br/>模板切成 token 序列]
    C --> D[Qwen3.5 VLM<br/>视觉编码 + prefill]
    D --> E[动作生成<br/>AR 离散 token 或 FM 连续头]
    E --> F[后处理<br/>反归一化 + 拆分部件]
    F --> G[机器人动作 chunk<br/>或训练时的 loss]
```

**按你的目标找章节**：

| 你现在的目标 | 建议先看 |
| --- | --- |
| 30 秒知道这个项目是什么 | §1、§2 |
| 把环境、配置和最小检查跑起来 | §3 |
| 找到某类文件或入口 | §4 |
| 理解整体架构 | §5、§6 |
| 理解一次观测如何变成动作 | §7 |
| 准备第一次改代码 | §9、§10 |
| 查已知风险、未验证项或精确证据 | §11、§12 |

**这份文档怎么读**：第 1–2 节建立全貌，第 5–7 节解释架构与主流程，第 9–10 节指导修改与阅读，第 11–12 节给出风险与证据。

## 2. 这个项目是什么

先理解它要解决的痛点：训练一个机器人基础模型，难点往往不在「写一个 Transformer」，而在 **让不同机器人、不同采集批次的数据说同一种语言**，并保证训练出来的模型在真实部署时看到完全相同的输入。这个仓库把数据清洗、动作离散化、模板拼接、训练、评测和在线服务放进同一套代码约定里。

**它解决什么问题**：为 G0.5 提供可复现的训练/后训练与部署实现。G0.5 的主线是让 Qwen3.5 视觉语言模型直接充当策略：在同一个自回归流里生成推理内容和动作 token；同时仓库保留了连续动作头，供不同任务或 checkpoint 使用。

**谁在用它**：

- 研究 VLA 架构、动作 tokenizer 和机器人后训练的工程师；
- 想用 `g05-base` 在自己的 Galaxea 机器人数据上微调的团队；
- 需要把训练好的 checkpoint 部署成在线 policy server、对接 ROS2 或 LeRobot 客户端的部署工程师；
- 需要在 LIBERO、RoboTwin 等仿真器里做批量评测的开发者。

**它负责什么**：

- 把 LeRobot 格式的多 embodiment 数据读成统一张量，做归一化、滤波、部件合并和样本模板拼接。
- 组装 Qwen3.5 VLM + 视觉塔 + 可选动作专家，支持离散动作 token 和连续 flow matching 两种输出。
- 用 Hydra 配置启动单机/多卡训练、保存 checkpoint、复制推理所需的 sidecar 文件。
- 加载 checkpoint 做离线评测，或启动 WebSocket 服务接收原始观测并返回动作 chunk。
- 提供各机器人/仿真的入口和客户端示例（R1 Lite、R1 Pro、SO-100/101、DROID、LIBERO、RoboTwin）。

**它不负责什么**：

- 不分发权重、数据集和仿真资产；这些需要从 Hugging Face 或外部仓库准备。
- 不包含完整的动作 tokenizer 训练脚本；仓库提供 tokenizer 实现和推理/编码逻辑，但注释里提到的 `train_vq.py` 不在当前源码树中。
- 不负责机器人底层控制、ROS2 驱动或 DROID 的 Franka 客户端；它们位于 `experiments` 的外部依赖或子模块中。
- 不继续维护 README 中提到的 legacy G0 / G0Plus 代码与 Docker/演示入口；当前分支聚焦 G0.5。

**技术栈**：

| 技术 | 用来做什么 | 依据 |
| --- | --- | --- |
| Python 3.10 + uv | 运行时与依赖锁定 | `pyproject.toml`、`.python-version`、`uv.lock` |
| PyTorch 2.7.1 (cu128) | 模型训练与推理 | `pyproject.toml` |
| Transformers 4.57.1 / Qwen3.5 实现 | 视觉语言基座与 processor | `pyproject.toml`、`src/g05/models/g05/qwen35/` |
| flash-attn-4、flash-linear-attention、liger-kernel | 混合注意力与省显存交叉熵 | `pyproject.toml` |
| Hydra 1.3 + OmegaConf | 四层配置组合与命令行覆盖 | `configs/train.yaml`、`configs/task/*.yaml` |
| LeRobot / datasets 3.6 / torchcodec | 读取机器人示范数据与视频 | `src/g05/data/` |
| Accelerate + DDP | 分布式训练 | `scripts/finetune.py` |
| WebSocket + msgpack | 在线推理服务协议 | `scripts/serve_policy.py`、`src/g05/utils/websocket/` |
| ROS2 / LeRobot 客户端 | 真机侧采集与执行 | `experiments/r1lite/`、`experiments/r1pro/`、`experiments/so100/` |

## 3. 五分钟跑起来

**前置条件**：

- Linux；Python `>=3.10.16,<3.11`（`.python-version` 指定 3.10.16）。
- 建议使用 `uv` 创建环境和安装依赖；需要与 CUDA 12.8 匹配的 PyTorch。
- 至少一张 NVIDIA GPU：推理官方模型通常需要超过 8 GB 显存，全量微调需要超过 70 GB 显存。
- 安装 `ffmpeg`（视频数据与部分评测需要）。
- 访问 Hugging Face 的 G0.5 gated 仓库需要登录并准备 HF token。
- 真机部署还需要机器人侧对应的 ROS2 或 LeRobot 环境。

**工作目录**：以下命令默认在仓库根目录执行。

**第 1 步：安装依赖**

```bash
uv sync --index-strategy unsafe-best-match
# 需要运行测试或开发工具时：
# uv sync --extra dev --index-strategy unsafe-best-match
source .venv/bin/activate
```

**第 2 步：准备必要文件**

从 Hugging Face 下载 `OpenGalaxea/G05` 到仓库根的 `checkpoints/`，并保持每个模型自己的 sidecar 文件：

```text
checkpoints/
├── action_tokenizer.pt
├── qwen3_5_2b_base_processor/
├── g05-base/
│   ├── .hydra/config.yaml
│   ├── checkpoints/model_state_dict.pt
│   └── dataset_stats.json
└── g05-libero/
    ├── .hydra/config.yaml
    ├── model.pt
    └── dataset_stats.json
```

训练还需要准备 LeRobot 格式数据集，并把 `configs/data/<task>.yaml` 中的示例 `dataset_dirs` 改成真实路径。LIBERO 评测需要在 checkpoint bundle 内额外准备 `action_tokenizer.pt` 与 `hf_processor` 的软链，具体清单见 [README](../README.md#model-checkpoints)。

**第 3 步：运行最小验证**

```bash
export G05_OUTPUT_DIR=/path/to/output

# 确认解释器、PyTorch、CUDA 与 g05 包
PYTHONPATH=src .venv/bin/python -c "import torch, g05; print(torch.__version__, torch.cuda.is_available())"

# 确认 Hydra 配置能解析，且模型入口、动作维度等字段正确
.venv/bin/python tools/resolve_config.py r1lite --key model.model_arch

# 打印生效检查值 + 最终命令并退出；不创建 run dir、不加载模型、不占 GPU
DRY_RUN=1 bash scripts/run/finetune.sh 1 r1pro --max_datasets 1
```

**怎么确认成功**：

- 导入命令应打印 PyTorch 版本和 `True`（CUDA 可用），且 `g05` 指向本仓库的 `src/g05/__init__.py`。
- `resolve_config.py` 应打印 `model.model_arch`，其中 `_target_` 为 `g05.models.g05.g05_policy_qwen35.G05PolicyQwen35`，`action_dim` 与 task 配置一致。
- dry-run 应打印 preflight 结果和最终 torchrun 命令后以 0 退出；这表示配置、tokenizer/权重路径和基础校验能走通。真正的训练 run 结束后会自动生成 `docs/reports/` 终报并触发最小开环测试。
- 真正训练时，日志应出现 `Max step ... reached` 或对应 step 的 loss 打印；serve 成功时会出现 `Policy server listening on ws://...`。

**如果跑不起来**：

- 先检查 `G05_OUTPUT_DIR` 是否设置；启动器会自动加载仓库 `.env`，缺失时会直接失败，不再静默写出仓库根 `None/`。
- 再检查 checkpoint 是否带齐 `.hydra/config.yaml`、`dataset_stats.json`、`action_tokenizer.pt` 和 `hf_processor/`；serve/eval 会从 checkpoint 目录解析运行配置和统计量。
- 如果卡在数据加载，检查 `configs/data/<task>.yaml` 里的 `dataset_dirs` 是否还是示例路径，以及数据是否为 LeRobot v3 结构、是否安装 `ffmpeg`。
- 如果卡在 CUDA 扩展，确认 `flash-attn`、`flash-linear-attention`、PyTorch 与驱动版本互相匹配；不同 CUDA/驱动环境可能需要换用兼容的 wheel。

- **已实际验证**：在 `main @ 89f2322`、Python 3.10.16、torch 2.7.1+cu128 的当前工作区中，实际执行了 `import torch, g05`（CUDA True）与 `tools/resolve_config.py r1lite --key model.model_arch`，均通过。另执行了仓库自带的合成单测，结果失败，详见 §11 与 §12。
- **尚未验证**：本次没有加载 11 GB 级模型权重，也没有启动推理服务、跑训练 step、跑 LIBERO/RoboTwin 闭环评测或真机客户端；这些命令都依赖外部权重、数据集或机器人环境。
- **后续验证（2026-12-21）**：当前工作区随后完成了 2B/0.8B 5k AR-only 微调、LIBERO AR 闭环评测、2B strict 权重加载探针以及 train-infra 端到端 smoke；证据见 [train-infra 整改报告](reports/train-infra-remediation_2026-12-21.md) 与 `docs/reports/`。

## 4. 仓库里有什么

仓库按「核心库 / 配置 / 入口脚本 / 实验适配 / 文档」分层。Git 跟踪约 327 个文件，其中 `src` 116 个、`experiments` 103 个、`configs` 32 个、`scripts` 17 个、`tests` 6 个。

```text
GalaxeaVLA/
├── src/g05/              # 核心 Python 包
│   ├── models/g05/       # Policy、Model、InputPreprocessor、AR/FM Helper、Qwen3.5 模块
│   ├── data/             # LeRobot 数据集、Mixture 数据集、embodiment 适配
│   ├── data_processor/   # Processor、图像/动作变换、SamplesBuilder
│   ├── tokenizer/        # ActionCodec（VQ）与动作 token 注册/编解码
│   └── utils/            # 配置解析、checkpoint、数据统计、日志、训练与评估工具
├── configs/              # Hydra 配置：train、task、model、tokenizer、data、parts_meta
├── scripts/              # 训练、在线推理、离线评估及运行脚本
├── experiments/          # R1 Lite/R1 Pro、SO-100、DROID、LIBERO、RoboTwin 入口与客户端
├── tests/                # 数据链路、服务和训练/评测一致性检查
├── tools/                # resolve_config、export_checkpoint
├── docs/                 # 架构设计、数据格式、部署与复现文档
├── skills/               # LIBERO 训练 setup 指南
├── checkpoints/          # 不入库：模型权重与 sidecar
└── data/                 # 不入库：LeRobot 数据集与统计量
```

**想找什么，去哪里**：

| 我想找…… | 看这里 |
| --- | --- |
| 怎么启动训练 | `scripts/finetune.py`、`scripts/run/finetune.sh` |
| 怎么启动在线推理服务 | `scripts/serve_policy.py`、`scripts/serve_policy_mem.py` |
| 模型主体与推理编排 | `src/g05/models/g05/g05_policy.py`、`src/g05/models/g05/g05_model.py` |
| 数据如何变成 token | `src/g05/data_processor/processor/`、`src/g05/models/g05/io/input_preprocessor.py` |
| 动作 token 如何编解码 | `src/g05/tokenizer/interface/vq_base.py`、`src/g05/tokenizer/models/actioncodec2_v2/` |
| 配置怎么写、怎么覆盖 | `configs/QUICK_START.md`、`docs/architecture/config.md` |
| 各机器人协议和示例 | `experiments/<robot>/README.md` |
| 测试与一致性检查 | `tests/`（见下方入口说明） |
| 已知设计与复现细节 | `docs/architecture/`、`docs/reproduction-report.md` |

**入口清单**：

- **训练**：`scripts/finetune.py` 是 Hydra 主入口；外层 `scripts/run/finetune.sh` 负责解析 task 名、组织 `torchrun` 参数并透传 Hydra override。
- **在线服务**：`scripts/serve_policy.py` 是基础 WebSocket 服务；`serve_policy_mem.py` 面向多帧记忆（每相机保存历史帧 deque）；`serve_policy_batched.py` 做动态批处理；`serve_policy_roboarena.py` 提供 RoboArena/OpenPI 兼容协议。
- **离线评估**：`scripts/eval_open_loop.py` 可以直接加载模型，也可以通过 `--client_mode` 连接 policy server；`--no_model` 只可视化 GT。
- **仿真/机器人入口**：`experiments/libero/eval_libero_parallel.py`、`experiments/robotwin/run_robotwin_manager.py`、`experiments/so100/so100_policy_client.py`、`experiments/r1lite/run.py`、`experiments/r1pro/run.py`。
- **测试**：`tests/test_dataloader_batch.py` 检查数据与 batch；`tests/test_train_eval_serve_consistency.py` 比较训练 batch、离线 eval 和 serve 的预处理；`tests/test_serve_vs_dataset.py` 比较数据集与在线服务的输入；`tests/test_serve_policy_dynamic_batching.py` 验证变长请求批处理一致性。

**生成物与第三方目录**：

- `.venv/`、`checkpoints/`、`data/` 是本地环境/资产目录，不随 Git 提交；`checkpoints/` 在本次工作区以软链形式挂载。
- `experiments/droid/droid-franka-client/` 是 Git 子模块，当前 checkout 未初始化；需要时执行 `git submodule update --init --recursive`。
- `src/g05` 下的 `__pycache__/`、`src/g05.egg-info/` 是生成物，不要手改。

**本次未深入的部分**：`experiments` 里各自客户端的调度、ROS2 topic 细节和仿真环境封装；外部 LIBERO/RoboTwin 代码；DROID 子模块仓库。它们由各目录 README 单独说明。

## 5. 它是怎么工作的

把仓库想成一条翻译流水线：**数据层**先把不同机器人的原始字段翻译成统一张量和统一模板；**processor / InputPreprocessor** 再把模板翻译成模型能读的 token 序列；**G05Model** 用 Qwen3.5 视觉语言主干做 prefill，再由 AR 或 FM 头生成动作；**Policy** 负责把这几步串起来，并把模型输出翻译回机器人能执行的部件动作。

```mermaid
flowchart LR
    subgraph Input
        R[机器人原始观测 / LeRobot 样本]
        C[配置 + dataset_stats.json]
    end
    R --> DS[MixtureLerobotDataset<br/>按 embodiment 路由]
    C --> P
    DS --> P[Processor + SamplesBuilder<br/>归一化、合并部件、填模板]
    P --> IP[InputPreprocessor<br/>模板到 token / label / mask]
    IP --> M[G05Model<br/>Vision + Qwen3.5 VLM + Action Expert]
    M --> AR[ARHelper<br/>交叉熵 / 自回归采样]
    M --> FM[FMHelper<br/>flow matching 连续动作]
    AR --> AC[ActionCodec<br/>动作 token 到连续动作]
    AC --> O[Postprocess<br/>反归一化、拆分部件]
    FM --> O
    O --> R
```

**几个主要角色**：

| 角色 | 它负责什么（人话） | 对应代码 |
| --- | --- | --- |
| 入口编排层 | 解析 Hydra 配置、创建数据/模型/优化器、决定训练或推理流程 | `scripts/finetune.py`、`scripts/serve_policy.py`、`scripts/eval_open_loop.py` |
| 数据与样本层 | 读 LeRobot 数据，按 embodiment 合并，做归一化、滤波、部件对齐，填充对话模板 | `src/g05/data/`、`src/g05/data_processor/` |
| 模型层 | 视觉塔 + Qwen3.5 VLM + 可选 action expert；一次 prefill 产出 hidden 与 KV cache | `src/g05/models/g05/g05_model_qwen35.py`、`src/g05/models/g05/qwen35/` |
| 算法 Helper 层 | 不带权重，只实现 AR 交叉熵/采样和 FM 损失/去噪等算法 | `src/g05/models/g05/helpers/ar_helper.py`、`fm_helper.py` |
| 动作编解码层 | 在动作 token 与连续动作之间转换，维护 codebook、部件标记和 block-wise 规则 | `src/g05/tokenizer/interface/vq_base.py`、`src/g05/tokenizer/models/actioncodec2_v2/` |
| 配置与运维层 | Hydra 配置解析、checkpoint 读写、统计量管理、日志与评测指标 | `configs/`、`src/g05/utils/config/`、`src/g05/utils/checkpoint/` |

**为什么这样分层**：

- **数据层不依赖模型层**：`src/g05/data` 和 `data_processor` 只处理张量与样本字典，因此可以单独做数据单元测试，也能替换数据源而不动模型。
- **token 化只有一个入口**：模型侧 `InputPreprocessor` 负责把 `samples` 变成 `input_ids / labels / attention_mask`，训练和推理走同一套模板解析，减少 train/serve skew。
- **Helper 不持有权重**：AR/FM 的算法逻辑独立于 `G05Model`，模型类只负责权重、前向和 KV cache 管理，便于单独修改损失或采样策略。
- **Policy 只做编排**：`G05Policy` 把“预处理 → 模型 → 后处理”串起来，`G05PolicyQwen35` 只覆盖 Qwen3.5 特有的词表和位置编码差异。

**扩展点**：

- **配置即插件表**：Hydra 通过 `_target_` 指向 Python 类，例如 `samples_builder._target_`、`processor._target_`、`model.model_arch._target_`，改配置就能换实现。
- **样本模板**：`SamplesBuilder` 的子类决定输入文本长什么样；新增一个 CoT 字段或新任务模板，通常只需继承 `BaseSamplesBuilder` 并实现 `template` 与 `_populate_extra_samples`。
- **数据变换**：`data_processor/transforms/` 里的动作/状态变换、图像增强、旋转表示都可以组合进 data config。
- **动作 tokenizer**：`tokenizer/models/` 下按后端家族实现不同的量化器；默认是 `actioncodec2_v2`。
- **外部接入**：`experiments/<robot>` 下的客户端只需遵守「发 raw obs、收动作字典」的 WebSocket 协议，不需要依赖 torch。

## 6. 几个必须懂的概念

| 概念 | 用大白话理解 | 对应代码 |
| --- | --- | --- |
| G0.5 / VLA | 机器人策略模型：输入图像、语言和本体状态，输出未来若干步动作。G0.5 用 Qwen3.5 作为视觉语言大脑，让动作也成为模型词表里的一部分。 | `src/g05/models/g05/g05_policy_qwen35.py` |
| ActionCodec | 动作 tokenizer。它不是把关节角直接当一个数字，而是先用残差向量量化（RVQ）把一段动作压成若干 codebook 索引，再用部件标记说明「这是左臂/右臂/下半身」。 | `src/g05/tokenizer/interface/vq_base.py`、`src/g05/tokenizer/models/actioncodec2_v2/` |
| AR 离散动作 vs FM 连续动作 | 两条并列的动作出口。AR 在词表上采样动作 code；FM 在连续空间里做 flow matching 去噪。**它们可以同时打开，不是互斥选项**。 | `src/g05/models/g05/helpers/ar_helper.py`、`fm_helper.py`、`g05_policy.py` |
| 模板与 SamplesBuilder | 每个样本会填进一段带占位符的文本模板，例如图像占位、任务指令、状态和动作。SamplesBuilder 负责决定模板结构和每个占位符填什么。 | `src/g05/data_processor/processor/samples_builder.py` |
| `TOKEN_INDEX` 与 attention mask | 这里的 `attention_mask` 不是简单 0/1，而是 token 类别编码：0 padding、1 image、2 proprio、3 action、4 text、5 CoT、6 predicted text。它同时告诉模型哪些位置算 loss、哪些是图像、哪些是动作块。 | `src/g05/models/g05/io/input_preprocessor.py` |
| MixtureDataset / MixtureProcessor | 多个 embodiment 的数据混在一起训练时，按 `embodiment_type` 找到对应的数据处理配置；不是按数据集名字路由。 | `src/g05/data/mixture_lerobot_dataset.py`、`src/g05/data_processor/processor/mixture_processor.py` |
| 归一化统计量 | 动作和状态要做 z-score / 分位数归一化；统计量按 embodiment 存成 `dataset_stats.json`。模型训练和部署必须用同一份，否则动作会被放大或缩小。 | `src/g05/utils/data/normalizer.py` |
| Prefill 与 KV cache | 图像和文字只算一次，得到 prefix 的 KV cache；动作头的去噪或自回归解码复用这份 cache，不需要每个 denoise step 都重新编码图像。 | `src/g05/models/g05/g05_model.py`、`g05_model_qwen35.py` |

**最容易混淆的一点**：**动作 token 不是物理动作，`discrete_action` / `continuous_action` 也不是「训练开关」。** 动作 token 是 codebook 索引，要经过 `decode_ar` 和 action tokenizer 才能变回连续动作，再经过 postprocess 做反归一化和部件拆分。另一方面，当配置同时打开 `discrete_action` 和 `continuous_action` 时，`generate_action` 会先算连续头、再算离散头；最终返回的 `action` 键优先取连续头，离散结果放在 `ar_action`。所以「看到模型输出 `action`」不等于「走的是 AR 路径」，排查前先确认 checkpoint 的两个开关。

## 7. 跟着一条数据走一遍

下面用「R1 Lite 机器人发来一帧观测，服务返回一段动作」这条最贴近用户的主路径，把仓库串起来。训练路径共享前面大半段，只是最后一步变成计算 loss。

1. **机器人发来一帧原始观测**：客户端把多相机图像（`[C,H,W]` uint8）、各关节状态（`[D]` float32）和任务指令打包成 msgpack，通过 WebSocket 发给 GPU 上的服务。服务端在 `scripts/serve_policy.py` 的 `handler` 中接收消息，并在 `__reset__` 时清空当前 chunk 缓存。
2. **先验形状，再转张量**：`_validate_obs` 按 `shape_meta` 检查图像 key、状态维度和任务字段；`build_obs_dict` 把状态转成张量、为 `num_obs_steps` 时间步复制观测，并塞入全零的占位 action，目的只是让后面的 merger 能算出 action 的 padding mask。若服务加载了多个 embodiment，`embodiment_type` 决定用哪个子 processor。
3. **Processor 把一帧观测讲成训练时见过的样子**：`processor.preprocess` 做归一化、图像 resize/增强、动作滤波和 `action_state_merger`；`SamplesBuilder` 把指令、图像占位、状态和动作填进模板，产出 `samples`、`pixel_values`、`proprio` 等字段。
4. **拼 batch，交给 Policy**：`collate_fn_pad_sequences` 把多个样本堆成 batch；`PolicyInferencer` 把 batch 搬到 GPU，调用 `G05Policy.predict_action`。这个入口会走 `forward_inference`，内部按“prefill → 可选文本生成 → 动作生成”三段执行。
5. **VLM 做一次 prefill**：`InputPreprocessor.encode_inference` 按推理模式编码模板前缀；`G05Model._forward_vision` 编码多视角图像，Qwen3.5 VLM 在因果 mask 下算一遍 prefix，得到 `last_hidden` 和 KV cache。如果 checkpoint 打开了 `predict_cot`，这里会继续自回归生成推理文本，直到遇到 `<EOV>`。
6. **动作生成**：如果 `discrete_action` 打开，AR helper 用 KV cache 继续采样动作 token，`decode_ar` 把 token 文本还原成连续动作；如果 `continuous_action` 打开，FM helper 以 prefix KV 为条件，在连续动作空间做多步 flow matching。两者都开时，两套结果会同时返回，`action` 键取连续头结果，`ar_action` 保存离散头结果。
7. **后处理并回给机器人**：`processor.postprocess` 做反归一化、按部件拆分动作并恢复成客户端协议格式；`ChunkedPolicyWrapper` 把一段动作缓存起来，按 `action_steps` 逐帧发给客户端，缓存耗尽或收到 `__reset__` 后再请求新观测。客户端收到动作后交给控制器执行。

**一句话总结**：一帧原始观测 → processor 归一化并填模板 → VLM prefill 一次 → AR token 或 FM 连续动作 → 反归一化成 action chunk → WebSocket 回给机器人。

**想逐行追踪**：从 `scripts/serve_policy.py:403` 的 `handler` 进入，跟着 `PolicyInferencer.infer` → `G05Policy.forward` → `forward_inference` → `generate_action`；输入编码看 `src/g05/models/g05/io/input_preprocessor.py:929` 的 `encode_train` 和 `encode_inference`，模型前向看 `src/g05/models/g05/g05_model.py:512`。训练路径则是 `scripts/finetune.py` 里的 `model(batch)` → `forward_train`，最后同时算 CE loss 和 FM loss。

## 8. 配置、依赖与边界

**你需要准备什么**：

| 输入/文件 | 为什么需要 | 从哪里来 |
| --- | --- | --- |
| `checkpoints/<model>/checkpoints/model_state_dict.pt` 或 `model.pt` | 模型权重 | Hugging Face `OpenGalaxea/G05` |
| `checkpoints/<model>/.hydra/config.yaml` | eval/serve 用它恢复训练时的模型与数据配置 | 训练产出或官方 bundle |
| `checkpoints/<model>/dataset_stats.json` | 动作/状态归一化统计量 | 训练产出或官方 bundle |
| `checkpoints/action_tokenizer.pt` | ActionCodec 权重 | Hugging Face 共享文件或训练产出 |
| `checkpoints/qwen3_5_2b_base_processor/` | Qwen3.5 的 tokenizer/processor 配置 | Hugging Face 共享文件 |
| `checkpoints/<model>/hf_processor/` | 让 eval/serve 不依赖原始 pretrained 路径的处理器副本 | `finetune.py` 自动复制，或手动准备 |
| LeRobot 数据集目录 | 训练与离线评测的输入 | 自己采集/转换，或官方数据 |
| LIBERO / RoboTwin 仿真资产 | 仅闭环评测需要 | 对应外部仓库与文档 |
| `configs/data/<task>.yaml` 中的 `dataset_dirs` | 指向上述数据 | 需要手动改成真实路径 |

**配置从哪里读**：

- **训练**：`configs/train.yaml` 是 Hydra 顶层入口；`configs/task/<task>.yaml` 选择 `/model`、`/tokenizer`、`/data` 并覆盖任务差异；`configs/model/g05.yaml` 定义模型结构，`configs/tokenizer/actioncodec.yaml` 定义动作 tokenizer，`configs/data/<task>.yaml` 定义数据集与 processor。配置是四层合并关系，命令行 override 优先级最高。
- **eval / serve**：它们优先读取 checkpoint 所在 run 目录的 `.hydra/config.yaml`，而不是仓库里当前的 task YAML；随后再应用命令行 override。`src/g05/utils/checkpoint/ckpt_utils.py` 的 `load_config_from_run_dir` 负责这件事，并会自动寻找 `action_tokenizer.pt` 与 `hf_processor/` sidecar。
- **动作空间与部件**：`configs/data/parts_meta/*.yaml` 和 `configs/tokenizer/actioncodec.yaml` 的 `parts_meta` 决定 20D/27D 等布局；`action_dim` / `proprio_dim` 应与它们匹配。`validate_train_config` 会检查 `action_dim` 与 `max_action_shape_meta` 的和是否一致。
- **归一化**：`configs/data/<task>.yaml` 里的 `norm_default_mode`、`norm_exception_mode` 以及 `dataset_stats.json` 共同决定动作尺度。

**环境变量**（只列名称，不写值）：

- 训练/通用：`G05_OUTPUT_DIR`（必需）、`EXP_NAME`、`MAX_DATASETS`、`MAX_EMBODIMENTS`、`OVERRIDE_DATASET`、`DRY_RUN`、`PYTHONPATH`。
- 分布式：`WORLD_SIZE`、`RANK`、`LOCAL_RANK`、`MASTER_ADDR`、`MASTER_PORT`。
- Hugging Face：`HF_HOME`、`HF_HUB_CACHE`、`HF_DATASETS_CACHE`、`HF_ENDPOINT`、`HF_TOKEN`（仅私有/gated 资源需要）。
- 日志：`WANDB_PROJECT`、`WANDB_ENTITY`、`WANDB_API_KEY`、`SWANLAB_API_KEY`。
- 仿真：`LIBERO_CONFIG_PATH`（仅 LIBERO 评测需要）。

**外部依赖**：

- 核心依赖在 `pyproject.toml` 和 `uv.lock` 中，包括 PyTorch、Transformers、LeRobot/datasets、Hydra、WebSocket、msgpack、wandb/swanlab 等。
- `flash-attn-4`、`flash-linear-attention`、`liger-kernel` 是本地 CUDA 扩展，需要与 CUDA、编译器及 PyTorch 版本匹配。
- 测试和开发依赖在 `[project.optional-dependencies].dev` 中，默认不安装。
- 在线服务不需要数据库；外部服务主要是 Hugging Face 下载和可选 experiment tracker。

**边界**：

- 仓库**不包含**模型权重、数据集、仿真资产和真机驱动；它们都是外部输入。
- 仓库**不包含**动作 tokenizer 的训练入口；虽然有 tokenizer 的实现和推理加载逻辑，但注释里引用的 `train_vq.py` 不在源码树中。
- 真机客户端依赖各自环境（ROS2 Humble、LeRobot conda 环境等），不在 Python 主环境的依赖闭包内。
- `checkpoints/`、`data/`、`.venv/` 被 `.gitignore` 或本地 exclude 忽略，不能作为仓库内容分发。

## 9. 想改东西时看哪里

| 我想做…… | 先读哪里 | 通常改哪里 | 怎么验证 |
| --- | --- | --- | --- |
| 接入自己的 LeRobot 数据或新 embodiment | `configs/data/r1lite.yaml`、`docs/data/schema.md` | 复制 data config，改 `shape_meta`、`dataset_groups`、processor transforms、`parts_meta` | `tools/resolve_config.py <task> --key data`；`tests/test_dataloader_batch.py` |
| 新增一个 CoT 字段或自定义输入模板 | `src/g05/data_processor/processor/samples_builder.py` | 继承 `BaseSamplesBuilder`，实现 `template` 和 `_populate_extra_samples`，在 data config 里用 `_target_` 选择 | `tests/show_vla_label.py` 看实际 token/文本；比较训练与推理输出 |
| 改动作空间（20D/27D、部件增删） | `configs/data/parts_meta/`、`configs/tokenizer/actioncodec.yaml` | `parts_meta`、`action_dim`、`proprio_dim`、`action_state_merger` 以及 tokenizer 的 `parts_meta` | 跑 `validate_train_config`；`tools/resolve_config.py` 检查维度；跑一个数据 batch |
| 换 VLM 主干或动作专家结构 | `configs/model/g05.yaml`、`src/g05/models/g05/qwen35/` | 改 `model_arch` 配置、对应的 `G05Model`/`Mixture` 类与权重加载逻辑 | 先做小 batch overfit；检查缺失/多余 key 日志；比较 serve 与 dataset 输出 |
| 新增机器人/仿真部署入口 | 对应 `experiments/<robot>/README.md`、`scripts/serve_policy.py` | 新建 `experiments/<robot>` 客户端，遵守 raw obs / action dict 协议 | 先连本地 server 跑一帧；再做与 dataset 的一致性对比 |
| 改推理服务协议或缓存策略 | `scripts/serve_policy.py`、`src/g05/models/g05/inferencer.py` | `ChunkedPolicyWrapper`、`handler`、客户端 `PolicyWebSocketClient` | `tests/test_serve_policy_dynamic_batching.py`；`tests/test_train_eval_serve_consistency.py` |
| 新增一个 task 配置 | `configs/task/*.yaml`、`configs/QUICK_START.md` | 复制 task yaml，指向已有 data，覆盖训练超参与动作头开关 | `tools/resolve_config.py <task> --key model.model_arch`；`bash scripts/run/finetune.sh 1 <task> --test` |

**改之前先确认**：

- 你改的是「仓库里未来的任务配置」，还是「某个 checkpoint 实际使用的运行配置」？后者由 checkpoint 的 `.hydra/config.yaml` 决定，改 repo 里的 task yaml 不会自动改变已有 checkpoint 的 serve 行为。
- 动作维度、`parts_meta`、tokenizer 的 `parts_meta`、`action_dim` / `proprio_dim` 是否一起改；只改一边会让 `validate_train_config` 报错，或者更隐蔽地在运行时产生错位。
- 归一化统计量是否随 checkpoint 一起准备；如果换了数据或动作空间，必须重新计算或加载匹配的 `dataset_stats.json`。
- 模板和 `SamplesBuilder` 是否同时影响训练和推理；改模板后至少跑一次 `tests/test_train_eval_serve_consistency.py`。

## 10. 推荐阅读路线

**路线 A：15 分钟建立全貌**

1. 读 [README](../README.md) 的「G0.5 Overview」和「Getting Started」，先知道模型是什么、checkpoint 怎么摆放。
2. 读 [configs/QUICK_START.md](../configs/QUICK_START.md) 的配置层次和「Where To Change Things」，建立「改哪里」的地图。
3. 翻一遍 [G05 架构设计](architecture/g05_architecture.md) 的组件图和分层表，再打开 `scripts/serve_policy.py` 的 `main`，确认一个请求从哪里进来。

**路线 B：1 小时准备第一次修改**

1. 按 `configs/train.yaml → configs/task/r1lite.yaml → configs/data/r1lite.yaml` 的顺序读配置，理解 Hydra 四层组合和 action/proprio 维度。
2. 读 `src/g05/data_processor/processor/base_processor.py` 与 `samples_builder.py`，理解 `preprocess` 输出和模板占位符。
3. 读 `src/g05/models/g05/io/input_preprocessor.py` 的 `encode_train` / `encode_inference` / `decode_ar`，把「样本字典」和「模型 token」对上。
4. 读 `src/g05/models/g05/g05_policy.py` 的 `forward_train` / `forward_inference`，再看 `g05_model.py` 的 `vlm_prefill` 与 `forward`。
5. 需要改动作侧时，读 `src/g05/tokenizer/interface/vq_base.py` 与 `src/g05/tokenizer/models/actioncodec2_v2/wrapper.py`。

**路线 C：带着任务查**

- 要跑起来 → §3，配合 [README](../README.md) 的 installation / checkpoint 章节。
- 要改数据或新本体 → §6 的模板、Mixture、归一化概念，配合 `configs/QUICK_START.md` 与 `docs/architecture/parts_meta.md`。
- 要改模型或动作头 → §5、§6，配合 `src/g05/models/g05/` 与 `docs/architecture/g05_io.md`。
- 要排查 train/serve 不一致 → §7、§11，配合 `tests/test_train_eval_serve_consistency.py` 与 `tests/test_serve_vs_dataset.py`。
- 要查证据和未验证项 → §11、§12。

## 11. 已知问题与待验证事项

**容易踩的坑**：

- **动作头不是固定 AR**：`configs/model/g05.yaml` 默认同时打开 `discrete_action` 和 `continuous_action`；不同 task 又各自覆盖。比如仓库默认 `libero`/`robotwin` 是 FM-only，`libero_ar` 是 AR-only，`r1lite` 二者都开。本次核对的官方 `g05-base` checkpoint 配置是 27D、`obs_size=6`、`predict_cot=true` 且两路都开，而 `g05-libero` 是 20D、`obs_size=1`、FM-only。**不要按 README 的「统一自回归」字样假设所有 checkpoint 都走 AR。**
- **checkpoint 的 `.hydra/config.yaml` 才是运行配置**：eval/serve 都通过 `load_config_from_run_dir` 从 checkpoint 往上找 `.hydra/config.yaml`，再应用命令行 override。只改 `configs/task/<task>.yaml` 不会影响已经下载的 checkpoint；两边不一致时，优先相信 checkpoint 的配置。
- **有些路径是作者私有路径**：`configs/model/g05_mem.yaml` 的 `pretrained_ckpt` 和 `configs/task/libero_ar.yaml` 的 `datastatics_path` 指向作者内部绝对路径（不在本仓库内），直接跑会找不到文件；使用前必须改成自己的路径。
- **`train_vq.py` 不在仓库中**：`src/g05/utils/data/processor_utils.py` 的注释、tokenizer wrapper 的报错信息都提到 `train_vq.py`，但当前仓库没有这个脚本。想重训动作 tokenizer 需要另找训练代码，或直接使用官方 `action_tokenizer.pt`。
- **`MixtureProcessor` 的键是 `embodiment_type`，不是数据源名字**：`configs/data/<task>.yaml` 的 `processors` 必须和 `embodiment_datasets.*.embodiment_type` 一一对应，否则 `build_processors` 会直接报错。
- **仿真依赖是外部环境**：LIBERO 需要额外安装 LIBERO 源码与 MuJoCo 资产；RoboTwin 需要单独的 `.venv-robotwin`。它们不在主 `.venv` 中，不能只靠 `uv sync` 跑闭环评测。
- **仓库没有 CI 配置**：未发现 `.github/workflows` 或类似 CI；测试主要在本地手动运行，而且不少测试依赖 GPU、checkpoint 或真实数据集。

**文档与代码不一致的地方**：

| 文档里怎么说 | 代码实际怎么做 | 影响 |
| --- | --- | --- |
| README 强调 G0.5 是「one autoregressive stream」 | 代码同时保留 FM 连续动作头，且 `configs/task/libero.yaml` / `robotwin.yaml` 默认 `continuous_action=true, discrete_action=false` | 容易误判推理路径和延迟来源；看 checkpoint 的开关再下结论 |
| `docs/architecture/g05_architecture.md` 部分例子仍写 18 层、PaliGemma 风格结构 | 当前默认 `configs/model/g05.yaml` 是 Qwen3.5：VLM 24 层、vision 24 层、action expert 24 层，processor 也改为 Qwen3.5 路径 | 旧文档适合理解分层思想，不适合当当前层数/词表的精确依据 |
| `configs/QUICK_START.md` 说当前 task 有 8 个 | `configs/task/` 实际有 9 个 YAML，额外包含 `libero_ar.yaml` | 想知道全部可用 task 时以目录为准 |
| `configs/task/r1lite.yaml` / `r1pro*.yaml` 仍保留 `use_fsdp`、`fsdp_*` 字段 | `scripts/finetune.py` 当前只走 Accelerate + DDP，未读取这些 FSDP 字段 | 以为打开 FSDP 能省显存会失望；多卡仍是每卡一份模型副本 |
| `README.md` 的 LIBERO 评测命令默认依赖 checkpoint bundle 内 sidecar | 如果下载工具没带 `action_tokenizer.pt` / `hf_processor` 软链，需要按 README 手动补 | 少文件时 serve/eval 会报路径错误，容易误以为是模型问题 |

**本次没有验证**：

- 没有加载模型权重做一次真实前向；没有验证 `serve_policy.py` / `serve_policy_mem.py` 的端到端请求。
- 没有跑训练 step、没有跑 LIBERO 2000 episodes、RoboTwin 评测或 R1 Lite/R1 Pro 真机客户端。
- 没有验证多卡 DDP/FSDP 行为，也没有验证 `serve_policy_batched.py` 的真实多客户端动态批处理。
- 仓库自带合成单测 `tests/test_serve_policy_dynamic_batching.py` 本次实际运行失败：变长 `input_ids/attention_mask` 在 `collate_fn_pad_sequences` 中触发 `default_collate` 的 stack 尺寸不一致错误。看起来是该测试的假 batch 与当前 collate 行为没有同步，需维护者确认。
- `pytest` 其它用例未执行（多数需要 GPU、checkpoint 或真实 LeRobot 数据）。

**需要维护者确认**：

1. 官方发布的每个 checkpoint 分别应该走 AR、FM 还是双路？README 的主叙事是 AR，但代码和 checkpoint 都保留了 FM 分支；需要一份「checkpoint 到动作头」的权威对照。
2. `configs/task` 与 checkpoint `.hydra/config.yaml` 的优先级是否符合预期？如果部署时想临时改任务配置，是应该推荐使用 CLI override，还是修改 checkpoint 内配置？
3. 动作 tokenizer 的正式训练入口在哪里？当前仓库只有 tokenizer 实现与加载逻辑，`train_vq.py` 缺失，这会影响新动作空间的本体适配。
4. `docs/architecture/g05_architecture.md` 是否计划更新到 Qwen3.5 当前配置（24 层、Qwen3.5 processor、memory 变体），还是只作为历史设计文档保留？

## 12. 证据与更新记录

**关键文件**：

- `src/g05/models/g05/g05_policy.py` — Policy 编排：训练前向、三段式推理、AR/FM 路由。
- `src/g05/models/g05/g05_model.py` 与 `g05_model_qwen35.py` — 视觉塔 + VLM + action expert 的组装，K/V cache 与 mask/position。
- `src/g05/models/g05/io/input_preprocessor.py` — 模板到 token 的唯一入口，`encode_train` / `encode_inference` / `decode_ar`。
- `src/g05/data_processor/processor/samples_builder.py` — 样本模板与占位符填充规则。
- `src/g05/tokenizer/interface/vq_base.py` — ActionCodec 的 token 注册、分组与编解码。
- `src/g05/utils/checkpoint/ckpt_utils.py` — eval/serve 的 run_dir 配置加载与 sidecar 处理。
- `scripts/finetune.py` — 训练主入口、checkpoint 保存与统计量处理。
- `scripts/serve_policy.py` — 在线服务主入口、协议校验与 chunk 缓存。
- `tests/test_train_eval_serve_consistency.py` — 训练/离线评测/在线服务的预处理一致性检查。
- `docs/architecture/g05_io.md` — 精确的张量形状、processor API 与 TOKEN_INDEX 说明。

**实际执行过的命令**：

| 命令 | 结果 |
| --- | --- |
| `git status --short --branch`（仓库根，核对开始时） | `## main...origin/main`；`docs/README.md` 已修改，另有 2 个未跟踪 docs 文件（不含本导览） |
| `git log -1 --format='%h %ad %s' --date=short` | `89f2322 2026-08-13 docs (readme): cite G0.5 arXiv paper` |
| `git ls-files \| wc -l` | 327 个被跟踪文件 |
| `.venv/bin/python --version` | Python 3.10.16 |
| `PYTHONPATH=src .venv/bin/python -c "import torch, g05; print(torch.__version__, torch.cuda.is_available())"` | 打印 `2.7.1+cu128 True`；`g05` 指向 `src/g05/__init__.py` |
| `.venv/bin/python tools/resolve_config.py r1lite --key model.model_arch` | 通过；解析出 `G05PolicyQwen35`、`action_dim: 27`、`discrete_action: true`、`continuous_action: true`、`predict_cot: false` 等字段 |
| `.venv/bin/python -m pytest tests/test_serve_policy_dynamic_batching.py -q` | 失败 1 项：变长假 batch 在 `collate_fn_pad_sequences` 里触发 `stack expects each tensor to be equal size` |
| `grep -n 'discrete_action\|continuous_action\|predict_cot' configs/model/g05.yaml configs/task/*.yaml` | 确认不同 task 的动作头开关不同；`libero` / `robotwin` 为 FM-only，`libero_ar` 为 AR-only |
| `grep -n 'discrete_action\|continuous_action\|predict_cot\|action_dim\|obs_size' checkpoints/g05-base/.hydra/config.yaml checkpoints/g05-libero/.hydra/config.yaml` | 确认 `g05-base` 为 27D/6 帧/双路/CoT 开，`g05-libero` 为 20D/1 帧/FM-only（仅本机已有 checkpoint） |

**参考链接**：

- 项目仓库：<https://github.com/OpenGalaxea/GalaxeaVLA>
- 项目主页：<https://opengalaxea.github.io/G05/>
- G0.5 论文：<https://arxiv.org/abs/2608.11739>（访问日期 2026-12-20）
- 模型权重：<https://huggingface.co/OpenGalaxea/G05>
- 仓库内设计文档：[G05 架构设计](architecture/g05_architecture.md)、[G05 I/O 格式](architecture/g05_io.md)、[Qwen3.5 设计](architecture/qwen35_design.md)、[Config 架构](architecture/config.md)
- 仓库内复现与配置资料：[复现报告](reproduction-report.md)、[Config 速查](../configs/QUICK_START.md)、[SamplesBuilder 目录](data/samples_builders.md)

**更新记录**：

| 日期 | 版本 | 变更 |
| --- | --- | --- |
| 2026-12-20 | `89f2322` | 首次创建：覆盖全仓结构、训练/在线推理主链路、配置与 checkpoint 约定；记录 AR/FM 动作头差异、checkpoint 配置优先级、私有路径和合成单测失败等已知问题 |
