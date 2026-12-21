# GalaxeaVLA（G0.5）复现报告

> 一句话结论：在单卡 RTX 4090（44.39GiB 可用）上跑通了 GalaxeaVLA / G0.5 的环境、官方权重/数据/仿真资产、冒烟与 **官方 g05-libero 权重的完整 LIBERO 评测（4 suites × 10 tasks × 50 trials = 2000 episodes）**；官方完整 LIBERO 微调要求 >70GB 显存，本次按使用者确认改为单卡缩规模（batch1 + AdamW8bit + 1,000 steps），只完成部分复现，未达到官方 100K-step 微调。

| 项目 | 内容 |
| --- | --- |
| 复现状态 | **部分完成**（完整 LIBERO 评测完成但低于官方 1.05 pt；官方完整微调未完成，缩规模训练为部分复现） |
| 复现目标 | 复现 G0.5 在 LIBERO 上的官方评测口径与结果（论文 Tab.3：Spatial 98.4 / Object 100.0 / Goal 98.6 / Long 98.6 / Avg 98.9）；在资源允许范围内验证 LIBERO 微调链路与 loss 趋势 |
| 代码版本 | `main @ 89f2322`（2026-08-13）；tracked 文件无改动；外部 LIBERO 有 1 处 `torch.load(weights_only=False)` 兼容补丁（见 §8） |
| 复现日期 | 2026-12-18 |
| 复现环境 | Ubuntu 22.04 / 16 vCPU / 117GB RAM / 单卡 RTX 4090 47.7GB（可用 44.39GiB，sm89）；Python 3.10.16；torch 2.7.1+cu128；transformers 4.57.1；flash-attn 2.8.0.post2（FA2）；LIBERO @8f1084e |
| 运行目录 | `/mnt/data/ora/smoke/GalaxeaVLA__repro__20261218-114817__setup`（`/mnt/shared/smoke` 为其软链） |
| 完整评测目录 | `/mnt/data/ora/smoke/GalaxeaVLA__full-eval__20261218-134411__official-ckpt` |
| 缩规模训练目录 | `/mnt/data/ora/smoke/GalaxeaVLA__partial-train__20261218-134858__bs1-8bit-4suite` |
| 运行记录 | 三个 run 目录各有 `repro-run.md` |
| 复现报告 | `/root/workspace/GalaxeaVLA/docs/reproduction-report.md`（本文件） |
| 总耗时 / 资源 | 环境+资产+冒烟约 2h；完整评测约 52m49s；缩规模训练约 10m12s；GPU 峰值：评测 39,190MiB / 最终微调 35,562MiB；存储占用：权重 23.4GB + 数据 9.65GB + LIBERO 0.65GB + smoke 清理后约 12.5GB（清理前约 73GB：repro 12GB + full-eval 4.4MB + partial-train 61GB） |

## 1. 结论速览

| 阶段 | 状态 | 关键结果 / 证据 |
| --- | --- | --- |
| 环境就绪 | 通过 | torch 2.7.1+cu128 / CUDA True / g05 可导入 / LIBERO 最小 reset-step-render 通过；见 `repro__.../logs/` |
| 冒烟测试 | 通过 | 单 episode goal task0 1/1（13 次 infer，46s，含视频）；10 并行 goal task0 10/10（46s）；训练 2 步 `Loss 0.2144 → 0.1161`，`Max step 2 reached` |
| 正式训练（如适用） | **部分完成**（缩规模） | 官方 100K steps / batch8 / AdamW / >70GB 不可在本机运行；改为 batch1 + AdamW8bit，1,000 steps；loss 初始 0.1773 / 最终 0.2719（单 batch 噪声）/ 最低 0.0072；前 100 步均值 0.1486 → 后 100 步均值 0.1291；见 §7.1 |
| 完整开环评测 | 不适用 | 项目官方评测为 LIBERO 闭环仿真；无开环定义 |
| 完整闭环评测 | **通过（完整 protocol）** | 官方 g05-libero 权重，4 suites × 10 tasks × 50 trials = 2000 episodes；Goal 97.0% (485/500)、Spatial 97.8% (489/500)、Object 99.8% (499/500)、Long 96.8% (484/500)；overall 97.85（1957/2000）；见 §7.2 |
| 复现报告 | 已生成 | `/root/workspace/GalaxeaVLA/docs/reproduction-report.md` |

- **关键数字**：官方 Avg 98.9%；本次官方权重完整评测 **97.85%（1957/2000）**（n=2000）。缩规模微调 **不用于** 声称 98.9%，仅验证训练链路与 loss 趋势。
- **能否宣称复现成功**：**部分能**。完整评测口径与官方一致且在单卡跑完，但 Avg 97.85% 比官方 98.9% 低 1.05 pt，不能说完全对齐；官方完整微调（100K steps、batch8、>70GB）未完成，缩规模训练不能宣称达到官方指标。
- **最大阻塞/风险**：单卡 44.39GiB 显存不足官方微调要求（>70GB）；同机 Ora sglang 评测占 18–29GB 显存，导致三次训练 OOM/等待；RTX 4090 sm89 需要 FA2 替换 FA4；LIBERO 在 torch 2.7 下需 `weights_only=False` 补丁；G05 权重为 HF gated 仓库。

## 2. 复现目标与官方口径

- **官方来源**：论文 [G0.5: One Autoregressive Stream for Robot Reasoning and Action](https://arxiv.org/abs/2608.11739)（2026-08-12，访问 2026-12-18）；仓库 [OpenGalaxea/GalaxeaVLA](https://github.com/OpenGalaxea/GalaxeaVLA) @ `89f2322`；权重 [OpenGalaxea/G05](https://huggingface.co/OpenGalaxea/G05)（sha `e312be81...`）；数据 [OpenGalaxea/G05-LIBERO-Dataset](https://huggingface.co/datasets/OpenGalaxea/G05-LIBERO-Dataset)（sha `dbea9317...`）。
- **本次复现的目标**：① 用官方 `g05-libero` 权重按官方 LIBERO 协议完整评测一次；② 在单卡上验证从 `g05-base` 的 LIBERO 微调链路与 loss 趋势（资源限制下缩规模）；③ 冒烟验证环境、权重、数据、仿真闭环。
- **验收入口**：`bash scripts/run/eval_libero.sh checkpoints/g05-libero/model.pt --num_trials 50 --num_parallel 10 --max_batch_size 30 --output_dir ...`；训练入口 `bash scripts/run/finetune.sh 1 libero ...`。

| 口径项 | 官方设定 / 本次采用 |
| --- | --- |
| 数据集与 split | 官方 `G05-LIBERO-Dataset`，LeRobot v3.0 @ 512×512；4 个 suite：libero_10/goal/object/spatial（不下载 libero_90，官方训练 config 只列 4 个）；episodes 388/433/457/434，frames 104280/52895/67309/53229 |
| 任务 / episode 数 | 4 suites × 10 tasks × 50 trials/task = 2000 episodes；每 task 使用官方 init states（50 个），trial `id % len(init_states)` |
| 随机种子 / 重复次数 | 官方协议未指定固定 seed；本次 `--num_trials 50`、`--num_parallel 10`、`--max_batch_size 30`、`--num_steps_wait 20`、`--action_steps 10`；每个任务 50 trials |
| 指标定义 | 成功率 = 成功 episodes / 总 episodes；per-suite 为 10 tasks × 50 trials 的 micro 平均，overall 为 2000 episodes 的 micro 平均（脚本 `summary.json` 的 `grand_success_rate`） |
| 预处理 / 归一化 | 评测使用 `g05-libero/dataset_stats.json`；训练使用官方 4-suite 计算出的 `data/stats/libero_stats.json`（见 §4 的说明） |
| 训练配置（如适用） | 官方：100K steps、batch 8、lr 1e-5、wd 1e-2、bf16、AdamW、seed 7、4 suites；本机：batch 1、AdamW8bit、gradient checkpointing（vision/VLM/action 全开）、flow samples 8→4、num_workers 8、1000 steps、lr 1e-5、wd 0.01、seed 7、4 suites 全量（部分复现） |
| 权重 / 检查点 | 评测：官方 `g05-libero/model.pt`（加载 946/946，Missing 0）；训练：官方 `g05-base/checkpoints/model_state_dict.pt`（加载 946/946，6 个 dim-mismatch 参数自动截断，Missing 0） |
| 仿真器 / 硬件 / 步数上限 | LIBERO @8f1084e + MuJoCo 3.3.2 + robosuite 1.4.0，EGL headless，256×256；单卡 RTX 4090；max steps：spatial 220、object 280、goal 300、10 520，另加 20 步 warmup |

**复现边界**：覆盖环境/资产/冒烟、官方权重的完整 LIBERO 评测、单卡缩规模 LIBERO 微调；未覆盖官方 100K-step 全量微调、RoboTwin 2.0 / DROID / 真机 / BEHAVIOR-1K 评测，以及全量视频保存。

## 3. 环境与版本

| 项 | 版本 / 值 | 验证命令或结果 |
| --- | --- | --- |
| 操作系统 / 内核 | Ubuntu 22.04（Linux x86_64） | `cat /etc/os-release` |
| CPU / 内存 | 16 vCPU / 117GB RAM | `nproc`、`free -g` |
| GPU / 显存 / 数量 | 1× RTX 4090，47.7GB 总显存（44.39GiB 可用），sm89 | `nvidia-smi`、`torch.cuda.get_device_properties(0)` |
| 驱动 / CUDA | 驱动 595.104.02 / CUDA 13.2 | `nvidia-smi` |
| Python / 环境路径 | Python 3.10.16（uv managed 3.10.16）/ `/root/workspace/GalaxeaVLA/.venv` | `source .env && python -V` |
| 关键依赖 | torch 2.7.1+cu128、transformers 4.57.1、flash-attn 2.8.0.post2（FA2）、flash-linear-attention 0.5.0、liger-kernel、bitsandbytes 0.49.2、robosuite 1.4.0、mujoco 3.3.2、numpy 1.26.4、av 14.2.0、torchcodec 0.4.0+cu128、nvidia-npp-cu12 12.4.1.87 | `python -c "import torch,g05,..."` 通过 |
| 仿真器 / 渲染后端 | LIBERO 0.1.0（GitHub `8f1084e`）+ MuJoCo EGL；无显示器 | `get_libero_env` reset/step、`agentview_image` (256,256,3)、保存 PNG 通过 |
| 补丁 / 本地改动 | 代码 tracked 无改动；仅本地 `.env`、`data/`/`checkpoints/` 软链、`docs/storage.md`（git exclude）；新增 `docs/reproduction-report.md` 并在 `docs/README.md` 加 Reproduction 索引；外部 LIBERO 1 行 `weights_only=False`；`site-packages/libero_source.pth`；替换 flash-attn-4→FA2；安装 npp | 见 §8 |

**环境创建/安装入口**：`uv sync --index-strategy unsafe-best-match`（`UV_CACHE_DIR=/mnt/data/ora/cache/uv`、`CMAKE_POLICY_VERSION_MINIMUM=3.5`、Aliyun PyPI 镜像）；随后 `uv pip install -e /mnt/shared/asset/libero/LIBERO --no-deps` + `libero_source.pth`；`uv pip install nvidia-npp-cu12==12.4.1.87`；卸载 flash-attn-4 并安装 `/mnt/shared/wheels/flash_attn-2.8.0.post2+cu12torch2.7cxx11abiFALSE-cp310-cp310-linux_x86_64.whl`。完整命令见 §5。

## 4. 数据、权重与仿真资产

**存储依据**：`/root/workspace/GalaxeaVLA/docs/storage.md`（首次由使用者确认；根 `/mnt/shared`；smoke `/mnt/data/ora/smoke`，通过 `/mnt/shared/smoke` 软链）。

| 类型 | 名称 | 来源 / 版本 | 本地路径 | 大小 | 获取方式 | 校验 / 备注 |
| --- | --- | --- | --- | --- | --- | --- |
| 数据集 | G05-LIBERO-Dataset（4 suites） | 官方 HF，sha `dbea9317243a8a9221199b0309a82c8dc90ec149` | `/mnt/shared/datasets/G05-LIBERO-Dataset` | 9.65GB（99 文件） | 新下载（hf-mirror + curl 并行） | 逐文件 size 校验 0 bad；LeRobot v3.0；未下载 libero_90（18.35GB） |
| 模型权重 | g05-libero / g05-base / action_tokenizer / processor | 官方 HF `OpenGalaxea/G05`，sha `e312be81e90c56a55bcb26b57429bd39a335b449`；gated auto，token 由使用者授权 | `/mnt/shared/models/G05` | 23.416GB（19 文件） | 新下载（hf-mirror + token；11GB 文件分块并行） | 逐文件 size 0 bad；g05-libero 推理加载 946/946、Missing 0；g05-base 训练加载 946/946、Missing 0、6 参数 dim mismatch 自动截断 |
| 仿真资产 | LIBERO | 官方 GitHub `8f1084e`（2025-03-15） | `/mnt/shared/asset/libero/LIBERO` | 647MB | git clone | assets/bddl/init 可加载；最小 env 验证通过 |
| 其他 | FA2 wheel | 官方 GitHub release v2.8.0.post2 | `/mnt/shared/wheels/flash_attn-2.8.0.post2+cu12torch2.7cxx11abiFALSE-cp310-cp310-linux_x86_64.whl` | 255.9MB | 新下载 | 用于替换 flash-attn-4（sm89 反向） |
| 统计量 | libero_stats.json | 由 4 suite 计算 | `/mnt/data/ora/smoke/GalaxeaVLA__repro__.../configs/stats/libero_stats.json`（`data/stats/libero_stats.json` 软链） | 99,589B | `tests/test_dataloader_batch.py --stats-downsample-rate 1` | dataloader `TEST PASSED`；与 `g05-libero/dataset_stats.json` 对比：global min/max 完全一致，right_ee_pose quantile 有差异（可能是训练混合权重/子集不同）；训练用 computed stats，评测用 bundle stats |

**下载前已有资产检查**：检查了 `/mnt/shared` 顶层索引、`/mnt/shared/models`、`/mnt/shared/datasets`、`/mnt/shared/asset`；运行 `find_existing_assets.py --kind all --query G05 --query libero` 命中本次 G05 / G05-LIBERO-Dataset 以及无关的 `models/pi05_libero_sft`，未发现既有 G05 可复用资产，故下载；未重复下载已有 LIBERO assets。权重/数据均未从仓库工作区加载，仓库内用软链。

**需要人工确认的记录**：

- **数据集来源**：官方 G05-LIBERO-Dataset；>200GB 规则不适用（完整 5 suite 28GB；本次按官方训练 config 下载 4 suite 9.65GB）。
- **权重来源**：官方 gated 权重；使用者提供已授权 HF token（不落报告）；选择 g05-libero（评测）与 g05-base（微调）两档。
- **覆盖/磁盘/权限/许可证**：无覆盖已有文件；G0.5 Community License 非商用；需要 HF 登录（使用者已授权）；smoke 目录按使用者要求放 `/mnt/data/ora`；`/mnt/shared` 存储检查对 `models/` 顶层既有团队散文件报 FAIL（非本次产生，未移动）。

## 5. 最短复现路径

> 目标：在干净环境按本节顺序再次得到 §7 的结果。命令默认从仓库根执行。预计：环境安装 30–40min（受 CPFS 缓存影响）、资产下载 40–60min（23.4GB+9.65GB）、完整评测 52m49s。

```bash
# 0) 版本与工作目录
cd /root/workspace/GalaxeaVLA
git checkout 89f2322

# 1) 存储规范（首次）：按 storage-planning 向使用者确认并生成 docs/storage.md
#    本次：root=/mnt/shared；tiers/models,datasets,asset,smoke；smoke 实际 /mnt/data/ora/smoke（/mnt/shared/smoke 软链）
#    docs/storage.md 已生成（本地配置，勿提交）

# 2) 安装隔离环境
export PATH="$HOME/.local/bin:$PATH"           # cmake (uv tool install cmake)
export CMAKE_POLICY_VERSION_MINIMUM=3.5
export UV_CACHE_DIR=/mnt/data/ora/cache/uv
export UV_DEFAULT_INDEX=https://mirrors.aliyun.com/pypi/simple/
export UV_PYTHON_INSTALL_MIRROR=https://gh-proxy.com/https://github.com/astral-sh/python-build-standalone/releases/download
export HF_ENDPOINT=https://hf-mirror.com
uv sync --index-strategy unsafe-best-match
# 如卡在 "Installed ... packages" 后不退出：安装已完成，可终止；确认 import 后再继续
source .env   # 本复现创建；设置 venv PATH、HF_HOME、G05_OUTPUT_DIR、LIBERO_CONFIG_PATH、NPP LD_LIBRARY_PATH

# 3) LIBERO 仿真器（评测需要；训练不需要）
git clone --depth 1 https://github.com/Lifelong-Robot-Learning/LIBERO.git /mnt/shared/asset/libero/LIBERO
uv pip install -e /mnt/shared/asset/libero/LIBERO --no-deps
# 该 repo 的 libero/ 是 namespace 包（find_packages 为空），补：
echo '/mnt/shared/asset/libero/LIBERO' > .venv/lib/python3.10/site-packages/libero_source.pth
# torch>=2.6 的 weights_only 兼容：LIBERO benchmark/__init__.py 的 torch.load 加 weights_only=False
# TorchCodec 需要 libnppicc.so.12：
uv pip install nvidia-npp-cu12==12.4.1.87
export LD_LIBRARY_PATH="$PWD/.venv/lib/python3.10/site-packages/nvidia/npp/lib:$LD_LIBRARY_PATH"

# 4) 官方资产（先查已有；G05 gated 需使用者 token 写 /root/.cache/huggingface/token）
# 权重：只取评测/微调所需（23.4GB）
#   g05-libero/{model.pt,.hydra/config.yaml,dataset_stats.json}
#   g05-base/{checkpoints/model_state_dict.pt,.hydra/config.yaml,dataset_stats.json}
#   action_tokenizer.pt、qwen3_5_2b_base_processor/、licenses/
# 数据集：G05-LIBERO-Dataset 的 4 个 suite（9.65GB，不含 libero_90）
# 评测侧车软链：
ln -sfn ../action_tokenizer.pt  checkpoints/g05-libero/action_tokenizer.pt
ln -sfn ../qwen3_5_2b_base_processor checkpoints/g05-libero/hf_processor
# 训练/数据侧车软链：
ln -sfn /mnt/shared/datasets/G05-LIBERO-Dataset data/libero
ln -sfn /mnt/shared/models/G05 checkpoints

# 5) RTX 4090 (sm89) 的 flash-attn：FA4 只支持 sm90+，训练 backward 会断言失败
uv pip uninstall flash-attn-4
uv pip install --no-deps /mnt/shared/wheels/flash_attn-2.8.0.post2+cu12torch2.7cxx11abiFALSE-cp310-cp310-linux_x86_64.whl
# 注意：这改变了 pyproject/uv.lock 的依赖；H100/B200 等 sm90+ 用 FA4 即可

# 6) 训练统计量（首次计算；之后直接加载）
python tests/test_dataloader_batch.py --mixture configs/data/libero.yaml \
  --stats data/stats/libero_stats.json --stats-downsample-rate 1
#   期望最后出现 "TEST PASSED — dataloader works."

# 7) 冒烟
CUDA_VISIBLE_DEVICES=0 python scripts/serve_policy_batched.py \
  --ckpt_path checkpoints/g05-libero/model.pt --host 0.0.0.0 --port 12345 \
  eval_embodiment=libero --action_steps 10 --max_batch_size 1 --max_wait_ms 1000 &
# 等端口 12345 可连后：
python experiments/libero/eval_libero_parallel.py --server_uri ws://127.0.0.1:12345 \
  --task_suite_name libero_goal --task_id 0 --num_trials_per_task 1 --num_parallel 1 \
  --num_steps_wait 20 --env_resolution 256 --output_dir "$RUN/eval/smoke_goal_task0" --save_videos
CUDA_VISIBLE_DEVICES=0 bash scripts/run/finetune.sh 1 libero --test --max_datasets 1 \
  model.max_steps=2 model.num_workers=2 model.batch_size=1 model.use_8bit_optimizer=true

# 8) 完整评测（官方口径；单卡）
CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
bash scripts/run/eval_libero.sh checkpoints/g05-libero/model.pt \
  --num_trials 50 --num_parallel 10 --max_batch_size 30 \
  --output_dir "$RUN_FULL/eval/libero_eval_g05-libero"
# 期望：4 clients 全完成；summary.json 有 4 suite + overall + per-task；本次 overall 97.85%，官方 98.9%

# 9) 缩规模微调（部分复现；官方 >70GB 显存不可用）
RUN_TRAIN=/mnt/data/ora/smoke/GalaxeaVLA__partial-train__20261218-134858__bs1-8bit-4suite
CUDA_VISIBLE_DEVICES=0 G05_OUTPUT_DIR="$RUN_TRAIN/checkpoints" \
bash scripts/run/finetune.sh 1 libero \
  model.batch_size=1 model.use_8bit_optimizer=true model.max_steps=1000 \
  model.num_workers=8 checkpointing_steps=250 eval_steps=500 \
  batch_size_val=1 logger.mode=offline exp_name=partial_bs1_8bit_ckpt4b \
  model.model_arch.checkpoint_vision=true model.model_arch.checkpoint_vlm=true \
  model.model_arch.checkpoint_action_expert=true model.model_arch.fm.num_flow_samples=4
```

**最短路径检查点**：

| 步骤 | 成功判据 | 失败先看 |
| --- | --- | --- |
| 环境 | `torch.cuda.is_available()` True、`import g05`、`import libero`、最小 env reset/step/render | cmake / CMake policy / LIBERO namespace / torch.load weights_only |
| 资产 | 权重与数据逐文件 size 校验；g05-libero 加载 946/946；g05-base 946/946 | HF gated token / 分块合并 / 侧车软链 |
| 冒烟 | single episode 1/1；训练 `Max step 2 reached`、Loss 有值 | 视频解码（npp）、FA2、8bit 优化器 |
| 完整评测 | 4 suite 全跑完，summary.json grand_total=2000，有 per-task/summary | GPU 显存（max_batch）、CPU/内存、LIBERO init states |
| 缩规模训练 | loss 无 NaN/Inf、整体下降、checkpoint 落盘 | 显存、8bit 优化器、log/batch 配置 |

**捷径 / 已有环境**：本次环境 `.venv` 与 `/mnt/shared` 资产已就绪；重复评测只需 `source .env` + 第 8 步；已有 `/mnt/shared/smoke` 软链与 `docs/storage.md`。若在 H100/B200 上，可保留 FA4、增大 batch 并按官方 100K 训练。

## 6. 分阶段过程与验收

### 6.1 环境就绪

- **命令**：`uv sync --index-strategy unsafe-best-match`（`CMAKE_POLICY_VERSION_MINIMUM=3.5`）；`uv pip install -e LIBERO --no-deps`；`uv pip install nvidia-npp-cu12==12.4.1.87`；替换 FA2。
- **结果**：Python 3.10.16；torch 2.7.1+cu128，CUDA True；GPU RTX 4090 sm89 47.7GB；transformers 4.57.1；flash-attn 2.8.0.post2；robosuite 1.4.0；LIBERO 可 import；最小 env reset/step/render 通过（goal task0，256×256，14.5s）。冒烟单 episode 初测使用 FA4 forward；随后的 10 并行、完整评测与训练均使用最终 FA2 环境。
- **证据**：`/mnt/data/ora/smoke/GalaxeaVLA__repro__20261218-114817__setup/logs/{env_uv_sync3.log,libero_clone.log,stats_libero_rerun.log}`。
- **未验证项**：无显示器的 GUI 渲染仅验证 EGL；未验证多卡/多机。

### 6.2 冒烟测试

- **命令**：见 §5 第 7 步；① 单 episode goal task0（1 trial，1 parallel，`--max_batch_size 1`，`--save_videos`）；② 10 并行（10 trials，1 task，`--max_batch_size 16`）；③ 训练 2 步（`--test --max_datasets 1 model.batch_size=1 model.use_8bit_optimizer=true model.max_steps=2 model.num_workers=2`）。
- **退出码 / 结果**：① 成功 1/1，13 次 infer，46s，视频 215KB；② 成功 10/10，46s，GPU 20.8GB；③ `Max step 2 reached`，Loss 0.2144 → 0.1161，16s，GPU 29.6GB，保存 `checkpoints/libero/test/checkpoints/step_2.pt`（11.44GB；已按清理要求删除）。
- **关键输出**：`[First Batch] pixel_values` shape `{'exterior':[1,1,3,256,256],'wrist_right':[1,1,3,256,256]}`；ActionCodec `LOSSLESS`；训练 `Loaded 946/946, Missing 0`。
- **证据**：repro run `eval/smoke_goal_task0/`、`eval/batch10_goal_task0/`、`logs/smoke_train_8bit.log`、`checkpoints/libero/test/`。
- **是否通过**：通过。

### 6.3 正式训练与 loss 收敛（如适用）

- **是否适用 / 原因**：适用但**硬件不足**：官方配置（README/论文）要求单卡 >70GB 显存；本机单卡 44.39GiB，实测 batch1 + AdamW 在 `optimizer.step()` OOM（`torch.OutOfMemoryError`，尝试分配 1.93GiB）；使用者确认改为单卡缩规模，标记“部分复现”。
- **配置**：`g05-base` 初始化；官方 4-suite LIBERO 数据（全量）；batch 1、AdamW8bit、gradient checkpointing（vision/VLM/action 全开）、flow samples 8→4、num_workers 8、1000 steps、lr 1e-5、wd 0.01、seed 7、bf16；训练数据 `data/stats/libero_stats.json`（computed）；单卡。同机 Ora sglang 评测占 18–29GB 显存，前三次尝试 OOM；最终等在 Ora ERQA 结束后的 GPU 空窗完成。
- **实际运行量与耗时**：1000 steps，14:47:05–14:57:17（10m12s），单卡 RTX 4090；约 0.6 s/step；checkpoint 在第 250/500/750/1000 步保存；GPU 峰值 35,562MiB。
- **loss 结果**：1000 步全部无 NaN/Inf；逐 step loss 波动大（batch1、flow samples=4）；前 100 步均值 0.1486，后 100 步均值 0.1291（-13.1%），最低 0.0072；最后一步 0.2719 是单 batch 噪声。曲线/CSV：`/mnt/data/ora/smoke/GalaxeaVLA__partial-train__20261218-134858__bs1-8bit-4suite/outputs/loss_curve.png`、`loss_curve.csv`。
- **收敛判据与判断**：官方完整训练目标为 100K steps；本次因硬件缩减，**不宣称达到官方收敛**；只检查无 NaN/Inf、loss 整体下降/稳定趋势。缩规模训练 loss 整体小幅下降、无 NaN/Inf；未达到官方 100K 训练目标，不能宣称收敛或对齐 98.9%；作为训练链路/loss 趋势证据（部分复现）。
- **checkpoint / 日志证据**：`/mnt/data/ora/smoke/GalaxeaVLA__partial-train__20261218-134858__bs1-8bit-4suite/checkpoints/libero/partial_bs1_8bit_ckpt4b/checkpoints/step_1000.pt`（11.44GB，最终，保留）；`step_250/500/750.pt`（各约 17.15GB，含优化器）与失败尝试目录已按清理要求删除；`logs/train_stdout_ckpt4b.log`、`outputs/loss_curve.png`、`train.log`
- **是否通过**：**部分复现**（训练链路与 loss 趋势通过；官方完整训练未完成）。

### 6.4 完整开环评测

- **不适用**：项目官方评测为 LIBERO 闭环仿真（init states + rollout），无独立开环定义；详见 §6.5。

### 6.5 完整闭环评测

- **仿真器 / 硬件 / 场景**：LIBERO @8f1084e（robosuite 1.4.0 / MuJoCo 3.3.2 / EGL），单卡 RTX 4090；4 suites × 10 tasks；官方 init states；256×256 观测（agentview + eye-in-hand）。
- **配置 / 权重 / 任务集合**：官方 `g05-libero/model.pt`（带 `.hydra`、`dataset_stats.json`）；`--num_trials 50 --num_parallel 10 --max_batch_size 30 --num_steps_wait 20 --action_steps 10`；4 suites 并行（4 client × 10 env = 40 env）；`--save_videos` 关闭（仅冒烟保存了 1 个视频）。
- **命令 / 退出码**：§5 第 8 步；EXIT=0
- **实际运行量与耗时**：2000 episodes（4 × 10 × 50）；墙钟 52m49s（2026-12-18 13:44 → 14:37:00）；GPU 峰值 39,190MiB；系统内存观测约 89GB/117GB（含同机其它任务）。
- **结果摘要**：Goal 485/500=97.0%、Spatial 489/500=97.8%、Object 499/500=99.8%、Long 484/500=96.8%、Overall 1957/2000=97.85%（官方 98.9%）（`summary.json`）。
- **是否通过**：通过（完整跑完 2000 episodes；结果未完全对齐）

## 7. 复现结果

### 7.1 训练 loss 与收敛（如适用）

| 项目 | 官方参考 / 目标 | 本次结果 | 证据 |
| --- | --- | --- | --- |
| 完成步数 / epochs | 100,000 steps | 1,000 steps（1.0% of 100K steps；样本 1000 vs 官方 800,000） | `/mnt/data/ora/smoke/GalaxeaVLA__partial-train__20261218-134858__bs1-8bit-4suite/logs/train_stdout_ckpt4b.log` |
| loss 初始 / 最终 / 最低 | 官方未给数值目标 | 初始 0.1773 / 最终 0.2719（单 batch 噪声）/ 最低 0.0072；前 100 步均值 0.1486 → 后 100 步均值 0.1291 | `/mnt/data/ora/smoke/GalaxeaVLA__partial-train__20261218-134858__bs1-8bit-4suite/logs/train_stdout_ckpt4b.log` |
| 是否 NaN/Inf | 不应出现 | 无 NaN/Inf（1000 个 loss 全部有限） | 日志 |
| 收敛判据与判断 | 官方 100K 训练目标；本次缩规模仅看趋势 | 小幅下降（前100均值 0.1486→后100均值 0.1291），无 NaN；未达官方 100K 完整训练，部分复现 | `outputs/loss_curve.png` |

> 说明：官方完整训练因单卡显存不足未完成；本次 batch1 + AdamW8bit + 1,000 steps 是**部分复现**，不能与官方 98.9% 指标直接比较。

### 7.2 完整评测结果

| 指标 | 官方值 | 本次复现 | 单位 | 样本量 / 口径 | 结论 | 证据 |
| --- | --- | --- | --- | --- | --- | --- |
| LIBERO Spatial | 98.4 | 97.8（489/500） | % | 10 tasks × 50 trials = 500 episodes | 未对齐（-0.6 pt） | `.../summary.json` |
| LIBERO Object | 100.0 | 99.8（499/500） | % | 500 episodes | 未对齐（-0.2 pt） | 同上 |
| LIBERO Goal | 98.6 | 97.0（485/500） | % | 500 episodes | 未对齐（-1.6 pt） | 同上 |
| LIBERO Long (10) | 98.6 | 96.8（484/500） | % | 500 episodes | 未对齐（-1.8 pt） | 同上 |
| **LIBERO Average** | **98.9** | 97.85（1957/2000） | % | **2000 episodes** | 未完全对齐（-1.05 pt） | 同上 |

逐 task 结果见 `/mnt/data/ora/smoke/GalaxeaVLA__full-eval__20261218-134411__official-ckpt/eval/libero_eval_g05-libero/summary.json` 的 `per_task` 与 `eval/libero_eval_g05-libero/*/client.log`。

## 8. 踩坑与解法

| 现象 | 根因 | 解决 / 规避 | 验证 |
| --- | --- | --- | --- |
| `uv sync` 构建 `egl-probe` 失败：`CMake must be installed` | 系统无 cmake | `uv tool install cmake` | 构建继续 |
| CMake 4.5 报 `Compatibility with CMake < 3.5 has been removed` | CMake 4 移除旧兼容 | `CMAKE_POLICY_VERSION_MINIMUM=3.5` | egl-probe 构建成功 |
| `uv sync` 安装完 279 包后进程不退出（futex） | uv 收尾卡住（已安装完成） | 终止进程（EXIT=143）；验证 import | torch/g05 可导入 |
| `import libero` 失败 / editable 映射为空 | LIBERO `libero/` 是无 `__init__.py` 的 namespace 包，`find_packages()` 为空 | venv 写 `libero_source.pth` 指向 LIBERO 根 | `import libero` 成功；`ensure_libero_config` 生成 config.yaml |
| `get_task_init_states` 报 `UnpicklingError: Weights only load failed` | torch 2.7 默认 `weights_only=True`，LIBERO 用 numpy pickle | 外部 LIBERO `benchmark/__init__.py` `torch.load(..., weights_only=False)` | init states (50,79) 可读 |
| TorchCodec 加载失败：`libnppicc.so.12 cannot open` | torch cu128 需要 npp 12；系统只有 CUDA 13 库 | 安装 `nvidia-npp-cu12==12.4.1.87` + `.env` 设 `LD_LIBRARY_PATH=.../nvidia/npp/lib` | `VideoDecoder` 解码 512×512 帧成功；dataloader TEST PASSED |
| 训练 backward 报 `Unsupported compute capability. Supported: 9.x...` | flash-attn-4 仅支持 sm90+，RTX 4090 是 sm89 | 卸载 flash-attn-4，安装 FA2 2.8.0.post2 wheel | 训练 backward/optimizer 通过；推理/评测正常 |
| 训练 `optimizer.step()` OOM（40.47GB allocated，1.29GB free） | 官方 batch8 + fp32 AdamW 状态需 >70GB | batch1 + `use_8bit_optimizer=true`；仍为部分复现 | 2 步冒烟通过；GPU 29.6GB |
| 微调反复 OOM（即使 batch1+8bit，或 DDP init） | 单卡 44.39GiB 不足 + 同机 Ora sglang 评测占 18–29GB 显存 | 等待 Ora ERQA 结束的 GPU 空窗；启用 checkpoint_vision/vlm/action + flow samples 4；最终 1000 steps 成功 | `step_1000.pt`、loss 曲线；失败记录见 partial-train `repro-run.md` |
| 完整评测 Avg 97.85% vs 官方 98.9%（-1.05 pt） | 未定位单一原因；可能 flow 采样随机性、RTX 4090/FA2/fp32 数值、评测协议微差 | 按官方脚本默认完整跑完；未额外调参/多种子 | summary.json 1957/2000 |
| 评测未知 seed / 结果波动 | 官方协议使用 benchmark init states，eval 脚本未传 seed | 采用官方脚本默认（initial_states[trial_id % 50]）；记录 50 trials | 2000 episodes summary |
| `/mnt/shared` storage check FAIL（models 顶层散文件） | 团队盘既有遗留 | 仅记录，不移动；写入 storage.md 免责说明 | 复现未受影响 |
| G05 权重 403 restricted | HF gated auto，需接受 license | 使用者提供 token；不放报告/日志 | 文件大小校验、加载 946/946 |
| LIBERO 报 `datasets path ... does not exist` | 未下载 LIBERO demonstrations；eval 只需 init states | 忽略；eval 不依赖 datasets | 500/50 trials 正常 rollout |
| `python-dotenv could not parse .env` | .env 中 `[ -f ] && source` 非 dotenv 语法 | 改为 `VIRTUAL_ENV`/`PATH` 导出，`source .env` 仍可激活 | 启动日志无 warning |

**未解决/绕行**：官方 100K 微调无法在单卡 48GB 上完成（且 GPU 与同机 Ora 评测共享）；多卡/大显存可去掉 batch1/8bit/checkpoint/flow 缩减。FA4→FA2、8bit、flow4 是硬件/资源适配差异，需在对比指标时注明；完整评测使用官方权重，不受训练适配影响。完整评测低于官方 1.05 pt 未进一步定位。

## 9. 产物路径清单

| 类别 | 路径 | 说明 |
| --- | --- | --- |
| 复现报告 | `/root/workspace/GalaxeaVLA/docs/reproduction-report.md` | 本文件（仓库文档，不随 smoke 清理） |
| 存储规范 | `/root/workspace/GalaxeaVLA/docs/storage.md` | 本地配置（git exclude） |
| 环境 | `/root/workspace/GalaxeaVLA/.venv`（约 12GB） | uv 环境；含 LIBERO editable、FA2、npp |
| 权重 | `/mnt/shared/models/G05`（23.416GB） | g05-libero/g05-base/action_tokenizer/processor/licenses |
| 数据集 | `/mnt/shared/datasets/G05-LIBERO-Dataset`（9.65GB） | 4 suites LeRobot v3.0 |
| 仿真资产 | `/mnt/shared/asset/libero/LIBERO`（647MB） | 官方 LIBERO assets/bddl/init |
| FA2 wheel | `/mnt/shared/wheels/flash_attn-2.8.0.post2+cu12torch2.7cxx11abiFALSE-cp310-cp310-linux_x86_64.whl` | 255.9MB |
| 冒烟 run | `/mnt/data/ora/smoke/GalaxeaVLA__repro__20261218-114817__setup` | env 日志、stats、单 episode/10 并行评测、2-step 训练日志/配置（step_2.pt 已清理） |
| 完整评测 run | `/mnt/data/ora/smoke/GalaxeaVLA__full-eval__20261218-134411__official-ckpt` | `eval/libero_eval_g05-libero/{summary.json,server.log,*/client.log}` |
| 缩规模训练 run | `/mnt/data/ora/smoke/GalaxeaVLA__partial-train__20261218-134858__bs1-8bit-4suite` | `logs/train.log`、`checkpoints/libero/...` |
| 训练 stats | `/mnt/data/ora/smoke/GalaxeaVLA__repro__.../configs/stats/libero_stats.json` | 软链 `data/stats/libero_stats.json` |
| 报告/记录 | `repro__.../repro-run.md`、`full-eval__.../repro-run.md`、`partial-train__.../repro-run.md` | 过程证据 |

> smoke 目录默认属于可清理产物；本报告的完整评测/训练/权重/数据属于长期输入或结果，不要随 smoke 一起删。若清理，保留 `docs/reproduction-report.md`、`docs/storage.md` 与外部资产；报告中的命令可重建。

## 10. 清理、保留与复用

- **保留**：`docs/reproduction-report.md`、`docs/storage.md`、`/mnt/shared/models/G05`、`/mnt/shared/datasets/G05-LIBERO-Dataset`、`/mnt/shared/asset/libero/LIBERO`、`/mnt/shared/wheels/...FA2.whl`、完整评测 `summary.json` 与日志、缩规模训练 checkpoint/日志。
- **已清理（2026-12-18，用户确认）**：repro run 的 2-step 冒烟 checkpoint `step_2.pt`（11.44GB）；partial-train 的中间 checkpoint `step_250/500/750.pt`（各约 17.15GB）及 3 个失败尝试目录（各约 484MB）；共释放约 60GB。清理后 smoke 占用约 12.5GB。
- **可清理（未执行）**：`experiments/libero/config.yaml`（评测启动会自动重建）、`/mnt/data/ora/cache`（uv/HF/pip 缓存；如不再复现可删）；不要删 `/mnt/shared/smoke` 软链本身前先确认。
- **复用**：后续复现只需 `source .env`（venv、HF_HOME、LIBERO 路径）并复用 `/mnt/shared` 资产；评测用 §5 第 8 步；训练在大显存机器上按官方 100K/batch8/AdamW 跑，去掉 8bit 与 batch1 缩减。
- **提升为正式产物**：本次未执行；如需将完整评测 summary/训练 checkpoint 移动到正式 `eval/` 或 `checkpoints/` 分类目录，需使用者确认后再移动并回写本报告路径。
