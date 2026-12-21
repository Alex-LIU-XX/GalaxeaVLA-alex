---
title: "G05-LIBERO-Dataset 数据集分析"
date: 2026-12-20
status: final
author: alex
category: reports
doc_type: dataset-analysis
tags: [G05, LIBERO, dataset, lerobot, data-quality, dataset-analysis]
---

# G05-LIBERO-Dataset 数据集分析

> **dataset_id**：`libero_10_no_noops_lerobot` / `libero_goal_no_noops_lerobot` / `libero_object_no_noops_lerobot` / `libero_spatial_no_noops_lerobot`（上游语义名，不是时间戳 ID）  
> **任务**：LIBERO 4 个 suite（单臂 Franka 仿真操作，共 40 个英文任务）  
> **机型**：`franka`（LIBERO Panda）  
> **格式**：LeRobot `v3.0`（每个 suite 是独立的完整包）  
> **分析日期**：2026-12-20

## 0. 结论速览（TL;DR）

| 项 | 值 |
| --- | --- |
| 数据集 | 4 个 suite：`libero_10` / `libero_goal` / `libero_object` / `libero_spatial`；1,712 episodes / 277,713 帧 |
| 时长 / 帧率 | `frames/fps` = 13,885.65 s ≈ 3.86 h；20 fps；dt 恒定 0.05 s（float32 舍入偏差 ≤ 1.1e-6 s） |
| 格式 / 机型 | LeRobot v3.0；`robot_type=franka`；每个 suite 10 tasks；`splits.train = 0:N` |
| 规模 | 9.65 GB 落盘（8.99 GiB）：active `videos/` 4.67 GB；未登记 `videos_h264/` 3.58 GB + `videos_depth/` 1.37 GB（合计 51.2%） |
| 观测 / 动作 | state 8D = xyz (m) + 旋转向量 3D (rad) + 两指 gripper qpos 2D；action 7D = 6D OSC_POSE 归一化 delta + 0/1 夹爪指令 |
| 相机 | 2 路：`image`（exterior）、`wrist_image`（wrist_right）；512×512、AV1（`av01`）、20 fps；逐文件帧数与数据表完全一致 |
| 结构体检 | `dataset_sanity.py` 每 suite 10/11（仅目录名不是时间戳 ID）；本次 15/15 项数据对账全过 |
| 主要注意点 | 上游 README 第 5 套 `libero_90` 未下载；`libero_object` 为 floor 场景（state z 比 tabletop 低约 0.91 m）；3:6 元数据标 roll/pitch/yaw，但实际行为是 rotation vector；夹爪闭合深度差异由任务/物体决定；当前 4-suite 的 val 只有 173 帧 |

> **一句话结论**：已下载的 4 个 suite 在结构、时间轴、帧数、任务标签和全局统计上全部对账，可以直接用于当前 `configs/data/libero.yaml` 的 4-suite 混训；但需要知道 `libero_object` 是 floor 场景（与 tabletop/多场景的另外三套不同），旋转列不是欧拉角且范数可超过 π，第 5 套 `libero_90` 未下载，当前 4-suite 验证集只有最后 1 条 episode（173 帧）。

## 1. 数据来源与位置

项目内 `data/libero` 是指向共享盘的软链：

```text
/root/workspace/GalaxeaVLA/data/libero
  -> /mnt/shared/datasets/G05-LIBERO-Dataset
```

本地落盘体量为 9.65 GB（decimal，1 GB = 10⁹ B；`du -sh` 会显示约 8.99 GiB）。`meta/info.json` 与四个 suite 的 `meta/` 文件 mtime 为 2026-12-18，属于下载/解压时间，不是采集时间。该数据来自 Hugging Face 数据集 [`OpenGalaxea/G05-LIBERO-Dataset`](https://huggingface.co/datasets/OpenGalaxea/G05-LIBERO-Dataset)（本地 `G05-LIBERO-Dataset/README.md` 有下载命令），不是 OSS/BOS 对象存储包，因此没有 `oss://` / `bos://` URI，也不需要取数凭证。

| suite | 本地路径 | 上游来源 | 角色 |
| --- | --- | --- | --- |
| `libero_10` | `/mnt/shared/datasets/G05-LIBERO-Dataset/libero_10_no_noops_lerobot` | HF `OpenGalaxea/G05-LIBERO-Dataset` 同名目录 | LIBERO-Long 长程任务（10 tasks） |
| `libero_goal` | `/mnt/shared/datasets/G05-LIBERO-Dataset/libero_goal_no_noops_lerobot` | 同上 | LIBERO-Goal 目标条件任务（10 tasks） |
| `libero_object` | `/mnt/shared/datasets/G05-LIBERO-Dataset/libero_object_no_noops_lerobot` | 同上 | LIBERO-Object 物体抓取（10 tasks，floor 场景） |
| `libero_spatial` | `/mnt/shared/datasets/G05-LIBERO-Dataset/libero_spatial_no_noops_lerobot` | 同上 | LIBERO-Spatial 空间关系任务（10 tasks） |

项目 `data/` 下当前只有 `libero` 这一个数据软链（另有 `stats/libero_stats.json` 统计量软链）；`configs/data/bridge|droid|r1lite|r1pro|robotwin|so100.yaml` 指向的其他数据集没有落盘，不在本次分析范围。

上游 `README.md` 列出 **5** 个 suite，还包含 `libero_90_no_noops_lerobot`（README 标注 3,952 episodes / 573,708 帧 / 73 tasks）；本地只下载了 4 个，`libero_90` 目录不存在。当前 `configs/data/libero.yaml` 也只登记了这 4 个目录，因此当前训练口径是自洽的，但与上游 README 的完整 5 套不同。

## 2. 目录结构

每个 suite 都是完整、独立的 LeRobot v3.0 布局：

```text
libero_10_no_noops_lerobot/
├── meta/
│   ├── info.json                         # episodes / frames / fps / features / 视频路径模板
│   ├── stats.json                        # 全局 min/max/mean/std
│   ├── tasks.parquet                     # index=任务串，列=task_index
│   └── episodes/chunk-000/file-000.parquet   # 每条 episode 的 length、视频 file_index、from/to_timestamp
├── data/
│   └── chunk-000/file-000.parquet        # 每帧一行；10 列（state/action/timestamp/...）
├── videos/                               # info.json 指定的 active 视频
│   ├── observation.images.image/chunk-000/file-*.mp4
│   └── observation.images.wrist_image/chunk-000/file-*.mp4
├── videos_h264/                          # 未在 info.json 登记；同帧数、同分辨率、avc1
└── videos_depth/                         # 未在 info.json 登记；同帧数、同分辨率、avc1 深度可视化
```

- 每个 suite 的 `data/` 只有 1 个 parquet；视频按 chunk 打包，单个 mp4 内含多条 episode，episode 与视频文件的映射在 `meta/episodes` 的 `videos/<camera>/file_index`、`from_timestamp`、`to_timestamp` 中。
- `videos_h264/`、`videos_depth/` 在四个 suite 里都存在，但 `meta/info.json` 的 `video_path` 只指向 `videos/`；LeRobot 加载器默认只读 `videos/`。
- 目录名是上游语义名（`libero_10_no_noops_lerobot` 等），不符合 skill 的 `<14 位时间戳>_<类型>_<8 位 hash>` 命名约定，因此 `dataset_sanity.py` 的第 8 项会 FAIL；这是上游命名约定差异，不是结构缺陷。本项目加载配置用显式 `dataset_dirs` 列表，因此不受影响。

## 3. 规模与元信息

下表字节数为十进制（1 GB = 10⁹ B）；“active videos” 指 `videos/`。

| suite | episodes | frames | frames/fps | fps | data | meta | videos (active) | videos_h264 | videos_depth | 合计 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `libero_10` | 388 | 104,280 | 1.45 h | 20 | 13.60 MB | 0.49 MB | 1.526 GB | 1.182 GB | 0.535 GB | 3.256 GB |
| `libero_goal` | 433 | 52,895 | 44.08 min | 20 | 7.82 MB | 0.53 MB | 0.831 GB | 0.644 GB | 0.260 GB | 1.743 GB |
| `libero_object` | 457 | 67,309 | 56.09 min | 20 | 9.45 MB | 0.55 MB | 1.346 GB | 1.028 GB | 0.337 GB | 2.721 GB |
| `libero_spatial` | 434 | 53,229 | 44.36 min | 20 | 7.85 MB | 0.53 MB | 0.962 GB | 0.725 GB | 0.237 GB | 1.933 GB |
| **合并** | **1,712** | **277,713** | **3.86 h** | — | **38.72 MB** | **2.09 MB** | **4.665 GB** | **3.579 GB** | **1.368 GB** | **9.653 GB** |

元信息要点：

- `codebase_version = v3.0`，`robot_type = franka`，四个 suite 的 `fps = 20`、`total_tasks = 10`。
- 每个 suite 的 `meta/stats.json` 中 state/action 的全局 min/max/mean/std 与数据表一致。
- 训练报告 `docs/reports/g05-libero-ar-finetune_2026-12-20.md` 记录 277,540 train + 173 val = 277,713 samples，与本地 `frames/fps` 口径的总帧数完全一致。
- `meta/episodes` 的 `length` 之和、`dataset_from_index/to_index` 与数据表逐 episode 完全一致。

## 4. episode 长度分布

长度来自数据表 `episode_index` 分组计数，已与 `meta/episodes.length` 对账一致。

| suite | min | max | mean | median | std | p10 | p90 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `libero_10` | 150 | 505 | 268.8 | 259 | 58.0 | 207.7 | 343.0 |
| `libero_goal` | 75 | 347 | 122.2 | 105 | 39.9 | 88.0 | 182.0 |
| `libero_object` | 114 | 254 | 147.3 | 146 | 18.0 | 126.0 | 168.0 |
| `libero_spatial` | 75 | 193 | 122.6 | 123 | 20.9 | 96.0 | 149.7 |
| **合并** | **75** | **505** | **162.2** | **141** | **69.3** | **96.0** | **266.0** |

- `libero_10` 是最长尾的 suite（max 505）；`libero_goal`、`libero_spatial` 有很多 ~75 帧的短 episode；`libero_object` 长度最集中（std 18.0）。
- 训练配置 `action_size = 32`。若以起始帧计，32 步动作窗口需要 clamp 的帧占比为：`libero_10` 11.5%、`libero_goal` 25.4%、`libero_object` 21.1%、`libero_spatial` 25.3%，合并 **19.1%**（53,072 / 277,713）。加载器对越界帧按首/末帧 clamp；这是尾部 padding 约定，不是缺失帧。

## 5. 观测分析

### 5.1 列与口径

数据表共 10 列：`observation.state`、`observation.states.ee_state`、`observation.states.joint_state`、`observation.states.gripper_state`、`action`、`timestamp`、`frame_index`、`episode_index`、`index`、`task_index`。

| key | 维度 | 内容 | 使用情况 |
| --- | ---: | --- | --- |
| `observation.state` | 8 | xyz (m) + 旋转向量 3D (rad) + 两指 gripper qpos 2 | 配置使用 `[0:7]`；第 8 维（另一指）未用 |
| `observation.states.ee_state` | 6 | 与 `observation.state[0:6]` 逐值相同 | 冗余；未使用 |
| `observation.states.joint_state` | 7 | 7 关节角（rad）；范围约 [-3.07, 3.77] | 未使用 |
| `observation.states.gripper_state` | 2 | 与 `observation.state[6:8]` 逐值相同 | 冗余；未使用 |

冗余列一致性：`ee_state == observation.state[:6]`、`gripper_state == observation.state[6:8]` 的最大绝对误差为 0。每帧实际有 23 个 state 浮点（8+6+7+2），其中 15 个是重复/未用；如果只为训练取数，`observation.state` 一列就够。

**单位与口径**：位置为 m；3:6 的朝向参数为 rad；夹爪 qpos 为两指关节位置（量级约 ±0.04，eval 侧以 0.015 作为开/合阈值，本文按同一量级比较）。速度是相邻帧差分 ×20 fps 的近似，不是驱动器实测。数据中**没有四元数列**；本文为算角速度从旋转向量导出的四元数顺序为 `xyzw`，只用于统计。若下游要四元数或规范轴角，需要显式转换并处理 3:6 范数 >π 的等价表示。

### 5.2 位置与朝向

| suite | x 范围 (m) | y 范围 (m) | z 范围 (m) | 首帧 z 均值 (m) |
| --- | --- | --- | --- | ---: |
| `libero_10` | [-0.483, 0.210] | [-0.331, 0.389] | [0.446, 1.333] | 0.914 |
| `libero_goal` | [-0.461, 0.132] | [-0.301, 0.327] | [0.908, 1.473] | 1.173 |
| `libero_object` | [-0.177, 0.146] | [-0.282, 0.332] | [0.008, 0.385] | 0.262 |
| `libero_spatial` | [-0.317, 0.176] | [-0.293, 0.390] | [0.909, 1.329] | 1.174 |

- `libero_object` 的 z 整体低约 0.91 m。它不是坐标轴损坏：该 suite 的 BDDL problem 是 `LIBERO_Floor_Manipulation`（目标在地面）；`libero_goal` / `libero_spatial` 是 `LIBERO_Tabletop_Manipulation`（桌面 offset 0.90 m），`libero_10` 则混合多个场景；见 §11 的归因。
- `libero_10` 内部也混合场景：任务 4–8 首帧 z≈0.68（LIVING_ROOM），任务 0–3、9 首帧 z≈1.17（KITCHEN/STUDY）。因此 `libero_10` 的 z 是双峰，不是单一工作台高度。
- 朝向 3:6 的行为更接近**旋转向量**而不是欧拉角：按 Rodrigues 公式把 `state[3:6]` 当旋转向量，得到世界系相对旋转向量，与 `action[3:6]` 的 x/y/z 相关系数为 0.68–0.98；按欧拉角解释时相关系数为 -0.09–0.75（多数 <0.4）。`meta/info.json` 把这三维命名为 `roll/pitch/yaw`，会误导下游；不要把 3:6 直接当 RPY 做欧拉角运算。
- 旋转向量范数（min / mean / max）与 >π 占比：

| suite | 范数 min | mean | max | >π 占比 |
| --- | ---: | ---: | ---: | ---: |
| `libero_10` | 2.637 | 3.245 | 4.343 | 66.2% |
| `libero_goal` | 1.903 | 3.014 | 3.517 | 28.6% |
| `libero_object` | 2.935 | 3.143 | 3.484 | 47.0% |
| `libero_spatial` | 2.710 | 3.100 | 3.502 | 31.2% |

旋转向量范数超过 π 意味着同一旋转的表示不唯一（等价于绕反向轴转 `2π−θ`）；本数据在轨迹上是连续的，没有突变。训练按 6D 原始值归一化可以工作，但任何把状态转四元数/规范轴角/欧拉角的下游都要先规范化，否则会在 π 附近出问题。

### 5.3 速度（差分近似）

| suite | 线速度 mean (m/s) | p95 | max | 角速度 mean (rad/s) | p95 | max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `libero_10` | 0.125 | 0.242 | 0.621 | 0.194 | 0.545 | 1.312 |
| `libero_goal` | 0.139 | 0.263 | 0.351 | 0.228 | 0.722 | 1.362 |
| `libero_object` | 0.159 | 0.246 | 0.320 | 0.139 | 0.313 | 0.707 |
| `libero_spatial` | 0.169 | 0.270 | 0.370 | 0.197 | 0.423 | 0.834 |

线速度 = `‖Δxyz‖·fps`；角速度 = 从旋转向量导出的四元数相邻帧相对角 `2·arccos|q_t·q_{t+1}|·fps`。两者都是差分近似，不是驱动器读数；不要拿去做动力学建模。

### 5.4 夹爪

夹爪开度定义为 `width = qpos[0] − qpos[1]`（两指近似镜像，宽度范围 0.001–0.081）。按 skill 口径看「每 episode 最小开度的中位」，而不是全局 min：

| suite | 每-ep 最小开度中位 | p10 | p90 | `min < 0.005` 的 episode |
| --- | ---: | ---: | ---: | ---: |
| `libero_10` | 0.0199 | 0.0048 | 0.0422 | 43 / 388（11.1%） |
| `libero_goal` | 0.0152 | 0.0041 | 0.0593 | 125 / 433（28.9%） |
| `libero_object` | 0.0422 | 0.0267 | 0.0624 | 28 / 457（6.1%） |
| `libero_spatial` | 0.0047 | 0.0038 | 0.0080 | 336 / 434（77.4%） |

跨 suite 差异很大，但按任务拆开后可以归因到任务/物体几何，而不是夹爪标定：

- `libero_spatial` 的 10 个任务全部抓同一个薄黑碗，逐任务中位数都在 0.0044–0.0049，60%–91% 的 episode 接近全闭；
- `libero_object` 抓不同尺寸/形状的物体，逐任务中位数为 0.0336–0.0625，闭合深度由物体宽度决定；
- `libero_goal` 混有抓取和非抓取任务：`open the middle drawer of the cabinet`（0.0707）、`push the plate to the front of the stove`（0.0475）几乎不闭合，而抓碗任务（`put the bowl on the plate` 等）中位数约 0.0047。

因此不要用全局 min 或 suite 级中位数断言“标定不一致”。本文的 0.005 只是观察阈值，不是上游标定值；`action[6]` 的 0/1 夹爪指令与宽度变化方向一致（1=开、0=合），1 的占比从 `libero_goal` 的 63.5% 到 `libero_spatial` 的 45.7% 不等，反映任务阶段差异。

## 6. 视觉分析

每个 suite 的 `videos/` 有 2 路相机，20 fps，所有 mp4 的帧数都与数据表总帧数完全一致；逐文件按 `meta/episodes` 的 `file_index` 汇总后，期望帧数 = probe 帧数，差异为 0；逐 episode 的 `to_timestamp − from_timestamp` 也与 `length/fps` 完全一致。

| suite | 相机 | 文件数 | 帧数 | 时长 | 分辨率 | codec | 码率 | 每帧字节 |
| --- | --- | ---: | ---: | ---: | --- | --- | ---: | ---: |
| `libero_10` | `image` | 5 | 104,280 | 5,214.0 s | 512×512 | av01 | 1.45 Mbps | 8.8 KiB |
| `libero_10` | `wrist_image` | 3 | 104,280 | 5,214.0 s | 512×512 | av01 | 0.89 Mbps | 5.4 KiB |
| `libero_goal` | `image` | 3 | 52,895 | 2,644.8 s | 512×512 | av01 | 1.27 Mbps | 7.7 KiB |
| `libero_goal` | `wrist_image` | 2 | 52,895 | 2,644.8 s | 512×512 | av01 | 1.25 Mbps | 7.6 KiB |
| `libero_object` | `image` | 4 | 67,309 | 3,365.4 s | 512×512 | av01 | 1.95 Mbps | 11.9 KiB |
| `libero_object` | `wrist_image` | 3 | 67,309 | 3,365.4 s | 512×512 | av01 | 1.25 Mbps | 7.6 KiB |
| `libero_spatial` | `image` | 3 | 53,229 | 2,661.4 s | 512×512 | av01 | 1.34 Mbps | 8.2 KiB |
| `libero_spatial` | `wrist_image` | 3 | 53,229 | 2,661.5 s | 512×512 | av01 | 1.55 Mbps | 9.5 KiB |

附加目录（未在 `meta/info.json` 登记）：

| 目录 | codec | 分辨率 | 帧数 | 大小 | 说明 |
| --- | --- | --- | --- | ---: | --- |
| `videos/` | av01 | 512×512 | 与数据表一致 | 4.665 GB | info.json 实际使用 |
| `videos_h264/` | avc1 | 512×512 | 与数据表一致 | 3.579 GB | 可作 AV1 解码备选，但当前 loader 不读 |
| `videos_depth/` | avc1 | 512×512 | 与数据表一致 | 1.368 GB | 抽帧确认是低饱和深度可视化（t=5s 时值域 45–211），当前 loader 不读 |

`meta/info.json` 的 `video.codec` 写的是 `av1`，probe 到 `av01`；pix_fmt `yuv420p`，无音轨。active `videos/` 只有 48.3% 的磁盘占用，h264+depth 占 51.2%；若存储紧张，这两套未登记目录可以移走（保留 `videos_h264` 可作为 AV1 解码备选），但移除前要确认没有自定义 loader 读取它们。

## 7. 动作与派生机制

- **有 `action` 列**，不需要按 `state[t+1]` 派生。`action` 是 7 维：前 6 维是 OSC_POSE 的归一化 delta（平移 + 旋转），第 7 维是 0/1 夹爪指令。`configs/data/libero.yaml` 把它拆成 `right_ee_pose(6)` + `right_gripper(1)`。
- 动作范围：前 3 维在 [-0.9375, 0.9375]（`libero_object` 的 x/y 略窄），后 3 维在 [-0.375, 0.375]，第 7 维只取 {0, 1}。**它是指令，不是米/弧度实测值**；不要按单位直接物理解释。
- 动作不是 `state[t+1] − state[t]` 的派生：逐帧回归 `Δpos[xyz] ≈ (0.010–0.013) × action[0:3]`（R² 0.80–0.98），存在控制器滞后/平滑，不能把动作当已实现位移。旋转方面，世界系相对旋转向量与 `action[3:6]` 相关 0.68–0.98，支持“3:6 是旋转向量”的判断（见 §5.2）。
- **夹爪 0/1 与 LIBERO 内部 ±1 的映射**：eval 侧 `experiments/libero/libero_eval_utils.py` 会把 [0,1] 映射成 LIBERO 的 `open=-1` / `close=+1`（≤0.5 为 close，>0.5 为 open）；数据里 1=张开、0=闭合，且与宽度变化方向一致。直接回放原始 `action[6]` 到 LIBERO env 时需要做这一步转换。
- **量化**：动作不是任意浮点。前 3 维落在约 0.00268 的离散步长上（每维约 641–701 个取值）；后 3 维步长随场景在 0.000357–0.001071 之间（`libero_10` 因混合场景出现更细的网格），每维约 274–1,008 个取值。若做连续动作回归，这是目标精度的上限之一；训练侧按 float32 读取；注意动作 tokenizer 的离散码仍然是在这个量化网格上编码的。
- **no-op 清理**：全 0 动作帧为 0；相邻帧 state 完全相同的帧为 0；没有静态重复帧。这与 `no_noops` 命名一致。
- 训练侧 `action_size=32`：动作 chunk 由后续帧拼成，越界时按末帧 clamp（尾部占比见 §4）。`past_action_size=0`，即不使用历史动作。

## 8. 任务语言标签

- 任务来源：`meta/tasks.parquet` 的 index（任务串）+ `task_index` 列；`meta/episodes.tasks` 与帧级 `task_index` 100% 一致。4 个 suite 各 10 个，共 **40 个唯一任务串**，跨 suite 没有重复。
- 只有英文原句，没有中文改写；`configs/data/libero.yaml` 的 `use_zh_instruction: false`。原始 parquet 里没有 CoT/high-level/bbox/memory 等额外语言字段；当前训练配置 `predict_cot=false`，所以任务串是唯一语言监督。
- 每个 task 的 episode 数/帧数：

| suite | 每任务 episode 数 | 每任务帧数 |
| --- | ---: | ---: |
| `libero_10` | 32–46 | 7,634–13,405 |
| `libero_goal` | 33–50 | 4,024–6,725 |
| `libero_object` | 42–50 | 6,252–7,964 |
| `libero_spatial` | 36–47 | 4,389–6,313 |

- 任务串（按 `task_index` 顺序）：
  - `libero_10`：`turn on the stove and put the moka pot on it`；`put the black bowl in the bottom drawer of the cabinet and close it`；`put the yellow and white mug in the microwave and close it`；`put both moka pots on the stove`；`put both the alphabet soup and the cream cheese box in the basket`；`put both the alphabet soup and the tomato sauce in the basket`；`put both the cream cheese box and the butter in the basket`；`put the white mug on the left plate and put the yellow and white mug on the right plate`；`put the white mug on the plate and put the chocolate pudding to the right of the plate`；`pick up the book and place it in the back compartment of the caddy`
  - `libero_goal`：`open the middle drawer of the cabinet`；`open the top drawer and put the bowl inside`；`push the plate to the front of the stove`；`put the bowl on the plate`；`put the bowl on the stove`；`put the bowl on top of the cabinet`；`put the cream cheese in the bowl`；`put the wine bottle on the rack`；`put the wine bottle on top of the cabinet`；`turn on the stove`
  - `libero_object`：`pick up the alphabet soup and place it in the basket`；`pick up the bbq sauce and place it in the basket`；`pick up the butter and place it in the basket`；`pick up the chocolate pudding and place it in the basket`；`pick up the cream cheese and place it in the basket`；`pick up the ketchup and place it in the basket`；`pick up the milk and place it in the basket`；`pick up the orange juice and place it in the basket`；`pick up the salad dressing and place it in the basket`；`pick up the tomato sauce and place it in the basket`
  - `libero_spatial`：`pick up the black bowl between the plate and the ramekin and place it on the plate`；`pick up the black bowl from table center and place it on the plate`；`pick up the black bowl in the top drawer of the wooden cabinet and place it on the plate`；`pick up the black bowl next to the cookie box and place it on the plate`；`pick up the black bowl next to the plate and place it on the plate`；`pick up the black bowl next to the ramekin and place it on the plate`；`pick up the black bowl on the cookie box and place it on the plate`；`pick up the black bowl on the ramekin and place it on the plate`；`pick up the black bowl on the stove and place it on the plate`；`pick up the black bowl on the wooden cabinet and place it on the plate`
- `libero_10` 的任务串本身没有场景前缀，但其底层 LIBERO task map 混合了 LIVING_ROOM（任务 4–8）、KITCHEN（0–3）和 STUDY（9）场景，这解释了该 suite 的 z 双峰与夹爪开度分布差异。

## 9. 采集与修复链

- 这是 LIBERO **仿真**数据，不是真机采集；数据表没有 `source_timestamp`、`mcap`、`bos_path` 等采集字段，也没有 `repair_history`。因此没有采集窗口/时区/修复历史可写；文件 mtime 2026-12-18 只是下载/解压时间。
- 时间轴：每个 episode 的 `timestamp` 从 0 开始，逐帧 `frame_index` 连续；`dt` 的 float32 存储值在 0.0499992–0.0500011 s 之间（中位 0.050000，最大偏差 1.1e-6 s），`episodes_with_gap = 0`；`timestamp − frame_index/20` 的最大偏差 < 1e-6 s。
- 索引：`index` 全局连续 0..N−1；`meta/episodes` 的 `dataset_from_index/to_index` 连续且总和等于 N；`episode_index` 0..N−1 连续。
- 视频：每路相机的帧数、逐文件期望帧数、逐 episode 视频片段时长全部与数据表/元数据对齐（差异 0），没有转换期掉帧迹象。因此不需要修复；后续如果重新导出，按这份对账做门禁即可。

## 10. 合并可行性与混训建议

### 10.1 一致性检查

| 检查 | 结果 |
| --- | --- |
| fps | 全部 20；dt 口径一致 |
| 机型 `robot_type` | 全部 `franka` |
| 相机布局 | 全部 `image` + `wrist_image`（2 路，512×512） |
| state / action 维数 | 全部 state 8D、action 7D；shape_meta 可共用 |
| 任务串 | 40 个唯一任务，无重复 |
| 动作表征 | 全部有 `action`，7D（6D delta + 0/1 gripper），无需派生 |
| 数据版本 | 全部 LeRobot v3.0 |

结论：**4 个 suite 可以按帧直接合并 / 混训**，不需要重排索引或补列；当前 `configs/data/libero.yaml` 正是把它们放在一个 group 的 4 个 `dataset_dirs` 里。`weight=1.0`、`use_weight_for_sampling=false`，`use_weight_normalization=true`。

### 10.2 跨 suite 标量对照（只做对比，结论见下）

| suite | 场景 | 首帧 z 均值 (m) | 线速度 mean (m/s) | 角速度 mean (rad/s) | 每-ep 最小夹爪开度中位 | 夹爪接近全闭占比 | action 开(1)占比 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `libero_10` | LIVING_ROOM/KITCHEN/STUDY 混合 | 0.914 | 0.125 | 0.194 | 0.0199 | 11.1% | 54.6% |
| `libero_goal` | tabletop | 1.173 | 0.139 | 0.228 | 0.0152 | 28.9% | 63.5% |
| `libero_object` | floor | 0.262 | 0.159 | 0.139 | 0.0422 | 6.1% | 46.5% |
| `libero_spatial` | tabletop | 1.174 | 0.169 | 0.197 | 0.0047 | 77.4% | 45.7% |

`libero_object` 的 z 低、夹爪开度大；`libero_spatial` 夹爪接近全闭；`libero_10` 内部场景混合。这些是真实的任务/场景差异（见 §11 归因），不是数据损坏，但会影响“用一个全局 z-score 归一化 state”的可解释性。

### 10.3 权重、epoch 与验证集

当前配置只有一个 dataset group、`weight=1.0`，且 `use_weight_for_sampling=false`：采样完全不看 weight，而是按拼接后的实际帧数均匀采样。因此实际采样占比为：

| suite | frames | 采样占比 |
| --- | ---: | ---: |
| `libero_10` | 104,280 | 37.55% |
| `libero_goal` | 52,895 | 19.05% |
| `libero_object` | 67,309 | 24.24% |
| `libero_spatial` | 53,229 | 19.17% |

- `1 epoch ≈ Σframes / 全局 batch`：按训练集 277,540 帧算，batch 8 约 34,693 steps、batch 16 约 17,347 steps（与训练日志 `steps/epoch=17347` 一致）；按全部 277,713 帧算则约 34,714 / 17,357。训练报告的 5,000 steps × batch 8 = 40,000 samples ≈ 0.144 epoch，与 `0.14 epoch` 的说法一致。
- 若想让 4 个 suite **等量出现**，需要把 `use_weight_for_sampling` 打开，并把 raw weight 设为与帧数成反比（以 `libero_10` 为 1.0，约为 `[1.00, 1.97, 1.55, 1.96]`）；否则保持当前 1.0 即可，当前就是按帧比例。
- **验证集口径要特别注意**：`val_set_proportion=0.0001`，按 `BaseLerobotDataset` 的 episode 级 split，4 个 suite 拼成一个 group 后 `int(1712 × (1−0.0001)) = 1711`，训练留到 episode 1710，验证只取全局最后 1 条 episode（`libero_spatial` 的最后一条，173 帧）。训练日志的 `train 277,540 / eval 173` 与此一致；这不是 4-suite 分层验证集，若要看各 suite 泛化，应另做分层 held-out。

### 10.4 混训建议

- 保持 4-suite 混训时，`libero_10` 占 37.6% 的采样，会主导长程任务；如果目标是四个 suite 平衡，按 §10.3 调整权重，并**按 suite 分层评测**（当前训练报告已是 4 suites × 10 tasks 分层评测）。
- 由于 `libero_object` 是 floor、`libero_10` 混合场景，建议在模型/消融中考虑显式场景条件或 per-suite 归一化，至少不要把 state z 当作同一物理高度做阈值规则。`libero_object` 的 image 外观/视角也与 tabletop 场景不同，这属于真实视觉域偏移，不是相机接错。
- 当前 `data/stats/libero_stats.json` 是四套合并统计；训练任务 `configs/task/libero_g05_ar_bs8_8bit_4090.yaml` 把 `processor.norm_default_mode` 覆盖为 `q01/q99`（`configs/data/libero.yaml` 的默认值是 `z-score`，两者要区分）。从 q01/q99 看，z 会被双峰分布压缩。当前训练已用这份统计量并且效果可用，但换模型/换数据时建议对比“按 suite 统计”的归一化。
- 若要完整对齐上游 README 的 5 套，需补下载 `libero_90`（3,952 episodes / 573,708 帧 / 73 tasks；帧数约为当前 277,713 的 2.1 倍，会显著改变采样与体量），并重新生成归一化统计与评测配置；当前 `configs/data/libero.yaml` 和训练报告都只按 4 套。

## 11. 数据质量观察与注意点

### 11.1 脚本观察（事实）

每个 suite 的自动检查 15/15 通过。关键项：

| 检查 | 结果 |
| --- | --- |
| null 数 | 全部列 0 |
| `(episode_index, frame_index)` 重复 | 0 |
| episode 数 = `info.total_episodes` | 388 / 433 / 457 / 434，全部一致 |
| `meta/episodes.length` 之和 = 数据表帧数 | 一致 |
| `dt`、时间戳偏差、gap | 0.05 s ± 1.1e-6；最大时间戳偏差 < 1e-6 s；0 个 gap |
| `frame_index` / `index` / `from_index..to_index` | 全部连续、无断点 |
| 视频帧数（逐相机、逐文件） | 全部等于数据表帧数；逐 episode 视频片段时长 = length/fps |
| 冗余 state 列 | `ee_state`、`gripper_state` 与 `observation.state` 子段逐值相等 |
| 夹爪 action | 严格 {0,1} |
| 任务标签 | `meta/tasks.parquet`、`meta/episodes.tasks`、帧级 `task_index` 三者一致 |
| `meta/stats.json` | state/action 全局 min/max/mean/std 与数据表一致 |

`dataset_sanity.py` 每 suite 10/11：唯一失败项是“目录名像数据集 ID（14 位时间戳_类型_8 位 hash）”。这是上游语义命名，加载侧用显式 `dataset_dirs`，不影响当前训练；如果下游有脚本按 `<dataset_id>` 猜目录名，需要额外映射。

其他事实：

- 上游 README 还有 `libero_90_no_noops_lerobot`，本地没有；本地四个 suite 与 `configs/data/libero.yaml` 一致。
- `videos_h264/` 与 `videos_depth/` 未登记，占 51.2% 磁盘；`videos_depth` 抽帧是低饱和深度可视化，不是 RGB。
- `observation.state` 8 维，但配置只取 `[0:7]`；第 8 维（另一根手指 qpos）未使用。
- 3:6 的元数据名字（roll/pitch/yaw）与实际旋转向量行为不一致；范数 >π 的帧占 28.6%–66.2%。
- 动作前 6 维有明显量化网格；动作不是 `state[t+1]−state[t]` 的派生。
- 32 步动作窗口尾部 clamp 覆盖 19.1% 的起始帧。

### 11.2 人工归因与判断

- **z 差 0.91 m（object vs tabletop）**：本地 LIBERO 资产中 `libero_object` 的 BDDL 使用 `LIBERO_Floor_Manipulation`（`libero_floor_manipulation.py`，floor），`libero_goal` / `libero_spatial` 使用 `LIBERO_Tabletop_Manipulation`（table offset 0.90）；`libero_10` 的任务 map 混合 LIVING_ROOM/KITCHEN/STUDY。这是场景设计差异，不是数据损坏，也不是单位错误。混训时按“多场景”处理，不要用全局 z 阈值。
- **夹爪开度差异**：`libero_spatial` 全任务抓同一黑碗、`libero_object` 抓不同物体、`libero_goal` 含不抓取任务（开抽屉/推盘子）——是任务/物体几何差异。按 episode 最小开度中位比较，不能据此判定零点/标定不一致；若要查标定，应看空抓/全闭样本或同任务分层。
- **动作语义**：`action` 是控制器指令，不是 `state[t+1]−state[t]`；`action[6]` 在数据集里是 0/1，LIBERO eval 侧再映射到 ±1。当前训练/评测代码已按这个约定处理；新写回放/评测脚本时不要直接把 0/1 当 LIBERO 的 open/close 命令。
- **验证集 173**：不是 4-suite 分层 val；按当前 group 的 episode 级 split 只留最后 1 条 `libero_spatial` episode。训练报告里的 173 是同一个口径；如果要用 val 做模型选择，需要改成按 suite/任务分层。
- **缺失 libero_90**：当前配置/训练报告都只按 4 套，属于项目范围选择；如果目标是复现完整 LIBERO（或上游 README 的 5 套），需要补下载并重算统计/评测。
- **未覆盖项**：本次没有逐帧解码做画质/重复帧/遮挡统计，也没有成功/失败标签（数据本身没有）；`libero_90` 未检查。视频只做了容器级帧数/时长/编码对账和少量抽帧确认。

## 12. 快速复现

```bash
cd /root/workspace/GalaxeaVLA

# 1) 结构体检（纯标准库；目录命名那条会 FAIL，属预期）
python3 /root/workspace/agent-skills/dataset-analysis/dataset_sanity.py \
  data/libero/libero_10_no_noops_lerobot

# 2) 重出分析和 JSON 摘要（只写临时目录；用项目 venv，系统 python 缺 pyarrow）
.venv/bin/python tools/analyze_libero_dataset.py \
  data/libero/libero_10_no_noops_lerobot \
  data/libero/libero_goal_no_noops_lerobot \
  data/libero/libero_object_no_noops_lerobot \
  data/libero/libero_spatial_no_noops_lerobot \
  --out /tmp/g05_libero_refresh.md \
  --json /tmp/g05_libero_summary.json

# 3) 自动草稿与本报告结构不同；diff 只用于抽查关键数字是否漂移，人工归因段落不要被覆盖
diff -u docs/reports/g05-libero_dataset_analysis.md /tmp/g05_libero_refresh.md | head -80
```

- `dataset_sanity.py` 的 10/11 是命名约定差异；结构检查如果除命名外还有失败项，先修结构再分析。
- JSON 只用于喂脚本/对账，不随报告入库；正式交付只保留本 Markdown。
- 数据源位置是共享盘软链；重新取数用上游 README 的 `hf download OpenGalaxea/G05-LIBERO-Dataset --repo-type dataset --local-dir ./G05-LIBERO-Dataset`，不要覆盖本地已校验的目录名。
