# Tasks

## 1. 基线：锁定旧 AR 行为

- [x] 1.1 运行现有相关测试并记录基线：`.venv/bin/python -m pytest -q tests/test_qwen35_08b_backbone.py tests/test_serve_policy_dynamic_batching.py`（期望 10 passed）
- [x] 1.2 新增默认路径表征测试：默认任务配置不启用 future、`BaseSamplesBuilder` 模板不含 `<future_future>`；运行该测试确认通过

## 2. 扩展点：future 词表与模态（默认关闭）

- [x] 2.1 在 `InputPreprocessor` 增加可选 `future_config`：启用时注册 `<future_0>...<future_{C-1}>`、记录 future token range，并注册 `future` modality processor；默认不注册、不改变旧词表
- [x] 2.2 实现 `BuiltinFutureProcessor`：把 code index 映射为词表 token，标签为自身 ID，注意力为 `COT_TOKEN_INDEX`；越界/长度不符时报错
- [x] 2.3 在 `ARHelper` 增加 future token range 映射（推理生成时归入 CoT/文本位置），默认 None
- [x] 2.4 在 `tests/test_latent_future_tokens.py` 覆盖：默认不注册 future token、启用后 code→token 映射、非法 code 报错；运行该测试通过

## 3. 数据目标：缓存、模板与注入

- [x] 3.1 新增 `FutureTokenCache`（支持 `.pt`/`.npy`，按 `idx` 或 locator key 读取）和 `attach_future_tokens`，缺失/长度不符抛出明确错误
- [x] 3.2 新增 `FutureLatentSamplesBuilder(BaseSamplesBuilder)`：模板在 `<EOC>` 后、动作前插入 `<future_future>`，填充 `samples["future"]`；`eval_required_fields` 不要求 future
- [x] 3.3 在 `GalaxeaCoTProcessor` 增加 `future_token_cache_path`/`future_num_tokens` 可选参数，在 `_process_tensors` 注入缓存；默认无行为变化
- [x] 3.4 新增测试覆盖缓存读取/缺失/长度错误、builder 模板与字段、默认不加载缓存；运行测试通过

## 4. 训练接线：future CE 与 accuracy

- [x] 4.1 扩展 `ARHelper.cal_ce_loss`：有 future token 时按 `L_non_future + future_ce_weight * L_future` 计算，记录 future accuracy，CoT 精度排除 future；无 future 时保持旧均值
- [x] 4.2 扩展 `G05Model` / `G05ModelQwen35` 返回 `future_accuracy`，`G05Policy.forward_train` 读取并推入 `TrainAccuracyAccumulator`；`finetune.py` 记录 `train/future_accuracy`
- [x] 4.3 在 `G05Policy.__init__` 同步 `future.enabled`、future range、future CE 权重，并校验启用时词表存在
- [x] 4.4 新增测试用小型 fake VLM 验证有/无 future 的 CE 公式、future accuracy 与默认等价；运行测试通过

## 5. 推理接线：先未来、后动作

- [x] 5.1 在 `ARHelper.infer`/`_sample` 增加可选 `allowed_token_ids` 掩码，默认 None 时行为不变
- [x] 5.2 在 `G05Policy` 增加 `predict_future`/`generate_future`：固定生成 K 个 future token，仅允许 future 范围，保留 CoT 生成 ID，写入 `InferenceState.future_ids`
- [x] 5.3 在 `forward_inference` 中按 CoT → future → action 顺序调用；`decode_ar` 解码前按 token ID 剔除 future token
- [x] 5.4 新增测试覆盖 allowed-token 采样、K 固定、future token 剔除、开关关闭时跳过 future 阶段；运行测试通过

## 6. 离线目标工具与配置

- [x] 6.1 新增 `src/g05/future/`：`FutureLatentTokenizer`（resampler + VQ，latent `[N,L,D]` → `[N,K]` code index）与最小 teacher latent 契约
- [x] 6.2 新增 `scripts/train_future_tokenizer.py` 与 `scripts/precompute_future_tokens.py`：从 latent 文件训练/编码 code cache，输出可被 `FutureTokenCache` 读取的 `.pt`
- [x] 6.3 新增 `configs/model/g05.yaml` 默认关闭的 `future` 段与 `configs/task/libero_g05_ar_lft_bs8_8bit_4090.yaml`（启用 future、LFT builder、缓存 env 路径）
- [x] 6.4 新增测试覆盖 tokenizer 输出形状/有限损失、配置解析与默认关闭；运行测试通过

## 7. 集成回归与文档

- [x] 7.1 运行 `tests/test_latent_future_tokens.py` 与既有 10 个测试，确认无回归
- [x] 7.2 运行 OpenSpec 校验：`npx --yes @fission-ai/openspec@latest validate add-latent-future-tokens --strict`，并运行 `check_change.py --stage verify`
- [x] 7.3 在任务配置/README 注释中记录离线缓存生成命令、开关、回滚方式；确认文档命令可复制运行
- [x] 7.4 检查 `git diff` 无未预期文件/大段重写，确认 future 关闭时默认路径无变化

## Workflow follow-up

- 全部任务勾选、OpenSpec 校验与回归通过、用户接受后再归档 change。
- 归档后验证 `openspec/specs/g05-latent-future-tokens/spec.md` 已生成。
