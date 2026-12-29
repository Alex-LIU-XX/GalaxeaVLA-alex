# LFT（Latent Future Tokens）代码接入说明

> 目标：在 G05 AR-only 路径中提供可选的 future-latent token 模态。启用后，模型在动作 token 前预测 K 个 `<future_i>` token，并与动作 token 共享 next-token CE；默认关闭，旧 AR 词表/模板/损失/推理路径不变。
>
> 范围：本仓库只实现 G05 侧的 **future token 消费/训练/推理** 与离线 latent→code 工具。V-JEPA encoder/predictor、DROID pretraining、VJEPA 权重不在本仓库内；teacher 必须在外部产生 future latents（形状 `[N, L, D]`）。

## 1. 开关与配置

默认 `configs/model/g05.yaml`：

```yaml
model:
  model_arch:
    future:
      enabled: false          # 默认关闭
      num_tokens: 8           # K
      codebook_size: 1024     # C，对应 <future_0>...<future_{C-1}>
      token_prefix: "<future_"
      ce_weight: 1.0          # L_non_future + ce_weight * L_future
      do_sample: false        # future 阶段采样；默认 greedy
```

LFT 任务入口：`configs/task/libero_g05_ar_lft_bs8_8bit_4090.yaml`

```yaml
model:
  model_arch:
    future:
      enabled: true
  processor:
    future_token_cache_path: ${oc.env:G05_FUTURE_TOKEN_CACHE,null}
    future_num_tokens: 8
    samples_builder:
      _target_: g05.data_processor.processor.samples_builder.FutureLatentSamplesBuilder
      _partial_: true
      _recursive_: false
```

训练前需要设置 `G05_FUTURE_TOKEN_CACHE`，或让样本直接提供 `future_tokens`（1D code index）。

## 2. 数据流

```text
teacher future latents [N,L,D]
        │  scripts/train_future_tokenizer.py
        ▼
FutureLatentTokenizer (resampler + VQ)
        │  scripts/precompute_future_tokens.py
        ▼
future_tokens.pt  [N,K] code indices (0..C-1)
        │  FutureTokenCache (by sample idx)
        ▼
GalaxeaCoTProcessor 注入 data["future_tokens"]
        │  FutureLatentSamplesBuilder
        ▼
<chat_user_prefix>...<EOV><EOC><future_future><action_action>|<eos>
        │  InputPreprocessor.BuiltinFutureProcessor: code → <future_i>
        ▼
VLM 序列：... <future_0>...<future_K-1> <action tokens> ...
        │  ARHelper: L_non_future + ce_weight * L_future
        ▼
G05Policy：训练 CE / 推理先生成 K 个 future token，再生成动作
```

### 离线命令

```bash
# 1) 训练 latent → code tokenizer（输入 teacher latents [N,L,D]）
.venv/bin/python scripts/train_future_tokenizer.py \
  --latents data/lft/libero_future_latents.pt \
  --output checkpoints/future_tokenizer.pt \
  --num-tokens 8 --codebook-size 1024

# 2) 把 latents 编码成 code-index 缓存 [N,K]
.venv/bin/python scripts/precompute_future_tokens.py \
  --latents data/lft/libero_future_latents.pt \
  --tokenizer checkpoints/future_tokenizer.pt \
  --output data/lft/libero_future_tokens.pt

# 3) 启动 LFT 训练
export G05_FUTURE_TOKEN_CACHE=data/lft/libero_future_tokens.pt
# 按既有 finetune 入口使用 task=libero_g05_ar_lft_bs8_8bit_4090
```

> `FutureTokenCache` 也支持 dict 形式（按 `idx`、`str(idx)` 或 `dataset_locator` 取行）；`.pt` 文本张量按全局 `idx` 取行。缺失行或行长度不等于 `K` 会直接报错。

## 3. 推理行为

`G05Policy.forward_inference` 顺序变为：`prefill → 可选 CoT → future(K) → action`。

- future 阶段只允许 `<future_0>...<future_{C-1}>`，因此不会采样到文本/EOS/动作 token。
- `state.future_ids` 保存 K 个 future token；`state.generated_ids` 保留 CoT+future 的完整前缀，供动作阶段构造全序列。
- `InputPreprocessor.decode_ar` 在动作字符串解码前按 token ID 剔除 future token，动作解码逻辑不变。
- `future.enabled=false` 时不运行 future 阶段，行为与旧版本一致。

## 4. 训练行为与指标

- `ARHelper.cal_ce_loss`：无 future token 时保持旧 `token_loss.mean()`；有 future 时按
  `L_non_future + future.ce_weight * L_future` 计算。
- `future_accuracy` 单独统计，不混入 `cot_accuracy`；训练日志增加 `train/future_accuracy`、teacher-forcing 日志增加 `teacher_forcing/ar_future_acc`（仅在启用 future 时）。
- `FutureLatentSamplesBuilder.required_fields=("future_tokens",)`；eval 侧 `eval_required_fields=()`，因为推理不需要 teacher codes。

## 5. 测试

CPU 契约测试：

```bash
.venv/bin/python -m pytest -q tests/test_latent_future_tokens.py
.venv/bin/python -m pytest -q tests/test_qwen35_08b_backbone.py tests/test_serve_policy_dynamic_batching.py
```

本地 GPU 冒烟测试：使用 LFT 配置在 4090 上构建随机权重/真实 checkpoint 的策略，跑一次 `forward_train`（含 future token labels）和 `prefill → generate_future → generate_action`，检查 loss 有限、future ids 数量为 K、动作输出形状正确。结果见交付报告。

## 6. 回滚与限制

- 回滚：设置 `model.model_arch.future.enabled=false` 并切回默认 `BaseSamplesBuilder`；进程不需要 future cache。新增文件/配置可单独 revert。
- 限制：本仓库不含 V-JEPA 权重/teacher，不能直接生成 latents；`FutureLatentTokenizer` 只消费已提取的 latents。future token 是否真正改善动作（H1–H3）仍需 2 周探针验证。
- 兼容：`future.enabled=false` 时词表不注册 `<future_i>`、AR 模板/损失/推理顺序不变；现有 AR-only checkpoint 可直接使用。
