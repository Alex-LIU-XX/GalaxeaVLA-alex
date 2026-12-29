# Spec Delta: g05-latent-future-tokens

## Purpose

为 G05 AR-only 策略提供可选的 Latent Future Tokens 能力：在不改变默认 AR 动作路径的前提下，把离线未来 latent 编成离散 `<future_i>` token，先预测未来 token 再预测动作 token，并让未来 token 与动作 token 共享 next-token CE。

## ADDED Requirements

### Requirement: 默认关闭时保持 AR 路径不变

系统 SHALL 在未配置或 `future.enabled=false` 时不注册 future token、不使用 future 模板占位符、不改变默认 AR 词表/模板/损失/推理顺序。

#### Scenario: 默认配置不注册未来 token

- **WHEN** 使用未启用 `future` 的默认 G05 AR 配置构建输入预处理器
- **THEN** 词表中不存在 `<future_0>` 等 future token，且默认 AR 模板不包含 future 占位符

#### Scenario: 关闭时动作生成顺序不变

- **WHEN** 使用 `future.enabled=false` 运行既有 AR-only 推理
- **THEN** 不运行未来 token 生成阶段，返回的动作与修改前一致

### Requirement: 启用后编码 K 个未来 token

系统 SHALL 在启用 future 配置并注册 `<future_0>...<future_{C-1}>` 后，把样本中的 K 个 future code index 映射为对应词表 token，并以与 CoT token 相同的方式进入训练序列。

#### Scenario: code index 映射为词表 token

- **WHEN** 输入样本的 `future_tokens` 是 `[0, 3]` 且 codebook size 为 16
- **THEN** 预处理器输出两个 future token 的 ID，分别对应 `<future_0>` 与 `<future_3>`，且它们的标签为自身 ID、注意力类型为 CoT token

#### Scenario: 启用后模板在动作前插入未来 token

- **WHEN** 使用 LFT 样本构建器生成模板并填入 K 个 future code index
- **THEN** 模板在 `<EOC>` 之后、动作占位符之前包含 `<future_future>`，样本中的 future token 数量等于 K

#### Scenario: code index 越界报错

- **WHEN** future code index 小于 0 或大于等于 codebook size
- **THEN** 预处理器抛出明确错误，不生成非法 token ID

### Requirement: future token 参与 next-token CE

系统 SHALL 在训练序列包含 future token 时，将 future token 的 next-token CE 计入总损失，并允许用单独的 future CE 权重控制其相对贡献；不包含 future token 时总损失与旧路径一致。

#### Scenario: 有 future token 时分别计算动作/文本与 future CE

- **WHEN** 一个 batch 的标签同时包含动作/文本 token 与 K 个 future token
- **THEN** 总 CE 等于非 future token 的平均 CE 加上 future 权重乘以 future token 的平均 CE

#### Scenario: 无 future token 时保持旧 CE

- **WHEN** 标签中没有任何 future token
- **THEN** 总 CE 等于所有有效 token 的平均 CE，与修改前一致

#### Scenario: future token 精度单独统计

- **WHEN** 训练前向包含 future token
- **THEN** 返回的 future token 精度等于 future token 预测正确的比例，且不混入 CoT 精度

### Requirement: 推理先采样 K 个未来 token 再生成动作

系统 SHALL 在启用 LFT 推理时，先按配置的 K 自回归采样 K 个 future token，且采样只允许 future token 词表范围；随后从更新后的状态生成动作 token，未来 token 不进入动作字符串解码。

#### Scenario: 未来 token 只从 future 范围采样

- **WHEN** 启用 LFT 推理并采样一步 future token
- **THEN** 采样结果一定落在 `<future_0>...<future_{C-1}>` 的 token ID 范围内

#### Scenario: 动作解码剔除未来 token

- **WHEN** 生成的 token 序列包含 K 个 future token 后接动作 token 与分隔符
- **THEN** 动作解码器在解析动作字符串前移除 future token，得到的动作与仅生成动作 token 时一致

#### Scenario: 未来 token 数量固定

- **WHEN** 启用 LFT 推理且 `future.num_tokens=8`
- **THEN** 未来 token 生成阶段恰好产生 8 个 token，再进入动作生成阶段

### Requirement: 离线 latent 转 code 缓存契约

系统 SHALL 提供离线 future latent 分词与缓存加载契约：分词器把形状为 `[N, L, D]` 的 latent 转为 `[N, K]` 的 code index；训练时按样本 `idx` 读取缓存并注入样本，缓存缺失或长度不等于 K 时报错。

#### Scenario: latent 转 K 个 code index

- **WHEN** 将形状为 `[2, 5, 8]` 的 latent 输入启用 `K=4` 的 future latent 分词器
- **THEN** 输出 token 形状为 `[2, 4]`、取值在 `[0, C)` 内，且训练损失为有限值

#### Scenario: 训练时加载缓存

- **WHEN** 样本 `idx=7` 且缓存第 7 行包含 K 个 code index
- **THEN** 数据处理器把该行注入 `future_tokens`，供模板与预处理器使用

#### Scenario: 缓存缺失或长度不符

- **WHEN** 样本索引不在缓存中，或缓存行长度不等于配置的 K
- **THEN** 数据处理器抛出明确错误，不静默填充或截断
