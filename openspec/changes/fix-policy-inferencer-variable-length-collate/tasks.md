# Tasks

## 1. 锁定旧行为并补扩展点

- [x] 1.1 在 `tests/test_serve_policy_dynamic_batching.py` 补一条等长 token 批的回归断言，验证等长批不插入额外 padding；运行 `pytest tests/test_serve_policy_dynamic_batching.py -q` 记录既有变长用例失败基线
- [x] 1.2 在 `collate_fn_pad_sequences` 增加默认关闭的 `pad_variable_length` 参数与等长/变长填充逻辑，保留默认路径；运行 `pytest tests/test_serve_policy_dynamic_batching.py -q` 验证默认路径无行为变化

## 2. 接线与验证

- [x] 2.1 在 `PolicyInferencer._collate` 开启 `pad_variable_length=True`，运行 `pytest tests/test_serve_policy_dynamic_batching.py -q` 验证变长批 `infer` 与 `infer_one` 逐元素一致
- [x] 2.2 更新函数 docstring 与变更说明，运行 `pytest -q` 验证完整测试套件通过
