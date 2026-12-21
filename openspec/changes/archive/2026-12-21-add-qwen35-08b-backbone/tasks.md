# Tasks

## 1. 锁定旧行为

- [x] 1.1 新增 `tests/test_qwen35_08b_backbone.py`，先写默认 `g05` 配置（VLM 2048 / Vision 24 层）与 2B HF 别名回归断言；运行 `pytest tests/test_qwen35_08b_backbone.py -q` 验证旧行为基线
- [x] 1.2 为新配置补配置解析与 HF 0.8B 别名测试用例（先红），运行 `pytest tests/test_qwen35_08b_backbone.py -q` 记录待实现项

## 2. 新增 0.8B 配置与别名

- [x] 2.1 新增 `configs/model/g05_qwen35_0_8b.yaml`，继承 `g05` 并只覆盖 0.8B VLM/Vision 维度、`pretrained_ckpt: null` 与 `pretrained_model_path`；运行 `tools/resolve_config.py libero model=g05_qwen35_0_8b --key model.model_arch` 验证解析结果
- [x] 2.2 在 `src/g05/utils/hf.py` 注册 `Qwen/Qwen3.5-0.8B` 与 `Qwen/Qwen3.5-0.8B-Base` 别名；运行 `pytest tests/test_qwen35_08b_backbone.py -q` 验证别名与配置测试通过
- [x] 2.3 补 meta 设备下完整 0.8B `G05ModelQwen35` 结构装配测试，运行 `pytest tests/test_qwen35_08b_backbone.py -q` 验证 248320×1024 embedding、12 层 vision、24 层 action expert 形状

## 3. 文档与集成验证

- [x] 3.1 更新 `configs/QUICK_START.md` 与 `configs/QUICK_START_zh.md` 增加选择 Qwen3.5-0.8B 骨干与覆盖权重路径的说明；执行文档中的 `resolve_config` 命令确认可复制运行
- [x] 3.2 运行 `pytest -q` 验证完整测试套件通过，并记录实际命令与结果
- [x] 3.3 若 `Qwen3.5-0.8B` 权重目录可用，运行临时 smoke 脚本验证 `G05ModelQwen35.from_pretrained` 的权重加载与一次前向；不可用则标注未验证
