# Config Quick Start

## Hierarchy

```mermaid
graph LR
    T[train.yaml<br/>top-level entry] --> TASK["task/&lt;name&gt;.yaml<br/>select model/tokenizer/data<br/>+ override task differences"]
    TASK --> M["model/g05.yaml<br/>only model entry"]
    TASK --> TOK["tokenizer/actioncodec.yaml<br/>only action tokenizer entry"]
    TASK --> D["data/&lt;name&gt;.yaml<br/>self-contained dataset + processor + parts schema"]
```

- Entry point: `bash scripts/run/finetune.sh <n_gpu> <task>`. The task can be `libero` or `configs/task/libero.yaml`.
- Current tasks are limited to `bridge`, `droid`, `libero`, `r1lite`, `r1pro`, `r1pro_wbc`, `robotwin`, and `so100`.
- `configs/data/<task>.yaml` is the complete data entry for that task. It is no longer split into mixture and embodiment subdirectories.
- Shared `parts_meta` / `merge_spec` layouts live under `configs/data/parts_meta/` and are referenced by `action_state_merger`.

## Model Backbone Variants

- `configs/model/g05.yaml`: default Qwen3.5-2B backbone.
- `configs/model/g05_qwen35_0_8b.yaml`: Qwen3.5-0.8B backbone (VLM hidden 1024 / intermediate 3584, vision 12 layers / hidden 768 / out_hidden 1024). It inherits `g05`; the action expert, vocab, MRoPE and Qwen3.5 processor stay unchanged.

Select the 0.8B backbone with Hydra's `model` group:

```bash
python tools/resolve_config.py libero model=g05_qwen35_0_8b --key model.model_arch
bash scripts/run/finetune.sh 1 libero model=g05_qwen35_0_8b
```

The 0.8B config initializes VLM/vision from `model.model_arch.pretrained_model_path` and sets `model.pretrained_ckpt=null`. If a task config overrides `model.pretrained_ckpt` (for example `libero_ar`), null it on the command line too:

```bash
bash scripts/run/finetune.sh 1 libero_ar model=g05_qwen35_0_8b model.pretrained_ckpt=null
```

Override the weights location with `model.model_arch.pretrained_model_path=/path/to/Qwen3.5-0.8B` (or a Hugging Face repo id such as `Qwen/Qwen3.5-0.8B-Base`).

## Where To Change Things

| Goal | File | Field |
|------|------|-------|
| Learning rate / batch size / epochs | `configs/task/<task>.yaml` | `model.learning_rate` / `model.batch_size` / `model.max_epochs` |
| Pretrained weights | `configs/task/<task>.yaml` | `model.pretrained_ckpt` |
| Dataset statistics | `configs/task/<task>.yaml` | `datastatics_path` |
| Dataset paths | `configs/data/<task>.yaml` | `embodiment_datasets.*.dataset_groups.*.dataset_dirs` |
| Raw action/state fields | `configs/data/<task>.yaml` | `processors.*.shape_meta` |
| Action horizon | `configs/data/<task>.yaml` | `action_size` |
| Parts schema / merge rules | `configs/data/parts_meta/*.yaml` and task/data configs | `action_state_merger.max_*_shape_meta` / `merge_spec` |
| Action tokenizer defaults | `configs/tokenizer/actioncodec.yaml` | `vq_config` |
| Task tokenizer differences | `configs/task/<task>.yaml` | `tokenizer.vq_config` |
| Model architecture defaults | `configs/model/g05.yaml` | `model_arch` |
| Qwen3.5-0.8B backbone | `configs/model/g05_qwen35_0_8b.yaml` | `model_arch` |
| Eval frequency / output directory | `configs/train.yaml` or CLI | `eval_steps` / `exp_name` |

Temporary CLI override example:

```bash
bash scripts/run/finetune.sh 1 libero model.batch_size=8 eval_steps=200
```

## Validation After Edits

```bash
python tools/resolve_config.py libero --key model.model_arch
python tools/resolve_config.py libero --diff bridge --only-diff
python tests/show_vla_label.py --task libero
bash scripts/run/finetune.sh 1 configs/task/libero.yaml --test
```

## Add Your Own Dataset

1. Copy the closest `configs/data/<task>.yaml` and update `shape_meta`, `dataset_groups`, processor transforms, and merger.
2. Copy the closest `configs/task/<task>.yaml` and point `/data` in `defaults` to the new data file.
3. If the output action dimension changes, also update `model.model_arch.action_dim/proprio_dim` and `tokenizer.vq_config.parts_meta`.
4. Run the validation commands above for resolved config, label inspection, and smoke training.
