from __future__ import annotations

from pathlib import Path

import pytest
import torch
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra

from g05.utils.hf import normalize_hf_model_id

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _compose(task: str = "libero", overrides: tuple[str, ...] = ()):
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(PROJECT_ROOT / "configs"), version_base="1.3"):
        return compose(config_name="train", overrides=[f"task={task}", *overrides])


def test_default_g05_config_stays_2b():
    cfg = _compose()

    arch = cfg.model.model_arch
    assert arch.vlm.hidden_size == 2048
    assert arch.vlm.intermediate_size == 6144
    assert arch.vision.depth == 24
    assert arch.vision.hidden_size == 1024
    assert arch.vision.out_hidden_size == 2048
    assert arch.pretrained_model_path is None
    assert str(cfg.model.pretrained_ckpt).endswith("g05-base/checkpoints/model_state_dict.pt")


def test_08b_model_config_overrides_backbone_only():
    cfg = _compose("libero", ("model=g05_qwen35_0_8b",))
    arch = cfg.model.model_arch

    assert str(arch._target_).endswith("G05PolicyQwen35")
    assert cfg.model.pretrained_ckpt is None
    assert str(arch.pretrained_model_path).endswith("Qwen3.5-0.8B")

    # Qwen3.5-0.8B text tower
    assert arch.vlm.hidden_size == 1024
    assert arch.vlm.intermediate_size == 3584
    assert arch.vlm.num_hidden_layers == 24
    assert arch.vlm.num_attention_heads == 8
    assert arch.vlm.num_key_value_heads == 2
    assert arch.vlm.head_dim == 256

    # Qwen3.5-0.8B vision tower
    assert arch.vision.depth == 12
    assert arch.vision.hidden_size == 768
    assert arch.vision.num_heads == 12
    assert arch.vision.intermediate_size == 3072
    assert arch.vision.out_hidden_size == 1024
    assert arch.vision.patch_size == 16
    assert arch.vision.spatial_merge_size == 2

    # Action expert is intentionally unchanged.
    assert arch.action_expert.hidden_size == 1024
    assert arch.action_expert.intermediate_size == 4096
    assert arch.action_expert.num_hidden_layers == 24
    assert all(str(t) == "full_attention" for t in arch.action_expert.layer_types)

    # Shared Qwen3.5 tokenizer/processor contract.
    assert str(arch.hf_processor_class).endswith("Qwen35ProcessorWrapper")
    assert arch.base_vocab_size == 248044
    assert arch.padded_vocab_size == 248320
    assert arch.vocab_size == 248320
    assert arch.image_token_index == 248056


def test_default_and_08b_vlm_layer_types_match():
    default_arch = _compose().model.model_arch
    arch_08b = _compose("libero", ("model=g05_qwen35_0_8b",)).model.model_arch

    assert list(arch_08b.vlm.layer_types) == list(default_arch.vlm.layer_types)


def test_hf_repo_aliases_for_08b():
    assert normalize_hf_model_id("qwen/qwen3.5-0.8b") == "Qwen/Qwen3.5-0.8B"
    assert normalize_hf_model_id("Qwen/Qwen3.5-0.8B") == "Qwen/Qwen3.5-0.8B"
    assert normalize_hf_model_id("qwen/qwen3.5-0.8b-base") == "Qwen/Qwen3.5-0.8B-Base"
    assert normalize_hf_model_id("Qwen/Qwen3.5-0.8B-Base") == "Qwen/Qwen3.5-0.8B-Base"
    # Existing 2B aliases must not change.
    assert normalize_hf_model_id("qwen/qwen3.5-2b-base") == "Qwen/Qwen3.5-2B-Base"
    assert normalize_hf_model_id("qwen/qwen3.5-2b") == "Qwen/Qwen3.5-2B"


def test_08b_model_builds_on_meta_device():
    from g05.models.g05.g05_model_qwen35 import G05ModelQwen35

    cfg = _compose("libero", ("model=g05_qwen35_0_8b",))
    arch = cfg.model.model_arch
    from unittest.mock import patch

    class _DummyDistribution:
        def __init__(self, *args, **kwargs):
            pass

    # Helpers eagerly build Normal/Beta distributions; keep model tensors on meta
    # while those helper objects use the regular CPU distribution objects.
    with (
        torch.device("meta"),
        patch("torch.distributions.Normal", _DummyDistribution),
        patch("torch.distributions.Beta", _DummyDistribution),
    ):
        model = G05ModelQwen35(arch)

    assert tuple(model.vlm.input_proj.weight.shape) == (248320, 1024)
    assert len(model.vlm.layers) == 24
    assert model.vlm.layers[0].mlp.gate_proj.out_features == 3584

    assert len(model.vision_tower.blocks) == 12
    assert model.vision_tower.patch_embed.embed_dim == 768
    assert model.vision_tower.blocks[0].attn.head_dim == 64
    assert model.vision_tower.merger.linear_fc2.out_features == 1024

    assert len(model.action_expert.layers) == 24
    assert model.action_expert.input_proj.out_features == 1024


@pytest.mark.parametrize("model_name", ["g05_qwen35_0_8b", "g05_0_8b", "g05_qwen35_08b"])
def test_08b_config_aliases_resolve(model_name):
    arch = _compose("libero", (f"model={model_name}",)).model.model_arch

    assert arch.vlm.hidden_size == 1024
    assert arch.vision.depth == 12
