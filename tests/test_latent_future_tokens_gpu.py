"""GPU smoke test for LFT training/inference wiring.

Run explicitly on a CUDA machine:
    .venv/bin/python -m pytest -q -m gpu tests/test_latent_future_tokens_gpu.py

Uses random policy weights (no V-JEPA teacher) so it checks the G05-side
contract: future labels enter AR CE, future accuracy is reported, and
prefill -> generate_future -> generate_action consumes exactly K future tokens.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from hydra.utils import instantiate

from g05.data_processor.processor.samples_builder import FutureLatentSamplesBuilder
from g05.utils.config.config_resolvers import register_default_resolvers

pytestmark = pytest.mark.gpu

PROJECT_ROOT = Path(__file__).resolve().parent.parent
register_default_resolvers()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_lft_gpu_train_and_future_then_action():
    GlobalHydra.instance().clear()
    with initialize_config_dir(
        config_dir=str(PROJECT_ROOT / "configs"), version_base="1.3"
    ):
        cfg = compose(
            config_name="train",
            overrides=[
                "task=libero_g05_ar_lft_bs8_8bit_4090",
                "model.pretrained_ckpt=null",
                "model.model_arch.pretrained_model_path=null",
                "model.model_arch.future.codebook_size=16",
                "model.model_arch.future.num_tokens=4",
                "model.processor.future_num_tokens=4",
            ],
        )

    device = torch.device("cuda")
    policy = instantiate(cfg.model.model_arch).to(device)
    policy.action_tokenizer.to(device)
    assert policy.predict_future is True
    assert policy.future_num_tokens == 4
    assert policy.processor.future_token_range is not None

    builder = FutureLatentSamplesBuilder(
        num_input_images=policy.num_input_images,
        image_sizes={
            "image": (224, 224),
            "wrist_image": (224, 224),
        },
    )
    horizon = int(cfg.model.model_arch.horizon_steps)
    action_dim = int(cfg.model.model_arch.action_dim)
    sample = {
        "template": builder.template,
        "command": "pick up the red block",
        "future": [0, 1, 2, 3],
        "proprio": {
            "value": torch.randn(1, action_dim),
            "proprio_dim_is_pad": torch.zeros(action_dim, dtype=torch.bool),
        },
        "action": {
            "value": torch.randn(horizon, action_dim),
            "action_dim_is_pad": torch.zeros(action_dim, dtype=torch.bool),
            "action_op_mask": torch.ones(1, action_dim, dtype=torch.bool),
        },
        "embodiment": "libero",
    }
    for i in range(policy.num_input_images):
        sample[f"image{i}"] = (224, 224)
    samples = [sample]
    pixel_values = torch.randn(
        1, policy.num_input_images, 3, 224, 224, device=device
    )
    actions = torch.randn(1, horizon, action_dim, device=device)
    action_is_pad = torch.zeros(1, horizon, dtype=torch.bool, device=device)
    action_dim_is_pad = torch.zeros(1, action_dim, dtype=torch.bool, device=device)

    policy.train()
    input_ids, labels, attention_mask, split_index = policy.processor.encode_train(
        samples, device=device, training=True
    )
    lo, hi = policy.processor.future_token_range
    future_label_count = int(((labels >= lo) & (labels < hi)).sum().item())
    assert future_label_count == 4
    assert int((attention_mask == 5).sum().item()) >= 4
    assert split_index < input_ids.shape[1]

    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss, loss_dict = policy.forward_train(
            samples, pixel_values, actions, action_is_pad, action_dim_is_pad
        )
    assert torch.isfinite(loss)
    assert "ce_loss" in loss_dict
    acc = policy.flush_train_accuracy()
    assert "future" in acc
    assert "action_token" in acc
    assert 0.0 <= acc["future"] <= 1.0

    policy.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        state = policy.prefill(samples, pixel_values)
        state = policy.generate_future(state)
        assert state.future_ids is not None
        assert state.future_ids.shape == (1, 4)
        lo, hi = policy.processor.future_token_range
        assert int(state.future_ids.min()) >= lo
        assert int(state.future_ids.max()) < hi
        # Keep the random-model action decode bounded; the real decoder path is
        # still exercised and future ids are stripped before parsing.
        policy._get_action_generation_max_new_tokens = lambda: 8
        result = policy.generate_action(state, samples)
    assert result["action"].shape == (1, horizon, action_dim)
    assert state.future_ids.shape == (1, 4)
