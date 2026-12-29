"""Contract tests for LFT (Latent Future Tokens) code path.

These tests run on CPU and use the local Qwen3.5 processor/action tokenizer
assets. They do not require a GPU, pretrained VLA weights, or a V-JEPA teacher.
"""

from __future__ import annotations

import types

import pytest
import torch
import torch.nn as nn
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import OmegaConf

from g05.data_processor.processor.samples_builder import (
    BaseSamplesBuilder,
    FutureLatentSamplesBuilder,
)
from g05.future.cache import FutureTokenCache, attach_future_tokens
from g05.future.tokenizer import FutureLatentTokenizer
from g05.models.g05.g05_policy import G05Policy
from g05.models.g05.helpers.ar_helper import ARHelper
from g05.models.g05.io.input_preprocessor import InputPreprocessor
from g05.utils.config.config_resolvers import register_default_resolvers

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
register_default_resolvers()


def _compose(task: str = "libero_g05_ar_bs8_8bit_4090", overrides: tuple[str, ...] = ()):
    GlobalHydra.instance().clear()
    with initialize_config_dir(
        config_dir=str(PROJECT_ROOT / "configs"), version_base="1.3"
    ):
        return compose(config_name="train", overrides=[f"task={task}", *overrides])


def _make_preprocessor(arch, future_config=None) -> InputPreprocessor:
    return InputPreprocessor(
        hf_processor_path=arch.hf_processor_path,
        hf_processor_class=arch.hf_processor_class,
        action_tokenizer_class=arch.action_tokenizer,
        at_config=arch.AT_CONFIG,
        model=None,
        base_vocab_size=int(arch.base_vocab_size),
        padded_vocab_size=int(arch.padded_vocab_size),
        pad_token_id=int(arch.pad_token_id),
        image_token_index=int(arch.image_token_index),
        num_image_tokens=arch.vision.num_image_tokens,
        proprio_encoder=arch.proprio_encoder,
        model_type="qwen35",
        model_cfg=arch,
        add_loc_tokens=bool(arch.get("add_loc_tokens", False)),
        future_config=future_config,
    )


def test_default_config_has_future_disabled_and_old_template():
    cfg = _compose()
    assert cfg.model.model_arch.future.enabled is False

    builder = BaseSamplesBuilder(
        num_input_images=2,
        image_sizes={"image": (224, 224), "wrist_image": (224, 224)},
    )
    assert "<future_future>" not in builder.template

    proc = _make_preprocessor(cfg.model.model_arch, cfg.model.model_arch.future)
    assert proc.future_token_range is None
    assert "<future_0>" not in proc.get_added_token_id_map()


def test_enabled_future_tokens_register_and_encode():
    cfg = _compose("libero_g05_ar_lft_bs8_8bit_4090")
    future_cfg = OmegaConf.create(
        {
            "enabled": True,
            "num_tokens": 4,
            "codebook_size": 16,
            "token_prefix": "<future_",
        }
    )
    proc = _make_preprocessor(cfg.model.model_arch, future_cfg)
    lo, hi = proc.future_token_range
    assert hi - lo == 16
    assert proc.future_num_tokens == 4

    ids, labels, attn = proc.preprocess(
        samples=[{"template": "<future_future>", "future": [0, 3, 5, 7]}],
        training=True,
    )
    expected = torch.tensor([[lo + 0, lo + 3, lo + 5, lo + 7]])
    assert torch.equal(ids, expected)
    assert torch.equal(labels, expected)
    assert torch.all(attn == 5)  # COT_TOKEN_INDEX


def test_future_token_length_and_range_errors():
    cfg = _compose("libero_g05_ar_lft_bs8_8bit_4090")
    future_cfg = OmegaConf.create(
        {
            "enabled": True,
            "num_tokens": 4,
            "codebook_size": 16,
            "token_prefix": "<future_",
        }
    )
    proc = _make_preprocessor(cfg.model.model_arch, future_cfg)

    with pytest.raises(ValueError, match="expected 4 future tokens"):
        proc.preprocess(
            samples=[{"template": "<future_future>", "future": [0, 1, 2]}],
            training=True,
        )
    with pytest.raises(ValueError, match="out of range"):
        proc.preprocess(
            samples=[{"template": "<future_future>", "future": [0, 1, 2, 16]}],
            training=True,
        )


def test_lft_template_places_future_before_action():
    builder = FutureLatentSamplesBuilder(
        num_input_images=2,
        image_sizes={"image": (224, 224), "wrist_image": (224, 224)},
    )
    assert "<future_future>" in builder.template
    assert builder.template.index("<EOC>") < builder.template.index("<future_future>")
    assert builder.template.index("<future_future>") < builder.template.index(
        "<action_action>"
    )
    assert builder.required_fields == ("future_tokens",)
    assert builder.eval_required_fields == ()

    sample = {
        "_instructions": "pick up the block",
        "_vlm_action": None,
        "proprio": torch.zeros(1, 4),
        "proprio_dim_is_pad": torch.zeros(4, dtype=torch.bool),
        "action": torch.zeros(2, 4),
        "action_dim_is_pad": torch.zeros(4, dtype=torch.bool),
    }
    built = builder.build({"future_tokens": [0, 1, 2, 3]}, dict(sample))
    assert built["future"] == [0, 1, 2, 3]


def test_future_token_cache_reads_and_validates(tmp_path):
    cache_path = tmp_path / "future_tokens.pt"
    torch.save(torch.tensor([[1, 2], [3, 4], [5, 6]]), cache_path)
    cache = FutureTokenCache(cache_path)
    assert len(cache) == 3
    data = {"idx": 1}
    attach_future_tokens(data, cache, num_tokens=2)
    assert torch.equal(data["future_tokens"], torch.tensor([3, 4]))

    with pytest.raises(KeyError, match="no row"):
        attach_future_tokens({"idx": 99}, cache, num_tokens=2)
    with pytest.raises(ValueError, match="length"):
        attach_future_tokens({"idx": 0}, cache, num_tokens=3)


def _make_ar_helper(future_range=None, future_weight=1.0):
    cfg = OmegaConf.create(
        {
            "ce_weight": 1.0,
            "vocab_size": 24,
            "text_token_end": 10,
            "loc_token_end": 16,
            "use_fused_ce": False,
            "ce_z_loss_scale": 0.0,
            "block_wise_autoregressive": False,
            "bos_blk_id": None,
            "eos_blk_id": None,
            "block_size": None,
        }
    )
    helper = ARHelper(cfg)
    helper.set_token_index_ranges(16, 20)
    if future_range is not None:
        helper.set_future_token_range(*future_range)
    helper.future_ce_weight = future_weight
    return helper


class _FakeVLM(nn.Module):
    def __init__(self, dim=4, vocab=24):
        super().__init__()
        self.lm = nn.Linear(dim, vocab, bias=False)
        self.output_proj = self.lm

    def decode(self, hidden):
        return self.lm(hidden)


class _FakeModel(nn.Module):
    def __init__(self, dim=4, vocab=24):
        super().__init__()
        self.vlm = _FakeVLM(dim, vocab)


class _FixedVLM(nn.Module):
    """Predict a fixed argmax per valid label row; used to test accuracy buckets."""

    def __init__(self, targets, dim=4, vocab=24):
        super().__init__()
        self.targets = list(targets)
        self.lm = nn.Linear(dim, vocab, bias=False)
        self.output_proj = self.lm

    def decode(self, hidden):
        vocab = self.lm.out_features
        n = hidden.shape[0]
        out = torch.full((n, vocab), -10.0, device=hidden.device)
        for i, target in enumerate(self.targets[:n]):
            out[i, int(target)] = 10.0
        return out


class _FixedModel(nn.Module):
    def __init__(self, targets):
        super().__init__()
        self.vlm = _FixedVLM(targets)


def test_ar_helper_future_ce_and_accuracy_contract():
    torch.manual_seed(0)
    helper = _make_ar_helper(future_range=(20, 24), future_weight=0.5)
    # True labels are [1, 11, 17, 21, 23]; predict future correctly but cot wrong.
    model = _FixedModel([3, 3, 17, 21, 23])
    hidden = torch.randn(1, 6, 4, requires_grad=True)
    labels = torch.tensor([[-100, 1, 11, 17, 21, 23]])

    loss, accuracy = helper.cal_ce_loss(hidden, labels, model)
    cache = helper._last_ce_cache
    shift_labels = cache["shift_labels_masked"]
    token_loss = cache["token_loss"]
    future_mask = (shift_labels >= 20) & (shift_labels < 24)
    expected = (
        token_loss[~future_mask].mean()
        + 0.5 * token_loss[future_mask].mean()
    )
    assert torch.allclose(loss, expected, atol=1e-5)
    # Future bucket is perfect; cot bucket (label 11 only) is wrong.
    assert float(cache["future_accuracy"]) == pytest.approx(1.0)
    assert float(cache["cot_accuracy"]) == pytest.approx(0.0)
    assert float(cache["action_accuracy"]) == pytest.approx(1.0)


def test_ar_helper_no_future_keeps_legacy_mean():
    torch.manual_seed(0)
    helper = _make_ar_helper()
    model = _FakeModel()
    hidden = torch.randn(1, 5, 4)
    labels = torch.tensor([[-100, 1, 11, 17, 3]])
    loss, _ = helper.cal_ce_loss(hidden, labels, model)
    cache = helper._last_ce_cache
    assert torch.allclose(loss, cache["token_loss"].mean(), atol=1e-6)


def test_ar_helper_allowed_token_sampling():
    logits = torch.tensor([[5.0, 1.0, 4.0, 3.0, 2.0]])
    token = ARHelper._sample(
        logits,
        temperature=0.0,
        allowed_token_ids=[2, 4],
    )
    # Among allowed ids {2, 4}, logit 4.0 (id 2) is the maximum.
    assert int(token.item()) == 2


def test_future_latent_tokenizer_shapes_and_loss():
    torch.manual_seed(0)
    tokenizer = FutureLatentTokenizer(
        latent_dim=8,
        hidden_dim=16,
        codebook_size=32,
        num_tokens=4,
        num_heads=2,
    )
    latents = torch.randn(2, 5, 8)
    out = tokenizer(latents)
    assert out["token_ids"].shape == (2, 4)
    assert out["recon"].shape == (2, 4, 8)
    assert torch.isfinite(out["loss"])
    assert int(out["token_ids"].min()) >= 0
    assert int(out["token_ids"].max()) < 32
    assert torch.isclose(out["code_usage"].sum(), torch.tensor(1.0))


def _make_fake_policy(generated_future):
    policy = object.__new__(G05Policy)
    policy.predict_future = True
    policy.future_num_tokens = 4
    policy.processor = types.SimpleNamespace(future_token_range=(100, 116))
    policy.future_config = OmegaConf.create({"do_sample": False})
    calls = {}

    def fake_generate_text(state, **kwargs):
        calls.update(kwargs)
        state.generated_ids = generated_future
        return state

    policy.generate_text = fake_generate_text
    return policy, calls


def test_generate_future_fixed_k_and_preserves_cot_ids():
    policy, calls = _make_fake_policy(torch.tensor([[100, 101, 102, 103]]))
    state = types.SimpleNamespace(
        generated_ids=torch.tensor([[7, 8]]),
        future_ids=None,
    )
    out = G05Policy.generate_future(policy, state)
    assert calls["max_new_tokens"] == 4
    assert calls["allowed_token_ids"] == list(range(100, 116))
    assert torch.equal(out.future_ids, torch.tensor([[100, 101, 102, 103]]))
    assert torch.equal(out.generated_ids, torch.tensor([[7, 8, 100, 101, 102, 103]]))


def test_generate_future_off_is_noop_and_wrong_k_raises():
    policy = object.__new__(G05Policy)
    policy.predict_future = False
    state = types.SimpleNamespace(generated_ids=None, future_ids=None)
    assert G05Policy.generate_future(policy, state) is state

    policy, _ = _make_fake_policy(torch.tensor([[100, 101, 102]]))
    state = types.SimpleNamespace(generated_ids=None, future_ids=None)
    with pytest.raises(RuntimeError, match="expected exactly 4"):
        G05Policy.generate_future(policy, state)


def test_decode_strips_future_token_ids():
    proc = types.SimpleNamespace(future_token_range=(100, 104))
    ids = torch.tensor([1, 100, 101, 2, 102, 3])
    stripped = InputPreprocessor._strip_future_token_ids(proc, ids)
    assert torch.equal(stripped, torch.tensor([1, 2, 3]))


def test_lft_task_config_enables_builder_and_future():
    cfg = _compose("libero_g05_ar_lft_bs8_8bit_4090")
    assert cfg.model.model_arch.future.enabled is True
    assert cfg.model.model_arch.future.num_tokens == 8
    assert cfg.model.processor.future_num_tokens == 8
    assert str(cfg.model.processor.samples_builder._target_).endswith(
        "FutureLatentSamplesBuilder"
    )
    assert cfg.model.processor.samples_builder._partial_ is True
