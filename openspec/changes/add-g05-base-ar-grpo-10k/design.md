# Design: G0.5 base LoRA-GRPO + GPU optimization

## Training & Action-Space Contract
- Base checkpoint `/mnt/shared/models/G05/g05-base/checkpoints/model_state_dict.pt`; AR-only LIBERO layout (action_dim=27, proprio_dim=27, obs_size=1, predict_cot=false, b1k_27dim grouped padding).
- Base pretrained AR emits left_control+right_control (36–39 tokens) though LIBERO uses only right_control (right_ee_pose, gripper held). Grammar forces `<right_control_0>` + 8 codes + `<right_control_1>` + 8 codes = 18 tokens; marker positions are fixed and excluded from GRPO loss_mask; code logits restricted to 4096 action codebook tokens.
- Constrained sampling returns full_ids with delimiter `|` for decode_ar; constrained teacher forcing computes code-token logprobs under same masked distribution (markers logp=0, loss_mask=False), old/current/ref all same path (ratio=1 single update).
- `G05Policy.generate_action` applies the same greedy grammar when task config sets `model.model_arch.ar.constrain_action_keys`; closed-loop server loads identical task config.

## Performance Contract
- `model_weights_to_bf16: true` casts base weights to bf16 then `apply_fp32_params` keeps norms/proprio etc fp32; LoRA A/B created in base param dtype (bf16 adapter ~40MB).
- `cache_prompt_embeds` caches frozen vision/text/proprio prompt embeddings once; `prefill_group_cached` runs batch=G VLM prefill (not repeat_batch KV; repeat_batch negative result); `teacher_forced_logprobs_cached` concatenates cached prompt embeddings with action embeddings.
- `disable_vlm_checkpointing` saves recompute; `gc_freeze` reduces jitter; `reuse_current_as_old` exact for single on-policy update.
- Trainer stage timers + `GRPO_PROFILE=1` trace; GPU utilization sampled externally with nvidia-smi 0.2s in exact steady window; baseline/optimized comparisons in optimization report.

## Compatibility & Rollback
- Non-base configs unaffected: no task config constrain keys means original ARHelper serving path; no `optimization.*` means false defaults; `model_weights_to_bf16` remains false in `configs/model/g05.yaml` and AR20k task config.
- Rollback base recipe: remove `constrain_action_keys` from task YAML and RL YAML, set `model_weights_to_bf16: false` → returns fp32/unconstrained behavior; grammar/cache code stays backward compatible.

## Risks & Trade-offs
- Constraint assumes LIBERO only right_control; other embodiments with multi-part active actions need dynamic active keys or disable.
- bf16 persistent weights are L1 precision change; verified finite training/closed-loop smoke but not bitwise equal to fp32 base.
- Sequential 17-token decode at batch8 remains launch/small-batch bound; mean util rises only modestly (P90 +9.8pp); cross-prompt batching/compile/CUDA graphs recorded as future work.
- Fixed WM reward can diverge from closed-loop success; held-out init-state closed-loop test is the arbiter.

## Non-Goals
- No multi-GPU, multi-seed, full LIBERO 2,000-episode eval, or non-task9 cross-task generalization.
- No modification to default SFT/serving behavior; no reward model retraining; no pixel decoder.

## Extension Points & Inherited Abstractions
- Reuses existing `G05PolicyQwen35` / `InputPreprocessor` / `ARHelper` / `SparseKVCache` by opt-in config keys (`model.model_arch.ar.constrain_action_keys`, `sampling.constrain_action_keys`) without modifying default class behavior.
- Reuses existing RL helpers in `g05.rl.ar_policy`, `g05.rl.lora`, `g05.rl.grpo`, `g05.rl.prompts`, `g05.rl.wm_reward`; adds `build_action_grammar`, cached-embedding prefill/TF and grammar sampling as additive functions.
- Reuses existing `experiments/libero/eval_libero_parallel.py` and `scripts.serve_policy_batched` via new `--init_state_start`/`--task_config` plumbing and new `scripts/serve_g05_lora_policy.py` / `scripts/eval_g05_closed_loop.py` wrappers.
