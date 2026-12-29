# Delta Spec: G0.5 AR LoRA-GRPO 10k + closed-loop

## Purpose
Define verifiable requirements for 10k-step G=8 LoRA-GRPO training with bounded KL, cached prompt fast path, and held-out LIBERO closed-loop comparison.

## ADDED Requirements
### Requirement: G=8 trajectory-candidate GRPO training
The system SHALL support a 10,000-step local-GPU LoRA-GRPO recipe for the G0.5 AR policy on LIBERO-Goal task9, sampling G=8 32-step action trajectory chunks per prompt, scoring each with the frozen task9 v3.3 world-model progress delta, and updating only LoRA parameters with group-relative advantages, clipped GRPO and reference KL.

#### Scenario: Full 10k run completes
- **WHEN** the 10k YAML is launched via the launcher on a local RTX 4090
- **THEN** the run records 10,000 optimizer steps (valid groups), saves `lora_adapter.pt` and periodic/best adapters, writes `train.jsonl`, `eval_fixed_prompts.json`, `summary.json`, and a valid 9-section `final_report.md`.

### Requirement: Bounded KL stability
The training entry SHALL support adaptive KL beta targeting a configured KL value, cosine LR decay, and evaluate fixed held-out validation prompts periodically to select `lora_best.pt`.

#### Scenario: KL stays bounded
- **WHEN** adaptive KL is enabled with target 0.05, lr 1e-5 and G=8
- **THEN** KL is logged each step with `kl_beta`, adaptive beta stays within configured bounds, and training completes without divergence.

### Requirement: Cached frozen-prompt fast path
The AR RL helpers SHALL build frozen prompt embeddings once per prompt and reuse them for sampling prefill and teacher-forced logprobs without changing LoRA gradient flow.

#### Scenario: Equivalence check
- **WHEN** cached G=1 teacher-forced logprobs are compared with the original path
- **THEN** max abs diff is 0; cached greedy sampling matches original batch1 greedy sampling.

### Requirement: Held-out closed-loop comparison
The repo SHALL provide a LoRA-aware policy server and closed-loop evaluation wrapper that runs LIBERO task9 with held-out init states for base and RL adapters and records per-trial success and environment steps.

#### Scenario: Base vs RL closed-loop
- **WHEN** closed-loop eval is run with `--task_id 7 --task_suite_name libero_goal --init_state_start 20 --num_trials 20`
- **THEN** both base and RL adapter runs produce `closed_loop_summary.json` with success rate, mean steps, per-trial details, and raw parallel results.
