# Delta Spec: G0.5 base LoRA-GRPO + GPU optimization

## Purpose
Specify base-policy world-model RL training, constrained action grammar, GPU performance observability/optimization, and held-out closed-loop verification.

## ADDED Requirements
### Requirement: Base AR-only training recipe
The system SHALL train G0.5 base with LoRA on task9 world-model reward using the AR-only LIBERO layout (27D padded groups, obs_size=1, predict_cot=false, bf16 persistent weights).

#### Scenario: Base debug run
- **WHEN** the base 10k YAML runs with `--max-steps 5`
- **THEN** all prompts decode 18 action tokens (right_control residual groups), loss/KL/grad finite, adapter saves 374 state keys finite.

### Requirement: Constrained action grammar
The system SHALL restrict sampling and teacher-forced logprobs to active `right_control` group markers + action codebook tokens when `sampling.constrain_action_keys` is configured, and apply the same greedy grammar in closed-loop policy serving when `model.model_arch.ar.constrain_action_keys` is configured.

#### Scenario: Consistent serving
- **WHEN** closed-loop eval loads the base checkpoint with the bf16 constrained task config and evaluates task9
- **THEN** postprocess receives right_ee_pose from right_control tokens and absent keys are handled by hold; a 1-trial smoke run completes without shape/key errors.

### Requirement: GPU profiling and performance evidence
The trainer SHALL record per-stage timing and optionally export a profiler trace; optimization evidence SHALL compare baseline and optimized steady-state step time, GPU utilization, power, and peak memory under identical sampling windows.

#### Scenario: Optimized throughput
- **WHEN** base training runs with bf16 weights, constrained grammar, GC freeze, cached prompt embeddings and checkpointing disabled
- **THEN** steady step time is reduced from ~1.525s to ~0.82s, sampling from ~1.14s to ~0.46s, GPU P90 utilization increases by ≥5 pp, and peak memory does not exceed 16GB.

### Requirement: Held-out closed-loop comparison
The system SHALL evaluate base and RL adapters on held-out LIBERO-Goal task9 init states 20–39 using the same task config and report per-model success rate, success steps and per-trial details.

#### Scenario: Base vs RL closed-loop
- **WHEN** closed-loop comparison finishes on 20 held-out init states
- **THEN** `closed_loop_summary.json` exists for base, RL final and RL best with success/episodes, mean steps and trials array.
