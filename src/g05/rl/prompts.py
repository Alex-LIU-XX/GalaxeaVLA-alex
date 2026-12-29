"""Collect deterministic LIBERO-Goal task9 prompt observations for GRPO smoke tests."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from scipy.spatial.transform import Rotation


def _state8(obs: Dict[str, Any]) -> np.ndarray:
    from experiments.libero.libero_eval_utils import quat2axisangle

    return np.concatenate(
        [
            np.asarray(obs["robot0_eef_pos"], dtype=np.float32),
            quat2axisangle(obs["robot0_eef_quat"]),
            np.asarray(obs["robot0_gripper_qpos"], dtype=np.float32)[:2],
        ]
    ).astype(np.float32)


def state7_from_state8(s8: np.ndarray) -> np.ndarray:
    s8 = np.asarray(s8, dtype=np.float32)
    out = np.empty(7, dtype=np.float32)
    out[:3] = s8[:3]
    out[3:6] = Rotation.from_rotvec(s8[3:6]).as_euler("xyz")
    out[6] = float(np.clip(1.0 - (s8[6] - s8[7]) / 0.08, 0.0, 1.0))
    return out


def collect_task9_prompts(
    *,
    task_index: int = 7,
    init_state_index: int = 0,
    prompt_steps: List[int] | None = None,
    num_steps_wait: int = 10,
    seed: int = 7,
    demo_actions_path: str = "/root/workspace/vla-wm/data/task9_demo_actions.npz",
    demo_key: str = "ep383_a",
) -> List[Dict[str, Any]]:
    """Replay task9 demo actions from an official init state and snapshot raw observations.

    Prompt states use the real LIBERO simulator observations (agentview + wrist camera,
    right_ee_pose / right_gripper). Returns a list of dicts with raw_obs for G0.5,
    exterior RGB uint8 frame + state7 for vla-wm task9 WM, and gripper hold command.
    """
    from experiments.libero.libero_eval_utils import (
        LIBERO_DUMMY_ACTION,
        LiberoGripperCommandState,
        build_libero_raw_obs,
        ensure_libero_config,
    )

    prompt_steps = sorted(int(s) for s in (prompt_steps or [10, 25, 40, 55]))
    ensure_libero_config()
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    import pathlib

    suite = benchmark.get_benchmark_dict()["libero_goal"]()
    task = suite.get_task(int(task_index))
    bddl = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    env = OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=256, camera_widths=256)
    env.seed(int(seed))
    obs = env.reset()
    obs = env.set_init_state(suite.get_task_init_states(int(task_index))[int(init_state_index)].copy())
    for _ in range(int(num_steps_wait)):
        obs, _, _, _ = env.step(LIBERO_DUMMY_ACTION)

    demo = np.load(demo_actions_path)
    actions = demo[demo_key].astype(np.float32).copy()
    actions[:, 6] = 1.0 - 2.0 * actions[:, 6]  # dataset gripper 0/1 -> simulator ±1
    want = set(prompt_steps)
    prompts: List[Dict[str, Any]] = []

    def snapshot(step: int):
        raw_obs, _ = build_libero_raw_obs(
            obs=obs, task_description=task.language, embodiment_type="libero"
        )
        frame = np.asarray(raw_obs["images"]["image"]).transpose(1, 2, 0).copy()
        s8 = _state8(obs)
        hold = LiberoGripperCommandState.from_obs(obs).current_command
        prompts.append(
            {
                "prompt_id": len(prompts),
                "step": int(step),
                "task": task.language,
                "raw_obs": raw_obs,
                "frame_exterior": frame,
                "state8": s8,
                "state7": state7_from_state8(s8),
                "gripper_hold_cmd": float(hold),
            }
        )

    total_steps = len(actions)
    if 0 in want:
        snapshot(0)
    for i in range(total_steps):
        obs, _, done, _ = env.step(actions[i].tolist())
        if (i + 1) in want:
            snapshot(i + 1)
        if done and max(prompt_steps) <= i + 1:
            break
    env.close()
    if len(prompts) != len(prompt_steps):
        raise RuntimeError(
            f"collected {len(prompts)} prompts for requested steps {prompt_steps} "
            f"(task={task.language}, len(demo)={total_steps})"
        )
    return prompts

def collect_task9_prompt_set(
    *,
    task_index: int = 7,
    init_state_indices: List[int],
    demo_keys: Optional[List[str]] = None,
    prompt_steps: List[int] | None = None,
    num_steps_wait: int = 10,
    seed: int = 7,
    demo_actions_path: str = "/root/workspace/vla-wm/data/task9_demo_actions.npz",
) -> List[Dict[str, Any]]:
    """Collect prompts from multiple official init states / demo episodes.

    Each init state contributes len(prompt_steps) snapshots; prompt_id is
    reassigned sequentially across the combined set.  demo_keys defaults to
    ep{383+i}_a which matches the official LIBERO-Goal task9 demo order.
    """
    inits = [int(x) for x in init_state_indices]
    if demo_keys is None:
        demo_keys = [f"ep{383 + i}_a" for i in inits]
    if len(demo_keys) != len(inits):
        raise ValueError(f"demo_keys len {len(demo_keys)} != init_state_indices len {len(inits)}")
    combined: List[Dict[str, Any]] = []
    for init_idx, demo_key in zip(inits, demo_keys):
        part = collect_task9_prompts(
            task_index=int(task_index),
            init_state_index=int(init_idx),
            prompt_steps=prompt_steps,
            num_steps_wait=int(num_steps_wait),
            seed=int(seed),
            demo_actions_path=demo_actions_path,
            demo_key=str(demo_key),
        )
        for p in part:
            q = dict(p)
            q["prompt_id"] = len(combined)
            q["init_state_index"] = int(init_idx)
            q["demo_key"] = str(demo_key)
            combined.append(q)
    return combined
