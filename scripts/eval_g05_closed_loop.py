#!/usr/bin/env python3
"""Run held-out LIBERO closed-loop evaluation for a G0.5 AR base/LoRA policy.

Starts the LoRA-aware policy WebSocket server, then calls the existing
experiments/libero/eval_libero_parallel.py protocol (10-step chunks, 10 warmup
steps, libero_goal max 300 env steps) with an initial-state offset so RL
training init states are never used for evaluation.
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]


def wait_port(host: str, port: int, proc: subprocess.Popen, timeout_s: float = 300.0) -> None:
    end = time.time() + timeout_s
    while time.time() < end:
        if proc.poll() is not None:
            raise RuntimeError(f"policy server exited early with code {proc.returncode}")
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(1.0)
            if s.connect_ex((host, port)) == 0:
                return
        time.sleep(0.5)
    raise TimeoutError(f"policy server did not listen on {host}:{port} within {timeout_s}s")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--task_config", default="")
    ap.add_argument("--adapter", default="")
    ap.add_argument("--label", default="policy")
    ap.add_argument("--task-suite", default="libero_goal")
    ap.add_argument("--task-id", type=int, default=7)
    ap.add_argument("--init-state-start", type=int, default=20)
    ap.add_argument("--num-trials", type=int, default=20)
    ap.add_argument("--num-parallel", type=int, default=8)
    ap.add_argument("--num-steps-wait", type=int, default=10)
    ap.add_argument("--action-steps", type=int, default=10)
    ap.add_argument("--max-batch-size", type=int, default=8)
    ap.add_argument("--max-wait-ms", type=float, default=100.0)
    ap.add_argument("--port", type=int, default=8780)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    host = "127.0.0.1"
    server_log = out_dir / "server.log"
    eval_log = out_dir / "eval_client.log"

    server_cmd = [
        sys.executable, str(ROOT / "scripts/serve_g05_lora_policy.py"),
        "--checkpoint", args.checkpoint,
        "--host", host, "--port", str(args.port),
        "--action_steps", str(args.action_steps),
        "--max_batch_size", str(args.max_batch_size),
        "--max_wait_ms", str(args.max_wait_ms),
    ]
    if args.task_config:
        server_cmd += ["--task_config", args.task_config]
    if args.adapter:
        server_cmd += ["--adapter", args.adapter]

    env = os.environ.copy()
    # Ensure subprocesses use the same project env / LIBERO config.
    env.setdefault("PYTHONPATH", str(ROOT))
    env.setdefault("LIBERO_CONFIG_PATH", "/root/.libero")
    print(f"[closed-loop] starting server: {' '.join(server_cmd)}", flush=True)
    with open(server_log, "w") as sf:
        server = subprocess.Popen(server_cmd, cwd=str(ROOT), stdout=sf, stderr=subprocess.STDOUT, env=env)
    summary_path = None
    t0 = time.time()
    try:
        wait_port(host, args.port, server)
        print(f"[closed-loop] server ready in {time.time()-t0:.1f}s", flush=True)
        client_cmd = [
            sys.executable, str(ROOT / "experiments/libero/eval_libero_parallel.py"),
            "--server_uri", f"ws://{host}:{args.port}",
            "--task_suite_name", args.task_suite,
            "--task_id", str(args.task_id),
            "--init_state_start", str(args.init_state_start),
            "--num_trials_per_task", str(args.num_trials),
            "--num_parallel", str(args.num_parallel),
            "--num_steps_wait", str(args.num_steps_wait),
            "--embodiment_type", "libero",
            "--output_dir", str(out_dir),
        ]
        if args.seed is not None:
            client_cmd += ["--seed", str(args.seed)]
        with open(eval_log, "w") as ef:
            rc = subprocess.call(client_cmd, cwd=str(ROOT), stdout=ef, stderr=subprocess.STDOUT, env=env)
        if rc != 0:
            raise RuntimeError(f"eval client failed rc={rc}; logs: {eval_log} / {server_log}")
        summary_path = out_dir / f"{args.task_suite}_parallel_results.json"
        if not summary_path.is_file():
            raise FileNotFoundError(summary_path)
        res = json.loads(summary_path.read_text())
        task = res.get("tasks", [{}])[0] if res.get("tasks") else {}
        trials = task.get("trials", [])
        succ_trials = [t for t in trials if t.get("success")]
        out = {
            "label": args.label,
            "checkpoint": args.checkpoint,
            "task_config": args.task_config or None,
            "adapter": args.adapter or None,
            "task_suite": args.task_suite,
            "task_id": args.task_id,
            "task_description": task.get("task_description"),
            "init_state_start": args.init_state_start,
            "num_trials": args.num_trials,
            "num_parallel": args.num_parallel,
            "num_steps_wait": args.num_steps_wait,
            "action_steps": args.action_steps,
            "successes": res.get("total_successes"),
            "episodes": res.get("total_episodes"),
            "success_rate": res.get("success_rate"),
            "infer_calls": res.get("total_infer_calls"),
            "mean_steps_all": round(sum(t.get("steps", 0) for t in trials) / max(1, len(trials)), 2) if trials else None,
            "mean_steps_success": round(sum(t.get("steps", 0) for t in succ_trials) / max(1, len(succ_trials)), 2) if succ_trials else None,
            "trials": trials,
            "elapsed_sec": round(time.time() - t0, 1),
            "started_at": res.get("started_at"),
            "finished_at": res.get("finished_at"),
            "raw_summary": str(summary_path),
        }
        (out_dir / "closed_loop_summary.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
        print(json.dumps(out, indent=2, ensure_ascii=False), flush=True)
    finally:
        if server.poll() is None:
            server.terminate()
            try:
                server.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server.kill()


if __name__ == "__main__":
    main()
