#!/usr/bin/env python3
"""Serve a G0.5 AR policy (optionally with a trained LoRA adapter) over WebSocket.

Reuses scripts.serve_policy.handler/serve so closed-loop eval protocol is
identical to standard serving (build_obs_dict, PolicyInferencer, chunk cache).
"""
from __future__ import annotations

import argparse
import asyncio
import logging
import sys
import time
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from g05.rl.ar_policy import load_policy_and_processor  # noqa: E402
from g05.rl.lora import inject_lora, load_lora  # noqa: E402
from scripts.serve_policy_batched import serve  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--task_config", default="", help="optional task yaml (needed for g05-base AR-only override)")
    ap.add_argument("--adapter", default="", help="optional lora_adapter.pt / lora_best.pt")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8780)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--action_steps", type=int, default=10)
    ap.add_argument("--max_batch_size", type=int, default=8)
    ap.add_argument("--max_wait_ms", type=float, default=100.0)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    t0 = time.time()
    policy, processor, cfg = load_policy_and_processor(
        args.checkpoint, task_config=args.task_config, device=args.device
    )
    if args.adapter:
        payload = torch.load(args.adapter, map_location="cpu", weights_only=False)
        meta = payload.get("metadata", {}) or {}
        state = payload.get("lora_state_dict", {})
        targets = list(meta.get("targets") or [
            "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj",
            "down_proj", "out_proj", "in_proj_qkv", "in_proj_z", "in_proj_b",
            "in_proj_a", "output_proj",
        ])
        # Infer rank/alpha from saved metadata or state shapes.
        rank = int(meta.get("rank", 16))
        if "rank" not in meta:
            for k, v in state.items():
                if k.endswith(".lora_A") and isinstance(v, torch.Tensor):
                    rank = int(v.shape[0]); break
        alpha = float(meta.get("alpha", float(2 * rank)))
        adapters = inject_lora(
            policy.model.vlm, targets, rank=rank, alpha=alpha, dropout=0.0,
            include_output_proj=("output_proj" in targets),
        )
        info = load_lora(args.adapter, adapters, strict=True)
        print(
            f"[lora-server] loaded adapter {args.adapter}: modules={len(adapters)} "
            f"rank={rank} alpha={alpha} meta={info.get('metadata', {})}",
            flush=True,
        )
    else:
        print("[lora-server] no adapter: serving base policy", flush=True)
    policy.eval()
    print(
        f"[lora-server] policy ready in {time.time()-t0:.1f}s -> ws://{args.host}:{args.port} "
        f"(action_steps={args.action_steps})",
        flush=True,
    )
    asyncio.run(
        serve(
            policy, processor, args.host, args.port,
            device=args.device, action_steps=args.action_steps,
            max_batch_size=args.max_batch_size, max_wait_ms=args.max_wait_ms,
        )
    )


if __name__ == "__main__":
    main()
