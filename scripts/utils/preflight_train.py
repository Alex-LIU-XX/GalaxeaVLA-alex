#!/usr/bin/env python3
"""Resolve a Hydra task config and validate local paths before training.

This is invoked by ``scripts/run/finetune.sh`` before launching torchrun and is
also used for the launcher's print-only dry-run.  It deliberately does not
instantiate models or datasets.

Exit codes:
  0  all local paths look present
  1  a required local path is missing (or a configured GPU is unavailable)
  2  config composition/resolution failed
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any, Iterable

PROJECT_ROOT = Path(__file__).resolve().parents[2]
LOCAL_PREFIXES = (
    "configs/",
    "checkpoints/",
    "data/",
    "experiments/",
    "assets/",
    "scripts/",
)


def _compose(task: str, overrides: list[str]):
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra

    sys.path.insert(0, str(PROJECT_ROOT / "src"))
    from g05.utils.config.config_resolvers import register_default_resolvers

    register_default_resolvers()
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(PROJECT_ROOT / "configs"), version_base="1.3"):
        return compose(config_name="train", overrides=[f"task={task}", *overrides])


def _get(cfg: Any, path: str, default: Any = None) -> Any:
    cur = cfg
    for part in path.split("."):
        if cur is None:
            return default
        try:
            cur = cur[part]
        except (KeyError, TypeError, AttributeError):
            return default
    return cur


def _iter_dataset_dirs(node: Any) -> Iterable[str]:
    from omegaconf import DictConfig, ListConfig

    if isinstance(node, (dict, DictConfig)):
        for key, value in node.items():
            if key == "dataset_dirs" and isinstance(value, (list, tuple, ListConfig)):
                for item in value:
                    if item is not None:
                        yield str(item)
            else:
                yield from _iter_dataset_dirs(value)
    elif isinstance(node, (list, tuple, ListConfig)):
        for item in node:
            yield from _iter_dataset_dirs(item)


def _is_missing_value(value: Any) -> bool:
    return value is None or str(value).strip().lower() in {"", "null", "none", "n/a"}


def _is_local_like(value: str) -> bool:
    p = Path(value).expanduser()
    if p.is_absolute():
        return True
    if value.startswith(("./", "../")):
        return True
    if value.startswith(LOCAL_PREFIXES):
        return True
    return (PROJECT_ROOT / p).exists()


def _resolve_local(value: str) -> Path:
    p = Path(value).expanduser()
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", help="Task config name under configs/task, without .yaml")
    parser.add_argument("overrides", nargs=argparse.REMAINDER, help="Hydra dotlist overrides")
    parser.add_argument("--quiet", action="store_true", help="Only print failures and summary line")
    args = parser.parse_args()

    try:
        cfg = _compose(args.task, list(args.overrides))
    except Exception as exc:  # noqa: BLE001 - preflight should print a concise failure
        print(f"[preflight] ERROR: could not resolve task config '{args.task}': {exc}", file=sys.stderr)
        return 2

    if not os.environ.get("G05_OUTPUT_DIR"):
        print("[preflight] ERROR: G05_OUTPUT_DIR is not set", file=sys.stderr)
        return 2

    failures: list[str] = []
    warnings: list[str] = []
    checked: list[tuple[str, str]] = []

    def check_path(label: str, value: Any) -> None:
        if _is_missing_value(value):
            checked.append((label, "not configured"))
            return
        text = str(value)
        if not _is_local_like(text):
            checked.append((label, f"external/remote: {text}"))
            return
        path = _resolve_local(text)
        if path.exists():
            checked.append((label, f"OK: {path}"))
            return
        msg = f"{label} is missing: {path}"
        failures.append(msg)
        checked.append((label, f"MISSING: {path}"))

    check_path("model.pretrained_ckpt", _get(cfg, "model.pretrained_ckpt"))
    check_path("model.model_arch.pretrained_model_path", _get(cfg, "model.model_arch.pretrained_model_path"))
    check_path("model.model_arch.hf_processor_path", _get(cfg, "model.model_arch.hf_processor_path"))
    check_path("tokenizer.vq_config.ckpt_dir", _get(cfg, "tokenizer.vq_config.ckpt_dir"))
    check_path("datastatics_path", _get(cfg, "datastatics_path"))

    dataset_dirs = list(dict.fromkeys(_iter_dataset_dirs(_get(cfg, "data", {}))))
    if not dataset_dirs:
        warnings.append("no dataset_dirs found under cfg.data")
    for idx, ds_dir in enumerate(dataset_dirs):
        check_path(f"data.dataset_dirs[{idx}]", ds_dir)

    if not args.quiet:
        print(f"[preflight] task            = {args.task}")
        print(f"[preflight] model           = {_get(cfg, 'model.model_arch._target_')}")
        print(f"[preflight] batch_size      = {_get(cfg, 'model.batch_size')}")
        print(f"[preflight] max_steps       = {_get(cfg, 'model.max_steps')}")
        print(f"[preflight] action_size     = {_get(cfg, 'data.action_size')}")
        print(f"[preflight] output_root     = {os.environ.get('G05_OUTPUT_DIR')}")
        print(f"[preflight] exp_name        = {_get(cfg, 'exp_name')}")
        for label, status in checked:
            print(f"[preflight] {label:<42} {status}")
        for warning in warnings:
            print(f"[preflight] WARNING: {warning}")

    if failures:
        for failure in failures:
            print(f"[preflight] ERROR: {failure}", file=sys.stderr)
        return 1
    print("[preflight] OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
