#!/usr/bin/env python3
"""Generate the fixed train-infra final report after a training run.

The launcher invokes this for success, failure and interruption.  It:
  * loads the effective config snapshot / archive;
  * optionally runs open-loop evaluation on the final checkpoint;
  * writes a 9-section Markdown report following the train-infra template;
  * updates the docs report index (when report_dir is docs/reports).

This module intentionally uses only the standard library plus PyYAML so it can
still write a failure report when the training environment is partially broken.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ANSI_RE = re.compile(r"\x1b\[[0-9;]*[mK]")
ISO_DATE = re.compile(r"_(\d{4}-\d{2}-\d{2})(?:-\d{2})?\.md$")


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def _read_text(path: Path | str, default: str = "") -> str:
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return default


def _read_json(path: Path | str, default: Any = None) -> Any:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default


def _read_yaml(path: Path | str, default: Any = None) -> Any:
    try:
        import yaml

        return yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001 - only used as a fallback display artifact
        return default


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _get(obj: Any, path: str, default: Any = None) -> Any:
    cur = obj
    for part in path.split("."):
        if cur is None:
            return default
        if isinstance(cur, dict):
            if part not in cur:
                return default
            cur = cur[part]
        else:
            try:
                cur = cur[part]
            except (KeyError, TypeError, AttributeError, IndexError):
                return default
    return cur


def _as_int(value: Any, default: int | None = None) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _as_float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _fmt_float(value: Any, digits: int = 6) -> str:
    number = _as_float(value)
    if number is None:
        return "N/A"
    return f"{number:.{digits}f}"


def _fmt_bytes(value: int | None) -> str:
    if value is None:
        return "N/A"
    size = float(value)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if size < 1024 or unit == "TiB":
            return f"{size:.2f} {unit}"
        size /= 1024
    return f"{size:.2f} TiB"


def _fmt_duration(start: str | None, end: str | None) -> str:
    try:
        start_dt = datetime.fromisoformat(start) if start else None
        end_dt = datetime.fromisoformat(end) if end else None
        if start_dt and end_dt:
            seconds = max(0, int((end_dt - start_dt).total_seconds()))
            return f"{seconds // 3600}h {(seconds % 3600) // 60}m {seconds % 60}s"
    except (TypeError, ValueError):
        pass
    return "N/A"


def _clean_log(text: str) -> str:
    return ANSI_RE.sub("", text).replace("\r", "\n")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _iter_dataset_dirs(node: Any) -> Iterable[str]:
    if isinstance(node, dict):
        for key, value in node.items():
            if key == "dataset_dirs" and isinstance(value, (list, tuple)):
                for item in value:
                    if item is not None:
                        yield str(item)
            else:
                yield from _iter_dataset_dirs(value)
    elif isinstance(node, (list, tuple)):
        for item in node:
            yield from _iter_dataset_dirs(item)


def _first_regex_int(text: str, patterns: list[str]) -> int | None:
    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE | re.MULTILINE)
        if match:
            raw = next((group for group in match.groups() if group), None)
            if raw is not None:
                value = _as_int(str(raw).replace(",", ""))
                if value is not None:
                    return value
    return None


def _table_cell(value: Any) -> str:
    text = str(value)
    return text.replace("|", "\\|").replace("\n", "<br>")


# ---------------------------------------------------------------------------
# Artifact collection
# ---------------------------------------------------------------------------
def _collect_repo_info(archive_dir: Path) -> dict[str, Any]:
    commit = _read_text(archive_dir / "git_commit.txt", "unknown").strip() or "unknown"
    branch = _read_text(archive_dir / "git_branch.txt", "unknown").strip() or "unknown"
    status = _read_text(archive_dir / "git_status.txt", "").strip()
    author = "GalaxeaVLA"
    for command in (
        ["git", "config", "user.name"],
        ["git", "log", "-1", "--format=%an"],
    ):
        try:
            value = (
                subprocess.check_output(command, cwd=PROJECT_ROOT, text=True).strip()
            )
            if value:
                author = value
                break
        except Exception:  # noqa: BLE001
            continue
    return {
        "commit": commit,
        "branch": branch,
        "dirty": bool(status),
        "status": status,
        "author": author,
    }


def _collect_hardware(archive_dir: Path, gpu_count: int | None) -> str:
    names: list[str] = []
    gpus_file = archive_dir / "gpus.txt"
    if gpus_file.is_file():
        for line in _read_text(gpus_file).splitlines():
            parts = [part.strip() for part in next(csv.reader([line]))] if line.strip() else []
            if len(parts) >= 3:
                names.append(f"{parts[1]} ({parts[2]})")
    if not names:
        names = [f"GPU×{gpu_count}" if gpu_count else "GPU unknown"]
    cpu_count = os.cpu_count() or 0
    mem_gib = 0.0
    try:
        for line in _read_text(Path("/proc/meminfo")).splitlines():
            if line.startswith("MemTotal:"):
                mem_gib = int(line.split()[1]) / (1024 * 1024)
                break
    except Exception:  # noqa: BLE001
        pass
    return f"{'; '.join(names)}; {cpu_count} CPU threads; {mem_gib:.1f} GiB RAM"


def _collect_software(archive_dir: Path) -> str:
    text = _read_text(archive_dir / "software.txt").strip()
    if not text:
        text = f"python={sys.version.split()[0]}"
    return " / ".join(line.strip() for line in text.splitlines() if line.strip())


def _collect_datasets(cfg: dict[str, Any], log_text: str) -> dict[str, Any]:
    dirs = list(dict.fromkeys(_iter_dataset_dirs(_get(cfg, "data", {}))))
    resolved: list[Path] = []
    versions: set[str] = set()
    fps_values: set[str] = set()
    episodes = frames = tasks = 0
    episodes_available = False
    for item in dirs:
        path = Path(item).expanduser()
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        resolved.append(path)
        info_path = path / "meta" / "info.json"
        if not info_path.is_file():
            continue
        info = _read_json(info_path, {}) or {}
        amount = _as_int(info.get("total_episodes"))
        if amount is not None:
            episodes_available = True
            episodes += amount
        frames += _as_int(info.get("total_frames"), 0) or 0
        tasks += _as_int(info.get("total_tasks"), 0) or 0
        version = info.get("codebase_version")
        if version:
            versions.add(str(version))
        fps = info.get("fps")
        if fps is not None:
            fps_values.add(str(fps))

    embodiment_map = _get(cfg, "data.embodiment_datasets", {}) or {}
    if isinstance(embodiment_map, dict) and embodiment_map:
        dataset_name = ", ".join(str(k) for k in embodiment_map.keys())
    else:
        dataset_name = "unknown"

    train_samples = _first_regex_int(
        log_text,
        [
            r"([\d,]+)\s+train\s+samples",
            r"train\s+samples\s*[:=]\s*([\d,]+)",
            r"([\d,]+)\s+samples\s+bs=",
        ],
    )
    eval_samples = _first_regex_int(
        log_text,
        [
            r"([\d,]+)\s+eval\s+samples",
            r"eval\s+samples\s*[:=]\s*([\d,]+)",
            r"([\d,]+)\s+samples\s+bs=\d+.*eval",
        ],
    )

    scale_parts = []
    if episodes_available:
        scale_parts.append(f"{episodes:,} episodes")
    if frames:
        scale_parts.append(f"{frames:,} frames")
    if tasks:
        scale_parts.append(f"{tasks} tasks")
    if not scale_parts:
        scale_parts.append("scale unavailable")
    scale = " / ".join(scale_parts)

    dataset_summary = f"{dataset_name} ({len(dirs)} dirs; {scale})"
    if train_samples is not None:
        dataset_summary += f"; {train_samples:,} train samples"

    data_target = _get(cfg, "data._target_", "unknown")
    val_prop = _get(cfg, "data.val_set_proportion")
    action_size = _get(cfg, "data.action_size")
    obs_size = _get(cfg, "data.obs_size")
    action_dim = _get(cfg, "model.model_arch.action_dim")
    proprio_dim = _get(cfg, "model.model_arch.proprio_dim")
    horizon = _get(cfg, "model.model_arch.horizon_steps")
    norm_mode = _get(cfg, "model.processor.norm_default_mode")
    return {
        "dirs": [str(p) for p in resolved],
        "name": dataset_name,
        "versions": ", ".join(sorted(versions)) or "unknown",
        "fps": ", ".join(sorted(fps_values)) or "unknown",
        "scale": scale,
        "episodes": episodes if episodes_available else None,
        "frames": frames or None,
        "tasks": tasks or None,
        "train_samples": train_samples,
        "eval_samples": eval_samples,
        "summary": dataset_summary,
        "target": data_target,
        "val_prop": val_prop,
        "action_size": action_size,
        "obs_size": obs_size,
        "action_dim": action_dim,
        "proprio_dim": proprio_dim,
        "horizon": horizon,
        "norm_mode": norm_mode,
    }


def _collect_training(cfg: dict[str, Any], log_text: str, final_ckpt: Path | None) -> dict[str, Any]:
    summary: dict[str, float] = {}
    block = re.search(
        r"wandb:\s*Run summary:\s*(.*?)(?=\n\s*\n|wandb:\s*You can sync|\Z)",
        log_text,
        re.DOTALL,
    )
    if block:
        for line in block.group(1).splitlines():
            match = re.match(r"\s*wandb:\s+(\S+)\s+(.+?)\s*$", line)
            if not match:
                continue
            value = _as_float(match.group(2).strip())
            if value is not None:
                summary[match.group(1)] = value

    loss_values = [
        _as_float(value)
        for value in re.findall(r"Epoch\s+\d+,\s*Step\s+\d+,\s*Loss:\s*([0-9.eE+-]+)", log_text)
    ]
    last_loss = next((v for v in reversed(loss_values) if v is not None), None)
    loss = summary.get("ce_loss", last_loss)

    max_step = _first_regex_int(log_text, [r"Max step\s+(\d+)\s+reached"])
    if max_step is None and final_ckpt is not None:
        match = re.search(r"step_(\d+)\.pt$", final_ckpt.name)
        if match:
            max_step = int(match.group(1))

    world_size = _first_regex_int(log_text, [r"World size\s+(\d+)"])
    peak_alloc = re.search(
        r"Peak GPU memory:\s*allocated=([0-9.]+)\s*GiB\s+reserved=([0-9.]+)\s*GiB",
        log_text,
    )
    loaded = re.search(r"Loaded\s+(\d+)\s*/\s*(\d+)", log_text)
    missing = re.search(r"Missing \(rand init\)\s+(\d+)", log_text)
    unexpected = re.search(r"Unexpected \(skip\)\s+(\d+)", log_text)
    partial = re.search(r"Partial \(handled\)\s+(\d+)", log_text)
    mapped = re.search(r"(\d+)\s+keys mapped,\s*(\d+)\s+missing", log_text)

    load_parts: list[str] = []
    if loaded:
        load_parts.append(f"{loaded.group(1)}/{loaded.group(2)} keys loaded")
        if partial:
            load_parts.append(f"partial={partial.group(1)}")
        if missing:
            load_parts.append(f"missing={missing.group(1)}")
        if unexpected:
            load_parts.append(f"unexpected={unexpected.group(1)}")
    if mapped:
        load_parts.append(f"VLM {mapped.group(1)} keys mapped, {mapped.group(2)} missing")
    if "action_expert: random init" in log_text:
        load_parts.append("action_expert random init")
    if not load_parts:
        load_parts.append("no load summary found in log")

    return {
        "summary": summary,
        "loss": loss,
        "max_step": max_step,
        "world_size": world_size,
        "peak_alloc": _as_float(peak_alloc.group(1)) if peak_alloc else None,
        "peak_reserved": _as_float(peak_alloc.group(2)) if peak_alloc else None,
        "load_summary": "; ".join(load_parts),
        "samples_per_sec": summary.get("performance/samples_per_sec"),
        "steps_per_sec": summary.get("performance/steps_per_sec"),
        "action_token_accuracy": summary.get("train/action_token_accuracy"),
        "overall_accuracy": summary.get("train/overall_accuracy"),
        "mfu": summary.get("performance/mfu"),
    }


# ---------------------------------------------------------------------------
# Open-loop evaluation
# ---------------------------------------------------------------------------
def _latest_checkpoint(run_dir: Path) -> Path | None:
    last = run_dir / "last.pt"
    if last.exists():
        try:
            resolved = last.resolve()
            if resolved.is_file():
                return resolved
        except OSError:
            pass
    ckpt_dir = run_dir / "checkpoints"
    candidates: list[tuple[int, Path]] = []
    if ckpt_dir.is_dir():
        for path in ckpt_dir.glob("step_*.pt"):
            match = re.search(r"step_(\d+)\.pt$", path.name)
            if match:
                candidates.append((int(match.group(1)), path))
    if not candidates:
        return None
    return max(candidates, key=lambda item: item[0])[1]


def _open_loop_command(
    ckpt: Path | None,
    out_dir: Path,
    max_datasets: int,
    episodes: int,
    max_batches: int,
) -> list[str]:
    if ckpt is None:
        return []
    command = [
        sys.executable,
        "scripts/eval_open_loop.py",
        "--ckpt_path",
        str(ckpt),
        f"max_datasets={max_datasets}",
        f"eval_episodes_num={episodes}",
        f"output_dir={out_dir}",
    ]
    if max_batches and max_batches > 0:
        command.append(f"max_eval_batches={max_batches}")
    return command


def _run_open_loop(
    *,
    run_dir: Path,
    final_ckpt: Path | None,
    status: str,
    enabled: bool,
    max_datasets: int,
    episodes: int,
    max_batches: int,
    timeout: int,
) -> dict[str, Any]:
    out_dir = run_dir / "open_loop"
    result: dict[str, Any] = {
        "status": "skipped",
        "reason": "",
        "command": [],
        "command_str": "",
        "returncode": None,
        "metrics": {},
        "metric_files": [],
        "log_path": str(out_dir / "eval.log"),
    }
    if not enabled:
        result["reason"] = "explicitly disabled by G05_OPEN_LOOP=0"
        result["command"] = _open_loop_command(
            final_ckpt, out_dir, max_datasets, episodes, max_batches
        )
        result["command_str"] = shlex.join(result["command"])
        return result
    if status != "success":
        result["status"] = "blocked"
        result["reason"] = f"training status is {status}; no final checkpoint to evaluate"
        return result
    if final_ckpt is None or not final_ckpt.is_file():
        result["status"] = "blocked"
        result["reason"] = "final checkpoint not found"
        return result

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    command = _open_loop_command(
        final_ckpt, out_dir, max_datasets, episodes, max_batches
    )
    result["command"] = command
    result["command_str"] = shlex.join(command)
    (out_dir / "command.txt").write_text(result["command_str"] + "\n", encoding="utf-8")

    log_path = out_dir / "eval.log"
    env = os.environ.copy()
    env.setdefault("PYTHONUNBUFFERED", "1")
    with log_path.open("w", encoding="utf-8", errors="replace") as log_fh:
        try:
            proc = subprocess.run(
                command,
                cwd=PROJECT_ROOT,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                timeout=timeout,
                env=env,
            )
            result["returncode"] = proc.returncode
        except subprocess.TimeoutExpired:
            result["returncode"] = 124
            result["status"] = "failed"
            result["reason"] = f"open-loop timed out after {timeout}s"
        except Exception as exc:  # noqa: BLE001
            result["returncode"] = 1
            result["status"] = "failed"
            result["reason"] = f"open-loop execution failed: {exc}"

    metric_files = sorted(out_dir.rglob("metrics.json"))
    for metric_file in metric_files:
        data = _read_json(metric_file, {}) or {}
        if isinstance(data, dict) and data:
            result["metric_files"].append(str(metric_file))
            for key, value in data.items():
                result["metrics"].setdefault(key, value)

    if result["status"] != "failed":
        if result["returncode"] == 0 and result["metrics"]:
            result["status"] = "passed"
        else:
            result["status"] = "failed"
            if not result["reason"]:
                result["reason"] = (
                    f"open-loop command returned {result['returncode']} and no metrics.json was produced"
                )

    if result["status"] == "failed" and not result["reason"]:
        tail = _read_text(log_path).splitlines()[-20:]
        result["reason"] = " | ".join(line.strip() for line in tail if line.strip()) or "unknown failure"

    result["summary"] = "; ".join(
        f"{key}={_fmt_float(value, 6)}" for key, value in sorted(result["metrics"].items())[:6]
    )
    status_file = out_dir / "status.json"
    _atomic_write_text(
        status_file,
        json.dumps(
            {
                "status": result["status"],
                "reason": result["reason"],
                "command": result["command"],
                "returncode": result["returncode"],
                "metrics": result["metrics"],
                "metric_files": result["metric_files"],
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
    )
    result["status_file"] = str(status_file)
    return result


def _open_loop_label(status: str) -> str:
    return {
        "passed": "通过（执行成功）",
        "failed": "未通过（执行失败）",
        "skipped": "未执行（已跳过）",
        "blocked": "未执行（受阻）",
    }.get(status, "未执行")


def _open_loop_reason(open_loop: dict[str, Any]) -> str:
    return open_loop.get("reason") or "未执行"


# ---------------------------------------------------------------------------
# Report path / docs index
# ---------------------------------------------------------------------------
def _read_kv(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    for line in _read_text(path).splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            values[key.strip()] = value.strip()
    return values


def _find_existing_report(report_dir: Path, run_id: str, task: str) -> Path | None:
    if not report_dir.is_dir():
        return None
    needle = f'run_id: "{run_id}"'
    task_needle = f'task: "{task}"'
    for path in sorted(report_dir.glob("*.md")):
        text = _read_text(path)
        if needle in text and task_needle in text:
            return path
    return None


def _report_date_from_path(path: Path) -> str | None:
    match = ISO_DATE.search(path.name)
    return match.group(1) if match else None


def _choose_report_path(
    report_dir: Path, task: str, run_id: str, date_str: str
) -> tuple[Path, str]:
    existing = _find_existing_report(report_dir, run_id, task)
    if existing is not None:
        return existing, _report_date_from_path(existing) or date_str
    slug = re.sub(r"[^a-z0-9]+", "-", task.lower()).strip("-") or "task"
    slug = slug[:60].strip("-")
    base = f"train-{slug}_{date_str}.md"
    candidate = report_dir / base
    if not candidate.exists():
        return candidate, date_str
    seq = 2
    while True:
        candidate = report_dir / f"train-{slug}_{date_str}-{seq:02d}.md"
        if not candidate.exists():
            return candidate, date_str
        seq += 1


def _update_index_readme(index_path: Path, report_filename: str, row: str) -> bool:
    if not index_path.is_file():
        return False
    text = _read_text(index_path)
    link_marker = f"](reports/{report_filename})"
    if link_marker in text:
        lines = text.splitlines(keepends=True)
        for idx, line in enumerate(lines):
            if link_marker in line:
                lines[idx] = row + "\n"
                _atomic_write_text(index_path, "".join(lines))
                return True
        return True
    start = "<!-- AUTO-FINAL-REPORTS:START -->"
    end = "<!-- AUTO-FINAL-REPORTS:END -->"
    start_idx = text.find(start)
    end_idx = text.find(end, start_idx + 1) if start_idx >= 0 else -1
    if start_idx < 0 or end_idx < 0:
        return False
    before = text[: start_idx + len(start)]
    block = text[start_idx + len(start) : end_idx]
    new_text = f"{before}\n{row}{block}{text[end_idx:]}"
    _atomic_write_text(index_path, new_text)
    return True


# ---------------------------------------------------------------------------
# Markdown generation
# ---------------------------------------------------------------------------
def _build_report(
    *,
    run_dir: Path,
    run_id: str,
    task: str,
    task_yaml: Path,
    train_script: Path,
    archive_dir: Path,
    console_log: Path,
    status: str,
    exit_code: int,
    mode: str,
    gpu_count: int | None,
    started_at: str,
    finished_at: str,
    report_path: Path,
    cfg: dict[str, Any],
    log_text: str,
    final_ckpt: Path | None,
    open_loop: dict[str, Any],
) -> str:
    repo = _collect_repo_info(archive_dir)
    hardware = _collect_hardware(archive_dir, gpu_count)
    software = _collect_software(archive_dir)
    dataset = _collect_datasets(cfg, log_text)
    training = _collect_training(cfg, log_text, final_ckpt)

    status_label = {"success": "成功", "failed": "失败", "interrupted": "中断"}.get(
        status, status
    )
    final_status_label = status_label
    if status == "success" and final_ckpt is None:
        final_status_label = "成功但未找到最终权重"

    ckpt_exists = bool(final_ckpt and final_ckpt.is_file())
    ckpt_size = final_ckpt.stat().st_size if ckpt_exists else None
    ckpt_sha = ""
    if ckpt_exists and os.environ.get("G05_REPORT_SHA256", "1") != "0":
        try:
            ckpt_sha = _sha256(final_ckpt)
        except OSError:
            ckpt_sha = "sha256 计算失败"

    cfg_snapshot = run_dir / "effective_config.json"
    cfg_snapshot_yaml = run_dir / "effective_config.yaml"
    if not cfg_snapshot.is_file():
        cfg_snapshot = run_dir / ".hydra" / "config.yaml"
    archive_task = archive_dir / "task.yaml"
    archive_script = archive_dir / "finetune.sh"
    dataset_stats = run_dir / "dataset_stats.json"
    checkpoints = sorted(
        (run_dir / "checkpoints").glob("step_*.pt"),
        key=lambda p: _as_int(re.search(r"step_(\d+)", p.name).group(1))
        if re.search(r"step_(\d+)", p.name)
        else -1,
    )

    batch_size = _as_int(_get(cfg, "model.batch_size")) or 0
    grad_accum = _as_int(_get(cfg, "model.grad_accumulation_steps"), 1) or 1
    world_size = _as_int(training.get("world_size")) or _as_int(gpu_count) or 0
    global_batch = batch_size * grad_accum * world_size if world_size else batch_size * grad_accum
    max_steps = _as_int(_get(cfg, "model.max_steps"))
    completed = _as_int(training.get("max_step"))
    if completed is None and final_ckpt is not None:
        completed = _as_int(re.search(r"step_(\d+)", final_ckpt.name).group(1)) if re.search(r"step_(\d+)", final_ckpt.name) else None
    optimizer = "AdamW8bit" if _get(cfg, "model.use_8bit_optimizer", False) else (
        "AdamW (fused)" if _get(cfg, "use_fused_optimizer", False) else "AdamW"
    )
    precision = "bf16" if _get(cfg, "model.enable_bf16_training", False) else "fp32"
    lr = _get(cfg, "model.learning_rate")
    scheduler = _get(cfg, "model.lr_scheduler_type")
    warmup = _get(cfg, "model.warmup_steps")
    seed = _get(cfg, "seed")
    resume = _get(cfg, "resume_ckpt")
    pretrained_ckpt = _get(cfg, "model.pretrained_ckpt")
    pretrained_model_path = _get(cfg, "model.model_arch.pretrained_model_path")
    pretrained = pretrained_ckpt or pretrained_model_path or "无"
    model_target = _get(cfg, "model.model_arch._target_", "unknown")
    save_interval = _get(cfg, "checkpointing_steps")
    parallel = f"DDP / {world_size} GPU(s)" if world_size else "DDP / unknown"
    run_env = _read_kv(archive_dir / "run_env.txt")
    output_root = run_env.get("G05_OUTPUT_DIR", str(run_dir.parent.parent))

    open_status = open_loop.get("status", "blocked")
    open_label = _open_loop_label(open_status)
    open_reason = _open_loop_reason(open_loop)
    all_open_metrics = open_loop.get("metrics") or {}
    discrete_enabled = bool(_get(cfg, "model.model_arch.discrete_action", True))
    continuous_enabled = bool(_get(cfg, "model.model_arch.continuous_action", False))
    open_metrics = {
        key: value
        for key, value in all_open_metrics.items()
        if (discrete_enabled or not key.startswith("rollout/ar_"))
        and (continuous_enabled or not key.startswith("rollout/fm_"))
    }
    metrics_summary = "; ".join(
        f"{key}={_fmt_float(value, 6)}" for key, value in sorted(open_metrics.items())
    )
    open_command = open_loop.get("command_str") or "N/A"
    open_output = run_dir / "open_loop"

    final_ckpt_display = str(final_ckpt) if final_ckpt else "未生成"
    if final_ckpt and final_ckpt.is_file():
        ckpt_check = f"存在（{_fmt_bytes(ckpt_size)}；sha256 `{ckpt_sha or '未计算'}`）"
    elif status == "success":
        ckpt_check = "不存在（训练返回成功但找不到最终 checkpoint）"
    else:
        ckpt_check = "不存在（训练未完成）"

    if status == "success":
        summary_sentence = (
            f"训练完成 {completed if completed is not None else 'N/A'}/"
            f"{max_steps if max_steps is not None else 'N/A'} 步；"
            f"最终权重 `{final_ckpt_display}`；"
            f"开环测试：{open_label}"
        )
        if open_status == "passed" and open_metrics:
            summary_sentence += f"（{metrics_summary}）"
        elif open_reason:
            summary_sentence += f"（{open_reason}）"
        summary_sentence += "。"
    else:
        summary_sentence = f"训练{status_label}（exit_code={exit_code}）；未生成可用最终权重。"

    report_date = _report_date_from_path(report_path) or finished_at[:10]

    lines: list[str] = []
    lines.append("---")
    lines.append(f'title: "{task} 训练最终报告（{run_id}）"')
    lines.append(f"date: {report_date}")
    lines.append("status: final")
    lines.append(f"author: {repo['author']}")
    lines.append("category: reports")
    lines.append(f"doc_type: {'testing' if mode in {'smoke', 'test'} else 'reproduction'}")
    lines.append(f'run_id: "{run_id}"')
    lines.append(f'task: "{task}"')
    lines.append("tags: [G05, training, final-report, auto]")
    lines.append("---")
    lines.append("")
    lines.append(f"# {task} 训练最终报告")
    lines.append("")
    lines.append(
        f"> **最终状态**：{final_status_label}｜**RUN_ID**：`{run_id}`｜**生成时间**：{finished_at}"
    )
    lines.append(f"> **一句话结论**：{summary_sentence}")
    lines.append(
        f"> **最终权重位置**：`{final_ckpt_display}`　"
        f"**训练数据集**：`{dataset['summary']}`"
    )
    lines.append("")

    # 1
    lines.append("## 1. 摘要")
    lines.append("")
    if status == "success":
        lines.append(f"- 训练状态：成功完成 {completed if completed is not None else 'N/A'} 步（exit_code=0）。")
    else:
        lines.append(f"- 训练状态：{status_label}，exit_code={exit_code}。")
    lines.append(
        f"- 最终产物：权重 `{final_ckpt_display}`（{ckpt_check}），report `{report_path}`。"
    )
    lines.append(
        f"- 数据与规模：{dataset['summary']}；数据集版本 {dataset['versions']}；"
        f"train samples {dataset['train_samples'] if dataset['train_samples'] is not None else 'N/A'}；"
        f"eval samples {dataset['eval_samples'] if dataset['eval_samples'] is not None else 'N/A'}。"
    )
    lines.append(
        f"- 基本配置摘要：{model_target} + {precision}，batch {batch_size} × GPU {world_size or 'N/A'} × "
        f"grad_accum {grad_accum}（global batch {global_batch}），max_steps "
        f"{max_steps if max_steps is not None else 'N/A'}，seed {seed}。"
    )
    loss_text = _fmt_float(training.get("loss"), 4)
    lines.append(
        f"- 训练效果：最终 loss {loss_text}；吞吐 "
        f"{_fmt_float(training.get('samples_per_sec'), 2)} samples/s；"
        f"峰值显存 {_fmt_float(training.get('peak_alloc'), 2)} GiB（allocated）。"
    )
    lines.append(
        f"- 开环测试：{open_label}；"
        f"{open_reason if open_status != 'passed' else metrics_summary}。"
    )
    lines.append("")

    # 2
    lines.append("## 2. 训练元信息")
    lines.append("")
    lines.append("| 项目 | 值 |")
    lines.append("| --- | --- |")
    lines.append(f"| RUN_ID | `{run_id}` |")
    lines.append(
        f"| 代码版本 | `{repo['commit']}`（分支 `{repo['branch']}`；是否有未提交改动："
        f"{'是' if repo['dirty'] else '否'}） |"
    )
    lines.append(
        f"| 日期 / 时长 | {started_at} → {finished_at}（总耗时 {_fmt_duration(started_at, finished_at)}） |"
    )
    lines.append(f"| 硬件 | {_table_cell(hardware)} |")
    lines.append(f"| 软件环境 | {_table_cell(software)} |")
    lines.append(
        f"| 训练启动入口 | `{train_script}`（归档副本：`{archive_script}`） |"
    )
    lines.append(f"| 复现命令 | `{_table_cell(_reproduce_command(archive_dir, task_yaml, run_id, mode, output_root))}` |")
    lines.append("")

    # 3
    lines.append("## 3. 产物与权重位置")
    lines.append("")
    lines.append("| 产物 | 路径 | 大小 / 校验 | 说明 |")
    lines.append("| --- | --- | --- | --- |")
    lines.append(
        f"| **最终权重** | `{final_ckpt_display}` | {_fmt_bytes(ckpt_size)} / "
        f"sha256 `{ckpt_sha or 'N/A'}` | 存在性：{_table_cell(ckpt_check)}；"
        f"开环加载：{open_label} |"
    )
    lines.append(
        f"| 中间权重 / checkpoint | `{run_dir / 'checkpoints'}` | "
        f"{len(checkpoints)} 个 step 文件 | "
        f"{_table_cell(', '.join(p.name for p in checkpoints) or '无')} |"
    )
    lines.append(
        f"| 模型/训练配置 | `{task_yaml}`、`{cfg_snapshot}` | — | "
        f"原始 YAML 归档：`{archive_task}`；effective YAML：`{cfg_snapshot_yaml}` |"
    )
    lines.append(
        f"| 归一化/统计量 sidecar | `{dataset_stats}` | "
        f"{_fmt_bytes(dataset_stats.stat().st_size if dataset_stats.is_file() else None)} | "
        f"{'与权重同 run：是' if dataset_stats.is_file() else '缺失'} |"
    )
    lines.append(
        f"| 训练日志 / trace | `{console_log}` | {_fmt_bytes(console_log.stat().st_size if console_log.is_file() else None)} | "
        f"Hydra/Python 日志目录：`{run_dir / 'logs'}` |"
    )
    lines.append(
        f"| 冒烟产物（如有） | `{run_dir if mode == 'smoke' else '不适用：正式 run'}` | — | "
        f"{'smoke tier 独立 run' if mode == 'smoke' else '无'} |"
    )
    lines.append(f"| 最终报告 | `{report_path}` | — | 本文档 |")
    lines.append("")
    lines.append("**权重位置确认**：")
    lines.append("")
    lines.append(f"- 实际存放路径：`{final_ckpt_display}`")
    lines.append(f"- 存在性检查：{ckpt_check}")
    lines.append(
        f"- 加载验证：训练日志 `{training.get('load_summary', 'N/A')}`；"
        f"开环测试 {open_label}。"
    )
    lines.append(
        f"- 使用的配置与 sidecar：`{task_yaml}`、`{cfg_snapshot}`、`{dataset_stats}`。"
    )
    lines.append("")

    # 4
    lines.append("## 4. 训练数据集")
    lines.append("")
    lines.append("| 项目 | 值 |")
    lines.append("| --- | --- |")
    lines.append(f"| 数据集名称 / 版本 | {dataset['name']} / {dataset['versions']} |")
    lines.append(f"| 存放路径 | {_table_cell('<br>'.join(f'`{p}`' for p in dataset['dirs']) or 'N/A')} |")
    lines.append(f"| 规模 | {dataset['scale']} |")
    lines.append(
        f"| 数据划分 | train/eval split 配置：val_set_proportion={dataset['val_prop']}；"
        f"train samples={dataset['train_samples'] if dataset['train_samples'] is not None else 'N/A'}；"
        f"eval samples={dataset['eval_samples'] if dataset['eval_samples'] is not None else 'N/A'} |"
    )
    lines.append(
        f"| 动作 / state 口径 | action_size={dataset['action_size']}，obs_size={dataset['obs_size']}，"
        f"action_dim={dataset['action_dim']}，proprio_dim={dataset['proprio_dim']}，"
        f"horizon={dataset['horizon']} |"
    )
    lines.append(
        f"| 归一化统计量 | `{dataset_stats}`（{'随 run 保存' if dataset_stats.is_file() else '缺失'}）；"
        f"norm mode={dataset['norm_mode']} |"
    )
    lines.append(
        f"| 数据过滤 / 权值 | 见 `{task_yaml}` 与归档 effective config；"
        f"data target={dataset['target']} |"
    )
    lines.append("")

    # 5
    lines.append("## 5. 基本训练参数配置")
    lines.append("")
    lines.append(f"- **YAML 真源**：`{task_yaml}`（归档：`{archive_task}`）")
    lines.append(
        f"- **生效配置快照**：`{cfg_snapshot}`（JSON，已解析）；"
        f"YAML 副本：`{cfg_snapshot_yaml}`。"
    )
    lines.append("")
    lines.append("| 参数 | 生效值 | 来源 / 说明 |")
    lines.append("| --- | --- | --- |")
    lines.append(f"| 模型 / 框架 | `{model_target}` | `configs/task` + `configs/model` |")
    lines.append(f"| 预训练权重 | `{pretrained}` | YAML `model.pretrained_ckpt` / `model.model_arch.pretrained_model_path` |")
    lines.append(
        f"| 精度 | {precision} | `model.enable_bf16_training`；"
        f"weights_to_bf16={_get(cfg, 'model.model_weights_to_bf16', 'N/A')} |"
    )
    lines.append(f"| per-device batch | {batch_size} | `model.batch_size` |")
    lines.append(
        f"| 梯度累积 / global batch | {grad_accum} / {global_batch} | "
        f"batch×GPU×accum；world_size={world_size} |"
    )
    lines.append(
        f"| 序列长度 / action horizon | action_size={_get(cfg, 'data.action_size')}；"
        f"horizon={_get(cfg, 'model.model_arch.horizon_steps')} | YAML |"
    )
    lines.append(f"| 优化器 / 权重衰减 | {optimizer} / {_get(cfg, 'model.weight_decay')} | `model` 配置 |")
    lines.append(f"| 学习率 / scheduler | {lr} / {scheduler} / warmup {warmup} | `model` 配置 |")
    lines.append(
        f"| 最大步数 / 存档间隔 | {max_steps if max_steps is not None else 'N/A'} / "
        f"{save_interval if save_interval is not None else 'N/A'} | 实际完成 {completed if completed is not None else 'N/A'} |"
    )
    lines.append(f"| seed / 确定性 | {seed} / 未强制确定性 | `configs/train.yaml` |")
    lines.append(f"| 并行 / 卡数 / 拓扑 | {parallel} | 启动器 `{train_script}` |")
    lines.append(
        f"| resume / 初始权重 | {'是: ' + str(resume) if resume else '否 / 从预训练开始'} | "
        f"`resume_ckpt`={resume} |"
    )
    lines.append(
        f"| 其他关键开关 | discrete_action={_get(cfg, 'model.model_arch.discrete_action')}，"
        f"continuous_action={_get(cfg, 'model.model_arch.continuous_action')}，"
        f"torch_compile={_get(cfg, 'model.use_torch_compile')} | 见 effective config |"
    )
    lines.append("")

    # 6
    lines.append("## 6. 训练结果")
    lines.append("")
    lines.append("| 指标 | 数值 | 条件 / 说明 |")
    lines.append("| --- | --- | --- |")
    lines.append(
        f"| 完成步数 / 总步数 | {completed if completed is not None else 'N/A'} / "
        f"{max_steps if max_steps is not None else 'N/A'} | exit_code={exit_code} |"
    )
    lines.append(f"| 最终 loss | {_fmt_float(training.get('loss'), 4)} | ce_loss / 训练日志 |")
    lines.append(
        f"| 训练吞吐 | {_fmt_float(training.get('samples_per_sec'), 2)} samples/s；"
        f"{_fmt_float(training.get('steps_per_sec'), 3)} steps/s | wandb summary |"
    )
    lines.append(f"| 总耗时 | {_fmt_duration(started_at, finished_at)} | 启动到训练结束 |")
    lines.append(
        f"| 峰值显存 | {_fmt_float(training.get('peak_alloc'), 2)} GiB allocated / "
        f"{_fmt_float(training.get('peak_reserved'), 2)} GiB reserved | 日志峰值（每进程） |"
    )
    lines.append(
        f"| 其他指标 | action_token_acc={_fmt_float(training.get('action_token_accuracy'), 4)}；"
        f"overall_acc={_fmt_float(training.get('overall_accuracy'), 4)}；"
        f"MFU={_fmt_float(training.get('mfu'), 4)} | wandb summary |"
    )
    lines.append("")
    lines.append(f"**训练过程问题**：{'无' if status == 'success' else '训练未成功结束，详见日志与最终状态。'}")
    if mode in {"smoke", "test"}:
        lines.append("**收敛/可接受性判断**：本次为短程 smoke/test，仅验证 infra 链路，不代表最终模型质量。")
    else:
        lines.append("**收敛/可接受性判断**：见最终 loss/指标与独立评测结果；本报告不替代质量评审。")
    lines.append("")

    # 7
    lines.append("## 7. 开环测试报告")
    lines.append("")
    lines.append("> 必填。测试对象是最终权重，加载与训练同档位的配置/统计量。")
    lines.append("")
    lines.append("### 7.1 测试配置")
    lines.append("")
    lines.append("| 项目 | 值 |")
    lines.append("| --- | --- |")
    lines.append(
        f"| 测试权重 | `{final_ckpt_display}`（checkpoint：`{final_ckpt.name if final_ckpt else 'N/A'}`） |"
    )
    lines.append(
        f"| 测试数据集 / 划分 | {dataset['name']} / val（版本：{dataset['versions']}） |"
    )
    lines.append(
        f"| 样本量 | max_datasets={max_datasets_for_report(open_loop)}；"
        f"eval_episodes_num={episodes_for_report(open_loop)}；"
        f"max_eval_batches={max_batches_for_report(open_loop)} |"
    )
    lines.append(f"| 测试命令 | `{_table_cell(open_command)}` |")
    lines.append(
        f"| 环境 | {_table_cell(hardware)}；Python {sys.version.split()[0]} |"
    )
    lines.append(
        f"| 配置与 sidecar | `{cfg_snapshot}` / `{dataset_stats}`（实际输出：`{open_output}`） |"
    )
    lines.append("")
    lines.append("### 7.2 加载与预处理校验")
    lines.append("")
    lines.append(f"- 权重加载：训练日志 `{training.get('load_summary', 'N/A')}`；最终开环状态：{open_label}。")
    lines.append(
        f"- 输入预处理：图像/状态/动作按 `{cfg_snapshot}` 与 `{dataset_stats}` 重建；"
        f"训练配置 norm mode={dataset['norm_mode']}。"
    )
    lines.append("- 归一化/反归一化：开环脚本加载 run 内 `dataset_stats.json`，与训练 sidecar 同档位。")
    lines.append(
        f"- 输出形状：action_size={dataset['action_size']}，action_dim={dataset['action_dim']}，"
        f"horizon={dataset['horizon']}；由 `eval_open_loop.py` 校验。"
    )
    lines.append("")
    lines.append("### 7.3 指标")
    lines.append("")
    lines.append("| 指标 | 数值 | 样本量 / 条件 | 通过阈值 | 判定 |")
    lines.append("| --- | --- | --- | --- | --- |")
    if open_status == "passed" and open_metrics:
        for key in sorted(open_metrics):
            value = open_metrics[key]
            if key == "rollout/ar_action_l1":
                label = "AR 动作 L1（归一化空间）"
            elif key == "rollout/ar_action_token_acc":
                label = "AR action token accuracy"
            elif key == "rollout/ar_action_acc":
                label = "AR action accuracy"
            elif key == "rollout/fm_action_l1":
                label = "FM 动作 L1（归一化空间）"
            else:
                label = key
            lines.append(
                f"| {label} | {_fmt_float(value, 6)} | "
                f"max_datasets={max_datasets_for_report(open_loop)}，"
                f"episodes={episodes_for_report(open_loop)}，"
                f"max_eval_batches={max_batches_for_report(open_loop)}；val split | — | 执行成功 |"
            )
    else:
        lines.append(
            f"| 开环动作 L1/MAE | 未执行 | {_open_loop_reason(open_loop)} | — | 未判定 |"
        )
    lines.append("")
    lines.append("### 7.4 结论与证据")
    lines.append("")
    lines.append(
        f"- **开环判定**：{open_label}；"
        f"{'指标已成功计算并记录。' if open_status == 'passed' else _open_loop_reason(open_loop)}"
    )
    lines.append(f"- 图表/日志/产物路径：`{open_output}`（eval.log、metrics.json、command.txt）")
    lines.append(
        f"- 失败样本 / 异常：{'无' if open_status == 'passed' else '见 eval.log；本次未通过/未执行'}。"
    )
    lines.append("")
    lines.append("### 7.5 未执行时的说明")
    lines.append("")
    if open_status == "passed":
        lines.append("不适用：已执行。")
    else:
        lines.append(
            f"未执行/未完成原因：{_open_loop_reason(open_loop)}。"
        )
        if open_command != "N/A":
            lines.append(f"补测命令：`{_table_cell(open_command)}`")
        else:
            lines.append("补测命令：待最终 checkpoint 生成后运行 `scripts/run/eval_open_loop.sh`。")
    lines.append("")

    # 8
    lines.append("## 8. 问题、风险与未覆盖项")
    lines.append("")
    if status != "success":
        lines.append(f"- 已知问题：训练未成功结束（exit_code={exit_code}）；本报告按失败/中断路径生成。")
    else:
        lines.append("- 已知问题：无（以日志与快照为准）。")
    if mode in {"smoke", "test"}:
        lines.append("- 风险：这是短程 smoke/test，权重仅用于验证链路，不应作为正式结果。")
    else:
        lines.append("- 风险：训练结果需结合独立闭环/质量评测；单次 run 不代表长训收敛。")
    if open_status != "passed":
        lines.append(f"- 未覆盖：开环测试 {open_label}：{_open_loop_reason(open_loop)}")
    else:
        lines.append("- 未覆盖：开环测试按最小样本执行（见 §7.1），未做全量数据集扫描。")
    lines.append("- 对后续训练的前置建议：迁移/重训前复用本 run 的 effective config、archive 和 dataset stats。")
    lines.append("")

    # 9
    lines.append("## 9. 复现与附件")
    lines.append("")
    lines.append("### 9.1 复现步骤")
    lines.append("")
    lines.append("```bash")
    lines.append("# 工作目录：<repo>/")
    lines.append("# 前置条件：source .env（或让启动器自动加载）；确认权重、数据和 GPU。")
    lines.append(_reproduce_command(archive_dir, task_yaml, run_id, mode, output_root))
    lines.append("```")
    lines.append("")
    lines.append("### 9.2 证据文件")
    lines.append("")
    lines.append("| 文件 / 路径 | 内容 |")
    lines.append("| --- | --- |")
    lines.append(f"| `{console_log}` | 训练控制台日志 |")
    lines.append(f"| `{cfg_snapshot}` | 生效配置快照 |")
    lines.append(f"| `{archive_task}` | 原始 task YAML 归档 |")
    lines.append(f"| `{archive_script}` | 启动脚本归档 |")
    lines.append(f"| `{dataset_stats}` | 归一化/统计量 sidecar |")
    lines.append(f"| `{open_output}` | 开环测试结果/日志 |")
    lines.append(f"| `{report_path}` | 本报告 |")
    lines.append("")
    lines.append("### 9.3 参考链接")
    lines.append("")
    lines.append(f"- 训练脚本：`{train_script}`（归档 `{archive_script}`）")
    lines.append(f"- 数据集/权重来源：见 `{task_yaml}` 与 effective config")
    lines.append(f"- 报告索引：`docs/README.md`")
    lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def max_datasets_for_report(open_loop: dict[str, Any]) -> str:
    return str(open_loop.get("max_datasets", "N/A"))


def episodes_for_report(open_loop: dict[str, Any]) -> str:
    return str(open_loop.get("episodes", "N/A"))


def max_batches_for_report(open_loop: dict[str, Any]) -> str:
    return str(open_loop.get("max_batches", "N/A"))


def _reproduce_command(
    archive_dir: Path, task_yaml: Path, run_id: str, mode: str, output_root: str
) -> str:
    caller_args = _read_text(archive_dir / "caller_args.txt").strip()
    if caller_args:
        prefix = "SMOKE=1 " if mode == "smoke" else ""
        return (
            f'G05_OUTPUT_DIR="{output_root}" EXP_NAME="{run_id}" '
            f"{prefix}bash scripts/run/finetune.sh {caller_args}"
        )
    launch = _read_text(archive_dir / "launch_command.txt").strip()
    return launch or f"bash scripts/run/finetune.sh <num_gpus> {task_yaml.stem}"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--task-yaml", required=True)
    parser.add_argument("--train-script", required=True)
    parser.add_argument("--archive-dir", required=True)
    parser.add_argument("--console-log", required=True)
    parser.add_argument("--status", choices=["success", "failed", "interrupted"], required=True)
    parser.add_argument("--exit-code", type=int, required=True)
    parser.add_argument("--mode", choices=["train", "test", "smoke"], default="train")
    parser.add_argument("--gpu-count", type=int, default=None)
    parser.add_argument("--started-at", default="")
    parser.add_argument("--finished-at", default="")
    parser.add_argument("--open-loop", default="1")
    parser.add_argument("--open-loop-max-datasets", type=int, default=1)
    parser.add_argument("--open-loop-episodes", type=int, default=1)
    parser.add_argument("--open-loop-max-batches", type=int, default=4)
    parser.add_argument("--open-loop-timeout", type=int, default=3600)
    parser.add_argument(
        "--report-dir", default=str(PROJECT_ROOT / "docs" / "reports")
    )
    args = parser.parse_args()

    run_dir = Path(args.run_dir).resolve()
    task_yaml = Path(args.task_yaml).resolve()
    train_script = Path(args.train_script).resolve()
    archive_dir = Path(args.archive_dir).resolve()
    console_log = Path(args.console_log).resolve()
    report_dir = Path(args.report_dir).resolve()
    report_dir.mkdir(parents=True, exist_ok=True)

    cfg: dict[str, Any] = {}
    eff_path = run_dir / "effective_config.json"
    if eff_path.is_file():
        cfg = _read_json(eff_path, {}) or {}
    if not cfg:
        cfg = _read_yaml(run_dir / ".hydra" / "config.yaml", {}) or {}
    if not isinstance(cfg, dict):
        cfg = {}

    log_parts = [_read_text(console_log)]
    for extra_log in (
        run_dir / "train.log",
        run_dir / "logs" / "pretrain_log.txt",
    ):
        if extra_log.is_file():
            log_parts.append(_read_text(extra_log))
    log_text = _clean_log("\n".join(log_parts))

    status = args.status
    final_ckpt = _latest_checkpoint(run_dir) if status == "success" else None

    finished_at = args.finished_at or datetime.now().isoformat(timespec="seconds")
    started_at = args.started_at or _read_text(archive_dir / "start_time.txt").strip()
    if not started_at:
        started_at = finished_at

    report_date = finished_at[:10] if re.match(r"\d{4}-\d{2}-\d{2}", finished_at) else datetime.now().strftime("%Y-%m-%d")
    report_path, report_date = _choose_report_path(
        report_dir, args.task, args.run_id, report_date
    )

    open_loop_enabled = str(args.open_loop).strip().lower() not in {"0", "false", "no"}
    open_loop = _run_open_loop(
        run_dir=run_dir,
        final_ckpt=final_ckpt,
        status=status,
        enabled=open_loop_enabled,
        max_datasets=args.open_loop_max_datasets,
        episodes=args.open_loop_episodes,
        max_batches=args.open_loop_max_batches,
        timeout=args.open_loop_timeout,
    )
    open_loop["max_datasets"] = args.open_loop_max_datasets
    open_loop["episodes"] = args.open_loop_episodes
    open_loop["max_batches"] = args.open_loop_max_batches

    markdown = _build_report(
        run_dir=run_dir,
        run_id=args.run_id,
        task=args.task,
        task_yaml=task_yaml,
        train_script=train_script,
        archive_dir=archive_dir,
        console_log=console_log,
        status=status,
        exit_code=args.exit_code,
        mode=args.mode,
        gpu_count=args.gpu_count,
        started_at=started_at,
        finished_at=finished_at,
        report_path=report_path,
        cfg=cfg,
        log_text=log_text,
        final_ckpt=final_ckpt,
        open_loop=open_loop,
    )
    _atomic_write_text(report_path, markdown)

    index_ok = False
    if report_dir == (PROJECT_ROOT / "docs" / "reports").resolve():
        status_label = {"success": "成功", "failed": "失败", "interrupted": "中断"}.get(status, status)
        open_label = _open_loop_label(open_loop.get("status", "blocked"))
        row = (
            f"| [{report_path.name}](reports/{report_path.name}) | "
            f"`{args.run_id}` / {args.task} / {status_label} / 开环：{open_label} |"
        )
        for index_path in (
            PROJECT_ROOT / "docs" / "README.md",
            PROJECT_ROOT / "docs" / "README_zh.md",
        ):
            index_ok = _update_index_readme(index_path, report_path.name, row) or index_ok
    else:
        index_ok = True

    # Make the report path discoverable in the training console log.
    try:
        with console_log.open("a", encoding="utf-8") as fh:
            fh.write(f"\n[final_report] {report_path}\n")
    except OSError:
        pass

    print(f"[final_report] report={report_path}")
    print(f"[final_report] status={open_loop.get('status')} reason={open_loop.get('reason')}")
    print(f"[final_report] index_updated={index_ok}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
