#!/usr/bin/env python3
"""Build static web viewer for G0.5 per-trajectory 32-action world-model scoring."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

ROOT = Path("/root/workspace/GalaxeaVLA")
SRC = ROOT / "results/g05_traj_score"
OUT = ROOT / "results/g05_traj_score_viewer"
TEMPLATE = ROOT / "tools/g05_traj_score_viewer_template"
PLOTLY = Path("/root/workspace/vla-wm/results/task9_value_v31_dashboard/assets/plotly.min.js")


def main():
    data_path = SRC / "score_data.json"
    if not data_path.is_file():
        raise SystemExit(f"missing {data_path}; run tools/generate_g05_trajectory_scores.py first")
    data = json.loads(data_path.read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "assets").mkdir(exist_ok=True)
    (OUT / "images").mkdir(exist_ok=True)
    (OUT / "reports").mkdir(exist_ok=True)
    for fn in ["index.html", "style.css", "app.js"]:
        src = TEMPLATE / fn
        if not src.is_file():
            raise SystemExit(f"missing template {src}")
        shutil.copyfile(src, OUT / fn)
    shutil.copyfile(PLOTLY, OUT / "assets/plotly.min.js")
    if (OUT / "images/prompts").exists():
        shutil.rmtree(OUT / "images/prompts")
    shutil.copytree(SRC / "images/prompts", OUT / "images/prompts")
    shutil.copyfile(data_path, OUT / "score_data.json")
    (OUT / "data.js").write_text(
        "window.G05_TRAJ_SCORE = " + json.dumps(data, ensure_ascii=False, separators=(",", ":")) + ";\n"
    )
    # report copies for offline links
    for src, dst in [
        (ROOT / "docs/reports/g05-base-ar-lora-grpo-task9-10k_2026-12-29.md", OUT / "reports/base-training-report.md"),
        (ROOT / "docs/reports/g05-base-grpo-gpu-optimization_2026-12-29.md", OUT / "reports/gpu-optimization-report.md"),
    ]:
        if src.is_file():
            shutil.copyfile(src, dst)
    print("wrote", OUT, "data.js", round((OUT / "data.js").stat().st_size / 1024 / 1024, 2), "MB")


if __name__ == "__main__":
    main()
