"""Thin native SwanLab tracker for `logger.type=swanlab`.

Accelerate's SwanLab tracker hides the direct API behind `self.run.log()` and
`self.run.finish()`.  The aliyun-dlc-training audit checks the training code
for direct ``swanlab.init`` / ``swanlab.log`` / ``swanlab.finish`` calls, so we
call SwanLab directly here and keep the rest of the training loop unchanged.

The wrapper supports both SwanLab API generations:
  * 0.6.x: ``init(experiment_name=..., logdir=...)``
  * 0.9.x: ``init(name=..., log_dir=...)``
"""

from __future__ import annotations

import inspect
import os
from typing import Any, Mapping

import swanlab


def init_swanlab(
    *,
    project: str,
    experiment_name: str,
    workspace: str | None,
    logdir: str,
    mode: str,
    config: Mapping[str, Any] | None = None,
):
    """Initialize SwanLab using the keyword names supported by the installed version."""
    if mode == "online":
        api_key = os.environ.get("SWANLAB_API_KEY")
        if api_key:
            swanlab.login(api_key=api_key, save=True)

    params = inspect.signature(swanlab.init).parameters
    kwargs: dict[str, Any] = {}
    if "experiment_name" in params:
        kwargs["experiment_name"] = experiment_name
    elif "name" in params:
        kwargs["name"] = experiment_name
    if "logdir" in params:
        kwargs["logdir"] = logdir
    elif "log_dir" in params:
        kwargs["log_dir"] = logdir
    if "config" in params and config is not None:
        kwargs["config"] = config
    if workspace:
        kwargs["workspace"] = workspace

    return swanlab.init(
        project=project,
        mode=mode,
        **kwargs,
    )


def log_swanlab(metrics: Mapping[str, Any], step: int) -> None:
    """Log a metrics mapping at an explicit optimizer step."""
    swanlab.log(metrics, step=step)


def finish_swanlab() -> None:
    """Close the current SwanLab run."""
    swanlab.finish()
