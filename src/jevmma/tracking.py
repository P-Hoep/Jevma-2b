"""Lightweight Weights & Biases (W&B) tracking helper with automatic WANDB secret support."""

from __future__ import annotations

import os
from typing import Any


def init_wandb(
    project: str | None,
    run_name: str,
    config: dict[str, Any],
    enabled: bool = True,
) -> Any | None:
    """Initialize a W&B run if enabled and an API key is available.

    Supports both ``WANDB`` (user secret name) and standard ``WANDB_API_KEY``.
    """
    if not enabled or not project:
        return None

    api_key = os.environ.get("WANDB_API_KEY") or os.environ.get("WANDB")
    if api_key:
        os.environ["WANDB_API_KEY"] = api_key

    try:
        import wandb

        if api_key:
            wandb.login(key=api_key, relogin=False)
        return wandb.init(project=project, name=run_name, config=config)
    except Exception as exc:
        print(f"[wandb] Skipping W&B logging ({exc})")
        return None


def log_metrics(run: Any | None, metrics: dict[str, Any], step: int | None = None) -> None:
    if run is not None:
        run.log(metrics, step=step)


def finish_wandb(run: Any | None) -> None:
    if run is not None:
        run.finish()
