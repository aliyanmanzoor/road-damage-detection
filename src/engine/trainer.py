"""Generic training loop for Baseline CNN and Faster R-CNN."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch


def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    metrics: dict[str, Any],
    checkpoint_dir: str | Path,
    model_name: str,
) -> Path:
    """Save a training checkpoint."""
    ckpt_dir = Path(checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    ckpt_path = ckpt_dir / f"{model_name}_epoch{epoch:03d}.pt"
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "metrics": metrics,
        },
        ckpt_path,
    )
    print(f"  [checkpoint] Saved {ckpt_path}")
    return ckpt_path


def load_checkpoint(
    checkpoint_path: str | Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
) -> dict[str, Any]:
    """Load a training checkpoint."""
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    print(f"  [checkpoint] Loaded {checkpoint_path} (epoch {ckpt['epoch']})")
    return ckpt


def find_latest_checkpoint(
    checkpoint_dir: str | Path,
    model_name: str,
) -> Path | None:
    """Find the latest checkpoint in a directory."""
    ckpt_dir = Path(checkpoint_dir)
    if not ckpt_dir.exists():
        return None

    checkpoints = sorted(ckpt_dir.glob(f"{model_name}_epoch*.pt"))
    return checkpoints[-1] if checkpoints else None
