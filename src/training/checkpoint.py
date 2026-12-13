from __future__ import annotations

from pathlib import Path
import torch


def save_checkpoint(
    path,
    model,
    optimizer,
    epoch: int,
    best_metric: float,
    config: dict,
    metadata: dict | None = None,
):
    """Save a reproducible training checkpoint."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict() if optimizer else None,
        "epoch": int(epoch),
        "best_metric": float(best_metric),
        "config": config,
        "metadata": metadata or {},
    }
    torch.save(payload, path)


def load_checkpoint(path, model, optimizer=None, map_location="cpu"):
    """Load model weights and optionally optimizer state."""
    checkpoint = torch.load(path, map_location=map_location, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    if optimizer is not None and checkpoint.get("optimizer_state_dict") is not None:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    return checkpoint
