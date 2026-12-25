from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import random

import numpy as np
import torch
from torch import nn

from .checkpoint import save_checkpoint
from .metrics import calculate_metrics


@dataclass
class TrainConfig:
    epochs: int = 300
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    patience: int = 30
    min_delta: float = 1e-4
    monitor: str = "macro_f1"
    num_classes: int = 4
    seed: int = 42
    device: str = "auto"
    grad_clip_norm: float | None = None


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    resolved = torch.device(device)
    if resolved.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    return resolved


def _run_epoch(model, loader, criterion, device, optimizer=None, grad_clip_norm=None):
    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    total_items = 0
    all_true, all_pred = [], []

    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for batch in loader:
            if not isinstance(batch, (tuple, list)) or len(batch) < 2:
                raise ValueError("Each DataLoader batch must contain (inputs, labels).")
            inputs, labels = batch[0].to(device), batch[1].to(device).long()

            if training:
                optimizer.zero_grad(set_to_none=True)

            logits = model(inputs)
            if logits.ndim != 2:
                raise ValueError(
                    f"Model must return logits shaped (batch, classes), got {tuple(logits.shape)}"
                )
            loss = criterion(logits, labels)

            if training:
                loss.backward()
                if grad_clip_norm is not None:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
                optimizer.step()

            batch_size = labels.size(0)
            total_loss += float(loss.item()) * batch_size
            total_items += batch_size
            all_true.append(labels.detach().cpu().numpy())
            all_pred.append(logits.argmax(dim=1).detach().cpu().numpy())

    if total_items == 0:
        raise ValueError("DataLoader produced no batches.")
    y_true = np.concatenate(all_true)
    y_pred = np.concatenate(all_pred)
    metrics = calculate_metrics(y_true, y_pred, num_classes=logits.shape[1])
    metrics["loss"] = total_loss / total_items
    return metrics


def evaluate_model(model: nn.Module, loader, device="auto") -> dict:
    """Evaluate a finalized model without updating its parameters."""
    resolved = resolve_device(device)
    model = model.to(resolved)
    return _run_epoch(model, loader, nn.CrossEntropyLoss(), resolved)


def train_model(
    model: nn.Module,
    train_loader,
    val_loader,
    config: TrainConfig | None = None,
    checkpoint_path: str | Path = "checkpoints/best_model.pth",
    metadata: dict | None = None,
):
    """Train a classifier and restore the best validation-Macro-F1 weights.

    The validation loader is for source-domain validation / model selection only.
    Never pass the held-out target test set here.
    """
    config = config or TrainConfig()
    if config.monitor not in {"macro_f1", "accuracy", "kappa"}:
        raise ValueError("monitor must be one of: macro_f1, accuracy, kappa")
    if config.epochs < 1 or config.patience < 1:
        raise ValueError("epochs and patience must both be >= 1")

    set_seed(config.seed)
    device = resolve_device(config.device)
    model = model.to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    criterion = nn.CrossEntropyLoss()

    best_metric = float("-inf")
    best_epoch = 0
    epochs_without_improvement = 0
    history = []

    for epoch in range(1, config.epochs + 1):
        train_metrics = _run_epoch(
            model, train_loader, criterion, device, optimizer, config.grad_clip_norm
        )
        val_metrics = _run_epoch(model, val_loader, criterion, device)

        current = float(val_metrics[config.monitor])
        history.append({
            "epoch": epoch,
            "train": train_metrics,
            "val": val_metrics,
        })

        if current > best_metric + config.min_delta:
            best_metric = current
            best_epoch = epoch
            epochs_without_improvement = 0
            save_checkpoint(
                checkpoint_path,
                model,
                optimizer,
                epoch,
                best_metric,
                asdict(config),
                metadata,
            )
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= config.patience:
            break

    # Restore best checkpoint so downstream code receives the selected model.
    checkpoint = torch.load(
        checkpoint_path, map_location=device, weights_only=False
    )
    model.load_state_dict(checkpoint["model_state_dict"])

    return {
        "model": model,
        "history": history,
        "best_epoch": best_epoch,
        "best_metric": best_metric,
        "epochs_trained": len(history),
        "checkpoint_path": str(checkpoint_path),
        "device": str(device),
    }
