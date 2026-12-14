from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.training.metrics import calculate_metrics
from src.transfer.msfs_loss import MSFSConfig, MSFSLoss


@dataclass(frozen=True)
class FineTuneConfig:
    epochs: int = 100
    batch_size: int = 64
    learning_rate: float = 1e-3
    weight_decay: float = 9e-3
    seed: int = 42
    device: str = "auto"


class MSFSFineTuner:
    """Fine-tune an EEG classifier on target calibration data with optional MSFS."""

    def __init__(self, model, config: FineTuneConfig | None = None, msfs_config: MSFSConfig | None = None):
        self.model = model
        self.config = config or FineTuneConfig()
        self.msfs_config = msfs_config or MSFSConfig()

    def fit(self, X, y, use_msfs=True, checkpoint_path=None):
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.int64)
        if X.ndim != 3 or X.shape[1:] != (22, 1000) or len(X) != len(y):
            raise ValueError("target calibration data must have shapes (N,22,1000) and (N,)")
        if self.config.epochs < 1 or self.config.batch_size < 2:
            raise ValueError("epochs must be positive and batch_size must be at least two")
        torch.manual_seed(self.config.seed)
        np.random.seed(self.config.seed)
        device = torch.device(
            "cuda" if self.config.device == "auto" and torch.cuda.is_available()
            else "cpu" if self.config.device == "auto" else self.config.device
        )
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested, but is unavailable")
        self.model.to(device)
        loader = DataLoader(
            TensorDataset(torch.from_numpy(X), torch.from_numpy(y)),
            batch_size=min(self.config.batch_size, len(y)),
            shuffle=True,
            generator=torch.Generator().manual_seed(self.config.seed),
            drop_last=False,
        )
        optimizer = torch.optim.Adam(
            self.model.parameters(), lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )
        criterion = nn.CrossEntropyLoss()
        msfs = MSFSLoss(self.msfs_config)
        history = []
        started = time.perf_counter()
        for epoch in range(1, self.config.epochs + 1):
            self.model.train()
            totals = {"loss": 0.0, "ce_loss": 0.0, "msfs_loss": 0.0, "msfs_batches": 0, "items": 0}
            for inputs, labels in loader:
                inputs, labels = inputs.to(device), labels.to(device)
                optimizer.zero_grad(set_to_none=True)
                logits, features = self.model(inputs, return_features=True)
                ce_loss = criterion(logits, labels)
                if use_msfs:
                    loss, pos_loss, active = msfs(features, labels, ce_loss)
                else:
                    loss, pos_loss, active = ce_loss, ce_loss.new_zeros(()), False
                loss.backward()
                optimizer.step()
                count = len(labels)
                totals["items"] += count
                totals["loss"] += float(loss.detach()) * count
                totals["ce_loss"] += float(ce_loss.detach()) * count
                totals["msfs_loss"] += float(pos_loss.detach()) * count
                totals["msfs_batches"] += int(active)
            history.append({
                "epoch": epoch,
                "loss": totals["loss"] / totals["items"],
                "ce_loss": totals["ce_loss"] / totals["items"],
                "msfs_loss": totals["msfs_loss"] / totals["items"],
                "msfs_batches": totals["msfs_batches"],
            })
        elapsed = time.perf_counter() - started
        if checkpoint_path is not None:
            path = Path(checkpoint_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({
                "model_state_dict": self.model.state_dict(),
                "config": asdict(self.config),
                "msfs_config": asdict(self.msfs_config),
                "use_msfs": bool(use_msfs),
                "history": history,
            }, path)
        return {"model": self.model, "history": history, "train_seconds": elapsed, "device": str(device)}

    @staticmethod
    @torch.inference_mode()
    def evaluate(model, X, y, device="cpu"):
        device = torch.device(device)
        model.to(device).eval()
        inputs = torch.as_tensor(np.asarray(X, dtype=np.float32), device=device)
        started = time.perf_counter()
        predictions = model(inputs).argmax(dim=1).cpu().numpy()
        inference_ms = (time.perf_counter() - started) * 1000.0 / max(len(inputs), 1)
        return calculate_metrics(y, predictions), inference_ms, predictions

\n