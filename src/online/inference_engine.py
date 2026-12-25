from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

from src.models.eegnet import EEGNet


CLASS_NAMES = ("Left Hand", "Right Hand", "Both Feet", "Tongue")


class OnlineInferenceEngine:
    """Load an EEGNet checkpoint and classify complete MI epochs."""

    def __init__(self, checkpoint_path, device="auto", model=None, warmup_runs=3):
        self.checkpoint_path = Path(checkpoint_path)
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested, but CUDA is unavailable")

        self.model = model or EEGNet(n_channels=22, n_times=1000, n_classes=4)
        if model is None:
            if not self.checkpoint_path.is_file():
                raise FileNotFoundError(f"EEGNet checkpoint not found: {self.checkpoint_path}")
            payload = torch.load(self.checkpoint_path, map_location="cpu", weights_only=False)
            state = payload.get("model_state_dict", payload)
            self.model.load_state_dict(state)
            self.checkpoint_metadata = payload.get("metadata", {})
            self.checkpoint_config = payload.get("config", {})
        else:
            self.checkpoint_metadata = {}
            self.checkpoint_config = {}
        self.n_channels = int(getattr(self.model, "n_channels", 22))
        self.n_times = int(getattr(self.model, "n_times", 1000))
        self.n_classes = int(getattr(self.model.classifier, "out_features", 4))
        self.class_names = tuple(self.checkpoint_metadata.get("class_names", CLASS_NAMES))
        if len(self.class_names) != self.n_classes:
            raise ValueError("class_names metadata count does not match model output classes")
        self.model.to(self.device).eval()
        if int(warmup_runs) != warmup_runs or warmup_runs < 0:
            raise ValueError("warmup_runs must be a non-negative integer")
        self.warmup_runs = int(warmup_runs)
        self.timing_method = "perf_counter_cuda_synchronized" if self.device.type == "cuda" else "perf_counter_cpu"
        self.warmup()

    @torch.inference_mode()
    def warmup(self):
        """Run dummy forwards after loading without changing model state."""
        dummy = torch.zeros((1, self.n_channels, self.n_times), dtype=torch.float32, device=self.device)
        for _ in range(self.warmup_runs):
            torch.softmax(self.model(dummy), dim=1)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    @torch.inference_mode()
    def predict(self, epoch):
        data = np.asarray(epoch.data if hasattr(epoch, "data") else epoch)
        if data.shape == (self.n_channels, self.n_times):
            data = data[None, ...]
        if data.shape != (1, self.n_channels, self.n_times):
            raise ValueError(f"expected a complete epoch shaped ({self.n_channels},{self.n_times}), got {data.shape}")
        if not np.isfinite(data).all():
            raise ValueError("epoch contains NaN or Inf")

        inputs = torch.as_tensor(data, dtype=torch.float32, device=self.device)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        started = time.perf_counter()
        probabilities = torch.softmax(self.model(inputs), dim=1)[0]
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        predicted = int(probabilities.argmax().item())
        return {
            "predicted_label": predicted,
            "predicted_class": self.class_names[predicted],
            "confidence": float(probabilities[predicted].item()),
            "probabilities": probabilities.cpu().numpy().astype(float).tolist(),
            "inference_ms": elapsed_ms,
        }

