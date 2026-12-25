from __future__ import annotations

import json
from pathlib import Path

import torch

from src.models.eegnet import EEGNet
from src.online.inference_engine import OnlineInferenceEngine


class SubjectModelManager:
    """Resolve and validate subject-scoped online checkpoints."""

    def __init__(self, root="models/subjects", device="auto"):
        self.root = Path(root)
        self.device = device

    def load(self, subject_id, *, ch_names=None, sfreq=None, preprocessing=None):
        folder = self.root / subject_id
        checkpoint = folder / "best_model.pth"
        metadata_path = folder / "metadata.json"
        if not checkpoint.is_file() or not metadata_path.is_file():
            raise FileNotFoundError(f"Model and metadata are required for {subject_id}: {folder}")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("subject_id") != subject_id:
            raise ValueError("Checkpoint subject_id does not match requested subject")
        if ch_names is not None and tuple(metadata.get("ch_names", ())) != tuple(ch_names):
            raise ValueError("EEG channel names/order do not match model metadata")
        if sfreq is not None and float(metadata.get("sfreq", -1)) != float(sfreq):
            raise ValueError("Sampling rate does not match model metadata")
        if preprocessing is not None and metadata.get("preprocessing") != preprocessing:
            raise ValueError("Preprocessing configuration does not match model metadata")
        shape = metadata.get("input_shape")
        if not shape or len(shape) != 2:
            raise ValueError("Model metadata must contain input_shape [channels, samples]")
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if payload.get("metadata", {}).get("subject_id") != subject_id:
            raise ValueError("Checkpoint payload subject_id does not match requested subject")
        model = EEGNet(n_channels=int(shape[0]), n_times=int(shape[1]),
                       n_classes=len(metadata.get("class_names", ())))
        model.load_state_dict(payload["model_state_dict"])
        engine = OnlineInferenceEngine(checkpoint, device=self.device, model=model)
        engine.checkpoint_metadata = metadata
        engine.class_names = tuple(metadata["class_names"])
        return engine
