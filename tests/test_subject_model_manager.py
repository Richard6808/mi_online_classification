import json

import pytest
import torch

from src.models.eegnet import EEGNet
from src.models.subject_model_manager import SubjectModelManager


def save_subject(tmp_path):
    folder = tmp_path / "A01"
    folder.mkdir()
    metadata = {"subject_id": "A01", "architecture": "EEGNet", "class_names":
                ["Left Hand", "Right Hand", "Both Feet", "Tongue"],
                "input_shape": [2, 64], "ch_names": ["C3", "C4"], "sfreq": 250.0,
                "preprocessing": {"filter": "causal", "band": [4, 38]}}
    model = EEGNet(n_channels=2, n_times=64, n_classes=4)
    torch.save({"model_state_dict": model.state_dict(), "metadata": metadata},
               folder / "best_model.pth")
    (folder / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    return metadata


def test_subject_model_manager_loads_and_validates_metadata(tmp_path):
    metadata = save_subject(tmp_path)
    engine = SubjectModelManager(tmp_path, device="cpu").load(
        "A01", ch_names=metadata["ch_names"], sfreq=250.0,
        preprocessing=metadata["preprocessing"])
    result = engine.predict(torch.zeros(2, 64).numpy())
    assert result["predicted_label"] in range(4)


@pytest.mark.parametrize("kwargs, message", [
    ({"ch_names": ["C4", "C3"]}, "channel names/order"),
    ({"sfreq": 1000.0}, "Sampling rate"),
    ({"preprocessing": {"filter": "zero-phase"}}, "Preprocessing"),
])
def test_subject_model_manager_rejects_incompatible_input(tmp_path, kwargs, message):
    save_subject(tmp_path)
    with pytest.raises(ValueError, match=message):
        SubjectModelManager(tmp_path, device="cpu").load("A01", **kwargs)
