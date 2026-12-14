import numpy as np
import pytest

from src.online.events import MIEpoch
from src.online.experiment_logger import ExperimentLogger
from src.online.inference_engine import OnlineInferenceEngine
from src.models.eegnet import EEGNet


def test_inference_returns_four_class_probabilities_and_rejects_bad_shape():
    engine = OnlineInferenceEngine("unused.pth", model=EEGNet())
    epoch = MIEpoch(np.zeros((22, 1000), dtype=np.float32), 1, "A01", 1, 0, 10, 1010, 0.04, 4.04)
    result = engine.predict(epoch)
    assert result["predicted_label"] in range(4)
    assert len(result["probabilities"]) == 4
    assert sum(result["probabilities"]) == pytest.approx(1.0)
    assert result["inference_ms"] >= 0
    with pytest.raises(ValueError, match="complete epoch"):
        engine.predict(np.zeros((22, 999), dtype=np.float32))


def test_logger_writes_trial_metrics_and_rejects_duplicate_trial(tmp_path):
    logger = ExperimentLogger()
    epoch = MIEpoch(np.zeros((22, 1000)), 7, "A01", 2, 1, 100, 1100, 0.4, 4.4)
    prediction = {
        "predicted_label": 1,
        "predicted_class": "Right Hand",
        "confidence": 0.8,
        "probabilities": [0.1, 0.8, 0.05, 0.05],
        "inference_ms": 2.0,
    }
    logger.log_prediction(epoch, prediction)
    with pytest.raises(ValueError, match="duplicate prediction"):
        logger.log_prediction(epoch, prediction)
    paths = logger.save(tmp_path / "run")
    assert paths["predictions"].is_file()
    assert '"accuracy": 1.0' in paths["report"].read_text(encoding="utf-8")
    with pytest.raises(FileExistsError):
        logger.save(tmp_path / "run")
\n