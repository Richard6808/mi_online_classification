import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.training import TrainConfig, train_model
from src.training.metrics import calculate_metrics


def make_loader(n=64, batch_size=16):
    torch.manual_seed(7)
    x = torch.randn(n, 1, 22, 1000)
    y = torch.arange(n) % 4
    return DataLoader(TensorDataset(x, y), batch_size=batch_size, shuffle=True)


class TinyClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(1, 4)

    def forward(self, x):
        x = self.pool(x).flatten(1)
        return self.fc(x)


def test_metrics_shape_and_values():
    result = calculate_metrics([0, 1, 2, 3], [0, 1, 1, 3], num_classes=4)
    assert result["accuracy"] == 0.75
    assert len(result["confusion_matrix"]) == 4
    assert "macro_f1" in result


def test_training_saves_and_restores_checkpoint(tmp_path):
    train_loader = make_loader()
    val_loader = make_loader()
    model = TinyClassifier()
    path = tmp_path / "best.pth"

    result = train_model(
        model,
        train_loader,
        val_loader,
        TrainConfig(epochs=3, patience=2, device="cpu"),
        checkpoint_path=path,
        metadata={"experiment": "unit_test"},
    )
    assert path.exists()
    assert result["best_epoch"] >= 1
    assert result["epochs_trained"] <= 3
    assert result["model"].training is False
