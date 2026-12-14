import torch

from src.transfer.msfs_loss import MSFSConfig, MSFSLoss
from src.transfer.finetuner import FineTuneConfig, MSFSFineTuner
from src.models.eegnet import EEGNet


def test_msfs_selects_batch_values_and_backpropagates():
    features = torch.tensor(
        [[0.0, 0.0], [0.1, 0.2], [3.0, 2.5], [3.2, 2.8]],
        requires_grad=True,
    )
    labels = torch.tensor([0, 0, 1, 1])
    objective = MSFSLoss(MSFSConfig(loss_min=2.0, weight=0.7))
    targets = objective.optimal_positions(features, labels)
    for feature_index in range(features.shape[1]):
        assert set(targets[:, feature_index].tolist()).issubset(
            set(features.detach()[:, feature_index].tolist())
        )
    total, position, active = objective(features, labels, torch.tensor(1.0))
    assert active
    assert position.item() >= 0
    total.backward()
    assert features.grad is not None
    assert torch.isfinite(features.grad).all()


def test_msfs_gate_and_singleton_class_skip():
    objective = MSFSLoss(MSFSConfig(loss_min=0.2))
    features = torch.randn(4, 3, requires_grad=True)
    total, auxiliary, active = objective(features, torch.tensor([0, 0, 1, 1]), torch.tensor(0.5))
    assert not active
    assert auxiliary.item() == 0
    assert total.item() == 0.5

    total, auxiliary, active = objective(features, torch.tensor([0, 0, 0, 1]), torch.tensor(0.1))
    assert not active
    assert auxiliary.item() == 0


def test_finetuner_runs_standard_and_msfs_steps():
    rng = torch.Generator().manual_seed(3)
    X = torch.randn(8, 22, 1000, generator=rng).numpy()
    y = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3]).numpy()
    initial = EEGNet()
    config = FineTuneConfig(epochs=1, batch_size=8, device="cpu")
    result = MSFSFineTuner(initial, config, MSFSConfig(loss_min=10.0)).fit(X, y, use_msfs=True)
    assert len(result["history"]) == 1
    assert result["history"][0]["msfs_batches"] == 1
    metrics, latency, predictions = MSFSFineTuner.evaluate(result["model"], X, y)
    assert 0 <= metrics["accuracy"] <= 1
    assert latency >= 0
    assert predictions.shape == y.shape
\n