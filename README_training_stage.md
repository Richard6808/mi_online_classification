# Training stage: source-domain EEGNet trainer

## Added files
- `src/training/metrics.py`: Accuracy, Macro-F1, Cohen's Kappa, confusion matrix and classification report.
- `src/training/checkpoint.py`: checkpoint save/load helpers.
- `src/training/trainer.py`: generic PyTorch trainer with AdamW, early stopping and best-checkpoint restoration.
- `configs/eegnet.yaml`: baseline training configuration.
- `tests/test_trainer.py`: smoke tests.

## Important experimental boundary
This trainer expects `train_loader` and `val_loader`. In the LOSO experiment, both loaders must contain source-subject trials only. The held-out target subject's test trials must never be passed to this trainer, including for early stopping or hyperparameter selection.

This stage does not yet implement target-subject fine-tuning. The calibration-validation policy (especially for 5-shot/class) is intentionally kept separate until the experimental protocol is finalized.

## Expected batch/model contract
Each loader yields `(X, y)`, where `X` is accepted by the model and `y` contains integer labels `0..3`. The model returns raw logits with shape `(batch_size, 4)`. Do not apply softmax before `CrossEntropyLoss`.

## Run tests
From the repository root:
```bash
python -m pytest tests/test_trainer.py -q
```

## Example integration
```python
from torch.utils.data import DataLoader, TensorDataset
from src.models.eegnet import EEGNet
from src.training import TrainConfig, train_model

# X_train: (N, 1, 22, 1000), y_train: (N,)
# X_val/y_val must be source-domain validation data only.
train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=32, shuffle=True)
val_loader = DataLoader(TensorDataset(X_val, y_val), batch_size=64, shuffle=False)

model = EEGNet()  # Adjust constructor arguments to match your local implementation.
result = train_model(
    model, train_loader, val_loader,
    TrainConfig(epochs=300, patience=30, device="auto"),
    checkpoint_path="checkpoints/eegnet_source_pretrained.pth",
    metadata={"source_subjects": ["A01", "A02"], "seed": 42},
)
print(result["best_epoch"], result["best_metric"])
```

## Dependencies
Requires `torch`, `numpy`, and `scikit-learn`. The YAML file is a reference configuration; loading it requires `PyYAML` if you choose to parse it programmatically.
