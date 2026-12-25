from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.data.multi_subject_dataset import load_processed_subject
from src.models.eegnet import EEGNet
from src.training.trainer import TrainConfig, evaluate_model, train_model


def split_subject_trials(labels, seed=42, sessions=None, test_fraction=0.2, val_fraction=0.2,
                         n_classes=None):
    """Return disjoint train/validation/test trial indices, stratified by class."""
    labels = np.asarray(labels, dtype=np.int64)
    rng = np.random.default_rng(seed)
    n_classes = int(n_classes or (int(labels.max()) + 1))
    if set(np.unique(labels)) != set(range(n_classes)):
        raise ValueError("Class labels must be contiguous integers starting at zero")
    sessions = None if sessions is None else np.asarray(sessions).astype(str)
    if sessions is not None and len(sessions) != len(labels):
        raise ValueError("sessions must contain one value per trial")
    test_session = None
    if sessions is not None and len(np.unique(sessions)) >= 2:
        test_session = sorted(np.unique(sessions))[-1]
        test_ids = np.flatnonzero(sessions == test_session)
        pool = np.flatnonzero(sessions != test_session)
    else:
        test_ids, pool = [], np.arange(len(labels))
    train_ids, val_ids = [], []
    for label in range(n_classes):
        class_pool = rng.permutation(pool[labels[pool] == label])
        if test_session is None:
            n_test = max(1, int(round(np.sum(labels == label) * test_fraction)))
            class_test = class_pool[:n_test]
            class_pool = class_pool[n_test:]
            test_ids.extend(class_test.tolist())
        if len(class_pool) < 2:
            raise ValueError(f"Insufficient trials for class {label} in training sessions")
        n_val = max(1, int(round(len(class_pool) * val_fraction)))
        val_ids.extend(class_pool[:n_val].tolist())
        train_ids.extend(class_pool[n_val:].tolist())
    parts = [np.asarray(x, dtype=np.int64) for x in (train_ids, val_ids, test_ids)]
    if any(len(x) == 0 for x in parts):
        raise ValueError("Train, validation, and test partitions must all be non-empty")
    if set(parts[0]) & set(parts[1]) or set(parts[0]) & set(parts[2]) or set(parts[1]) & set(parts[2]):
        raise RuntimeError("Trial split overlap detected")
    return parts[0], parts[1], parts[2], test_session


def main():
    parser = argparse.ArgumentParser(description="Train one subject-specific EEGNet")
    parser.add_argument("--subject-id", required=True, help="e.g. A01")
    parser.add_argument("--data", type=Path, required=True, help="that subject's processed NPZ")
    parser.add_argument("--output-root", type=Path, default=Path("models/subjects"))
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    subject_id = args.subject_id.upper()
    dataset = load_processed_subject(args.data)
    if dataset.subject_ids != [subject_id]:
        raise ValueError(f"Input contains {dataset.subject_ids}; requested {subject_id}")
    n_classes = int(dataset.y.max()) + 1
    if n_classes not in (2, 4):
        raise ValueError(f"Subject training supports 2 or 4 classes, found {n_classes}")
    counts = np.bincount(dataset.y, minlength=n_classes)
    if np.any(counts < 3):
        raise ValueError(f"Need at least three trials per class for train/validation/test: {counts.tolist()}")
    sessions = None
    with np.load(args.data, allow_pickle=False) as stored:
        if "sessions" in stored.files:
            sessions = np.asarray(stored["sessions"]).astype(str)
    train_ids, val_ids, test_ids, test_session = split_subject_trials(
        dataset.y, args.seed, sessions=sessions, n_classes=n_classes)
    def loader(indices, shuffle):
        x = torch.from_numpy(dataset.X[indices, None, :, :])
        y = torch.from_numpy(dataset.y[indices])
        return DataLoader(TensorDataset(x, y), batch_size=32, shuffle=shuffle,
                          generator=torch.Generator().manual_seed(args.seed))
    if dataset.X.shape[1] < 1 or dataset.X.shape[2] < 32:
        raise ValueError(f"Invalid EEG input shape: {dataset.X.shape[1:]}")
    model = EEGNet(n_channels=dataset.X.shape[1], n_times=dataset.X.shape[2], n_classes=n_classes)
    out = args.output_root / subject_id
    all_class_names = ["Left Hand", "Right Hand", "Both Feet", "Tongue"]
    metadata = {"subject_id": subject_id, "architecture": "EEGNet", "model_version": 1,
                "class_names": all_class_names[:n_classes],
                "class_codes": list(range(n_classes)),
                "ch_names": dataset.ch_names.tolist() if dataset.ch_names is not None else None,
                "sfreq": dataset.sfreq, "preprocessing": "as stored in processed NPZ",
                "input_shape": list(dataset.X.shape[1:]), "dataset": str(args.data.resolve()),
                "split": {"method": "held-out session" if test_session else "stratified whole-trial split",
                          "test_session": test_session, "train_indices": train_ids.tolist(),
                          "validation_indices": val_ids.tolist(), "test_indices": test_ids.tolist()},
                "seed": args.seed, "train_config": {"epochs": args.epochs}}
    result = train_model(model, loader(np.asarray(train_ids), True),
                         loader(np.asarray(val_ids), False),
                         TrainConfig(epochs=args.epochs, seed=args.seed),
                         out / "best_model.pth", metadata)
    evaluation = evaluate_model(result["model"], loader(test_ids, False), device="auto")
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (out / "training_history.json").write_text(json.dumps(result["history"], indent=2), encoding="utf-8")
    (out / "evaluation.json").write_text(json.dumps({
        "subject_id": subject_id, "split": metadata["split"], "test_metrics": evaluation,
        "scope": "held-out complete trials; same-session split is not a session-independent estimate"
    }, indent=2), encoding="utf-8")
    with (out / "training_history.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["epoch", "train_loss", "train_accuracy", "train_macro_f1",
                         "validation_loss", "validation_accuracy", "validation_macro_f1"])
        for row in result["history"]:
            writer.writerow([row["epoch"], row["train"]["loss"], row["train"]["accuracy"],
                             row["train"]["macro_f1"], row["val"]["loss"],
                             row["val"]["accuracy"], row["val"]["macro_f1"]])
    print(f"Best validation macro-F1={result['best_metric']:.4f} at epoch {result['best_epoch']}")
    print(f"Held-out test macro-F1={evaluation['macro_f1']:.4f}")


if __name__ == "__main__":
    main()
