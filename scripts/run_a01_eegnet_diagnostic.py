
from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.data.multi_subject_dataset import load_processed_subject
from src.models.eegnet import EEGNet
from src.training import TrainConfig, train_model
from src.training.metrics import calculate_metrics


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def stratified_split(
    y: np.ndarray,
    val_fraction: float = 0.2,
    seed: int = 42,
    n_classes: int = 4,
):
    """按照类别分层划分训练集和验证集。"""

    if not 0.0 < val_fraction < 1.0:
        raise ValueError("val_fraction 必须在 0 和 1 之间")

    rng = np.random.default_rng(seed)

    train_parts = []
    val_parts = []

    for class_id in range(n_classes):

        class_indices = np.flatnonzero(y == class_id)

        if len(class_indices) < 2:
            raise ValueError(
                f"类别 {class_id} 样本不足，无法划分"
            )

        shuffled = rng.permutation(class_indices)

        n_val = max(
            1,
            int(round(len(shuffled) * val_fraction))
        )

        n_val = min(n_val, len(shuffled) - 1)

        val_parts.append(shuffled[:n_val])
        train_parts.append(shuffled[n_val:])

    train_idx = np.sort(np.concatenate(train_parts))
    val_idx = np.sort(np.concatenate(val_parts))

    if set(train_idx.tolist()) & set(val_idx.tolist()):
        raise AssertionError("训练集和验证集发生交叉")

    return train_idx, val_idx


def make_loader(
    X,
    y,
    batch_size,
    shuffle,
    seed,
):
    dataset = TensorDataset(
        torch.as_tensor(X, dtype=torch.float32),
        torch.as_tensor(y, dtype=torch.long),
    )

    generator = torch.Generator()
    generator.manual_seed(seed)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
        num_workers=0,
        drop_last=False,
    )


def evaluate(model, X, y, device):

    model.eval()

    loader = make_loader(
        X,
        y,
        batch_size=64,
        shuffle=False,
        seed=0,
    )

    y_true = []
    y_pred = []

    with torch.no_grad():

        for inputs, labels in loader:

            logits = model(inputs.to(device))

            predictions = logits.argmax(dim=1)

            y_true.extend(labels.numpy().tolist())
            y_pred.extend(
                predictions.cpu().numpy().tolist()
            )

    return calculate_metrics(
        y_true,
        y_pred,
        num_classes=4,
    )


def main():

    parser = argparse.ArgumentParser(
        description="A01 单受试者 EEGNet 学习能力诊断"
    )

    parser.add_argument(
        "--data",
        type=str,
        required=True,
        help="A01T_processed.npz 文件路径",
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default="results/diagnostics/a01_eegnet",
    )

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--val-fraction", type=float, default=0.2)

    args = parser.parse_args()

    if args.epochs < 1 or args.patience < 1:
        raise ValueError("epochs 和 patience 必须大于等于1")

    set_seed(args.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 68)
    print("A01 Single-Subject EEGNet Diagnostic")
    print("=" * 68)

    # --------------------------------------------------
    # 1. 加载 A01 数据
    # --------------------------------------------------

    dataset = load_processed_subject(args.data)

    if dataset.subject_ids != ["A01"]:
        raise ValueError(
            f"本实验只允许加载 A01，实际为 {dataset.subject_ids}"
        )

    if dataset.X.shape[1] != 22 or dataset.X.shape[2] != 1000:
        raise ValueError(
            f"预期 X 为 (N,22,1000)，实际为 {dataset.X.shape}"
        )

    if dataset.sfreq is not None:
        if not np.isclose(dataset.sfreq, 250.0):
            raise ValueError(
                f"预期采样率250Hz，实际为{dataset.sfreq}Hz"
            )

    class_counts = {
        str(c): int(np.sum(dataset.y == c))
        for c in range(4)
    }

    if any(v == 0 for v in class_counts.values()):
        raise ValueError(f"存在空类别：{class_counts}")

    print(f"X shape: {dataset.X.shape}")
    print(f"Class counts: {class_counts}")

    # --------------------------------------------------
    # 2. 划分训练集和验证集
    # --------------------------------------------------

    train_idx, val_idx = stratified_split(
        dataset.y,
        val_fraction=args.val_fraction,
        seed=args.seed,
    )

    X_train = dataset.X[train_idx]
    y_train = dataset.y[train_idx]

    X_val = dataset.X[val_idx]
    y_val = dataset.y[val_idx]

    print(f"Train trials: {len(train_idx)}")
    print(f"Validation trials: {len(val_idx)}")

    print(
        "Train class counts:",
        {
            str(c): int(np.sum(y_train == c))
            for c in range(4)
        },
    )

    print(
        "Validation class counts:",
        {
            str(c): int(np.sum(y_val == c))
            for c in range(4)
        },
    )

    # --------------------------------------------------
    # 3. 创建 DataLoader
    # --------------------------------------------------

    train_loader = make_loader(
        X_train,
        y_train,
        batch_size=args.batch_size,
        shuffle=True,
        seed=args.seed,
    )

    val_loader = make_loader(
        X_val,
        y_val,
        batch_size=args.batch_size,
        shuffle=False,
        seed=args.seed,
    )

    # --------------------------------------------------
    # 4. 创建 EEGNet
    # --------------------------------------------------

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = EEGNet(
        n_channels=22,
        n_times=1000,
        n_classes=4,
    )

    print(f"Device: {device}")

    # --------------------------------------------------
    # 5. 配置训练
    # --------------------------------------------------

    config = TrainConfig(
        epochs=args.epochs,
        learning_rate=1e-3,
        weight_decay=1e-4,
        patience=args.patience,
        min_delta=1e-4,
        monitor="macro_f1",
        num_classes=4,
        seed=args.seed,
        device=str(device),
    )

    checkpoint_path = (
        output_dir / "a01_eegnet_best.pth"
    )

    # --------------------------------------------------
    # 6. 开始训练
    # --------------------------------------------------

    print("\nTraining EEGNet...")

    result = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=config,
        checkpoint_path=checkpoint_path,
        metadata={
            "experiment": "A01_single_subject_diagnostic",
            "seed": args.seed,
            "train_trials": len(train_idx),
            "validation_trials": len(val_idx),
            "class_counts": class_counts,
        },
    )

    best_model = result["model"]

    # --------------------------------------------------
    # 7. 评价最佳模型
    # --------------------------------------------------

    train_metrics = evaluate(
        best_model,
        X_train,
        y_train,
        device,
    )

    val_metrics = evaluate(
        best_model,
        X_val,
        y_val,
        device,
    )

    # --------------------------------------------------
    # 8. 保存训练曲线数据
    # --------------------------------------------------

    history_path = output_dir / "training_history.csv"

    with history_path.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=[
                "epoch",
                "train_loss",
                "train_accuracy",
                "train_macro_f1",
                "val_loss",
                "val_accuracy",
                "val_macro_f1",
            ],
        )

        writer.writeheader()

        for item in result["history"]:

            writer.writerow({
                "epoch": item["epoch"],

                "train_loss": item["train"]["loss"],
                "train_accuracy": item["train"]["accuracy"],
                "train_macro_f1": item["train"]["macro_f1"],

                "val_loss": item["val"]["loss"],
                "val_accuracy": item["val"]["accuracy"],
                "val_macro_f1": item["val"]["macro_f1"],
            })

    # --------------------------------------------------
    # 9. 保存实验汇总
    # --------------------------------------------------

    summary = {
        "experiment": "A01_single_subject_diagnostic",
        "seed": args.seed,

        "n_trials": int(len(dataset.y)),
        "class_counts": class_counts,

        "train_trials": int(len(train_idx)),
        "validation_trials": int(len(val_idx)),

        "epochs_trained": int(result["epochs_trained"]),
        "best_epoch": int(result["best_epoch"]),

        "best_validation_macro_f1_during_training":
            float(result["best_metric"]),

        "train_metrics": train_metrics,
        "validation_metrics": val_metrics,

        "checkpoint": str(checkpoint_path),
        "history_csv": str(history_path),

        "interpretation_note": (
            "单次随机划分诊断实验，不是最终性能报告。"
            "验证集用于早停和模型选择。"
        ),
    }

    summary_path = output_dir / "summary.json"

    with summary_path.open(
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            summary,
            f,
            indent=2,
            ensure_ascii=False,
        )

    # --------------------------------------------------
    # 10. 输出结果
    # --------------------------------------------------

    print("\n" + "=" * 68)
    print("DIAGNOSTIC COMPLETED")
    print("=" * 68)

    print(f"Epochs trained: {result['epochs_trained']}")
    print(f"Best epoch: {result['best_epoch']}")

    print(
        f"Best validation Macro-F1: "
        f"{result['best_metric']:.4f}"
    )

    print("\nFinal selected-model metrics:")

    print(
        f"Train: Accuracy={train_metrics['accuracy']:.4f}, "
        f"Macro-F1={train_metrics['macro_f1']:.4f}"
    )

    print(
        f"Validation: Accuracy={val_metrics['accuracy']:.4f}, "
        f"Macro-F1={val_metrics['macro_f1']:.4f}, "
        f"Kappa={val_metrics['kappa']:.4f}"
    )

    print(f"\nCheckpoint: {checkpoint_path}")
    print(f"History: {history_path}")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
