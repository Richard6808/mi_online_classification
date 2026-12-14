
from __future__ import annotations

import argparse
import copy
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.data.multi_subject_dataset import load_all_subjects
from src.models.eegnet import EEGNet
from src.training import TrainConfig, train_model
from src.training.metrics import calculate_metrics
from src.transfer.subject_split import make_transfer_fold


# ============================================================
# 1. 实验默认配置
# ============================================================

SHOTS = [5, 10, 20, 40]
SEEDS = [42, 43, 44]

SOURCE_EPOCHS = 300
SOURCE_PATIENCE = 30
SOURCE_LR = 1e-3

FINETUNE_EPOCHS = 50
FINETUNE_LR = 1e-4

WEIGHT_DECAY = 1e-4
BATCH_SIZE = 64
FINETUNE_BATCH_SIZE = 16

NUM_CLASSES = 4


# ============================================================
# 2. 随机种子
# ============================================================

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# 3. 数据加载器
# ============================================================

def make_loader(
    X,
    y,
    batch_size,
    shuffle=False,
    seed=42,
):
    X_tensor = torch.as_tensor(X, dtype=torch.float32)
    y_tensor = torch.as_tensor(y, dtype=torch.long)

    dataset = TensorDataset(X_tensor, y_tensor)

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


# ============================================================
# 4. 源域训练集 / 验证集划分
# ============================================================

def split_source_train_val(
    dataset,
    source_indices,
    val_fraction=0.1,
    seed=42,
):
    """
    在每名源受试者内部，按类别分层划分训练集和验证集。

    每名源受试者的四类数据都会进入训练集和验证集。
    不使用目标受试者的任何数据。
    """

    rng = np.random.default_rng(seed)

    train_parts = []
    val_parts = []

    source_subjects = np.unique(
        dataset.subjects[source_indices]
    )

    for subject in source_subjects:

        for class_id in range(NUM_CLASSES):

            indices = source_indices[
                (dataset.subjects[source_indices] == subject)
                & (dataset.y[source_indices] == class_id)
            ]

            if len(indices) < 2:
                raise ValueError(
                    f"{subject} 类别 {class_id} 样本不足，"
                    "无法划分训练集和验证集"
                )

            shuffled = rng.permutation(indices)

            n_val = max(
                1,
                int(round(len(shuffled) * val_fraction))
            )

            if n_val >= len(shuffled):
                n_val = len(shuffled) - 1

            val_parts.append(shuffled[:n_val])
            train_parts.append(shuffled[n_val:])

    train_indices = np.sort(
        np.concatenate(train_parts)
    )

    val_indices = np.sort(
        np.concatenate(val_parts)
    )

    if set(train_indices) & set(val_indices):
        raise AssertionError("源域训练集和验证集发生交叉")

    return train_indices, val_indices


# ============================================================
# 5. 模型评估
# ============================================================

def evaluate_model(model, X, y, device):
    model.eval()

    loader = make_loader(
        X,
        y,
        batch_size=64,
        shuffle=False,
    )

    all_true = []
    all_pred = []

    with torch.no_grad():

        for inputs, labels in loader:

            inputs = inputs.to(device)

            logits = model(inputs)

            predictions = logits.argmax(dim=1)

            all_true.extend(
                labels.numpy().tolist()
            )

            all_pred.extend(
                predictions.cpu().numpy().tolist()
            )

    return calculate_metrics(
        all_true,
        all_pred,
        num_classes=NUM_CLASSES,
    )


# ============================================================
# 6. 目标域固定轮数微调
# ============================================================

def finetune_fixed_epochs(
    model,
    X_cal,
    y_cal,
    device,
    seed,
    epochs,
):
    """
    使用全部目标域校准数据微调。

    不使用验证集。
    不使用早停。
    不根据测试集选择模型。
    """

    set_seed(seed)

    model = model.to(device)

    loader = make_loader(
        X_cal,
        y_cal,
        batch_size=min(
            FINETUNE_BATCH_SIZE,
            len(y_cal),
        ),
        shuffle=True,
        seed=seed,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=FINETUNE_LR,
        weight_decay=WEIGHT_DECAY,
    )

    criterion = torch.nn.CrossEntropyLoss()

    for epoch in range(epochs):

        model.train()

        total_loss = 0.0
        total_samples = 0

        for inputs, labels in loader:

            inputs = inputs.to(device)
            labels = labels.to(device)

            optimizer.zero_grad(set_to_none=True)

            logits = model(inputs)

            loss = criterion(logits, labels)

            loss.backward()

            optimizer.step()

            batch_size = labels.size(0)

            total_loss += loss.item() * batch_size
            total_samples += batch_size

        mean_loss = total_loss / total_samples

        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(
                f"    Finetune Epoch "
                f"{epoch + 1:03d}/{epochs} "
                f"Loss={mean_loss:.5f}"
            )

    return model


# ============================================================
# 7. 单个目标受试者、单个随机种子的实验
# ============================================================

def run_one_subject(
    dataset,
    target_subject,
    seed,
    shots_list,
    output_dir,
    device,
    source_epochs,
    finetune_epochs,
):
    print("\n" + "=" * 65)
    print(f"Target Subject: {target_subject}")
    print(f"Random Seed: {seed}")
    print("=" * 65)

    # --------------------------------------------------------
    # 7.1 创建 LOSO 划分
    # --------------------------------------------------------

    # 使用同一 seed 生成嵌套校准集：
    # 5-shot 是 10-shot 的子集，依此类推。
    max_shots = max(shots_list)

    fold = make_transfer_fold(
        dataset=dataset,
        target_subject=target_subject,
        shots_per_class=max_shots,
        seed=seed,
    )

    source_indices = fold.source_indices

    train_indices, val_indices = split_source_train_val(
        dataset,
        source_indices,
        val_fraction=0.1,
        seed=seed + 10000,
    )

    # --------------------------------------------------------
    # 7.2 源域预训练
    # --------------------------------------------------------

    print("\n[Stage 1] Source-domain pretraining")

    print(
        f"Source subjects: {fold.source_subjects}"
    )

    print(
        f"Source train trials: {len(train_indices)}"
    )

    print(
        f"Source validation trials: {len(val_indices)}"
    )

    train_loader = make_loader(
        dataset.X[train_indices],
        dataset.y[train_indices],
        batch_size=BATCH_SIZE,
        shuffle=True,
        seed=seed,
    )

    val_loader = make_loader(
        dataset.X[val_indices],
        dataset.y[val_indices],
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    set_seed(seed)

    model = EEGNet(
        n_channels=dataset.X.shape[1],
        n_times=dataset.X.shape[2],
        n_classes=NUM_CLASSES,
    )

    checkpoint_dir = (
        output_dir
        / "checkpoints"
        / f"seed_{seed}"
        / target_subject
    )

    checkpoint_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    source_checkpoint = (
        checkpoint_dir / "source_pretrained.pth"
    )

    config = TrainConfig(
        epochs=source_epochs,
        learning_rate=SOURCE_LR,
        weight_decay=WEIGHT_DECAY,
        patience=SOURCE_PATIENCE,
        min_delta=1e-4,
        monitor="macro_f1",
        num_classes=NUM_CLASSES,
        seed=seed,
        device=str(device),
    )

    result = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=config,
        checkpoint_path=source_checkpoint,
        metadata={
            "target_subject": target_subject,
            "source_subjects": list(fold.source_subjects),
            "seed": seed,
            "protocol": "LOSO",
        },
    )

    pretrained_model = result["model"]

    print(
        f"Source best epoch: {result['best_epoch']}"
    )

    print(
        f"Source best Macro-F1: {result['best_metric']:.4f}"
    )

    # --------------------------------------------------------
    # 7.3 对不同 shots 进行迁移学习
    # --------------------------------------------------------

    rows = []

    for shots in shots_list:

        print("\n" + "-" * 55)
        print(f"[Stage 2] Target calibration: {shots}-shot")
        print("-" * 55)

        # 重新构造该 shots 对应的校准集和测试集。
        # 使用相同 seed，保证不同 shots 的校准集嵌套。
        current_fold = make_transfer_fold(
            dataset=dataset,
            target_subject=target_subject,
            shots_per_class=shots,
            seed=seed,
        )

        cal_idx = current_fold.calibration_indices
        # 所有 shot 共用 max_shots 折留出的同一测试集，避免测试样本组成随 shot 改变。
        test_idx = fold.test_indices

        # 同一 seed 下 make_transfer_fold 的随机排列应保证校准集嵌套。
        if not set(cal_idx.tolist()).issubset(
            set(fold.calibration_indices.tolist())
        ):
            raise AssertionError(
                f"{shots}-shot 校准集不是 {max_shots}-shot 校准集的子集"
            )

        X_cal = dataset.X[cal_idx]
        y_cal = dataset.y[cal_idx]

        X_test = dataset.X[test_idx]
        y_test = dataset.y[test_idx]

        assert not (
            set(cal_idx.tolist())
            & set(test_idx.tolist())
        )

        print(f"Calibration trials: {len(cal_idx)}")
        print(f"Test trials: {len(test_idx)}")

        # ----------------------------------------------------
        # 7.3.1 Zero-shot baseline
        # ----------------------------------------------------

        zero_model = copy.deepcopy(pretrained_model)

        zero_metrics = evaluate_model(
            zero_model,
            X_test,
            y_test,
            device,
        )

        print(
            f"Zero-shot Accuracy: "
            f"{zero_metrics['accuracy']:.4f}"
        )

        # ----------------------------------------------------
        # 7.3.2 目标域微调
        # ----------------------------------------------------

        adapted_model = copy.deepcopy(
            pretrained_model
        )

        adapted_model = finetune_fixed_epochs(
            model=adapted_model,
            X_cal=X_cal,
            y_cal=y_cal,
            device=device,
            seed=seed + shots * 100,
            epochs=finetune_epochs,
        )

        # ----------------------------------------------------
        # 7.3.3 最终测试
        # ----------------------------------------------------

        metrics = evaluate_model(
            adapted_model,
            X_test,
            y_test,
            device,
        )

        print(
            f"Transfer Accuracy: "
            f"{metrics['accuracy']:.4f}"
        )

        print(
            f"Transfer Macro-F1: "
            f"{metrics['macro_f1']:.4f}"
        )

        print(
            f"Transfer Kappa: "
            f"{metrics['kappa']:.4f}"
        )

        # 保存微调后的模型
        adapted_path = (
            checkpoint_dir
            / f"adapted_{shots}shot.pth"
        )

        torch.save(
            {
                "model_state_dict": adapted_model.state_dict(),
                "target_subject": target_subject,
                "shots_per_class": shots,
                "seed": seed,
                "finetune_epochs": finetune_epochs,
                "learning_rate": FINETUNE_LR,
            },
            adapted_path,
        )

        rows.append({
            "target_subject": target_subject,
            "seed": seed,
            "shots_per_class": shots,
            "calibration_trials": len(cal_idx),
            "test_trials": len(test_idx),

            "zero_shot_accuracy":
                zero_metrics["accuracy"],

            "zero_shot_macro_f1":
                zero_metrics["macro_f1"],

            "zero_shot_kappa":
                zero_metrics["kappa"],

            "transfer_accuracy":
                metrics["accuracy"],

            "transfer_macro_f1":
                metrics["macro_f1"],

            "transfer_kappa":
                metrics["kappa"],

            "confusion_matrix":
                json.dumps(
                    metrics["confusion_matrix"]
                ),

            "source_best_epoch":
                result["best_epoch"],

            "adapted_model":
                str(adapted_path),
        })

    return rows


# ============================================================
# 8. 实验入口
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--processed-dir",
        type=str,
        required=True,
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default="results/transfer_learning",
    )

    parser.add_argument(
        "--subjects",
        nargs="+",
        default=[
            f"A{i:02d}" for i in range(1, 10)
        ],
    )

    parser.add_argument(
        "--shots",
        nargs="+",
        type=int,
        default=SHOTS,
    )

    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=SEEDS,
    )

    parser.add_argument(
        "--source-epochs",
        type=int,
        default=SOURCE_EPOCHS,
    )

    parser.add_argument(
        "--finetune-epochs",
        type=int,
        default=FINETUNE_EPOCHS,
    )

    args = parser.parse_args()

    if not args.shots or any(s < 1 or s >= 72 for s in args.shots):
        parser.error("--shots 必须是 1 到 71 之间的正整数")
    if len(set(args.shots)) != len(args.shots):
        parser.error("--shots 不应包含重复值")
    if not args.seeds:
        parser.error("--seeds 至少需要一个随机种子")
    if not args.subjects:
        parser.error("--subjects 至少需要一个目标受试者")
    if args.source_epochs < 1 or args.finetune_epochs < 1:
        parser.error("--source-epochs 和 --finetune-epochs 必须 >= 1")

    args.subjects = [s.upper() for s in args.subjects]

    output_dir = Path(args.output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("=" * 65)
    print("LOSO EEGNet Transfer Learning Experiment")
    print("=" * 65)

    print(f"Device: {device}")
    print(f"Subjects: {args.subjects}")
    print(f"Shots: {args.shots}")
    print(f"Seeds: {args.seeds}")

    # --------------------------------------------------------
    # 加载九名受试者数据
    # --------------------------------------------------------

    print("\nLoading multi-subject dataset...")

    dataset = load_all_subjects(
        processed_dir=args.processed_dir,
        expected_subjects=[
            f"A{i:02d}" for i in range(1, 10)
        ],
    )

    print(f"X shape: {dataset.X.shape}")
    print(f"y shape: {dataset.y.shape}")
    print(f"Subjects: {dataset.subject_ids}")
    print(f"Sampling rate: {dataset.sfreq}")

    if dataset.X.shape[1] != 22:
        raise ValueError(
            f"预期22个EEG通道，实际为{dataset.X.shape[1]}"
        )

    if dataset.X.shape[2] != 1000:
        raise ValueError(
            f"预期1000个采样点，实际为{dataset.X.shape[2]}"
        )

    if dataset.sfreq is not None and dataset.sfreq != 250:
        raise ValueError(
            f"预期250Hz，实际为{dataset.sfreq}Hz"
        )

    all_rows = []

    # --------------------------------------------------------
    # 九名受试者 LOSO 实验
    # --------------------------------------------------------

    for seed in args.seeds:

        for subject in args.subjects:

            if subject not in dataset.subject_ids:
                raise ValueError(
                    f"未知目标受试者: {subject}"
                )

            rows = run_one_subject(
                dataset=dataset,
                target_subject=subject,
                seed=seed,
                shots_list=args.shots,
                output_dir=output_dir,
                device=device,
                source_epochs=args.source_epochs,
                finetune_epochs=args.finetune_epochs,
            )

            all_rows.extend(rows)

    # --------------------------------------------------------
    # 保存逐折结果 CSV
    # --------------------------------------------------------

    csv_path = output_dir / "metrics.csv"

    if not all_rows:
        raise RuntimeError("没有产生任何实验结果，请检查 subjects/shots 参数")

    fieldnames = list(all_rows[0].keys())

    with open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(all_rows)

    # --------------------------------------------------------
    # 汇总结果
    # --------------------------------------------------------

    summary = {}

    for shots in args.shots:

        selected = [
            row for row in all_rows
            if row["shots_per_class"] == shots
        ]

        summary[str(shots)] = {}

        for metric in [
            "zero_shot_accuracy",
            "transfer_accuracy",
            "zero_shot_macro_f1",
            "transfer_macro_f1",
            "zero_shot_kappa",
            "transfer_kappa",
        ]:

            values = np.asarray(
                [row[metric] for row in selected],
                dtype=float,
            )

            summary[str(shots)][metric] = {
                "mean": float(values.mean()),
                "std": float(values.std(ddof=1))
                if len(values) > 1 else 0.0,
            }

    summary_path = (
        output_dir / "summary.json"
    )

    with open(
        summary_path,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            summary,
            f,
            indent=4,
            ensure_ascii=False,
        )

    print("\n" + "=" * 65)
    print("EXPERIMENT COMPLETED")
    print("=" * 65)

    print(f"CSV: {csv_path}")
    print(f"Summary: {summary_path}")

    print(json.dumps(
        summary,
        indent=4,
        ensure_ascii=False,
    ))


if __name__ == "__main__":
    main()
