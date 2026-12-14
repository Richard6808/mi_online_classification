from __future__ import annotations

import copy
import csv
import json
from pathlib import Path
import time

import numpy as np
import torch
from scipy.stats import wilcoxon
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import DataLoader, TensorDataset

from src.data.multi_subject_dataset import load_all_subjects
from src.models.eegnet import EEGNet
from src.training.trainer import TrainConfig, train_model
from src.transfer.finetuner import FineTuneConfig, MSFSFineTuner
from src.transfer.msfs_loss import MSFSConfig
from src.transfer.subject_split import make_transfer_fold


def _write_csv(path, rows):
    if not rows:
        return
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        fieldnames = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _summary(rows):
    summary = []
    metrics = ("accuracy", "macro_f1", "kappa", "inference_ms_per_trial")
    for shot in sorted({row["shots_per_class"] for row in rows}):
        group = [row for row in rows if row["shots_per_class"] == shot]
        methods = sorted({row["method"] for row in group})
        by_method = {method: {r["target_subject"]: r for r in group if r["method"] == method} for method in methods}
        for method in methods:
            method_rows = list(by_method[method].values())
            for metric in metrics:
                values = np.asarray([r[metric] for r in method_rows], dtype=float)
                summary.append({
                    "shots_per_class": shot,
                    "method": method,
                    "metric": metric,
                    "mean": float(np.mean(values)),
                    "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
                    "median": float(np.median(values)),
                    "n_subjects": len(values),
                })
        for comparator in ("standard_finetune", "msfs_finetune"):
            if comparator not in by_method or "standard_finetune" not in by_method:
                continue
            common = sorted(set(by_method[comparator]) & set(by_method["standard_finetune"]))
            if comparator == "standard_finetune" or not common:
                continue
            for metric in ("accuracy", "macro_f1"):
                differences = np.asarray([
                    by_method[comparator][sid][metric] - by_method["standard_finetune"][sid][metric]
                    for sid in common
                ])
                p_value = (
                    float(wilcoxon(differences).pvalue)
                    if len(differences) >= 2 and np.any(differences)
                    else 1.0 if len(differences) >= 2 else None
                )
                summary.append({
                    "shots_per_class": shot,
                    "method": "msfs_minus_standard",
                    "metric": metric,
                    "mean": float(differences.mean()),
                    "std": float(differences.std(ddof=1)) if len(differences) > 1 else 0.0,
                    "median": float(np.median(differences)),
                    "n_subjects": len(common),
                    "wilcoxon_p": p_value,
                })
    return summary


def _write_figures(output_dir, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure_dir = Path(output_dir) / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    shots = sorted({row["shots_per_class"] for row in rows})
    methods = ["zero_shot", "standard_finetune", "msfs_finetune", "target_only"]
    for metric, filename, title in (
        ("accuracy", "accuracy_by_shot.png", "Accuracy by calibration size"),
        ("macro_f1", "macro_f1_by_shot.png", "Macro F1 by calibration size"),
    ):
        fig, ax = plt.subplots(figsize=(9, 5))
        width = 0.8 / len(methods)
        for index, method in enumerate(methods):
            means, errors = [], []
            for shot in shots:
                values = [r[metric] for r in rows if r["shots_per_class"] == shot and r["method"] == method]
                means.append(float(np.mean(values)) if values else 0.0)
                errors.append(float(np.std(values, ddof=1)) if len(values) > 1 else 0.0)
            positions = np.arange(len(shots)) - 0.4 + width / 2 + index * width
            ax.bar(positions, means, width, yerr=errors, capsize=3, label=method)
        ax.set_xticks(np.arange(len(shots)), [str(shot) for shot in shots])
        ax.set_xlabel("Calibration trials per class")
        ax.set_ylabel(metric.replace("_", " ").title())
        ax.set_title(title)
        ax.legend()
        fig.tight_layout()
        fig.savefig(figure_dir / filename, dpi=160)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5))
    target_subjects = sorted({r["target_subject"] for r in rows})
    for shot in shots:
        differences = []
        for subject in target_subjects:
            values = {
                r["method"]: r["accuracy"] for r in rows
                if r["shots_per_class"] == shot and r["target_subject"] == subject
            }
            if "msfs_finetune" in values and "standard_finetune" in values:
                differences.append(values["msfs_finetune"] - values["standard_finetune"])
        ax.plot(target_subjects[:len(differences)], differences, marker="o", label=f"{shot}-shot/class")
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set_xlabel("Target subject")
    ax.set_ylabel("Accuracy gain, MSFS minus standard fine-tuning")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figure_dir / "msfs_accuracy_gain.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 6))
    positions = np.arange(len(target_subjects))
    width = 0.8 / max(len(shots), 1)
    for shot_index, shot in enumerate(shots):
        values = []
        for subject in target_subjects:
            match = next((r["accuracy"] for r in rows if r["target_subject"] == subject and
                          r["shots_per_class"] == shot and r["method"] == "msfs_finetune"), np.nan)
            values.append(match)
        ax.bar(positions - 0.4 + width / 2 + shot_index * width, values, width, label=f"{shot}-shot/class")
    ax.set_xticks(positions, target_subjects)
    ax.set_xlabel("Target subject")
    ax.set_ylabel("Accuracy")
    ax.set_title("Individual target-subject accuracy with MSFS fine-tuning")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figure_dir / "subject_accuracy.png", dpi=160)
    plt.close(fig)

    if rows:
        representative_shot = min(shots, key=lambda shot: abs(shot - 10))
        confusion = np.zeros((4, 4), dtype=np.float64)
        selected = [r for r in rows if r["shots_per_class"] == representative_shot and r["method"] == "msfs_finetune"]
        for row in selected:
            confusion += np.asarray(json.loads(row["confusion_matrix"]), dtype=float)
        row_sums = confusion.sum(axis=1, keepdims=True)
        normalized = np.divide(confusion, row_sums, out=np.zeros_like(confusion), where=row_sums != 0)
        fig, ax = plt.subplots(figsize=(6, 5))
        image = ax.imshow(normalized, vmin=0, vmax=1, cmap="Blues")
        ax.set_xticks(range(4), ("Left", "Right", "Feet", "Tongue"))
        ax.set_yticks(range(4), ("Left", "Right", "Feet", "Tongue"))
        ax.set_xlabel("Predicted class")
        ax.set_ylabel("True class")
        ax.set_title(f"MSFS confusion matrix, {representative_shot}-shot/class")
        fig.colorbar(image, ax=ax)
        fig.tight_layout()
        fig.savefig(figure_dir / "msfs_confusion_matrix.png", dpi=160)
        plt.close(fig)


def run_transfer_experiment(
    processed_dir,
    output_dir,
    subjects=None,
    shots=(5, 10, 20, 40),
    source_epochs=300,
    finetune_epochs=100,
    batch_size=64,
    seed=42,
    device="auto",
    loss_min=0.5,
    msfs_weight=1.0,
):
    output_dir = Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty transfer output {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset = load_all_subjects(processed_dir, expected_subjects=None)
    subjects = list(subjects or dataset.subject_ids)
    subject_rows, history_rows, source_summary_rows = [], [], []

    for subject_index, target in enumerate(subjects):
        print(f"Source pretraining for {target}")
        target_mask = dataset.subjects == target
        source_idx = np.flatnonzero(~target_mask)
        splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.1, random_state=seed + subject_index)
        train_local, val_local = next(splitter.split(source_idx, dataset.y[source_idx]))
        train_idx, val_idx = source_idx[train_local], source_idx[val_local]
        source_loader = lambda idx, shuffle: DataLoader(
            TensorDataset(torch.from_numpy(dataset.X[idx]), torch.from_numpy(dataset.y[idx])),
            batch_size=batch_size, shuffle=shuffle,
            generator=torch.Generator().manual_seed(seed + subject_index) if shuffle else None,
        )
        source_model = EEGNet(n_channels=dataset.X.shape[1], n_times=dataset.X.shape[2], n_classes=4)
        checkpoint = output_dir / "checkpoints" / f"{target}_source.pth"
        source_result = train_model(
            source_model,
            source_loader(train_idx, True),
            source_loader(val_idx, False),
            TrainConfig(epochs=source_epochs, seed=seed + subject_index, device=device),
            checkpoint_path=checkpoint,
            metadata={
                "target_subject_excluded": target,
                "source_subjects": sorted(set(dataset.subjects[source_idx])),
                "source_fit_trials": len(train_idx),
                "source_validation_trials": len(val_idx),
            },
        )
        source_summary_rows.append({
            "target_subject": target,
            "source_subjects": ",".join(sorted(set(dataset.subjects[source_idx]))),
            "source_total_trials": len(source_idx),
            "source_fit_trials": len(train_idx),
            "source_validation_trials": len(val_idx),
            "selected_epoch": source_result["best_epoch"],
            "best_source_validation_macro_f1": source_result["best_metric"],
            "checkpoint": str(checkpoint),
        })
        for item in source_result["history"]:
            history_rows.append({
                "target_subject": target,
                "shots_per_class": "",
                "method": "source_pretrain",
                "epoch": item["epoch"],
                "train_loss": item["train"]["loss"],
                "train_accuracy": item["train"]["accuracy"],
                "train_macro_f1": item["train"]["macro_f1"],
                "val_loss": item["val"]["loss"],
                "val_accuracy": item["val"]["accuracy"],
                "val_macro_f1": item["val"]["macro_f1"],
                "msfs_loss": 0.0,
                "msfs_batches": 0,
            })
        initial_state = copy.deepcopy(source_result["model"].state_dict())
        for shot in shots:
            fold = make_transfer_fold(dataset, target, shots_per_class=shot, seed=seed + subject_index)
            calibration_x, calibration_y = dataset.X[fold.calibration_indices], dataset.y[fold.calibration_indices]
            test_x, test_y = dataset.X[fold.test_indices], dataset.y[fold.test_indices]
            if set(np.asarray(dataset.subjects[fold.test_indices]).tolist()) != {target}:
                raise AssertionError("target test set contains a source subject")

            zero_model = EEGNet()
            zero_model.load_state_dict(initial_state)
            zero_metrics, zero_latency, _ = MSFSFineTuner.evaluate(zero_model, test_x, test_y)
            source_counts = (len(fold.source_indices), len(train_idx), len(val_idx))
            subject_rows.append(_result_row(target, shot, "zero_shot", zero_metrics, zero_latency, 0.0, *source_counts))

            for method, use_msfs in (("standard_finetune", False), ("msfs_finetune", True)):
                model = EEGNet()
                model.load_state_dict(initial_state)
                output_path = output_dir / "checkpoints" / f"{target}_{shot}_{method}.pth"
                fitter = MSFSFineTuner(
                    model,
                    FineTuneConfig(epochs=finetune_epochs, batch_size=batch_size, seed=seed + subject_index, device=device),
                    MSFSConfig(loss_min=loss_min, weight=msfs_weight),
                )
                trained = fitter.fit(calibration_x, calibration_y, use_msfs=use_msfs, checkpoint_path=output_path)
                metrics, inference_ms, _ = fitter.evaluate(trained["model"], test_x, test_y, device=device if device != "auto" else "cpu")
                subject_rows.append(_result_row(target, shot, method, metrics, inference_ms, trained["train_seconds"], *source_counts))
                for item in trained["history"]:
                    history_rows.append({
                        "target_subject": target,
                        "shots_per_class": shot,
                        "method": method,
                        **item,
                    })

            target_model = EEGNet()
            torch.manual_seed(seed + subject_index)
            target_model.apply(_reset_module_parameters)
            target_path = output_dir / "checkpoints" / f"{target}_{shot}_target_only.pth"
            target_fit = MSFSFineTuner(
                target_model,
                FineTuneConfig(epochs=finetune_epochs, batch_size=batch_size, seed=seed + subject_index, device=device),
                MSFSConfig(loss_min=loss_min, weight=msfs_weight),
            ).fit(calibration_x, calibration_y, use_msfs=False, checkpoint_path=target_path)
            target_metrics, target_latency, _ = MSFSFineTuner.evaluate(target_fit["model"], test_x, test_y, device=device if device != "auto" else "cpu")
            subject_rows.append(_result_row(target, shot, "target_only", target_metrics, target_latency, target_fit["train_seconds"], 0, 0, 0))

    summary_rows = _summary(subject_rows)
    _write_csv(output_dir / "subject_results.csv", subject_rows)
    _write_csv(output_dir / "summary_results.csv", summary_rows)
    _write_csv(output_dir / "training_history.csv", history_rows)
    _write_csv(output_dir / "source_pretraining_summary.csv", source_summary_rows)
    _write_figures(output_dir, subject_rows)
    config = {
        "processed_dir": str(processed_dir), "subjects": subjects, "shots_per_class": list(shots),
        "source_epochs": source_epochs, "finetune_epochs": finetune_epochs,
        "batch_size": batch_size, "seed": seed, "device": device,
        "optimizer": "Adam", "learning_rate": 0.001, "weight_decay": 0.009,
        "msfs": {"loss_min": loss_min, "weight": msfs_weight},
        "unit_of_statistical_analysis": "subject",
        "input_note": "Uses the project's verified 4 s, 1000-sample cue epochs.",
    }
    (output_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    return subject_rows, summary_rows


def _reset_module_parameters(module):
    if hasattr(module, "reset_parameters"):
        module.reset_parameters()


def _result_row(target, shot, method, metrics, inference_ms, train_seconds, source_total_trials,
                source_fit_trials, source_validation_trials):
    report = metrics["classification_report"]
    return {
        "target_subject": target,
        "shots_per_class": shot,
        "method": method,
        "accuracy": metrics["accuracy"],
        "macro_f1": metrics["macro_f1"],
        "kappa": metrics["kappa"],
        "recall_left_hand": report["0"]["recall"],
        "recall_right_hand": report["1"]["recall"],
        "recall_both_feet": report["2"]["recall"],
        "recall_tongue": report["3"]["recall"],
        "confusion_matrix": json.dumps(metrics["confusion_matrix"]),
        "training_seconds": train_seconds,
        "inference_ms_per_trial": inference_ms,
        "source_total_trials": source_total_trials,
        "source_fit_trials": source_fit_trials,
        "source_validation_trials": source_validation_trials,
    }
\n