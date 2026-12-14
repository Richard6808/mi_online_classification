from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.data.multi_subject_dataset import load_all_subjects
from src.transfer.subject_split import iter_loso_transfer_folds


def validate_dataset(
    processed_dir: str | Path,
    expected_trials: int = 288,
    shot_values: tuple[int, ...] = (5, 10, 20, 40),
) -> dict:
    """Load all nine subjects and validate data integrity and LOSO splits."""
    dataset = load_all_subjects(
        processed_dir,
        expected_subjects=[f"A{i:02d}" for i in range(1, 10)],
    )

    report = {
        "n_trials": int(len(dataset.y)),
        "n_subjects": len(dataset.subject_ids),
        "subject_ids": dataset.subject_ids,
        "X_shape": list(dataset.X.shape),
        "X_dtype": str(dataset.X.dtype),
        "y_shape": list(dataset.y.shape),
        "sfreq": dataset.sfreq,
        "ch_names": dataset.ch_names.tolist() if dataset.ch_names is not None else None,
        "subjects": {},
    }

    if dataset.X.shape[1:] != (22, 1000):
        raise ValueError(
            f"期望每个 trial 为 (22, 1000)，实际为 {dataset.X.shape[1:]}"
        )
    if len(dataset.y) != 9 * expected_trials:
        raise ValueError(
            f"期望总 trial 数 {9 * expected_trials}，实际为 {len(dataset.y)}"
        )
    if dataset.sfreq is not None and not np.isclose(dataset.sfreq, 250.0):
        raise ValueError(f"期望采样率 250 Hz，实际为 {dataset.sfreq}")
    if not np.isfinite(dataset.X).all():
        raise ValueError("数据包含 NaN 或 Inf")

    for subject in dataset.subject_ids:
        idx = np.flatnonzero(dataset.subjects == subject)
        counts = np.bincount(dataset.y[idx], minlength=4)
        if len(idx) != expected_trials:
            raise ValueError(
                f"{subject}: 期望 {expected_trials} trials，实际 {len(idx)}"
            )
        if not np.array_equal(counts, np.full(4, expected_trials // 4)):
            raise ValueError(
                f"{subject}: 四类数量不符合预期，实际 {counts.tolist()}"
            )
        report["subjects"][subject] = {
            "n_trials": int(len(idx)),
            "class_counts_0_3": counts.tolist(),
        }

    split_checks = {}
    for shots in shot_values:
        folds = list(
            iter_loso_transfer_folds(
                dataset, shots_per_class=shots, seed=2026
            )
        )
        for fold in folds:
            fold.validate()
            source_subjects = set(dataset.subjects[fold.source_indices].tolist())
            cal_subjects = set(dataset.subjects[fold.calibration_indices].tolist())
            test_subjects = set(dataset.subjects[fold.test_indices].tolist())

            if source_subjects != set(fold.source_subjects):
                raise AssertionError(
                    f"{fold.target_subject}: source subject 集合不匹配"
                )
            if (
                cal_subjects != {fold.target_subject}
                or test_subjects != {fold.target_subject}
            ):
                raise AssertionError(
                    f"{fold.target_subject}: target subject 划分错误"
                )
            if len(fold.calibration_indices) != 4 * shots:
                raise AssertionError(
                    f"{fold.target_subject}: calibration 数量错误"
                )
            expected_test = 4 * (expected_trials // 4 - shots)
            if len(fold.test_indices) != expected_test:
                raise AssertionError(
                    f"{fold.target_subject}: test 数量错误"
                )

        split_checks[str(shots)] = {
            "folds": len(folds),
            "calibration_trials_per_fold": 4 * shots,
            "test_trials_per_fold": 4 * (expected_trials // 4 - shots),
            "status": "passed",
        }

    report["loso_split_checks"] = split_checks
    report["status"] = "passed"
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate the 9-subject BCI IV 2a processed dataset."
    )
    parser.add_argument("--processed-dir", default="data/processed")
    parser.add_argument("--expected-trials", type=int, default=288)
    parser.add_argument("--report", default="results/dataset_validation.json")
    args = parser.parse_args()

    report = validate_dataset(args.processed_dir, args.expected_trials)
    print(json.dumps(report, ensure_ascii=False, indent=2))

    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\n验证报告已保存: {report_path}")


if __name__ == "__main__":
    main()
