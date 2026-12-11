from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import numpy as np

from src.data.multi_subject_dataset import EEGDataset


@dataclass(frozen=True)
class TransferFold:
    """一个 LOSO 迁移学习折。

    source_indices: 其余 8 名受试者的全部训练 trial
    calibration_indices: 目标受试者用于少样本微调的 trial
    test_indices: 目标受试者独立留出的 trial
    """
    target_subject: str
    source_subjects: tuple[str, ...]
    source_indices: np.ndarray
    calibration_indices: np.ndarray
    test_indices: np.ndarray
    shots_per_class: int
    seed: int

    def validate(self) -> None:
        source = set(self.source_indices.tolist())
        calibration = set(self.calibration_indices.tolist())
        test = set(self.test_indices.tolist())

        if source & calibration or source & test or calibration & test:
            raise AssertionError("source/calibration/test 存在样本交叉")
        if not calibration or not test or not source:
            raise AssertionError("source、calibration、test 均不能为空")


def make_transfer_fold(
    dataset: EEGDataset,
    target_subject: str,
    shots_per_class: int,
    seed: int = 42,
    n_classes: int = 4,
) -> TransferFold:
    """构造一个目标受试者少样本迁移学习实验折。

    对目标受试者：每类随机抽取 shots_per_class 个 trial 做校准，
    其余 trial 全部作为独立测试集。
    对其他受试者：所有 trial 作为源域训练数据。

    注意：如果数据来自 BCI IV 2a 的 T session，
    该划分是同一 session 内的 trial-level 留出测试，
    不能等同于跨 session 测试。
    """
    target_subject = target_subject.upper()
    if target_subject not in dataset.subject_ids:
        raise ValueError(
            f"目标受试者 {target_subject} 不在数据集中；"
            f"可用受试者: {dataset.subject_ids}"
        )
    if shots_per_class < 1:
        raise ValueError("shots_per_class 必须 >= 1")

    target_mask = dataset.subjects == target_subject
    target_indices = np.flatnonzero(target_mask)
    source_indices = np.flatnonzero(~target_mask)

    rng = np.random.default_rng(seed)
    calibration_parts: list[np.ndarray] = []
    test_parts: list[np.ndarray] = []

    for class_id in range(n_classes):
        class_indices = target_indices[dataset.y[target_indices] == class_id]
        if len(class_indices) <= shots_per_class:
            raise ValueError(
                f"{target_subject} 类别 {class_id} 只有 {len(class_indices)} 个样本，"
                f"无法抽取 {shots_per_class} 个校准样本并保留测试样本"
            )

        shuffled = rng.permutation(class_indices)
        calibration_parts.append(shuffled[:shots_per_class])
        test_parts.append(shuffled[shots_per_class:])

    calibration_indices = np.sort(np.concatenate(calibration_parts))
    test_indices = np.sort(np.concatenate(test_parts))
    source_subjects = tuple(
        subject for subject in dataset.subject_ids
        if subject != target_subject
    )

    fold = TransferFold(
        target_subject=target_subject,
        source_subjects=source_subjects,
        source_indices=np.sort(source_indices),
        calibration_indices=calibration_indices,
        test_indices=test_indices,
        shots_per_class=shots_per_class,
        seed=seed,
    )
    fold.validate()
    return fold


def iter_loso_transfer_folds(
    dataset: EEGDataset,
    shots_per_class: int,
    seed: int = 42,
) -> Iterator[TransferFold]:
    """依次将每名受试者作为目标域，生成完整 LOSO 迁移实验折。"""
    for subject_index, target_subject in enumerate(dataset.subject_ids):
        # 不同目标受试者使用不同但可复现的随机种子。
        fold_seed = seed + subject_index
        yield make_transfer_fold(
            dataset=dataset,
            target_subject=target_subject,
            shots_per_class=shots_per_class,
            seed=fold_seed,
        )
