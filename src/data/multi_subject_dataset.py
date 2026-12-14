from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Iterable

import numpy as np


SUBJECT_PATTERN = re.compile(r"(A\d{2})", re.IGNORECASE)
N_CLASSES = 4


@dataclass
class EEGDataset:
    """合并后的多受试者 EEG trial 数据。

    X: (n_trials, n_channels, n_samples)
    y: (n_trials,), 类别编码 0..3
    subjects: (n_trials,), 例如 A01、A02
    """
    X: np.ndarray
    y: np.ndarray
    subjects: np.ndarray
    ch_names: np.ndarray | None = None
    sfreq: float | None = None

    def __post_init__(self) -> None:
        self.X = np.asarray(self.X, dtype=np.float32)
        self.y = np.asarray(self.y, dtype=np.int64)
        self.subjects = np.asarray(self.subjects, dtype=str)

        if self.X.ndim != 3:
            raise ValueError(
                f"X 应为 (trials, channels, samples)，实际形状: {self.X.shape}"
            )
        if self.y.ndim != 1 or self.subjects.ndim != 1:
            raise ValueError("y 和 subjects 必须是一维数组")
        if len(self.X) != len(self.y) or len(self.y) != len(self.subjects):
            raise ValueError("X、y、subjects 的 trial 数量不一致")
        if not np.isfinite(self.X).all():
            raise ValueError("X 中存在 NaN 或 Inf")
        if not np.isin(self.y, np.arange(N_CLASSES)).all():
            raise ValueError("标签必须是 0、1、2、3")

    @property
    def subject_ids(self) -> list[str]:
        return sorted(np.unique(self.subjects).tolist())

    def indices_for_subjects(self, subject_ids: Iterable[str]) -> np.ndarray:
        wanted = np.asarray(list(subject_ids), dtype=str)
        return np.flatnonzero(np.isin(self.subjects, wanted))

    def subset(self, indices: np.ndarray) -> "EEGDataset":
        indices = np.asarray(indices, dtype=np.int64)
        return EEGDataset(
            X=self.X[indices],
            y=self.y[indices],
            subjects=self.subjects[indices],
            ch_names=self.ch_names,
            sfreq=self.sfreq,
        )


def _subject_id_from_path(path: Path) -> str:
    match = SUBJECT_PATTERN.search(path.name)
    if match is None:
        raise ValueError(
            f"无法从文件名识别受试者编号: {path.name}；"
            "文件名应包含 A01、A02 等编号"
        )
    return match.group(1).upper()


def load_processed_subject(path: str | Path) -> EEGDataset:
    """读取单个受试者的预处理 NPZ 文件。

    兼容现有 preprocess.py 产生的 X、y、sfreq、ch_names 字段。
    不读取原始 GDF，也不在这里拟合任何归一化参数。
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)

    subject_id = _subject_id_from_path(path)

    with np.load(path, allow_pickle=False) as data:
        required = {"X", "y"}
        missing = required.difference(data.files)
        if missing:
            raise KeyError(f"{path.name} 缺少字段: {sorted(missing)}")

        X = np.asarray(data["X"], dtype=np.float32)
        y = np.asarray(data["y"], dtype=np.int64)
        sfreq = float(data["sfreq"]) if "sfreq" in data.files else None
        ch_names = (
            np.asarray(data["ch_names"]).astype(str)
            if "ch_names" in data.files else None
        )

    # 兼容 EEGNet 常见的 (N, 1, C, T) 存储形式。
    if X.ndim == 4 and X.shape[1] == 1:
        X = X[:, 0, :, :]

    subjects = np.full(
    len(y),
    subject_id,
    dtype=f"<U{len(subject_id)}"
)
    return EEGDataset(X=X, y=y, subjects=subjects,
                      ch_names=ch_names, sfreq=sfreq)


def load_all_subjects(
    processed_dir: str | Path,
    pattern: str = "A??T_processed.npz",
    expected_subjects: Iterable[str] | None = None,
) -> EEGDataset:
    """加载预处理目录中的多个受试者训练集文件。

    默认只匹配 A01T_processed.npz ... A09T_processed.npz，
    避免将不同 session 或测试数据无意混入训练数据。
    """
    processed_dir = Path(processed_dir)
    paths = sorted(processed_dir.glob(pattern))
    if not paths:
        raise FileNotFoundError(
            f"在 {processed_dir} 中没有找到匹配 {pattern!r} 的文件"
        )

    datasets = [load_processed_subject(path) for path in paths]
    found = [ds.subject_ids[0] for ds in datasets]

    if len(found) != len(set(found)):
        raise ValueError(f"发现重复受试者文件: {found}")

    if expected_subjects is not None:
        expected = {str(s).upper() for s in expected_subjects}
        actual = set(found)
        if actual != expected:
            raise ValueError(
                f"受试者文件不完整。缺少: {sorted(expected-actual)}；"
                f"多出: {sorted(actual-expected)}"
            )

    channel_shapes = {ds.X.shape[1:] for ds in datasets}
    if len(channel_shapes) != 1:
        raise ValueError(f"不同受试者的数据维度不一致: {channel_shapes}")

    sfreqs = {ds.sfreq for ds in datasets if ds.sfreq is not None}
    if len(sfreqs) > 1:
        raise ValueError(f"不同受试者采样率不一致: {sfreqs}")

    channel_names = [
        tuple(ds.ch_names.tolist()) if ds.ch_names is not None else None
        for ds in datasets
    ]
    known_names = {names for names in channel_names if names is not None}
    if len(known_names) > 1:
        raise ValueError("不同受试者的 EEG 通道名称或顺序不一致")

    return EEGDataset(
        X=np.concatenate([ds.X for ds in datasets], axis=0),
        y=np.concatenate([ds.y for ds in datasets], axis=0),
        subjects=np.concatenate([ds.subjects for ds in datasets], axis=0),
        ch_names=datasets[0].ch_names,
        sfreq=next(iter(sfreqs)) if sfreqs else None,
    )
