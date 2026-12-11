import numpy as np
import pytest

from src.data.multi_subject_dataset import EEGDataset
from src.transfer.subject_split import (
    make_transfer_fold,
    iter_loso_transfer_folds,
)


def make_toy_dataset(n_subjects=3, trials_per_class=12):
    rng = np.random.default_rng(7)
    X_parts, y_parts, subject_parts = [], [], []
    for subject_idx in range(1, n_subjects + 1):
        subject = f"A{subject_idx:02d}"
        y = np.repeat(np.arange(4), trials_per_class)
        X = rng.normal(size=(len(y), 22, 1000)).astype(np.float32)
        X_parts.append(X)
        y_parts.append(y)
        subject_parts.append(np.full(len(y), subject))
    return EEGDataset(
        X=np.concatenate(X_parts),
        y=np.concatenate(y_parts),
        subjects=np.concatenate(subject_parts),
        sfreq=250.0,
    )


def test_target_calibration_has_exact_shots_per_class():
    ds = make_toy_dataset()
    fold = make_transfer_fold(ds, "A01", shots_per_class=3, seed=11)

    y_cal = ds.y[fold.calibration_indices]
    assert np.array_equal(np.bincount(y_cal, minlength=4), [3, 3, 3, 3])


def test_source_target_are_subject_disjoint():
    ds = make_toy_dataset()
    fold = make_transfer_fold(ds, "A02", shots_per_class=2, seed=11)

    assert set(ds.subjects[fold.source_indices]) == {"A01", "A03"}
    assert set(ds.subjects[fold.calibration_indices]) == {"A02"}
    assert set(ds.subjects[fold.test_indices]) == {"A02"}


def test_no_trial_overlap_and_complete_target_partition():
    ds = make_toy_dataset()
    fold = make_transfer_fold(ds, "A03", shots_per_class=4, seed=19)

    assert not set(fold.calibration_indices) & set(fold.test_indices)
    target_indices = set(np.flatnonzero(ds.subjects == "A03"))
    assert set(fold.calibration_indices) | set(fold.test_indices) == target_indices


def test_loso_generates_one_fold_per_subject():
    ds = make_toy_dataset()
    folds = list(iter_loso_transfer_folds(ds, shots_per_class=2, seed=100))
    assert len(folds) == 3
    assert {fold.target_subject for fold in folds} == {"A01", "A02", "A03"}


def test_rejects_too_many_shots():
    ds = make_toy_dataset(trials_per_class=5)
    with pytest.raises(ValueError):
        make_transfer_fold(ds, "A01", shots_per_class=5)


def test_seed_is_reproducible():
    ds = make_toy_dataset()
    f1 = make_transfer_fold(ds, "A01", shots_per_class=3, seed=123)
    f2 = make_transfer_fold(ds, "A01", shots_per_class=3, seed=123)
    assert np.array_equal(f1.calibration_indices, f2.calibration_indices)
