import numpy as np
import pytest

from scripts.validate_multisubject_dataset import validate_dataset


def _write_subject(path, subject, trials_per_class=3):
    y = np.repeat(np.arange(4), trials_per_class)
    rng = np.random.default_rng(int(subject[-2:]))
    X = rng.normal(size=(len(y), 22, 1000)).astype(np.float32)
    np.savez_compressed(
        path / f"{subject}T_processed.npz",
        X=X,
        y=y,
        sfreq=np.float64(250.0),
        ch_names=np.asarray([f"EEG{i:02d}" for i in range(22)]),
    )


def test_loader_combines_nine_subjects_and_validates_loso(tmp_path):
    for i in range(1, 10):
        _write_subject(tmp_path, f"A{i:02d}", trials_per_class=3)

    report = validate_dataset(
        tmp_path, expected_trials=12, shot_values=(1, 2)
    )
    assert report["status"] == "passed"
    assert report["X_shape"] == [108, 22, 1000]
    assert report["n_subjects"] == 9
    assert all(
        item["status"] == "passed"
        for item in report["loso_split_checks"].values()
    )


def test_loader_rejects_inconsistent_channel_order(tmp_path):
    for i in range(1, 10):
        _write_subject(tmp_path, f"A{i:02d}", trials_per_class=3)

    path = tmp_path / "A09T_processed.npz"
    with np.load(path, allow_pickle=False) as data:
        X, y, sfreq = data["X"], data["y"], data["sfreq"]

    wrong_names = np.asarray([f"EEG{i:02d}" for i in reversed(range(22))])
    np.savez_compressed(
        path, X=X, y=y, sfreq=sfreq, ch_names=wrong_names
    )

    with pytest.raises(ValueError, match="通道名称或顺序不一致"):
        validate_dataset(
            tmp_path, expected_trials=12, shot_values=(1, 2)
        )
