from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import mne
import numpy as np
from scipy.signal import butter, sosfilt

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "BCICIV_2a_gdf"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"
SUBJECTS = [f"A{i:02d}" for i in range(1, 10)]
EVENT_LABELS = {"769": 0, "770": 1, "771": 2, "772": 3}
CLASS_NAMES = ["Left Hand", "Right Hand", "Both Feet", "Tongue"]
LOW_FREQ, HIGH_FREQ, FILTER_ORDER = 4.0, 38.0, 4
TMIN, TMAX = 0.0, 4.0
EXPECTED_SFREQ, EXPECTED_CHANNELS, EXPECTED_SAMPLES = 250.0, 22, 1000
EXPECTED_TRIALS_PER_CLASS = 72


def load_raw_data(path: str | Path) -> mne.io.BaseRaw:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"找不到原始 GDF 文件: {path}")
    raw = mne.io.read_raw_gdf(str(path), preload=True, verbose=False)
    eog_types = {name: "eog" for name in ("EOG-left", "EOG-central", "EOG-right") if name in raw.ch_names}
    if eog_types:
        raw.set_channel_types(eog_types, verbose=False)
    return raw


def select_eeg_channels(raw: mne.io.BaseRaw) -> mne.io.BaseRaw:
    raw_eeg = raw.copy().pick("eeg")
    if len(raw_eeg.ch_names) != EXPECTED_CHANNELS:
        raise ValueError(f"预期 {EXPECTED_CHANNELS} 个 EEG 通道，实际 {len(raw_eeg.ch_names)} 个: {raw_eeg.ch_names}")
    sfreq = float(raw_eeg.info["sfreq"])
    if not np.isclose(sfreq, EXPECTED_SFREQ):
        raise ValueError(f"预期采样率 {EXPECTED_SFREQ} Hz，实际 {sfreq} Hz")
    print(f"EEG通道数={len(raw_eeg.ch_names)}, sfreq={sfreq} Hz")
    print(f"通道顺序: {raw_eeg.ch_names}")
    return raw_eeg


def causal_bandpass_filter(raw: mne.io.BaseRaw) -> mne.io.BaseRaw:
    """连续数据因果滤波；不使用 filtfilt 或零相位滤波。"""
    sos = butter(FILTER_ORDER, [LOW_FREQ, HIGH_FREQ], btype="bandpass", fs=float(raw.info["sfreq"]), output="sos")
    filtered = raw.copy()
    filtered._data = sosfilt(sos, raw.get_data(), axis=-1)
    return filtered


def extract_epochs(raw: mne.io.BaseRaw) -> tuple[np.ndarray, np.ndarray]:
    events, annotation_event_id = mne.events_from_annotations(raw, verbose=False)
    missing = [key for key in EVENT_LABELS if key not in annotation_event_id]
    if missing:
        raise ValueError(f"缺少运动想象事件 {missing}；实际 annotation: {list(annotation_event_id)}")
    selected_event_id = {key: annotation_event_id[key] for key in EVENT_LABELS}
    epochs = mne.Epochs(raw, events, event_id=selected_event_id, tmin=TMIN, tmax=TMAX,
                        baseline=None, preload=True, picks="eeg", event_repeated="error", verbose=False)
    # 250 Hz 下 [0,4] 秒包含 1001 个端点采样；去掉最后一个点得到 1000 点。
    X = epochs.get_data(copy=True)[..., :-1].astype(np.float32)
    code_to_label = {annotation_event_id[event_code]: label for event_code, label in EVENT_LABELS.items()}
    y = np.asarray([code_to_label[int(code)] for code in epochs.events[:, 2]], dtype=np.int64)
    return X, y


def check_dataset(X: np.ndarray, y: np.ndarray, subject_id: str, strict_trial_count: bool = True) -> None:
    if X.ndim != 3:
        raise ValueError(f"X 应为 (trials, channels, samples)，实际 {X.shape}")
    if X.shape[1:] != (EXPECTED_CHANNELS, EXPECTED_SAMPLES):
        raise ValueError(f"每个 trial 应为 ({EXPECTED_CHANNELS}, {EXPECTED_SAMPLES})，实际 {X.shape[1:]}")
    if len(X) != len(y):
        raise ValueError(f"X/y 数量不一致: {len(X)} vs {len(y)}")
    if not np.isfinite(X).all():
        raise ValueError("X 中存在 NaN 或 Inf")
    if not np.isin(y, [0, 1, 2, 3]).all():
        raise ValueError(f"标签超出 0–3: {np.unique(y)}")
    counts = np.bincount(y, minlength=4)
    print(f"{subject_id}: X={X.shape}, y={y.shape}")
    for name, count in zip(CLASS_NAMES, counts):
        print(f"  {name}: {int(count)}")
    if strict_trial_count and not np.array_equal(counts, np.full(4, EXPECTED_TRIALS_PER_CLASS)):
        raise ValueError(f"{subject_id} 类别数量异常：预期每类 72，实际 {counts.tolist()}")


def process_subject(subject_id: str, raw_dir: str | Path = RAW_DIR, output_dir: str | Path = OUTPUT_DIR,
                    session: str = "T", overwrite: bool = False, strict_trial_count: bool = True) -> Path:
    subject_id = subject_id.upper()
    if subject_id not in SUBJECTS:
        raise ValueError(f"不支持的受试者编号: {subject_id}")
    raw_path = Path(raw_dir) / f"{subject_id}{session}.gdf"
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{subject_id}{session}_processed.npz"
    if output_path.exists() and not overwrite:
        print(f"[跳过] 已存在: {output_path}；如需重做请使用 --overwrite")
        return output_path

    print(f"\n{'=' * 56}\n开始处理 {subject_id}{session}\n{'=' * 56}")
    raw = load_raw_data(raw_path)
    raw_eeg = select_eeg_channels(raw)
    filtered = causal_bandpass_filter(raw_eeg)
    X, y = extract_epochs(filtered)
    check_dataset(X, y, subject_id, strict_trial_count)
    np.savez_compressed(
        output_path, X=X, y=y, sfreq=float(raw_eeg.info["sfreq"]),
        ch_names=np.asarray(raw_eeg.ch_names, dtype=str),
        event_labels=np.asarray(CLASS_NAMES, dtype=str), subject_id=np.asarray(subject_id),
        session=np.asarray(session), filter_type=np.asarray("causal_butterworth_sosfilt"),
        filter_band=np.asarray([LOW_FREQ, HIGH_FREQ], dtype=np.float32),
        filter_order=np.asarray(FILTER_ORDER, dtype=np.int64),
        tmin=np.asarray(TMIN, dtype=np.float32), tmax=np.asarray(TMAX, dtype=np.float32),
    )
    print(f"保存完成: {output_path}")
    return output_path


def process_all_subjects(subjects: Iterable[str] = SUBJECTS, raw_dir: str | Path = RAW_DIR,
                         output_dir: str | Path = OUTPUT_DIR, session: str = "T",
                         overwrite: bool = False, strict_trial_count: bool = True) -> dict[str, str]:
    results: dict[str, str] = {}
    for subject_id in subjects:
        subject_id = subject_id.upper()
        try:
            path = process_subject(subject_id, raw_dir, output_dir, session, overwrite, strict_trial_count)
            results[subject_id] = f"OK: {path}"
        except Exception as exc:
            results[subject_id] = f"FAILED: {type(exc).__name__}: {exc}"
            print(f"\n[失败] {subject_id}: {results[subject_id]}")
    print("\n批量预处理汇总:")
    for subject_id, status in results.items():
        print(f"{subject_id}: {status}")
    failed = [sid for sid, status in results.items() if status.startswith("FAILED")]
    if failed:
        raise RuntimeError(f"以下受试者预处理失败: {failed}")
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="BCI IV 2a 多受试者 MI EEG 因果预处理")
    parser.add_argument("--subjects", nargs="+", default=SUBJECTS, choices=SUBJECTS)
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--session", choices=["T", "E"], default="T")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--allow-nonstandard-count", action="store_true",
                        help="不强制要求每类恰好 72 个 trial")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    process_all_subjects(args.subjects, args.raw_dir, args.output_dir, args.session,
                         args.overwrite, not args.allow_nonstandard_count)


if __name__ == "__main__":
    main()
