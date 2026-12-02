
from pathlib import Path
from scipy.signal import butter, sosfilt
import mne
import numpy as np


# ==================================================
# 1. 路径配置
# ==================================================

PROJECT_ROOT = Path(r"E:\bci_codes\mi_online_classification")

RAW_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "BCICIV_2a_gdf"
    / "A01T.gdf"
)

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_PATH = OUTPUT_DIR / "A01T_processed.npz"


# ==================================================
# 2. 实验参数
# ==================================================

# 四种运动想象任务对应的原始事件代码
EVENT_LABELS = {
    "769": 0,  # Left Hand
    "770": 1,  # Right Hand
    "771": 2,  # Both Feet
    "772": 3,  # Tongue
}

# 滤波频段
LOW_FREQ = 4.0
HIGH_FREQ = 38.0

# Trial 提取时间窗口
TMIN = 0.0
TMAX = 4.0

# 目标采样率
SFREQ = 250


# ==================================================
# 3. 读取原始 GDF 数据
# ==================================================

def load_raw_data(path):
    print("\n[1] 正在读取原始 GDF 数据...")

    if not path.exists():
        raise FileNotFoundError(f"找不到文件: {path}")

    raw = mne.io.read_raw_gdf(
        str(path),
        preload=True,
        verbose=False
    )

    # 手动修正 EOG 通道类型
    raw.set_channel_types({
        "EOG-left": "eog",
        "EOG-central": "eog",
        "EOG-right": "eog"
    })

    print("采样率:", raw.info["sfreq"])
    print("原始通道数量:", len(raw.ch_names))

    return raw


# ==================================================
# 4. EEG 通道选择
# ==================================================

def select_eeg_channels(raw):
    print("\n[2] 正在选择 EEG 通道...")

    raw_eeg = raw.copy().pick("eeg")

    print("EEG 通道数量:", len(raw_eeg.ch_names))
    print("EEG 通道:", raw_eeg.ch_names)

    if len(raw_eeg.ch_names) != 22:
        raise ValueError(
            f"预期 22 个 EEG 通道，实际为 {len(raw_eeg.ch_names)}"
        )

    return raw_eeg


# ==================================================
# 5. 带通滤波
# ==================================================

# def bandpass_filter(raw):
#     print("\n[3] 正在进行带通滤波...")

#     raw_filtered = raw.copy()

#     raw_filtered.filter(
#         l_freq=LOW_FREQ,
#         h_freq=HIGH_FREQ,
#         picks="eeg",
#         method="fir",
#         phase="zero",
#         verbose=False
#     )

#     print(f"滤波范围: {LOW_FREQ}-{HIGH_FREQ} Hz")

#     return raw_filtered

def bandpass_filter(raw):
    print("\n[3] 正在进行因果带通滤波...")

    sfreq = raw.info["sfreq"]

    # 设计 Butterworth 带通滤波器
    sos = butter(
        N=4,
        Wn=[LOW_FREQ, HIGH_FREQ],
        btype="bandpass",
        fs=sfreq,
        output="sos"
    )

    # 获取连续 EEG 数据
    data = raw.get_data()

    # 沿时间轴执行因果滤波
    filtered_data = sosfilt(
        sos,
        data,
        axis=-1
    )

    # 将滤波后的数据写入 Raw 对象
    raw_filtered = raw.copy()
    raw_filtered._data = filtered_data

    print(f"滤波范围: {LOW_FREQ}-{HIGH_FREQ} Hz")
    print("滤波器: 4阶 Butterworth IIR")
    print("滤波模式: Causal (sosfilt)")

    return raw_filtered


# ==================================================
# 6. 事件提取和 Trial 切分
# ==================================================

def extract_epochs(raw):
    print("\n[4] 正在提取运动想象 Trial...")

    events, event_id_all = mne.events_from_annotations(
        raw,
        verbose=False
    )

    # 只选择四种运动想象事件
    event_id = {
        event_name: event_id_all[event_name]
        for event_name in EVENT_LABELS
        if event_name in event_id_all
    }

    if len(event_id) != 4:
        raise ValueError(
            f"没有找到完整的四类事件，实际找到: {event_id}"
        )

    epochs = mne.Epochs(
        raw,
        events,
        event_id=event_id,
        tmin=TMIN,
        tmax=TMAX,
        baseline=None,
        preload=True,
        picks="eeg",
        event_repeated="error",
        verbose=False
    )

    # 获取 EEG 数据
    X = epochs.get_data(copy=True)

    # 统一为 4 秒 × 250 Hz = 1000 个采样点
    X = X[..., :-1]

    # 获取原始事件代码并映射为 0、1、2、3
    original_event_codes = epochs.events[:, 2]

    reverse_event_id = {
        internal_code: event_name
        for event_name, internal_code in event_id.items()
    }

    y = np.array([
        EVENT_LABELS[reverse_event_id[code]]
        for code in original_event_codes
    ], dtype=np.int64)

    print("Trial 数量:", len(epochs))
    print("X 形状:", X.shape)
    print("y 形状:", y.shape)

    return X, y


# ==================================================
# 7. 检查数据集
# ==================================================

def check_dataset(X, y):
    print("\n[5] 正在检查数据集...")

    print("数据形状:", X.shape)
    print("标签形状:", y.shape)
    print("数据类型:", X.dtype)
    print("数据最小值:", np.min(X))
    print("数据最大值:", np.max(X))

    classes, counts = np.unique(y, return_counts=True)

    class_names = {
        0: "Left Hand",
        1: "Right Hand",
        2: "Both Feet",
        3: "Tongue"
    }

    print("\n类别分布:")

    for label, count in zip(classes, counts):
        print(f"{class_names[label]}: {count}")

    if X.shape != (288, 22, 1000):
        raise ValueError(
            f"数据形状与当前预期不符: {X.shape}"
        )

    if len(classes) != 4:
        raise ValueError("没有找到完整的四个类别")

    if not np.isfinite(X).all():
        raise ValueError("数据中存在 NaN 或 Inf")


# ==================================================
# 8. 保存预处理结果
# ==================================================

def save_dataset(X, y):
    print("\n[6] 正在保存数据集...")

    np.savez_compressed(
        OUTPUT_PATH,
        X=X.astype(np.float32),
        y=y,
        sfreq=SFREQ,
        ch_names=np.array(
            mne.io.read_raw_gdf(
                str(RAW_PATH),
                preload=False,
                verbose=False
            ).ch_names[:22]
        ),
        event_labels=np.array([
            "Left Hand",
            "Right Hand",
            "Both Feet",
            "Tongue"
        ])
    )

    print("保存位置:", OUTPUT_PATH)


# ==================================================
# 9. 主程序
# ==================================================

def main():

    raw = load_raw_data(RAW_PATH)

    raw_eeg = select_eeg_channels(raw)

    raw_filtered = bandpass_filter(raw_eeg)

    X, y = extract_epochs(raw_filtered)

    check_dataset(X, y)

    save_dataset(X, y)

    print("\n===================================")
    print("EEG 数据预处理完成！")
    print("===================================")


if __name__ == "__main__":
    main()
