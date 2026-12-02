
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfilt


# 读取已经预处理的原始连续数据？
# 注意：这里需要重新从 GDF 读取连续 EEG，
# 因为 NPZ 中保存的是已经切分的 Trial。

import mne


PROJECT_ROOT = Path(
    r"E:\bci_codes\mi_online_classification"
)

GDF_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "BCICIV_2a_gdf"
    / "A01T.gdf"
)

# 读取连续数据
raw = mne.io.read_raw_gdf(
    str(GDF_PATH),
    preload=True,
    verbose=False
)

raw.set_channel_types({
    "EOG-left": "eog",
    "EOG-central": "eog",
    "EOG-right": "eog"
})

raw.pick("eeg")

data = raw.get_data()

sfreq = raw.info["sfreq"]

# 设计滤波器
sos = butter(
    4,
    [4.0, 38.0],
    btype="bandpass",
    fs=sfreq,
    output="sos"
)

# 方法一：一次性滤波
filtered_full = sosfilt(
    sos,
    data,
    axis=-1
)

# 方法二：分块滤波，保留状态
chunk_size = 250  # 每块 1 秒

filtered_stream = np.zeros_like(data)

# 初始化每个 EEG 通道的滤波器状态
zi = np.zeros(
    (sos.shape[0], data.shape[0], 2)
)

for start in range(0, data.shape[1], chunk_size):

    end = min(start + chunk_size, data.shape[1])

    chunk = data[:, start:end]

    filtered_chunk, zi = sosfilt(
        sos,
        chunk,
        axis=-1,
        zi=zi
    )

    filtered_stream[:, start:end] = filtered_chunk

# 比较两种结果
difference = np.abs(
    filtered_full - filtered_stream
)

print("整段滤波形状:", filtered_full.shape)
print("分块滤波形状:", filtered_stream.shape)

print("最大绝对误差:", np.max(difference))
print("平均绝对误差:", np.mean(difference))

print("\n在线分块滤波一致性测试完成！")
