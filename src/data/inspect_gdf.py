
from pathlib import Path
import mne
import numpy as np

# 1. 指定数据文件
DATA_PATH = Path(
    r"E:\bci_codes\mi_online_classification\data\raw\BCICIV_2a_gdf\A01T.gdf"
)

if not DATA_PATH.exists():
    raise FileNotFoundError(f"找不到数据文件：{DATA_PATH}")

# 2. 读取 GDF 文件
print("=" * 60)
print("正在读取 GDF 文件...")
raw = mne.io.read_raw_gdf(
    str(DATA_PATH),
    preload=False,
    verbose=False
)

# 手动指定 EOG 通道类型
raw.set_channel_types({
    "EOG-left": "eog",
    "EOG-central": "eog",
    "EOG-right": "eog"
})

# 3. 查看基本信息
print("\n【原始数据基本信息】")
print("采样率:", raw.info["sfreq"], "Hz")
print("通道总数:", len(raw.ch_names))
print("数据时长:", round(raw.times[-1], 2), "秒")
print("通道名称:")
for i, name in enumerate(raw.ch_names):
    print(f"  {i + 1:02d}. {name}")

# 4. 查看通道类型
print("\n【通道类型统计】")
print(raw.get_channel_types())

# 5. 查看原始事件标记
print("\n【原始标注信息】")
print("标注数量:", len(raw.annotations))

descriptions, counts = np.unique(
    raw.annotations.description,
    return_counts=True
)

for description, count in zip(descriptions, counts):
    print(f"事件 {description}: {count} 次")

# 6. 将标注转换为 MNE 事件
events, event_id = mne.events_from_annotations(
    raw,
    verbose=False
)

print("\n【事件映射关系】")
print(event_id)

print("\n【事件数量统计】")
event_counts = np.bincount(events[:, 2])

for name, code in event_id.items():
    print(f"{name}: {event_counts[code]} 次")

print("\n事件矩阵形状:", events.shape)
print("事件矩阵前三行:")
print(events[:3])

print("\nGDF 文件读取完成！")
