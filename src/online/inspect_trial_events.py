
import mne
import numpy as np
from collections import Counter

file_path = (
    r"E:\bci_codes\mi_online_classification"
    r"\data\raw\BCICIV_2a_gdf\A01T.gdf"
)

raw = mne.io.read_raw_gdf(
    file_path,
    preload=False,
    verbose="ERROR"
)

print("=" * 60)
print("GDF 基本信息")
print("=" * 60)
print("采样率:", raw.info["sfreq"])
print("总采样点:", raw.n_times)
print("首样本索引:", raw.first_samp)

events, event_id = mne.events_from_annotations(
    raw,
    event_id=None,
    verbose="ERROR"
)

# 反向映射：MNE event integer -> annotation description
id_to_desc = {v: k for k, v in event_id.items()}

counts = Counter(events[:, 2])

print("\n" + "=" * 60)
print("事件数量统计")
print("=" * 60)

for event_code, count in sorted(counts.items()):
    desc = id_to_desc.get(event_code, "Unknown")
    print(f"{desc:>10s} | 数量: {count:4d}")

# 重点查看 Trial 相关事件
target_codes = {
    "768", "769", "770", "771", "772",
    "783", "1023", "32766"
}

selected = []

for sample, _, code in events:
    desc = id_to_desc.get(code, "")
    if desc in target_codes:
        selected.append((sample, desc))

selected.sort(key=lambda x: x[0])

print("\n" + "=" * 60)
print("前 40 个关键事件")
print("=" * 60)

for sample, desc in selected[:40]:
    relative_sample = sample - raw.first_samp
    time_sec = relative_sample / raw.info["sfreq"]

    print(
        f"code={desc:>5s} | "
        f"sample={relative_sample:8d} | "
        f"time={time_sec:9.3f}s"
    )

# 检查 768 与类别提示事件之间的间隔
trial_starts = [
    sample for sample, desc in selected if desc == "768"
]

cues = [
    (sample, desc)
    for sample, desc in selected
    if desc in {"769", "770", "771", "772"}
]

print("\n" + "=" * 60)
print("Trial 开始与 Cue 之间的时间间隔")
print("=" * 60)

for trial_start in trial_starts[:20]:
    next_cue = next(
        (
            (sample, desc)
            for sample, desc in cues
            if trial_start < sample < trial_start + 2000
        ),
        None
    )

    if next_cue is None:
        print("Trial start:", trial_start, "没有找到后续 Cue")
    else:
        cue_sample, cue_code = next_cue
        delta = cue_sample - trial_start

        print(
            f"768={trial_start:8d} | "
            f"Cue={cue_code} | "
            f"间隔={delta:4d} samples | "
            f"时间={delta / raw.info['sfreq']:.3f}s"
        )

print("\n" + "=" * 60)
print("完整事件数量统计")
print("=" * 60)

for desc, event_code in sorted(
    event_id.items(),
    key=lambda item: item[1]
):
    count = np.sum(events[:, 2] == event_code)
    print(f"{desc:>10s} : {count}")

print("\n" + "=" * 60)
print("1023 拒绝 Trial 的位置")
print("=" * 60)

reject_samples = [
    sample for sample, desc in selected
    if desc == "1023"
]

for sample in reject_samples:
    previous_events = [
        (s, d) for s, d in selected
        if s < sample
    ][-3:]

    next_events = [
        (s, d) for s, d in selected
        if s > sample
    ][:3]

    print(f"\n1023 sample = {sample}")

    print("前面的事件:")
    for s, d in previous_events:
        print(f"  {d}: {s}, delta={sample-s}")

    print("后面的事件:")
    for s, d in next_events:
        print(f"  {d}: {s}, delta={s-sample}")

print("\n" + "=" * 60)
print("Run 标记位置")
print("=" * 60)

run_samples = [
    sample for sample, desc in selected
    if desc == "32766"
]

for i, sample in enumerate(run_samples):
    print(
        f"Run marker {i+1}: "
        f"sample={sample}, "
        f"time={sample / raw.info['sfreq']:.3f}s"
    )

print("\n" + "=" * 60)
print("EEG 数据中的 NaN 检查")
print("=" * 60)
# 正确设置 EOG 通道类型
raw.set_channel_types({
    "EOG-left": "eog",
    "EOG-central": "eog",
    "EOG-right": "eog"
})
eeg_data = raw.get_data(picks="eeg")

nan_count = np.isnan(eeg_data).sum()
inf_count = np.isinf(eeg_data).sum()

print("EEG 数据形状:", eeg_data.shape)
print("NaN 数量:", nan_count)
print("Inf 数量:", inf_count)

if nan_count > 0:
    nan_per_sample = np.isnan(eeg_data).any(axis=0)
    nan_indices = np.where(nan_per_sample)[0]

    print("包含 NaN 的采样点数量:", len(nan_indices))
    print("前 30 个 NaN 位置:", nan_indices[:30])

del eeg_data

raw.close()
