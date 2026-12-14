
from pathlib import Path
import time

import mne
import numpy as np


# 四类运动想象事件
EVENT_LABELS = {
    769: "Left Hand",
    770: "Right Hand",
    771: "Both Feet",
    772: "Tongue",
}

# Trial、Run及辅助事件
ALL_EVENT_LABELS = {
    768: "Trial Start",
    769: "Left Hand",
    770: "Right Hand",
    771: "Both Feet",
    772: "Tongue",
    783: "Unknown Cue",
    1023: "Reject Trial",
    1072: "Auxiliary Marker 1072",
    276: "Auxiliary Marker 276",
    277: "Auxiliary Marker 277",
    32766: "Run Start",
}


class GDFReplaySource:
    """
    将GDF文件包装成模拟EEG数据源。

    events:
        仅包含四类运动想象类别事件，兼容旧接口。

    all_events:
        包含Trial、类别Cue、Run、伪迹及辅助事件。
    """

    def __init__(self, file_path, chunk_size=250, replay_speed=0.0):
        self.file_path = Path(file_path)
        self.chunk_size = chunk_size

        if not self.file_path.exists():
            raise FileNotFoundError(
                f"GDF文件不存在: {self.file_path}"
            )

        if chunk_size <= 0:
            raise ValueError("chunk_size必须大于0")
        if replay_speed < 0:
            raise ValueError("replay_speed不能小于0")
        self.replay_speed = float(replay_speed)

        print(f"正在加载GDF文件: {self.file_path}")

        self.raw = mne.io.read_raw_gdf(
            str(self.file_path),
            preload=True,
            verbose=False
        )

        # 修正EOG通道类型
        eog_channels = [
            "EOG-left",
            "EOG-central",
            "EOG-right"
        ]

        channel_types = {
            name: "eog"
            for name in eog_channels
            if name in self.raw.ch_names
        }

        if channel_types:
            self.raw.set_channel_types(
                channel_types,
                verbose=False
            )

        self.raw_eeg = self.raw.copy().pick(
            "eeg",
            verbose=False
        )

        self.n_channels = len(self.raw_eeg.ch_names)
        self.sfreq = self.raw_eeg.info["sfreq"]
        self.n_samples = self.raw_eeg.n_times

        # 从GDF标注中读取所有关注的事件
        descriptions = set(
            self.raw.annotations.description
        )

        event_id = {
            str(code): code
            for code in ALL_EVENT_LABELS
            if str(code) in descriptions
        }

        if not event_id:
            raise RuntimeError(
                "没有找到关注的GDF事件，请检查文件标注。"
            )

        all_events, _ = mne.events_from_annotations(
            self.raw,
            event_id=event_id,
            use_rounding=True,
            verbose=False
        )

        # 转换成相对于数据起点的采样点索引
        all_events = all_events.copy()
        all_events[:, 0] -= self.raw.first_samp

        all_events = all_events[
            np.argsort(all_events[:, 0], kind="stable")
        ]

        # 完整事件列表
        self.all_events = all_events

        # 保留旧接口：只包含四类Cue
        mask = np.isin(
            self.all_events[:, 2],
            list(EVENT_LABELS.keys())
        )

        self.events = self.all_events[mask].copy()

        self.reset()

        print("GDF数据加载完成")
        print(f"EEG通道数: {self.n_channels}")
        print(f"采样率: {self.sfreq} Hz")
        print(f"总采样点数: {self.n_samples}")
        print(f"四类运动想象事件数量: {len(self.events)}")
        print(f"完整事件数量: {len(self.all_events)}")

    def _convert_events(self, events, start):
        """将MNE事件数组转换为Python字典列表。"""

        event_list = []

        for event in events:
            sample_index = int(event[0])
            event_code = int(event[2])

            event_list.append({
                "sample_index": sample_index,
                "relative_sample": sample_index - start,
                "code": event_code,
                "timestamp": sample_index / float(self.sfreq),
                "label": ALL_EVENT_LABELS.get(
                    event_code,
                    f"Unknown Event {event_code}"
                )
            })

        return event_list

    def reset(self):
        """将数据读取位置重置到起点。"""
        self.current_sample = 0
        self.playback_started_at = None

    def read_chunk(self):
        """
        读取下一批EEG数据。

        数据区间采用左闭右开形式[start, end)。
        """

        if self.current_sample >= self.n_samples:
            return None

        start = self.current_sample

        if self.replay_speed > 0:
            if self.playback_started_at is None:
                self.playback_started_at = time.monotonic()
            target_elapsed = start / float(self.sfreq) / self.replay_speed
            delay = target_elapsed - (time.monotonic() - self.playback_started_at)
            if delay > 0:
                time.sleep(delay)

        end = min(
            start + self.chunk_size,
            self.n_samples
        )

        data = self.raw_eeg.get_data(
            start=start,
            stop=end
        )

        # 当前数据块内的完整事件
        mask = (
            (self.all_events[:, 0] >= start)
            & (self.all_events[:, 0] < end)
        )

        chunk_all_events = self.all_events[mask]

        # 当前数据块内的四类运动想象事件
        mask_mi = (
            (self.events[:, 0] >= start)
            & (self.events[:, 0] < end)
        )

        chunk_events = self.events[mask_mi]

        self.current_sample = end

        return {
            "data": data,
            "start_sample": start,
            "end_sample": end,
            "timestamp": start / float(self.sfreq),
            "sfreq": float(self.sfreq),
            "ch_names": tuple(self.raw_eeg.ch_names),
            "events": self._convert_events(
                chunk_events, start
            ),
            "all_events": self._convert_events(
                chunk_all_events, start
            ),
            "replay_speed": self.replay_speed,
        }

    def get_progress(self):
        return self.current_sample / self.n_samples

    def close(self):
        self.raw.close()
        self.raw_eeg.close()
        self.playback_started_at = None
