
from pathlib import Path

import mne
import numpy as np


# 四类运动想象事件编码
EVENT_LABELS = {
    769: "Left Hand",
    770: "Right Hand",
    771: "Both Feet",
    772: "Tongue",
}


class GDFReplaySource:
    """
    将 GDF 文件包装成模拟 EEG 数据源。

    每次调用 read_chunk()，返回一批连续 EEG 数据。
    数据形状为 (n_channels, n_samples)。
    """

    def __init__(self, file_path, chunk_size=250):
        self.file_path = Path(file_path)
        self.chunk_size = chunk_size

        if not self.file_path.exists():
            raise FileNotFoundError(
                f"GDF 文件不存在: {self.file_path}"
            )

        if chunk_size <= 0:
            raise ValueError("chunk_size 必须大于 0")

        print(f"正在加载 GDF 文件: {self.file_path}")

        # 读取原始数据
        self.raw = mne.io.read_raw_gdf(
            str(self.file_path),
            preload=True,
            verbose=False
        )

        # 修正 EOG 通道类型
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

        # 提取 EEG 通道
        self.raw_eeg = self.raw.copy().pick(
            "eeg",
            verbose=False
        )

        self.n_channels = len(self.raw_eeg.ch_names)
        self.sfreq = self.raw_eeg.info["sfreq"]
        self.n_samples = self.raw_eeg.n_times

        # 获取运动想象事件
        descriptions = set(
            self.raw.annotations.description
        )

        event_id = {
            str(code): code
            for code in EVENT_LABELS
            if str(code) in descriptions
        }

        if not event_id:
            raise RuntimeError(
                "没有找到769、770、771、772运动想象事件，"
                "请检查GDF文件中的标注信息。"
            )

        events, _ = mne.events_from_annotations(
            self.raw,
            event_id=event_id,
            use_rounding=True,
            verbose=False
        )

        # 转换为相对于数据起点的样本索引
        self.events = events.copy()
        self.events[:, 0] -= self.raw.first_samp

        # 按时间排序
        self.events = self.events[
            np.argsort(self.events[:, 0])
        ]

        self.reset()

        print("GDF 数据加载完成")
        print(f"EEG 通道数: {self.n_channels}")
        print(f"采样率: {self.sfreq} Hz")
        print(f"总采样点数: {self.n_samples}")
        print(f"事件数量: {len(self.events)}")

    def reset(self):
        """将数据读取位置重置到起点。"""
        self.current_sample = 0

    def read_chunk(self):
        """
        读取下一批 EEG 数据。

        返回:
            dict:
                data: EEG数据，shape=(22, n_samples)
                start_sample: 起始采样点
                end_sample: 结束采样点（不包含）
                events: 当前数据块内的事件列表

            如果数据读取完毕，返回 None。
        """

        if self.current_sample >= self.n_samples:
            return None

        start = self.current_sample

        end = min(
            start + self.chunk_size,
            self.n_samples
        )

        # 读取当前数据块
        data = self.raw_eeg.get_data(
            start=start,
            stop=end
        )

        # 查找落在当前数据块内的事件
        # 采用左闭右开区间 [start, end)
        mask = (
            (self.events[:, 0] >= start)
            & (self.events[:, 0] < end)
        )

        chunk_events = self.events[mask]

        event_list = []

        for event in chunk_events:
            sample_index = int(event[0])
            event_code = int(event[2])

            event_list.append({
                "sample_index": sample_index,
                "relative_sample": sample_index - start,
                "code": event_code,
                "label": EVENT_LABELS[event_code]
            })

        # 更新读取位置
        self.current_sample = end

        return {
            "data": data,
            "start_sample": start,
            "end_sample": end,
            "events": event_list
        }

    def get_progress(self):
        """返回当前数据读取进度。"""
        return self.current_sample / self.n_samples

    def close(self):
        """释放数据资源。"""
        self.raw.close()
        self.raw_eeg.close()
