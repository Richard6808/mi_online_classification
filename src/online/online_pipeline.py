from pathlib import Path

import numpy as np

from .online_filter import CausalBandpassFilter
from .sliding_window import SlidingWindowBuffer


class OnlinePipeline:
    """
    GDF 数据块 -> 因果滤波 -> 滑动窗口。

    窗口区间采用左闭右开形式 [start_sample, end_sample)，
    sample 索引相对于本次连续数据流的起点。
    """

    def __init__(
        self,
        n_channels=22,
        sfreq=250,
        low_freq=4.0,
        high_freq=38.0,
        filter_order=4,
        window_seconds=4.0,
        update_seconds=0.1,
    ):
        self.n_channels = n_channels
        self.sfreq = sfreq

        self.eeg_filter = CausalBandpassFilter(
            n_channels=n_channels,
            sfreq=sfreq,
            low_freq=low_freq,
            high_freq=high_freq,
            order=filter_order,
        )
        self.window_buffer = SlidingWindowBuffer(
            n_channels=n_channels,
            sfreq=sfreq,
            window_seconds=window_seconds,
            update_seconds=update_seconds,
        )

        self.window_size = self.window_buffer.window_size
        self.hop_size = self.window_buffer.hop_size
        self.total_samples = 0
        self.next_window_end = self.window_size

    def reset(self):
        """开始一段全新的连续记录时重置滤波器和窗口缓冲区。"""
        self.eeg_filter.reset()
        self.window_buffer.reset()
        self.total_samples = 0
        self.next_window_end = self.window_size

    def process_chunk(self, chunk):
        """
        处理 GDFReplaySource.read_chunk() 返回的数据块。

        返回：
            {
                "start_sample": 当前块起点,
                "end_sample": 当前块终点（不包含）,
                "events": 原样透传的事件列表,
                "windows": [
                    {
                        "data": (n_channels, window_size) float32,
                        "start_sample": 窗口起点,
                        "end_sample": 窗口终点（不包含）
                    }, ...
                ]
            }
        """
        if chunk is None:
            return None

        raw_data = np.asarray(chunk["data"])
        chunk_start = int(chunk["start_sample"])
        chunk_end = int(chunk["end_sample"])

        if raw_data.ndim != 2 or raw_data.shape[0] != self.n_channels:
            raise ValueError(
                f"数据形状错误，期望 ({self.n_channels}, n_samples)，"
                f"实际为 {raw_data.shape}"
            )

        if chunk_end - chunk_start != raw_data.shape[1]:
            raise ValueError("数据块索引范围与实际采样点数不一致")

        if chunk_start != self.total_samples:
            raise ValueError(
                f"数据块不连续：期望 start_sample={self.total_samples}，"
                f"实际为 {chunk_start}。如需重新回放，请先调用 reset()。"
            )

        filtered = self.eeg_filter.process(raw_data)
        window_arrays = self.window_buffer.process(filtered)

        self.total_samples = chunk_end

        windows = []
        for window_data in window_arrays:
            end_sample = self.next_window_end
            start_sample = end_sample - self.window_size

            # 保护性检查：窗口输出时刻应与缓冲区累计采样数一致。
            if end_sample > self.total_samples:
                raise RuntimeError("窗口结束索引超过当前已接收的数据")

            windows.append({
                "data": window_data,
                "start_sample": start_sample,
                "end_sample": end_sample,
            })
            self.next_window_end += self.hop_size

        return {
            "start_sample": chunk_start,
            "end_sample": chunk_end,
            "events": chunk.get("events", []),
            "windows": windows,
        }

    def get_status(self):
        return {
            "total_samples": self.total_samples,
            "window_count": (self.next_window_end - self.window_size) // self.hop_size,
            "window_size": self.window_size,
            "hop_size": self.hop_size,
            "buffer": self.window_buffer.get_status(),
        }
