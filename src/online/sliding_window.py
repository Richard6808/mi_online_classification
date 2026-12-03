
import numpy as np


class SlidingWindowBuffer:
    """
    EEG滑动窗口缓冲区。

    输入数据形状：
        (n_channels, n_samples)

    输出窗口形状：
        (n_channels, window_size)

    当数据积累到一个完整窗口后，首次输出。
    此后每收到 hop_size 个新采样点，输出一个新窗口。
    """

    def __init__(
        self,
        n_channels=22,
        sfreq=250,
        window_seconds=4.0,
        update_seconds=0.1
    ):
        self.n_channels = n_channels
        self.sfreq = sfreq

        self.window_size = int(
            round(sfreq * window_seconds)
        )

        self.hop_size = int(
            round(sfreq * update_seconds)
        )

        if self.window_size <= 0 or self.hop_size <= 0:
            raise ValueError("窗口长度和更新步长必须大于0")

        if self.hop_size > self.window_size:
            raise ValueError("更新步长不能大于窗口长度")

        # 固定容量的循环缓冲区
        self.buffer = np.zeros(
            (n_channels, self.window_size),
            dtype=np.float32
        )

        # 下一个写入位置
        self.write_pos = 0

        # 当前已经积累的采样点数
        self.filled = 0

        # 从开始到现在一共接收了多少采样点
        self.total_samples = 0

        # 下一次应该输出窗口的总采样点位置
        self.next_output_sample = self.window_size

    def reset(self):
        """清空缓冲区，重新开始接收数据。"""
        self.buffer.fill(0)

        self.write_pos = 0
        self.filled = 0
        self.total_samples = 0
        self.next_output_sample = self.window_size

    def _get_window(self):
        """
        按时间顺序提取完整窗口。
        返回数据副本，避免后续写入修改已经输出的窗口。
        """

        if self.filled < self.window_size:
            return None

        # write_pos指向最旧数据的位置
        if self.write_pos == 0:
            return self.buffer.copy()

        return np.concatenate(
            (
                self.buffer[:, self.write_pos:],
                self.buffer[:, :self.write_pos]
            ),
            axis=1
        )

    def process(self, data):
        """
        输入一批新EEG数据，返回本次产生的所有完整窗口。

        注意：
        一个数据块可能产生多个窗口。
        例如输入250点、更新步长25点，
        缓冲区已满时可能产生10个新窗口。
        """

        data = np.asarray(data, dtype=np.float32)

        if data.ndim != 2:
            raise ValueError("输入数据必须是二维数组")

        if data.shape[0] != self.n_channels:
            raise ValueError(
                f"通道数错误：期望{self.n_channels}，"
                f"实际{data.shape[0]}"
            )

        if not np.isfinite(data).all():
            raise ValueError("输入数据包含NaN或无穷值")

        windows = []

        # 逐个采样点写入循环缓冲区
        for i in range(data.shape[1]):

            self.buffer[:, self.write_pos] = data[:, i]

            self.write_pos = (
                self.write_pos + 1
            ) % self.window_size

            self.filled = min(
                self.filled + 1,
                self.window_size
            )

            self.total_samples += 1

            # 到达下一次输出时刻
            if self.total_samples == self.next_output_sample:

                window = self._get_window()
                windows.append(window)

                self.next_output_sample += self.hop_size

        return windows

    def get_status(self):
        """查看缓冲区当前状态。"""
        return {
            "total_samples": self.total_samples,
            "filled_samples": self.filled,
            "window_size": self.window_size,
            "hop_size": self.hop_size,
            "ready": self.filled == self.window_size
        }
