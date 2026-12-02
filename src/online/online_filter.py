
import numpy as np
from scipy.signal import butter, sosfilt


class CausalBandpassFilter:
    """
    因果 Butterworth 带通滤波器。

    支持连续 EEG 数据流分块输入。
    滤波器状态在不同数据块之间持续保留。
    """

    def __init__(
        self,
        n_channels=22,
        sfreq=250,
        low_freq=4.0,
        high_freq=38.0,
        order=4
    ):
        self.n_channels = n_channels
        self.sfreq = sfreq

        # 设计 Butterworth 带通滤波器
        self.sos = butter(
            order,
            [low_freq, high_freq],
            btype="bandpass",
            fs=sfreq,
            output="sos"
        )

        self.reset()

    def reset(self):
        """
        重置滤波器状态。
        仅在开始一段全新的连续 EEG 记录时调用。
        """

        self.zi = np.zeros(
            (self.sos.shape[0], self.n_channels, 2),
            dtype=np.float64
        )

        self.initialized = True

    def process(self, data):
        """
        处理一个 EEG 数据块。

        参数：
            data: (n_channels, n_samples)

        返回：
            filtered_data: (n_channels, n_samples)
        """

        data = np.asarray(data, dtype=np.float64)

        if data.ndim != 2:
            raise ValueError(
                "输入数据必须为二维数组"
            )

        if data.shape[0] != self.n_channels:
            raise ValueError(
                f"预期 {self.n_channels} 个通道，"
                f"实际为 {data.shape[0]} 个通道"
            )

        if not np.isfinite(data).all():
            raise ValueError("输入数据包含 NaN 或 Inf")

        filtered_data, self.zi = sosfilt(
            self.sos,
            data,
            axis=-1,
            zi=self.zi
        )

        return filtered_data

