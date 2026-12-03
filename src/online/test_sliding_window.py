
import numpy as np

from sliding_window import SlidingWindowBuffer


def main():

    print("=" * 50)
    print("滑动窗口缓冲区测试")
    print("=" * 50)

    # 参数
    n_channels = 22
    sfreq = 250
    window_size = 1000
    hop_size = 25

    # 生成5000个采样点的模拟数据
    # 使用递增数据，便于检查窗口顺序
    original_data = np.arange(
        n_channels * 5000,
        dtype=np.float32
    ).reshape(n_channels, 5000)

    # 创建缓冲区
    buffer = SlidingWindowBuffer(
        n_channels=n_channels,
        sfreq=sfreq,
        window_seconds=4.0,
        update_seconds=0.1
    )

    all_windows = []

    # 模拟数据源每次提供250个采样点
    chunk_size = 250

    for start in range(0, 5000, chunk_size):

        end = min(start + chunk_size, 5000)

        chunk = original_data[:, start:end]

        windows = buffer.process(chunk)

        all_windows.extend(windows)

    print("\n========== 基本信息 ==========")

    print(f"原始数据形状: {original_data.shape}")
    print(f"窗口大小: {window_size}")
    print(f"更新步长: {hop_size}")
    print(f"产生窗口数量: {len(all_windows)}")

    # 理论窗口数量
    expected_count = (
        (5000 - window_size) // hop_size + 1
    )

    print(f"理论窗口数量: {expected_count}")

    assert len(all_windows) == expected_count

    # 检查每一个窗口
    max_error = 0.0

    for i, window in enumerate(all_windows):

        start = i * hop_size
        end = start + window_size

        expected_window = original_data[:, start:end]

        error = np.max(
            np.abs(window - expected_window)
        )

        max_error = max(max_error, error)

        assert window.shape == (22, 1000)

        assert np.allclose(
            window,
            expected_window,
            atol=0
        ), f"第{i + 1}个窗口数据错误"

    print(f"窗口最大误差: {max_error}")

    # 检查前几个窗口的位置
    print("\n========== 窗口位置检查 ==========")

    for i in range(3):
        start = i * hop_size
        end = start + window_size

        print(
            f"窗口{i + 1}: "
            f"[{start}, {end})"
        )

    # 检查最后一个窗口
    last_start = (len(all_windows) - 1) * hop_size

    print(
        f"最后一个窗口: "
        f"[{last_start}, {last_start + window_size})"
    )

    # 检查缓冲区状态
    print("\n========== 缓冲区状态 ==========")

    print(buffer.get_status())

    # 检查重置功能
    buffer.reset()

    assert buffer.get_status()["total_samples"] == 0
    assert buffer.get_status()["ready"] is False

    print("\n重置功能测试通过！")
    print("所有滑动窗口测试通过！")


if __name__ == "__main__":
    main()
