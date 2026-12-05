from pathlib import Path
import sys

import numpy as np

# 支持从项目根目录运行：
# python -m src.online.test_online_pipeline
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.online.gdf_replay import GDFReplaySource
from src.online.online_filter import CausalBandpassFilter
from src.online.online_pipeline import OnlinePipeline


GDF_PATH = PROJECT_ROOT / "data" / "raw" / "BCICIV_2a_gdf" / "A01T.gdf"


def main():
    print("=" * 60)
    print("在线数据处理流水线集成测试")
    print("=" * 60)

    if not GDF_PATH.exists():
        raise FileNotFoundError(
            f"找不到 GDF 文件：{GDF_PATH}\n"
            "请确认文件位于项目的 data/raw/BCICIV_2a_gdf/A01T.gdf"
        )

    source = GDFReplaySource(GDF_PATH, chunk_size=250)
    pipeline = OnlinePipeline(
        n_channels=22,
        sfreq=250,
        low_freq=4.0,
        high_freq=38.0,
        filter_order=4,
        window_seconds=4.0,
        update_seconds=0.1,
    )

    # 独立生成整段因果滤波参考结果。
    # 使用新滤波器，确保初始状态与在线流水线相同（零状态）。
    raw_eeg = source.raw_eeg.get_data().astype(np.float64)
    reference_filter = CausalBandpassFilter(
        n_channels=22,
        sfreq=250,
        low_freq=4.0,
        high_freq=38.0,
        order=4,
    )
    reference_filtered = reference_filter.process(raw_eeg).astype(np.float32)

    total_windows = 0
    max_window_error = 0.0
    index_errors = []
    event_count = 0
    chunk_count = 0
    first_window = None
    second_window = None
    last_window = None

    while True:
        chunk = source.read_chunk()
        if chunk is None:
            break

        result = pipeline.process_chunk(chunk)
        chunk_count += 1
        event_count += len(result["events"])

        for item in result["windows"]:
            start = item["start_sample"]
            end = item["end_sample"]

            expected_start = total_windows * pipeline.hop_size
            expected_end = expected_start + pipeline.window_size

            if (start, end) != (expected_start, expected_end):
                index_errors.append(
                    ((start, end), (expected_start, expected_end))
                )

            expected_window = reference_filtered[:, start:end]
            error = float(
                np.max(np.abs(item["data"] - expected_window))
            )
            max_window_error = max(max_window_error, error)

            if total_windows == 0:
                first_window = (start, end)
            elif total_windows == 1:
                second_window = (start, end)

            last_window = (start, end)
            total_windows += 1

    expected_count = (
        (source.n_samples - pipeline.window_size) // pipeline.hop_size + 1
        if source.n_samples >= pipeline.window_size else 0
    )

    print("\n========== 数据源信息 ==========")
    print(f"EEG通道数: {source.n_channels}")
    print(f"采样率: {source.sfreq} Hz")
    print(f"总采样点数: {source.n_samples}")
    print(f"数据块数量: {chunk_count}")
    print(f"事件数量: {event_count}")

    print("\n========== 流水线结果 ==========")
    print(f"窗口长度: {pipeline.window_size}")
    print(f"更新步长: {pipeline.hop_size}")
    print(f"实际窗口数量: {total_windows}")
    print(f"理论窗口数量: {expected_count}")
    print(f"窗口数据最大误差: {max_window_error:.10g}")
    print(f"窗口索引错误数量: {len(index_errors)}")
    print(f"第一个窗口: {first_window}")
    print(f"第二个窗口: {second_window}")
    print(f"最后一个窗口: {last_window}")

    print("\n========== 判定 ==========")
    checks = {
        "数据块全部读取": pipeline.total_samples == source.n_samples,
        "窗口数量正确": total_windows == expected_count,
        "窗口索引连续正确": len(index_errors) == 0,
        "窗口内容与整段因果滤波参考一致": max_window_error == 0.0,
        "事件数量一致": event_count == len(source.events),
    }

    for name, passed in checks.items():
        print(f"{name}: {'通过' if passed else '失败'}")

    source.close()

    if not all(checks.values()):
        raise AssertionError("在线数据处理流水线集成测试未全部通过")

    print("\n所有在线数据处理流水线集成测试通过！")


if __name__ == "__main__":
    main()
