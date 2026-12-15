
from pathlib import Path
import numpy as np

from src.online.gdf_replay import GDFReplaySource


# 项目根目录
PROJECT_ROOT = Path(__file__).resolve().parents[2]

GDF_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "BCICIV_2a_gdf"
    / "A01T.gdf"
)


def main():

    print("=" * 50)
    print("GDF 在线回放模块测试")
    print("=" * 50)

    # 创建数据源
    source = GDFReplaySource(
        file_path=GDF_PATH,
        chunk_size=250
    )

    # 保存每个数据块
    all_chunks = []
    total_events = 0
    chunk_count = 0

    while True:

        chunk = source.read_chunk()

        if chunk is None:
            break

        data = chunk["data"]

        all_chunks.append(data)

        chunk_count += 1
        total_events += len(chunk["events"])

        # 打印前几个数据块
        if chunk_count <= 3:
            print(
                f"数据块 {chunk_count}: "
                f"shape={data.shape}, "
                f"范围=[{chunk['start_sample']}, "
                f"{chunk['end_sample']}), "
                f"事件数={len(chunk['events'])}"
            )

    # 拼接所有数据块
    replay_data = np.concatenate(
        all_chunks,
        axis=1
    )

    # 直接读取完整 EEG 数据作为参考
    original_data = source.raw_eeg.get_data()

    # 比较结果
    max_error = np.max(
        np.abs(replay_data - original_data)
    )

    mean_error = np.mean(
        np.abs(replay_data - original_data)
    )

    print("\n========== 测试结果 ==========")

    print(f"数据块数量: {chunk_count}")
    print(f"事件数量: {total_events}")

    print(f"回放数据形状: {replay_data.shape}")
    print(f"原始数据形状: {original_data.shape}")

    print(f"最大误差: {max_error}")
    print(f"平均误差: {mean_error}")

    # 验证数据一致性
    assert np.allclose(
        replay_data,
        original_data,
        atol=1e-12
    ), "数据回放结果与原始数据不一致！"

    assert total_events == len(source.events), (
        "回放过程中存在事件丢失！"
    )

    # 验证结束标志
    assert source.read_chunk() is None, (
        "数据结束后没有正确返回 None！"
    )

    # 验证重置功能
    source.reset()

    first_chunk = source.read_chunk()

    assert first_chunk["start_sample"] == 0
    assert first_chunk["data"].shape == (22, 250)

    print("\n所有测试通过！")

    source.close()


if __name__ == "__main__":
    main()
