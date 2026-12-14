
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from src.online.gdf_replay import GDFReplaySource
from src.online.online_filter import CausalBandpassFilter
from src.online.trial_manager import TrialManager


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_GDF = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "BCICIV_2a_gdf"
    / "A01T.gdf"
)

DEFAULT_PROCESSED = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "A01T_processed.npz"
)

EVENT_TO_LABEL = {
    769: 0,
    770: 1,
    771: 2,
    772: 3,
}

CLASS_NAMES = [
    "Left Hand",
    "Right Hand",
    "Both Feet",
    "Tongue",
]


def run_experiment(gdf_path: Path, processed_path: Path):
    if not gdf_path.exists():
        raise FileNotFoundError(gdf_path)

    if not processed_path.exists():
        raise FileNotFoundError(processed_path)

    reference = np.load(processed_path)

    X_reference = reference["X"].astype(np.float32)
    y_reference = reference["y"].astype(np.int64)

    source = GDFReplaySource(
        file_path=gdf_path,
        chunk_size=250,
    )

    eeg_filter = CausalBandpassFilter(
        n_channels=22,
        sfreq=250,
        low_freq=4.0,
        high_freq=38.0,
        order=4,
    )

    manager = TrialManager(
        sfreq=250,
        window_seconds=4.0,
    )

    n_samples = source.n_samples

    # 仅用于离线回放一致性验证。
    filtered_recording = np.empty(
        (22, n_samples),
        dtype=np.float32,
    )

    pending = []
    extracted = []

    chunk_count = 0
    event_count = 0

    try:
        while True:
            chunk = source.read_chunk()

            if chunk is None:
                break

            chunk_count += 1

            start = chunk["start_sample"]
            end = chunk["end_sample"]

            # 1. 因果滤波
            filtered = eeg_filter.process(
                chunk["data"]
            ).astype(np.float32)

            filtered_recording[:, start:end] = filtered

            # 2. 处理 Marker
            events = chunk["all_events"]
            event_count += len(events)

            manager.process_events(events)

            # 3. 找出当前数据块中的四分类 Cue
            for event in events:
                code = int(event["code"])

                if code not in EVENT_TO_LABEL:
                    continue

                cue_sample = int(event["sample_index"])

                pending.append({
                    "cue_sample": cue_sample,
                    "label": EVENT_TO_LABEL[code],
                })

            # 4. 检查哪些 Epoch 已经收集完整
            remaining = []

            for item in pending:
                cue = item["cue_sample"]
                epoch_end = cue + 1000

                if epoch_end > end:
                    remaining.append(item)
                    continue

                trial = manager.get_trial_for_window(
                    cue,
                    epoch_end,
                )

                if trial is None:
                    raise RuntimeError(
                        f"Cue {cue} 没有匹配到 Trial"
                    )

                if not manager.is_window_valid(
                    cue,
                    epoch_end,
                ):
                    raise RuntimeError(
                        f"Trial {trial.trial_id} 无效"
                    )

                epoch = filtered_recording[
                    :,
                    cue:epoch_end,
                ].copy()

                if epoch.shape != (22, 1000):
                    raise RuntimeError(
                        f"Epoch形状错误: {epoch.shape}"
                    )

                extracted.append({
                    "trial_id": trial.trial_id,
                    "cue_sample": cue,
                    "label": item["label"],
                    "X": epoch,
                })

            pending = remaining

        if pending:
            raise RuntimeError(
                f"回放结束后仍有 {len(pending)} 个未完成 Epoch"
            )

    finally:
        source.close()

    # 5. 按 Cue 采样点排序
    extracted.sort(
        key=lambda item: item["cue_sample"]
    )

    X_online = np.stack([
        item["X"] for item in extracted
    ])

    y_online = np.asarray([
        item["label"] for item in extracted
    ], dtype=np.int64)

    print("\n========== 数据统计 ==========")
    print("数据块数量:", chunk_count)
    print("事件数量:", event_count)
    print("在线提取 Epoch 数量:", len(extracted))
    print("在线 Epoch 形状:", X_online.shape)
    print("在线标签形状:", y_online.shape)

    print("\n========== Trial Manager ==========")
    for key, value in manager.get_summary().items():
        print(f"{key}: {value}")

    # 6. 对照批量预处理结果
    if X_online.shape != X_reference.shape:
        raise AssertionError(
            f"X形状不一致: "
            f"{X_online.shape} vs {X_reference.shape}"
        )

    if y_online.shape != y_reference.shape:
        raise AssertionError(
            f"y形状不一致: "
            f"{y_online.shape} vs {y_reference.shape}"
        )

    label_matches = np.array_equal(
        y_online,
        y_reference,
    )

    max_error = float(
        np.max(np.abs(X_online - X_reference))
    )

    mean_error = float(
        np.mean(np.abs(X_online - X_reference))
    )

    print("\n========== 一致性验证 ==========")
    print("标签完全一致:", label_matches)
    print(f"最大绝对误差: {max_error:.10g}")
    print(f"平均绝对误差: {mean_error:.10g}")

    class_counts = np.bincount(
        y_online,
        minlength=4,
    )

    print("\n========== 类别数量 ==========")
    for name, count in zip(CLASS_NAMES, class_counts):
        print(f"{name}: {count}")

    checks = {
        "Epoch数量正确": len(extracted) == 288,
        "Epoch形状正确": X_online.shape == (288, 22, 1000),
        "标签一致": label_matches,
        "类别数量正确": np.array_equal(
            class_counts,
            np.full(4, 72),
        ),
        "数据数值一致": np.allclose(
            X_online,
            X_reference,
            rtol=1e-5,
            atol=1e-6,
        ),
        "Trial全部有效": (
            manager.get_summary()["invalid_trials"] == 0
        ),
        "没有遗留Epoch": len(pending) == 0,
    }

    print("\n========== 实验判定 ==========")

    for name, passed in checks.items():
        print(
            f"{name}: {'PASS' if passed else 'FAIL'}"
        )

    if not all(checks.values()):
        raise AssertionError(
            "事件驱动 Epoch 提取一致性测试失败"
        )

    output_path = (
        PROJECT_ROOT
        / "results"
        / "online"
        / "A01T_event_epochs.npz"
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    np.savez_compressed(
        output_path,
        X=X_online,
        y=y_online,
        trial_ids=np.asarray([
            item["trial_id"] for item in extracted
        ]),
        cue_samples=np.asarray([
            item["cue_sample"] for item in extracted
        ]),
    )

    print("\n提取结果已保存:", output_path)
    print("\n全部测试通过！")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--gdf",
        type=Path,
        default=DEFAULT_GDF,
    )

    parser.add_argument(
        "--processed",
        type=Path,
        default=DEFAULT_PROCESSED,
    )

    args = parser.parse_args()

    run_experiment(
        args.gdf,
        args.processed,
    )


if __name__ == "__main__":
    main()
