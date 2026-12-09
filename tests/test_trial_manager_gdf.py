
from collections import Counter

from src.online.gdf_replay import GDFReplaySource
from src.online.online_pipeline import OnlinePipeline
from src.online.trial_manager import TrialManager


GDF_PATH = (
    r"E:\bci_codes\mi_online_classification"
    r"\data\raw\BCICIV_2a_gdf\A01T.gdf"
)


def main():

    source = GDFReplaySource(
        file_path=GDF_PATH,
        chunk_size=250
    )

    pipeline = OnlinePipeline(
        n_channels=22,
        sfreq=250,
        low_freq=4.0,
        high_freq=38.0,
        filter_order=4,
        window_seconds=4.0,
        update_seconds=0.1
    )

    manager = TrialManager(
        sfreq=250,
        window_seconds=4.0
    )

    total_chunks = 0
    total_windows = 0

    valid_windows = 0
    invalid_windows = 0

    event_counter = Counter()
    window_records = []

    try:

        while True:

            chunk = source.read_chunk()

            if chunk is None:
                break

            result = pipeline.process_chunk(chunk)

            total_chunks += 1

            # 统计完整事件
            for event in result["all_events"]:
                event_counter[event["code"]] += 1

            # 先处理当前数据块内的事件
            manager.process_events(
                result["all_events"]
            )

            # 再检查当前数据块产生的窗口
            for window in result["windows"]:

                total_windows += 1

                start = window["start_sample"]
                end = window["end_sample"]

                manager.advance_to(end)

                trial = manager.get_trial_for_window(
                    start,
                    end
                )

                is_valid = manager.is_window_valid(
                    start,
                    end
                )

                if is_valid:
                    valid_windows += 1
                else:
                    invalid_windows += 1

                if trial is not None:
                    trial_id = trial.trial_id
                    label = trial.label
                else:
                    trial_id = None
                    label = None

                window_records.append({
                    "window_start": start,
                    "window_end": end,
                    "trial_id": trial_id,
                    "label": label,
                    "valid": is_valid
                })

        print("\n========== 数据回放统计 ==========")

        print(f"数据块数量: {total_chunks}")
        print(f"滑动窗口数量: {total_windows}")

        print("\n========== 事件统计 ==========")

        for code in sorted(event_counter):
            print(
                f"事件 {code}: {event_counter[code]}"
            )

        print("\n========== Trial Manager统计 ==========")

        summary = manager.get_summary()

        for key, value in summary.items():
            print(f"{key}: {value}")

        print("\n========== 窗口统计 ==========")

        print(f"有效窗口: {valid_windows}")
        print(f"无效窗口: {invalid_windows}")

        print("\n========== 前20个Trial ==========")

        for trial in manager.get_trial_records()[:20]:
            print(trial)

        print("\n========== 前20个窗口 ==========")

        for record in window_records[:20]:
            print(record)

        print("\n========== 无效Trial原因统计 ==========")

        reasons = Counter(
            trial["invalid_reason"]
            for trial in manager.get_trial_records()
            if not trial["valid"]
        )

        for reason, count in reasons.items():
            print(f"{reason}: {count}")

    finally:
        source.close()


if __name__ == "__main__":
    main()
