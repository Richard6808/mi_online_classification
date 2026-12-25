
import numpy as np

from .online_filter import CausalBandpassFilter
from .sliding_window import SlidingWindowBuffer
from .buffer import ContinuousEEGBuffer
from .epoch_extractor import MIEpochExtractor
from .trial_manager import TrialManager


class OnlinePipeline:
    """
    GDF数据块 -> 因果滤波 -> 滑动窗口。

    窗口区间采用左闭右开形式：
    [start_sample, end_sample)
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
        max_buffer_seconds=120.0,
        subject_id=None,
        implicit_trial_start=False,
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

        self.subject_id = subject_id
        self.implicit_trial_start = bool(implicit_trial_start)
        self.eeg_buffer = ContinuousEEGBuffer(
            n_channels=n_channels,
            max_samples=int(round(sfreq * max_buffer_seconds)),
        )
        self.trial_manager = TrialManager(
            sfreq=sfreq,
            window_seconds=window_seconds,
        )
        self.epoch_extractor = MIEpochExtractor(
            sfreq=sfreq,
            duration_seconds=window_seconds,
        )

    def reset(self):
        self.eeg_filter.reset()
        self.window_buffer.reset()
        self.eeg_buffer.reset()
        self.trial_manager.reset()
        self.epoch_extractor.reset()

        self.total_samples = 0
        self.next_window_end = self.window_size

    def process_chunk(self, chunk):

        if chunk is None:
            return None

        raw_data = np.asarray(chunk["data"])

        chunk_start = int(chunk["start_sample"])
        chunk_end = int(chunk["end_sample"])

        if raw_data.ndim != 2:
            raise ValueError("EEG数据必须是二维数组")

        if raw_data.shape[0] != self.n_channels:
            raise ValueError(
                f"期望{self.n_channels}个通道，"
                f"实际为{raw_data.shape[0]}个通道"
            )

        if chunk_end - chunk_start != raw_data.shape[1]:
            raise ValueError(
                "数据块索引范围与实际采样点数不一致"
            )

        if chunk_start != self.total_samples:
            raise ValueError(
                f"数据块不连续：期望{self.total_samples}，"
                f"实际{chunk_start}"
            )

        # 因果滤波
        filtered = self.eeg_filter.process(raw_data)

        # Preserve the already validated causal filtering and window API.
        pending_starts = [cue for cue, _ in self.epoch_extractor.pending]
        retain_from = min(pending_starts) if pending_starts else None
        self.eeg_buffer.append(filtered, chunk_start, retain_from=retain_from)

        # 滑动窗口
        window_arrays = self.window_buffer.process(filtered)

        self.total_samples = chunk_end

        all_events = chunk.get("all_events", [])
        normalized_events = [
            {**event, "code": int(event.get("mapped_code", event["code"]))}
            for event in all_events
        ]
        if chunk.get("events"):
            # Adapters may preserve raw device codes in all_events and provide
            # explicitly mapped task codes in events.
            mapped_by_sample = {int(event["sample_index"]): event for event in chunk["events"]}
            normalized_events = [
                mapped_by_sample.get(int(event["sample_index"]), event)
                for event in normalized_events
            ]
        if self.implicit_trial_start:
            cues = [event for event in normalized_events
                    if int(event["code"]) in (769, 770, 771, 772)]
            starts = [{"sample_index": int(event["sample_index"]), "code": 768,
                       "label": "Trial Start"} for event in cues]
            normalized_events.extend(starts)
        self.trial_manager.process_events(normalized_events)
        for event in normalized_events:
            if int(event["code"]) in (769, 770, 771, 772):
                trial = next(
                    (trial for trial in reversed(self.trial_manager.trials)
                     if trial.cue_sample == int(event["sample_index"])),
                    None,
                )
                if trial is not None and trial.valid:
                    self.epoch_extractor.add_cue(event, trial)
        self.trial_manager.advance_to(chunk_end)
        epochs = self.epoch_extractor.ready(
            self.eeg_buffer,
            chunk_end,
            self.sfreq,
            subject_id=self.subject_id,
        )
        for epoch in epochs:
            self.trial_manager.mark_epoch_extracted(epoch.trial_id)

        windows = []

        for window_data in window_arrays:

            end_sample = self.next_window_end
            start_sample = end_sample - self.window_size

            if end_sample > self.total_samples:
                raise RuntimeError(
                    "窗口结束索引超过当前已接收的数据"
                )

            windows.append({
                "data": window_data,
                "start_sample": start_sample,
                "end_sample": end_sample,
            })

            self.next_window_end += self.hop_size

        return {
            "start_sample": chunk_start,
            "end_sample": chunk_end,

            # 兼容原来的事件接口
            "events": chunk.get("events", []),

            # 新增完整事件接口
            "all_events": chunk.get("all_events", []),

            "epochs": epochs,

            "windows": windows,
        }

    def get_status(self):
        return {
            "total_samples": self.total_samples,
            "window_count": (
                self.next_window_end - self.window_size
            ) // self.hop_size,
            "window_size": self.window_size,
            "hop_size": self.hop_size,
            "buffer": self.window_buffer.get_status(),
            "eeg_buffer_range": self.eeg_buffer.sample_range,
            "pending_epochs": len(self.epoch_extractor.pending),
            "trial_summary": self.trial_manager.get_summary(),
        }

    def finish(self):
        """Mark end-of-stream and return any incomplete cue epochs for diagnosis."""
        self.trial_manager.finish_stream(self.total_samples)
        incomplete = [
            {"trial_id": trial.trial_id, "reason": trial.invalid_reason}
            for trial in self.trial_manager.trials
            if not trial.valid
        ]
        if self.epoch_extractor.pending:
            already_reported = {item["trial_id"] for item in incomplete}
            incomplete.extend(
                {"trial_id": trial.trial_id, "reason": "stream_ended_before_epoch_complete"}
                for _, trial in self.epoch_extractor.pending
                if trial.trial_id not in already_reported
            )
            self.epoch_extractor.pending.clear()
        return {"incomplete_trials": incomplete, "summary": self.trial_manager.get_summary()}
