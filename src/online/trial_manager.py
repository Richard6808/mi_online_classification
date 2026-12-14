
from dataclasses import dataclass, asdict
from collections import Counter


EVENT_LABELS = {
    769: "Left Hand",
    770: "Right Hand",
    771: "Both Feet",
    772: "Tongue",
}

CLASS_CODES = set(EVENT_LABELS.keys())


@dataclass
class TrialRecord:
    trial_id: int

    run_marker_index: int
    mi_run_number: int

    trial_start_sample: int
    state: str = "TRIAL_STARTED"

    cue_sample: int = None
    class_code: int = None
    label: str = None

    classification_start_sample: int = None
    classification_end_sample: int = None

    valid: bool = True
    invalid_reason: str = None

    artifact_flag: bool = False
    artifact_sample: int = None

    closed: bool = False


class TrialManager:
    """
    实验任务驱动型Trial管理器。

    事件：
        32766: Run Start
        768: Trial Start
        769-772: 四类运动想象Cue
        1023: Reject Trial / Artifact

    分类窗口：
        [cue_sample, cue_sample + window_size)

    注意：
        1023只记录伪迹信息，不直接使Trial失效。
    """

    def __init__(
        self,
        sfreq=250,
        window_seconds=4.0
    ):
        self.sfreq = sfreq
        self.window_seconds = window_seconds

        self.window_size = int(
            round(sfreq * window_seconds)
        )

        self.reset()

    def reset(self):
        self.trials = []

        self.current_trial = None

        self.current_run_marker_index = -1
        self.mi_run_number = 0
        self.current_run_has_mi_trial = False

        self.orphan_events = []

        self.current_state = "IDLE"

    def _event_priority(self, code):
        """
        同一个采样点存在多个事件时的处理优先级。

        先处理1023，保证它归属于前一个Trial。
        """

        priority = {
            1023: 0,
            32766: 1,
            768: 2,
            769: 3,
            770: 3,
            771: 3,
            772: 3,
            783: 3,
        }

        return priority.get(code, 10)

    def _close_current_trial(
        self,
        sample_index,
        reason
    ):
        trial = self.current_trial

        if trial is None:
            return
        if trial.state == "TRIAL_FINISHED":
            self.current_state = "TRIAL_FINISHED"
            self.current_trial = None
            return

        trial.closed = True

        if trial.cue_sample is None:
            trial.valid = False
            trial.invalid_reason = (
                f"{reason}_before_class_cue"
            )

        else:
            expected_end = (
                trial.cue_sample + self.window_size
            )

            trial.classification_start_sample = (
                trial.cue_sample
            )

            trial.classification_end_sample = (
                expected_end
            )

            # 新Trial或Run在分类窗口结束前开始
            if sample_index < expected_end:
                trial.valid = False
                trial.invalid_reason = (
                    f"{reason}_before_classification_window_end"
                )
        trial.state = "INVALID_TRIAL" if not trial.valid else "TRIAL_FINISHED"

        self.current_trial = None
        self.current_state = trial.state

    def _handle_run_start(self, sample_index):
        # Run切换时，关闭前一个Trial
        self._close_current_trial(
            sample_index,
            reason="run_started"
        )

        self.current_run_marker_index = sample_index
        self.current_run_has_mi_trial = False

    def _handle_trial_start(self, sample_index):

        # 新Trial开始，关闭旧Trial
        self._close_current_trial(
            sample_index,
            reason="next_trial_started"
        )

        # 一个Run中第一次出现MI Trial
        # 才增加MI Run编号
        if not self.current_run_has_mi_trial:
            self.mi_run_number += 1
            self.current_run_has_mi_trial = True

        trial = TrialRecord(
            trial_id=len(self.trials) + 1,
            run_marker_index=self.current_run_marker_index,
            mi_run_number=self.mi_run_number,
            trial_start_sample=sample_index
        )

        self.trials.append(trial)
        self.current_trial = trial

        self.current_state = "TRIAL_STARTED"

    def _handle_class_cue(
        self,
        sample_index,
        code
    ):

        if self.current_trial is None:
            self.orphan_events.append({
                "sample_index": sample_index,
                "code": code,
                "reason": "cue_without_trial_start"
            })
            return

        trial = self.current_trial

        if trial.cue_sample is not None:
            self.orphan_events.append({
                "sample_index": sample_index,
                "code": code,
                "reason": "duplicate_or_multiple_cue"
            })
            return

        trial.cue_sample = sample_index
        trial.class_code = code
        trial.label = EVENT_LABELS[code]

        trial.classification_start_sample = sample_index
        trial.classification_end_sample = (
            sample_index + self.window_size
        )

        trial.state = "MI_ACTIVE"
        self.current_state = "CUE_RECEIVED"

    def _handle_artifact(self, sample_index):

        if self.current_trial is None:
            self.orphan_events.append({
                "sample_index": sample_index,
                "code": 1023,
                "reason": "artifact_without_current_trial"
            })
            return

        self.current_trial.artifact_flag = True
        self.current_trial.artifact_sample = sample_index

    def process_events(self, events):
        """
        处理一批事件。

        events中的每个元素格式：
        {
            "sample_index": int,
            "code": int,
            "label": str
        }
        """

        if not events:
            return

        sorted_events = sorted(
            events,
            key=lambda event: (
                int(event["sample_index"]),
                self._event_priority(int(event["code"]))
            )
        )

        for event in sorted_events:

            sample_index = int(event["sample_index"])
            code = int(event["code"])

            if code == 32766:
                self._handle_run_start(sample_index)

            elif code == 768:
                self._handle_trial_start(sample_index)

            elif code in CLASS_CODES:
                self._handle_class_cue(
                    sample_index,
                    code
                )

            elif code == 1023:
                self._handle_artifact(sample_index)

            # 783及其他辅助事件暂不参与四分类状态管理

    def advance_to(self, sample_index):
        """
        根据数据流当前进度更新Trial状态。
        """

        trial = self.current_trial

        if trial is None:
            return
        if trial.state == "TRIAL_FINISHED":
            self.current_state = "TRIAL_FINISHED"
            return

        if trial.cue_sample is None:
            self.current_state = "TRIAL_STARTED"
            trial.state = "TRIAL_STARTED"
            return

        expected_end = (
            trial.cue_sample + self.window_size
        )

        if sample_index >= expected_end:
            trial.state = "EPOCH_READY"
            self.current_state = "EPOCH_READY"
        else:
            trial.state = "MI_ACTIVE"
            self.current_state = "MI_ACTIVE"

    def mark_epoch_extracted(self, trial_id):
        for trial in reversed(self.trials):
            if trial.trial_id == int(trial_id):
                if not trial.valid:
                    raise ValueError(f"cannot complete invalid trial {trial_id}")
                trial.state = "TRIAL_FINISHED"
                trial.closed = True
                if self.current_trial is trial:
                    self.current_state = "TRIAL_FINISHED"
                return
        raise KeyError(f"unknown trial id {trial_id}")

    def finish_stream(self, sample_index):
        """Close the active trial and record truncation at end of input."""
        trial = self.current_trial
        if trial is None:
            return
        trial.closed = True
        if trial.cue_sample is None:
            trial.valid = False
            trial.invalid_reason = "stream_ended_before_class_cue"
        elif int(sample_index) < trial.cue_sample + self.window_size:
            trial.valid = False
            trial.invalid_reason = "stream_ended_before_classification_window_end"
        trial.state = "INVALID_TRIAL" if not trial.valid else "TRIAL_FINISHED"
        self.current_trial = None
        self.current_state = trial.state

    def get_trial_for_window(
        self,
        start_sample,
        end_sample
    ):
        """
        根据窗口绝对采样点查找对应Trial。

        只有窗口严格等于：
        [cue_sample, cue_sample + window_size)

        才允许作为本阶段的分类输入。
        """

        start_sample = int(start_sample)
        end_sample = int(end_sample)

        for trial in reversed(self.trials):

            if trial.cue_sample is None:
                continue

            if (
                trial.classification_start_sample
                == start_sample
                and
                trial.classification_end_sample
                == end_sample
            ):
                return trial

        return None

    def is_window_valid(
        self,
        start_sample,
        end_sample
    ):
        trial = self.get_trial_for_window(
            start_sample,
            end_sample
        )

        if trial is None:
            return False

        if not trial.valid:
            return False

        if end_sample - start_sample != self.window_size:
            return False

        return True

    def get_summary(self):

        class_counter = Counter()

        valid_count = 0
        invalid_count = 0
        artifact_count = 0

        for trial in self.trials:

            if trial.class_code is not None:
                class_counter[trial.label] += 1

            if trial.valid:
                valid_count += 1
            else:
                invalid_count += 1

            if trial.artifact_flag:
                artifact_count += 1

        return {
            "total_trials": len(self.trials),

            "mi_runs": self.mi_run_number,

            "valid_trials": valid_count,
            "invalid_trials": invalid_count,

            "artifact_trials": artifact_count,

            "class_counts": dict(class_counter),

            "orphan_event_count": len(self.orphan_events),

            "current_state": self.current_state,
        }

    def get_trial_records(self):
        return [
            asdict(trial)
            for trial in self.trials
        ]
