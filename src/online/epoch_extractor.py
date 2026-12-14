from __future__ import annotations

from src.online.events import MIEpoch


EVENT_TO_LABEL = {769: 0, 770: 1, 771: 2, 772: 3}


class MIEpochExtractor:
    """Extract complete cue-locked epochs using the validated [cue,cue+4s) rule."""

    def __init__(self, sfreq: float = 250.0, duration_seconds: float = 4.0):
        self.sfreq = float(sfreq)
        self.n_samples = int(round(self.sfreq * duration_seconds))
        self.pending = []
        self._emitted_trials = set()

    def reset(self):
        self.pending.clear()
        self._emitted_trials.clear()

    def add_cue(self, event, trial):
        code = int(event["code"])
        if code not in EVENT_TO_LABEL or trial is None:
            return
        if trial.trial_id in self._emitted_trials:
            raise ValueError(f"duplicate epoch requested for trial {trial.trial_id}")
        self.pending.append((int(event["sample_index"]), trial))

    def ready(self, buffer, current_sample: int, sfreq: float, subject_id: str | None = None):
        output, remaining = [], []
        for cue, trial in self.pending:
            end = cue + self.n_samples
            if end > current_sample:
                remaining.append((cue, trial))
                continue
            if not trial.valid:
                continue
            data = buffer.get(cue, end)
            if data.shape[1] != self.n_samples:
                raise RuntimeError("extracted epoch has an unexpected sample count")
            output.append(MIEpoch(
                data=data,
                trial_id=trial.trial_id,
                subject_id=subject_id,
                run_id=trial.mi_run_number,
                label=EVENT_TO_LABEL[trial.class_code],
                start_sample=cue,
                end_sample=end,
                timestamp=cue / sfreq,
                end_timestamp=end / sfreq,
            ))
            self._emitted_trials.add(trial.trial_id)
        self.pending = remaining
        return output

\n