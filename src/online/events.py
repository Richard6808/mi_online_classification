from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class EEGChunk:
    data: np.ndarray
    start_sample: int
    timestamp: float
    sfreq: float
    ch_names: tuple[str, ...] = ()


@dataclass(frozen=True)
class MarkerEvent:
    event_code: int
    event_name: str
    sample_index: int
    timestamp: float
    trial_id: int | None = None
    metadata: dict = field(default_factory=dict)


@dataclass(frozen=True)
class MIEpoch:
    data: np.ndarray
    trial_id: int
    subject_id: str | None
    run_id: int | None
    label: int
    start_sample: int
    end_sample: int
    timestamp: float
    end_timestamp: float

\n