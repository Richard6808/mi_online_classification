from __future__ import annotations

from collections import deque

import numpy as np


class ContinuousEEGBuffer:
    """Bounded EEG storage addressable by absolute, half-open sample ranges."""

    def __init__(self, n_channels: int, max_samples: int = 30000):
        if n_channels <= 0 or max_samples <= 0:
            raise ValueError("n_channels and max_samples must be positive")
        self.n_channels = int(n_channels)
        self.max_samples = int(max_samples)
        self.reset()

    def reset(self):
        self._chunks: deque[tuple[int, np.ndarray]] = deque()
        self._start = None
        self._end = None

    @property
    def sample_range(self):
        if self._start is None:
            return None
        return self._start, self._end

    def append(self, data, start_sample: int, retain_from: int | None = None):
        data = np.asarray(data)
        start_sample = int(start_sample)
        if data.ndim != 2 or data.shape[0] != self.n_channels:
            raise ValueError(f"data must have shape ({self.n_channels}, samples)")
        if data.shape[1] == 0:
            return
        end_sample = start_sample + data.shape[1]
        if self._end is not None and start_sample != self._end:
            raise ValueError(f"non-contiguous append: expected {self._end}, got {start_sample}")
        if retain_from is not None and end_sample - int(retain_from) > self.max_samples:
            raise BufferError(
                f"unfinished trial needs {end_sample - int(retain_from)} samples, "
                f"exceeding buffer capacity {self.max_samples}"
            )
        self._chunks.append((start_sample, data.copy()))
        if self._start is None:
            self._start = start_sample
        self._end = end_sample

        target_start = max(self._start, self._end - self.max_samples)
        if retain_from is not None:
            target_start = min(target_start, int(retain_from))
        while self._chunks:
            chunk_start, chunk = self._chunks[0]
            chunk_end = chunk_start + chunk.shape[1]
            if chunk_end <= target_start:
                self._chunks.popleft()
                self._start = chunk_end
                continue
            if chunk_start < target_start:
                trim = target_start - chunk_start
                self._chunks[0] = (target_start, chunk[:, trim:].copy())
                self._start = target_start
            break
        if self._chunks:
            self._start = self._chunks[0][0]

    def get(self, start_sample: int, end_sample: int) -> np.ndarray:
        start_sample, end_sample = int(start_sample), int(end_sample)
        if end_sample <= start_sample:
            raise ValueError("end_sample must be greater than start_sample")
        if self._start is None or start_sample < self._start or end_sample > self._end:
            raise IndexError(f"requested [{start_sample}, {end_sample}) outside buffer {self.sample_range}")
        parts = []
        for chunk_start, chunk in self._chunks:
            chunk_end = chunk_start + chunk.shape[1]
            left, right = max(start_sample, chunk_start), min(end_sample, chunk_end)
            if left < right:
                parts.append(chunk[:, left - chunk_start:right - chunk_start])
        result = np.concatenate(parts, axis=1)
        if result.shape[1] != end_sample - start_sample:
            raise RuntimeError("buffer contains a gap in requested interval")
        return result

\n