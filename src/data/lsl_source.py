from __future__ import annotations

import numpy as np


class LSLDataSource:
    """Optional LSL EEG and marker input adapted to the GDF replay chunk schema."""

    def __init__(self, eeg_stream_name=None, marker_stream_name=None, chunk_size=250, timeout=10.0):
        try:
            from pylsl import StreamInlet, resolve_byprop
        except ImportError as exc:
            raise RuntimeError("LSL EEG input requires the optional 'pylsl' package") from exc
        self._StreamInlet = StreamInlet
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        self.chunk_size = int(chunk_size)
        eeg_streams = resolve_byprop("type", "EEG", timeout=timeout)
        if eeg_stream_name:
            eeg_streams = [stream for stream in eeg_streams if stream.name() == eeg_stream_name]
        if not eeg_streams:
            raise RuntimeError("No matching LSL EEG stream was found")
        info = eeg_streams[0]
        self.eeg_inlet = StreamInlet(info, max_buflen=60)
        self.sfreq = float(info.nominal_srate())
        if self.sfreq <= 0:
            raise RuntimeError("LSL EEG stream must advertise a positive nominal sample rate")
        self.n_channels = int(info.channel_count())
        self.ch_names = self._read_channel_names(info)
        marker_streams = resolve_byprop("type", "Markers", timeout=timeout) if marker_stream_name else []
        if marker_stream_name:
            marker_streams = [stream for stream in marker_streams if stream.name() == marker_stream_name]
        self.marker_inlet = StreamInlet(marker_streams[0], max_buflen=60) if marker_streams else None
        self.current_sample = 0
        self.origin_timestamp = None
        self._stopped = False

    @staticmethod
    def _read_channel_names(info):
        names = []
        node = info.desc().child("channels").child("channel")
        for _ in range(info.channel_count()):
            names.append(node.child_value("label") or f"EEG{len(names) + 1}")
            node = node.next_sibling()
        return tuple(names)

    def read_chunk(self):
        samples, eeg_timestamps = self.eeg_inlet.pull_chunk(timeout=1.0, max_samples=self.chunk_size)
        while not samples and not self._stopped:
            samples, eeg_timestamps = self.eeg_inlet.pull_chunk(timeout=1.0, max_samples=self.chunk_size)
        if self._stopped:
            return None
        data = np.asarray(samples, dtype=np.float64).T
        if data.shape[0] != self.n_channels:
            raise RuntimeError("LSL sample channel count changed during acquisition")
        start = self.current_sample
        self.current_sample += data.shape[1]
        if self.origin_timestamp is None:
            self.origin_timestamp = float(eeg_timestamps[0])
        timestamp = float(eeg_timestamps[0])
        events = []
        if self.marker_inlet is not None:
            markers, marker_timestamps = self.marker_inlet.pull_chunk(timeout=0.0)
            for marker, marker_timestamp in zip(markers, marker_timestamps):
                try:
                    code = int(marker[0])
                except (ValueError, TypeError, IndexError):
                    continue
                sample_index = int(round((float(marker_timestamp) - self.origin_timestamp) * self.sfreq))
                events.append({
                    "sample_index": sample_index,
                    "relative_sample": sample_index - start,
                    "code": code,
                    "label": str(code),
                    "timestamp": float(marker_timestamp),
                })
        events.sort(key=lambda event: event["sample_index"])
        return {
            "data": data,
            "start_sample": start,
            "end_sample": self.current_sample,
            "timestamp": timestamp,
            "sfreq": self.sfreq,
            "ch_names": self.ch_names,
            "events": [event for event in events if event["code"] in (769, 770, 771, 772)],
            "all_events": events,
        }

    def reset(self):
        raise RuntimeError("LSL streams are live inputs and cannot be rewound")

    def stop(self):
        self._stopped = True

    def close(self):
        self._stopped = True
        self.eeg_inlet.close_stream()
        if self.marker_inlet is not None:
            self.marker_inlet.close_stream()

\n