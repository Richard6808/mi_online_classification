"""Neuracle/Jellyfish adapter with a testable vendor-server boundary."""
from __future__ import annotations

import time
import numpy as np


class NeuracleSource:
    def __init__(self, server, *, sfreq, input_sfreq=None, ch_names=None, trigger_index=None,
                 trigger_name=None,
                 event_mapping=None, chunk_size=250, read_timeout=1.0):
        if sfreq <= 0 or chunk_size <= 0:
            raise ValueError("sfreq and chunk_size must be positive")
        self.server = server
        self.sfreq = float(sfreq)
        self.input_sfreq = float(input_sfreq if input_sfreq is not None else sfreq)
        ratio = self.input_sfreq / self.sfreq
        if self.input_sfreq < self.sfreq or not np.isclose(ratio, round(ratio)):
            raise ValueError("Neuracle output sfreq must be an integer downsample of input_sfreq")
        self.decimation = int(round(ratio))
        self._input_samples = 0
        self._filter_state = None
        if self.decimation > 1:
            from scipy.signal import butter
            self._sos = butter(8, 0.8 / self.decimation, btype="lowpass", output="sos")
        else:
            self._sos = None
        self.ch_names = tuple(ch_names) if ch_names is not None else None
        self.trigger_index = trigger_index
        self.trigger_name = trigger_name
        self.event_mapping = dict(event_mapping or {})
        self.chunk_size = int(chunk_size)
        self.read_timeout = float(read_timeout)
        self.current_sample = 0
        self._stopped = False
        self._trigger_state = 0

    @classmethod
    def from_jellyfish(cls, *, host="127.0.0.1", port=8712, sfreq=1000,
                       output_sfreq=None,
                       buffer_seconds=5, ch_names=None, trigger_index=None,
                       trigger_name=None, event_mapping=None, read_timeout=10.0):
        """Create/connect the migrated Neuracle API using explicit lab settings."""
        from src.data.neuracle_api.neuracle_api import DataServerThread
        server = DataServerThread(sample_rate=int(sfreq), t_buffer=buffer_seconds)
        source = cls(server, sfreq=output_sfreq or sfreq, input_sfreq=sfreq, ch_names=ch_names,
                     trigger_index=trigger_index, trigger_name=trigger_name,
                     event_mapping=event_mapping, read_timeout=read_timeout)
        return source.connect(host, port)

    def connect(self, host, port=8712):
        # This vendor API returns True when connection failed ("notconnect").
        if self.server.connect(host, port):
            raise ConnectionError(f"Could not connect to Jellyfish at {host}:{port}")
        deadline = time.monotonic() + self.read_timeout
        while not self.server.isReady():
            if time.monotonic() >= deadline:
                self.close()
                raise TimeoutError("Jellyfish did not provide ready metadata")
            time.sleep(0.01)
        names = tuple(getattr(self.server, "channelNames", ()))
        types = tuple(getattr(self.server, "channelTypes", ()))
        if not names:
            self.close()
            raise RuntimeError("Jellyfish metadata did not provide channel names")
        if self.trigger_name is not None:
            if self.trigger_name not in names:
                raise ValueError(f"Configured trigger channel {self.trigger_name!r} not found")
            self.trigger_index = names.index(self.trigger_name)
        elif self.trigger_index is None:
            trigger_candidates = [i for i, kind in enumerate(types)
                                 if "trigger" in str(kind).lower() or "stim" in str(kind).lower()]
            self.trigger_index = trigger_candidates[0] if len(trigger_candidates) == 1 else None
        if self.trigger_index is None:
            self.close()
            raise ValueError("Trigger channel is ambiguous; configure trigger_index or trigger_name")
        if self.ch_names is None:
            if len(types) == len(names):
                eeg_indices = [i for i, kind in enumerate(types) if "eeg" in str(kind).lower()]
                self.ch_names = tuple(names[i] for i in eeg_indices)
            else:
                self.ch_names = tuple(name for i, name in enumerate(names)
                                      if i != self.trigger_index)
        self.vendor_ch_names = names
        self.vendor_channel_types = types
        self.server.start()
        return self

    def read_chunk(self):
        if self._stopped:
            return None
        # getUpdate() consumes only samples since its previous call. GetBufferData()
        # returns the entire ring and must never be treated as incremental input.
        buffer = getattr(self.server, "buffer", None)
        if buffer is None or not callable(getattr(buffer, "getUpdate", None)):
            raise RuntimeError("Vendor API must expose buffer.getUpdate() incremental reads")
        deadline = time.monotonic() + self.read_timeout
        while not self._stopped:
            block = np.asarray(buffer.getUpdate(), dtype=np.float64)
            if block.ndim == 2 and block.shape[1] > 0:
                break
            if time.monotonic() >= deadline:
                raise TimeoutError("Timed out waiting for new Neuracle samples")
            time.sleep(0.005)
        if self._stopped:
            return None
        if block.ndim != 2 or block.shape[0] <= len(self.ch_names):
            raise RuntimeError("Vendor buffer must contain configured EEG channels and a trigger channel")
        if self.trigger_index < 0:
            trigger_index = block.shape[0] + self.trigger_index
        else:
            trigger_index = self.trigger_index
        if trigger_index >= block.shape[0] or trigger_index < 0:
            raise ValueError("trigger_index is outside the vendor buffer")
        if len(self.vendor_ch_names) != block.shape[0]:
            raise RuntimeError("Vendor metadata channel count changed during acquisition")
        try:
            keep = [self.vendor_ch_names.index(name) for name in self.ch_names]
        except ValueError as exc:
            raise RuntimeError("Configured EEG channel is missing from vendor metadata") from exc
        if trigger_index in keep:
            raise ValueError("Configured EEG channels include the Trigger channel")
        eeg = block[keep]
        if eeg.shape[0] != len(self.ch_names):
            raise RuntimeError("EEG channel count does not match configured ch_names")
        input_start = self._input_samples
        if self._sos is not None:
            from scipy.signal import sosfilt, sosfilt_zi
            if self._filter_state is None:
                self._filter_state = sosfilt_zi(self._sos)[:, None, :] * eeg[:, 0][None, :, None]
            filtered, self._filter_state = sosfilt(self._sos, eeg, axis=-1, zi=self._filter_state)
            select = np.flatnonzero((np.arange(eeg.shape[1]) + input_start) % self.decimation == 0)
            eeg = filtered[:, select]
        self._input_samples += block.shape[1]
        start = self.current_sample
        self.current_sample += eeg.shape[1]
        events = []
        for offset, value in enumerate(block[trigger_index]):
            code = int(value)
            if code and code != self._trigger_state:
                event_sample = int(round((input_start + offset) / self.decimation))
                event = {"sample_index": event_sample, "relative_sample": event_sample - start,
                         "code": code, "label": str(code),
                         "timestamp": (input_start + offset) / self.input_sfreq}
                events.append(event)
            self._trigger_state = code
        mapped_events = []
        for event in events:
            target = self.event_mapping.get(event["code"])
            if target is not None:
                mapped_code = int(target)
                if mapped_code in range(4):
                    mapped_code += 769
                mapped_events.append({**event, "device_code": event["code"],
                                      "code": mapped_code, "mapped_code": mapped_code})
        return {"data": eeg, "start_sample": start, "end_sample": self.current_sample,
                "timestamp": start / self.sfreq, "sfreq": self.sfreq,
                "ch_names": self.ch_names, "all_events": events,
                "events": mapped_events}

    def stop(self):
        self._stopped = True
        stop = getattr(self.server, "stop", None)
        if callable(stop):
            stop()

    def close(self):
        self.stop()
        sock = getattr(self.server, "sock", None)
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass
