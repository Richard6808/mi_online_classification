from __future__ import annotations

import csv
from pathlib import Path


class RecordingMarkerPublisher:
    """Record generated markers locally, without claiming hardware acquisition."""

    def __init__(self, output_path):
        self.output_path = Path(output_path)
        self.events = []

    def publish(self, event):
        self.events.append(dict(event))

    def close(self):
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        if self.output_path.exists():
            raise FileExistsError(f"refusing to overwrite marker log {self.output_path}")
        fields = list(self.events[0]) if self.events else ["trial_id", "event_code", "event_name", "timestamp"]
        with self.output_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(self.events)


class LSLMarkerPublisher:
    """Optional Lab Streaming Layer marker outlet, loaded only when requested."""

    def __init__(self, stream_name="MI_Markers", source_id="mi-online-classification"):
        try:
            from pylsl import StreamInfo, StreamOutlet, cf_string, local_clock
        except ImportError as exc:
            raise RuntimeError("LSL publishing requires the optional 'pylsl' package") from exc
        info = StreamInfo(stream_name, "Markers", 1, 0, cf_string, source_id)
        self.outlet = StreamOutlet(info)
        self.local_clock = local_clock

    def publish(self, event):
        self.outlet.push_sample([str(event["event_code"])], timestamp=self.local_clock())

    def close(self):
        self.outlet = None

\n