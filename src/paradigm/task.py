from __future__ import annotations

from dataclasses import dataclass
import random
import time


CLASS_CODES = {"Left Hand": 769, "Right Hand": 770, "Both Feet": 771, "Tongue": 772}


@dataclass(frozen=True)
class ParadigmConfig:
    trials: int = 72
    preparation_seconds: float = 2.0
    imagery_seconds: float = 4.0
    rest_seconds: float = 2.0
    seed: int = 42


class TaskScheduler:
    """Create a reproducible, class-balanced four-class trial sequence."""

    def __init__(self, config: ParadigmConfig | None = None):
        self.config = config or ParadigmConfig()
        if self.config.trials < 4 or self.config.trials % 4:
            raise ValueError("trials must be a positive multiple of four")
        if min(self.config.preparation_seconds, self.config.imagery_seconds, self.config.rest_seconds) < 0:
            raise ValueError("trial durations cannot be negative")

    def build(self, start_time: float = 0.0):
        labels = list(CLASS_CODES)
        sequence = labels * (self.config.trials // 4)
        random.Random(self.config.seed).shuffle(sequence)
        events = []
        t = float(start_time)
        for trial_id, label in enumerate(sequence, start=1):
            events.append({"trial_id": trial_id, "event_code": 768, "event_name": "Trial Start", "timestamp": t})
            t += self.config.preparation_seconds
            code = CLASS_CODES[label]
            events.append({"trial_id": trial_id, "event_code": code, "event_name": label, "timestamp": t})
            t += self.config.imagery_seconds + self.config.rest_seconds
        return events


class TaskParadigm:
    def __init__(self, publisher, config: ParadigmConfig | None = None):
        self.publisher = publisher
        self.config = config or ParadigmConfig()
        self.scheduler = TaskScheduler(self.config)

    def run(self, realtime=True, display=print):
        start = time.monotonic()
        events = self.scheduler.build(start_time=0.0)
        for event in events:
            delay = event["timestamp"] - (time.monotonic() - start)
            if realtime and delay > 0:
                time.sleep(delay)
            if event["event_code"] in CLASS_CODES.values():
                display(f"Trial {event['trial_id']}: Imagine {event['event_name']}")
            self.publisher.publish({**event, "timestamp": time.time()})
        self.publisher.close()
        return events

\n