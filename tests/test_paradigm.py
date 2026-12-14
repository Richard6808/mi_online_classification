import csv
from collections import Counter

import pytest

from src.paradigm.marker_publisher import RecordingMarkerPublisher
from src.paradigm.task import ParadigmConfig, TaskParadigm, TaskScheduler


def test_scheduler_is_reproducible_balanced_and_emits_start_then_cue():
    config = ParadigmConfig(trials=12, preparation_seconds=1, imagery_seconds=4, rest_seconds=2, seed=11)
    first = TaskScheduler(config).build()
    second = TaskScheduler(config).build()
    assert first == second
    cues = [event for event in first if event["event_code"] != 768]
    assert Counter(event["event_code"] for event in cues) == {769: 3, 770: 3, 771: 3, 772: 3}
    for start, cue in zip(first[::2], first[1::2]):
        assert start["event_code"] == 768
        assert cue["event_code"] in (769, 770, 771, 772)
        assert cue["trial_id"] == start["trial_id"]
        assert cue["timestamp"] - start["timestamp"] == 1


def test_paradigm_records_markers_without_waiting_and_refuses_overwrite(tmp_path):
    output = tmp_path / "markers.csv"
    publisher = RecordingMarkerPublisher(output)
    events = TaskParadigm(publisher, ParadigmConfig(trials=4)).run(realtime=False, display=lambda _: None)
    rows = list(csv.DictReader(output.open(encoding="utf-8")))
    assert len(rows) == 8 == len(events)
    with pytest.raises(FileExistsError):
        publisher.close()


def test_scheduler_rejects_unbalanced_trial_count():
    with pytest.raises(ValueError, match="multiple of four"):
        TaskScheduler(ParadigmConfig(trials=5))
\n