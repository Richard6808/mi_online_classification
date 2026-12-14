import numpy as np
import pytest
from pathlib import Path

from src.online.buffer import ContinuousEEGBuffer
from src.online.online_filter import CausalBandpassFilter
from src.online.online_pipeline import OnlinePipeline
from src.online.gdf_replay import GDFReplaySource


def test_buffer_reads_across_chunks_and_enforces_absolute_range():
    buffer = ContinuousEEGBuffer(n_channels=2, max_samples=8)
    data = np.arange(20, dtype=np.float64).reshape(2, 10)
    buffer.append(data[:, :4], 100)
    buffer.append(data[:, 4:], 104)
    np.testing.assert_array_equal(buffer.get(102, 108), data[:, 2:8])
    assert buffer.sample_range == (102, 110)
    with pytest.raises(IndexError):
        buffer.get(101, 103)


def test_pipeline_emits_one_cue_locked_epoch_across_chunks():
    rng = np.random.default_rng(7)
    raw = rng.standard_normal((22, 1250))
    pipeline = OnlinePipeline(n_channels=22, sfreq=250, max_buffer_seconds=10)
    reference_filter = CausalBandpassFilter(n_channels=22, sfreq=250)
    expected = reference_filter.process(raw)[:, 50:1050]

    chunks = [
        {"data": raw[:, :500], "start_sample": 0, "end_sample": 500,
         "all_events": [
             {"sample_index": 20, "code": 768, "label": "Trial Start"},
             {"sample_index": 50, "code": 770, "label": "Right Hand"},
         ]},
        {"data": raw[:, 500:1000], "start_sample": 500, "end_sample": 1000,
         "all_events": []},
        {"data": raw[:, 1000:], "start_sample": 1000, "end_sample": 1250,
         "all_events": []},
    ]
    emitted = []
    for chunk in chunks:
        emitted.extend(pipeline.process_chunk(chunk)["epochs"])

    assert len(emitted) == 1
    assert emitted[0].data.shape == (22, 1000)
    assert (emitted[0].start_sample, emitted[0].end_sample) == (50, 1050)
    assert emitted[0].label == 1
    assert emitted[0].trial_id == 1
    np.testing.assert_array_equal(emitted[0].data, expected)


def test_pipeline_marks_truncated_epoch_at_end_of_stream():
    pipeline = OnlinePipeline(n_channels=22, sfreq=250, max_buffer_seconds=10)
    chunk = {
        "data": np.zeros((22, 200)), "start_sample": 0, "end_sample": 200,
        "all_events": [
            {"sample_index": 10, "code": 768, "label": "Trial Start"},
            {"sample_index": 50, "code": 769, "label": "Left Hand"},
        ],
    }
    assert pipeline.process_chunk(chunk)["epochs"] == []
    result = pipeline.finish()
    assert result["incomplete_trials"] == [
        {"trial_id": 1, "reason": "stream_ended_before_classification_window_end"}
    ]


def test_a01t_full_replay_matches_validated_epochs():
    root = Path(__file__).resolve().parents[1]
    gdf_path = root / "data/raw/BCICIV_2a_gdf/A01T.gdf"
    reference_path = root / "results/online/A01T_event_epochs.npz"
    if not gdf_path.exists() or not reference_path.exists():
        pytest.skip("A01T GDF or previously validated epoch artifact is unavailable")

    source = GDFReplaySource(gdf_path, chunk_size=250)
    pipeline = OnlinePipeline(n_channels=22, sfreq=250, max_buffer_seconds=30)
    epochs = []
    try:
        while (chunk := source.read_chunk()) is not None:
            epochs.extend(pipeline.process_chunk(chunk)["epochs"])
        status = pipeline.finish()
    finally:
        source.close()

    reference = np.load(reference_path)
    epochs.sort(key=lambda item: item.start_sample)
    actual_x = np.stack([epoch.data for epoch in epochs])
    actual_y = np.asarray([epoch.label for epoch in epochs])
    assert actual_x.shape == (288, 22, 1000)
    assert np.array_equal(actual_y, reference["y"])
    assert np.array_equal(np.asarray([e.trial_id for e in epochs]), reference["trial_ids"])
    assert np.allclose(actual_x, reference["X"], rtol=1e-5, atol=1e-6)
    assert np.array_equal(np.bincount(actual_y, minlength=4), np.full(4, 72))
    assert not status["incomplete_trials"]
    assert pipeline.get_status()["pending_epochs"] == 0
\n