import numpy as np
import pytest

from src.data.neuracle_source import NeuracleSource
from src.data.neuracle_api.neuracle_api import RingBuffer
from src.online.online_pipeline import OnlinePipeline


def test_ring_buffer_incremental_reads_wrap_and_no_duplicates():
    ring = RingBuffer(2, 5)
    ring.appendBuffer(np.array([[0, 1, 2], [10, 11, 12]]))
    first = ring.getUpdate()
    ring.appendBuffer(np.array([[3, 4, 5, 6], [13, 14, 15, 16]]))
    second = ring.getUpdate()
    assert np.array_equal(first[0], [0, 1, 2])
    assert np.array_equal(second[0], [3, 4, 5, 6])
    assert ring.getUpdate().shape == (2, 0)


def test_ring_buffer_reports_overrun_instead_of_replaying_latest_ring():
    ring = RingBuffer(1, 4)
    ring.appendBuffer(np.arange(6)[None, :])
    with pytest.raises(BufferError, match="overrun"):
        ring.getUpdate()


def test_ring_buffer_exact_capacity_update_returns_full_ring_in_order():
    ring = RingBuffer(1, 4)
    ring.appendBuffer(np.arange(4)[None, :])
    assert np.array_equal(ring.getUpdate()[0], [0, 1, 2, 3])
    ring.appendBuffer(np.arange(4, 8)[None, :])
    assert np.array_equal(ring.getUpdate()[0], [4, 5, 6, 7])


class FakeBuffer:
    def __init__(self, blocks):
        self.blocks = list(blocks)

    def getUpdate(self):
        if self.blocks:
            return self.blocks.pop(0)
        return np.empty((3, 0))


class FakeServer:
    channelNames = ["C3", "C4", "TRG"]
    channelTypes = ["EEG", "EEG", "Trigger"]

    def __init__(self, blocks):
        self.buffer = FakeBuffer(blocks)
        self.started = False
        self.stopped = False

    def connect(self, host, port):
        return False

    def isReady(self):
        return True

    def start(self):
        self.started = True

    def stop(self):
        self.stopped = True


def test_source_separates_trigger_maps_events_and_advances_indices():
    server = FakeServer([
        np.array([[1, 2, 3], [4, 5, 6], [0, 7, 0]], dtype=float),
        np.array([[8, 9], [10, 11], [8, 0]], dtype=float),
    ])
    source = NeuracleSource(server, sfreq=1000, event_mapping={7: 0, 8: 1},
                            read_timeout=0.01).connect("localhost", 8712)
    first, second = source.read_chunk(), source.read_chunk()
    assert first["data"].shape == (2, 3)
    assert first["ch_names"] == ("C3", "C4")
    assert first["events"][0]["device_code"] == 7
    assert first["events"][0]["code"] == 769
    assert second["start_sample"] == first["end_sample"] == 3
    assert second["all_events"][0]["sample_index"] == 3
    source.close()
    assert server.stopped


def test_source_rejects_ambiguous_trigger_metadata():
    server = FakeServer([])
    server.channelTypes = ["EEG", "EEG", "AUX"]
    source = NeuracleSource(server, sfreq=1000, read_timeout=0.01)
    with pytest.raises(ValueError, match="Trigger channel is ambiguous"):
        source.connect("localhost", 8712)


def test_source_causally_decimates_and_preserves_event_sample_alignment():
    server = FakeServer([np.array([[1., 2., 3., 4., 5., 6., 7., 8.],
                                   [0., 0., 0., 769., 769., 0., 0., 0.]])])
    server.channelNames = ["C3", "TRG"]
    server.channelTypes = ["EEG", "Trigger"]
    source = NeuracleSource(server, sfreq=250, input_sfreq=1000,
                            event_mapping={769: 769}, read_timeout=0.01).connect("localhost")
    chunk = source.read_chunk()
    assert chunk["data"].shape == (1, 2)
    assert chunk["sfreq"] == 250
    assert chunk["events"][0]["sample_index"] == 1


def test_simulated_neuracle_chunk_flows_through_trial_epoch_pipeline():
    n_input = 4012
    trigger = np.zeros(n_input)
    trigger[[0, 4, 8]] = [30, 31, 1]
    eeg = np.zeros((2, n_input), dtype=float)
    server = FakeServer([np.vstack([eeg, trigger])])
    server.channelNames = ["C3", "C4", "TRG"]
    server.channelTypes = ["EEG", "EEG", "Trigger"]
    source = NeuracleSource(server, sfreq=250, input_sfreq=1000,
                            event_mapping={30: 32766, 31: 768, 1: 769},
                            read_timeout=0.01).connect("localhost")
    pipeline = OnlinePipeline(n_channels=2, sfreq=250, subject_id="A01")
    chunk = source.read_chunk()
    result = pipeline.process_chunk(chunk)
    assert result["epochs"]
    assert result["epochs"][0].data.shape == (2, 1000)
    assert result["epochs"][0].label == 0
    source.close()
