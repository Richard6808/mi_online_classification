# MI online classification

The new subject-specific workflow defaults to two-class motor imagery (Left Hand and Right Hand), matching the current `MI_Robothand` task. Existing four-class GDF/LOSO/MSFS experiments and their event handling remain available as legacy paths. GDF replay or LSL input still uses the existing causal filter, buffer, trial manager, epoch extractor, and EEGNet inference.

## Train an individual model

Prepare one subject's processed NPZ using `src/data/preprocess.py`, then train with:

```powershell
python -m scripts.train_subject --subject-id A01 --data data/processed/A01T_processed.npz
```

Artifacts are written below `models/subjects/A01/`, including best checkpoint, metadata, training history, and held-out test evaluation. The split is stratified by complete trial. If the NPZ includes a per-trial `sessions` array with at least two sessions, the last sorted session is held out for testing; otherwise trials are split into train, validation, and test partitions within the available session. Same-session test scores are held-out trial estimates, not session-independent estimates.

## Neuracle/Jellyfish adapter

`src.data.neuracle_api/neuracle_api.py` contains the Jellyfish API migrated from the lab's `MI_Robothand` project, retaining its Neuracle copyright notice. `src.data.neuracle_source.NeuracleSource.from_jellyfish()` creates the vendor server and connects it; the adapter consumes only `buffer.getUpdate()` samples, separates EEG/Trigger using API metadata or explicit configuration, maps device trigger codes to task codes, assigns monotonically increasing stream sample indices, and raises on timeout or ring overflow. `GetBufferData()` is deliberately not used because it returns the full ring buffer.

## PyQt acquisition GUI

Launch with `python -m scripts.run_acquisition_gui` in an environment with PyQt5 and pyqtgraph. The window connects to Jellyfish on a worker thread, displays up to four EEG traces, accepts subject/session and channel settings, and saves complete cue-locked left/right epochs under `data/subjects/<subject>/<session>/`. Enter a trained model root to display online prediction feedback. This GUI module is syntax-checked here; PyQt5 is not installed in the current `eegnet311` environment, so the native window has not been launched or visually verified.

The GUI currently uses externally received Trigger 1/2 as left/right cues and treats each cue as a trial start for epoch extraction. It does not send TriggerBox pulses or display the legacy MI_Robothand cue task. Confirm the task software and TriggerBox timing when doing hardware integration.

Example setup for the current lab task (left/right Trigger 1/2):

```python
source = NeuracleSource.from_jellyfish(
    host="127.0.0.1", port=8712, sfreq=1000, buffer_seconds=5,
    trigger_name="TRG",
    event_mapping={1: 769, 2: 770},
)
```

The API is bundled because both repositories use the same laboratory device. The source repository configures `127.0.0.1:8712`, 1000 Hz, and 64 transmitted channels; treat these as starting settings and confirm the Jellyfish metadata at connection time. The source code sends Trigger 1 for left hand and 2 for right hand. Hardware connection and BDF comparison remain pending lab access.

## Subject model loading

Use `SubjectModelManager(root="models/subjects").load("A01", ch_names=..., sfreq=...)` to load a subject checkpoint after metadata validation. The inference engine uses the dimensions stored by the model, while the existing GDF online pipeline remains configured for its validated 22-channel, 250 Hz path.

For live Neuracle inference, create a JSON config with `host`, `port`, `input_sfreq`, `output_sfreq`, `buffer_seconds`, `trigger_name` (or `trigger_index`), `eeg_channels` (optional when metadata types identify EEG), and `event_mapping` (for this binary task, `{"1": 769, "2": 770}`). Then run:

```powershell
python -m scripts.run_neuracle_online --config configs/neuracle.local.json --subject-id A01
```

The source adapter applies causal anti-alias filtering and integer decimation when `input_sfreq` is higher than `output_sfreq`. The subject training entry accepts either two or four contiguous class labels; two-class training writes a two-output EEGNet. Confirm channel metadata before a real session.
