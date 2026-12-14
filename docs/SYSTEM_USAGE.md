# System usage

All commands below use the project `eegnet311` environment and run from the repository root.

## Event-driven GDF replay and classification

```powershell
python -m scripts.run_system --mode replay
```

The default replay uses `data/raw/BCICIV_2a_gdf/A01T.gdf`, filters EEG causally, manages trial markers, extracts complete cue-locked 4-second epochs, and runs the configured checkpoint. Use `--replay-speed 1` for real-time playback or `0` for maximum speed. Results are written to a timestamped directory under `results/online/` with `predictions.csv`, `events.json`, and `report.json`.

The default checkpoint is the existing A01 diagnostic model. Its recorded validation accuracy was 64.3% on a single A01 split. That checkpoint is useful for verifying end-to-end inference and should not be interpreted as cross-subject performance. Specify a different model with `--checkpoint`.

## Task paradigm and markers

```powershell
python -m scripts.run_system --mode paradigm --realtime
```

The default task schedules 72 balanced trials, records Trial Start and class Cue markers, and writes a timestamped CSV under `results/paradigm/`. Without `--realtime`, markers are generated immediately for a software check. Add `--lsl` to publish to an LSL marker outlet. LSL support requires `pylsl` and an active LSL environment.

For a short non-realtime smoke run:

```powershell
python -m scripts.run_paradigm --trials 8 --output results/paradigm/smoke.csv
```

## LOSO transfer experiment

```powershell
python -m scripts.run_system --mode transfer --device cuda
```

This command pretrains an EEGNet per target subject using only the other subjects, then compares zero-shot, standard fine-tuning, MSFS fine-tuning, and target-only training at 5, 10, 20, and 40 labeled trials per class. The target test trials are never passed to training. Results, checkpoints, source selection metadata, histories, summaries, and plots are written to a new timestamped directory under `results/transfer_learning/`. The paired Wilcoxon test treats the nine subjects as its sample units.

Use smaller epoch counts for a code smoke run, for example `--subjects A01 --shots 5 --source-epochs 1 --finetune-epochs 1`. This verifies the pipeline and is not a scientific result. The default source pretraining and fine-tuning epoch counts are configured in `configs/system.json` and may require substantial runtime on CPU. The full run currently in `results/transfer_learning/loso_full_20261214/` was started before source per-epoch curves were added to the CSV writer. Its `source_pretraining_summary.csv` and each source checkpoint record the selected validation epoch and metric. Runs started with the current code also write source training and validation curves to `training_history.csv`.

The MSFS target-position search follows Xu and Yu, *Maximizing Single-Feature Separability for Improving Transfer Learning in Motor Imagery EEG Decoding*, Brain Sciences 16(2), 230 (2026), DOI [10.3390/brainsci16020230](https://doi.org/10.3390/brainsci16020230). It acts on EEGNet's flattened feature vector immediately before the classifier. The project's validated four-second, 1000-sample epoch and 4–38 Hz causal preprocessing are retained for consistency with the existing dataset pipeline. The configured MSFS threshold and weight are 0.5 and 1.0. Therefore, the experiment is a project-protocol adaptation of the paper, rather than an exact reproduction of all paper preprocessing and hyperparameter settings.

## Configuration

`configs/system.json` contains replay, paradigm, and transfer settings used by `scripts.run_system`. Command-line options override the relevant defaults. The existing `configs/eegnet.yaml` remains the source-training configuration.

\n