# Implementation audit

Audit performed against the working tree on 2026-12-14. The `main` branch tracks `origin/main` and has no committed divergence visible in the recent local history. The working tree contains user changes in `data/processed/A01T_processed.npz` and untracked experiment outputs under `results/diagnostics/`, `results/online/`, and `results/transfer_learning/`. These files are preserved.

## Existing implementation

| Planned function | Current implementation | Status |
|---|---|---|
| EEGNet | `src/models/eegnet.py` | Four-class model, accepts `(B,C,T)` and `(B,1,C,T)`. |
| Training and checkpointing | `src/training/trainer.py`, `src/training/checkpoint.py` | Reusable trainer and checkpoint helpers exist. |
| Metrics | `src/training/metrics.py` | Accuracy, macro F1, kappa, confusion matrix, and class report exist. |
| Offline causal preprocessing | `src/data/preprocess.py` | Continuous SOS filtering and 4-second epoch preparation exist. |
| Stateful online causal filter | `src/online/online_filter.py` | `sosfilt` state is retained across chunks. |
| GDF replay | `src/online/gdf_replay.py` | Chunked EEG and full event annotations are available. No pacing or common typed source interface yet. |
| Trial management | `src/online/trial_manager.py` | Cue mapping and basic lifecycle exist. Stream finalization and explicit per-event error reporting need improvement. |
| Verified event-driven extraction | `scripts/test_event_driven_epoch_extraction.py`, `results/online/A01T_event_epochs.npz` | A01T reference comparison reports 288 epochs, shape `(288,22,1000)`, balanced labels, and exact sample agreement. Reuse this cue-to-4-second convention. |
| Online pipeline | `src/online/online_pipeline.py` | Currently emits free-running sliding windows only. It does not coordinate markers, trials, buffering, or epochs. |
| Online inference and feedback | None found | Missing. A diagnostic checkpoint exists at `results/diagnostics/a01_eegnet/a01_eegnet_best.pth`, but it is subject-specific and must not be presented as a general pretrained model. |
| Paradigm and marker publisher | None found | Missing. |
| LOSO split and multi-subject loading | `src/transfer/subject_split.py`, `src/data/multi_subject_dataset.py` | Data loading and fold construction exist. |
| MSFS transfer learning | None found | Missing. Paper formulation/source must be established before implementation. |
| Configuration and unified entry point | `configs/eegnet.yaml`; no `scripts/run_system.py` | Partial configuration, no integrated entry point. |

## Existing tests and artifacts

Tests cover EEGNet, training, subject splits, multi-subject loading, and Trial Manager behavior. Online checks are currently scripts under `src/online/` and `scripts/`. The verified epoch extraction result is present. The model checkpoint found is the A01 diagnostic checkpoint. No raw GDF files or general source-domain checkpoint were found during the file inventory.

## Issues and implementation order

1. Add a bounded absolute-sample EEG buffer and a typed epoch/event interface. Integrate them with the existing causal filter, replay source, and Trial Manager while preserving the existing sliding-window API.
2. Add model inference, prediction logging, and a replay command. Report the subject-specific checkpoint provenance clearly.
3. Add an independent four-class task schedule and marker recording, with LSL publishing optional when the dependency is installed.
4. Verify the specified MSFS paper and implement its exact feature-level objective, then add LOSO fine-tuning and aggregate reporting.
5. Add a unified command/configuration and update user documentation after the components are integrated.

The current working-tree outputs are user-owned and must not be overwritten as part of implementation.

## Implementation progress

The event-driven pipeline now has absolute-index buffering, cross-chunk epoch extraction, stream-finalization reporting, replay speed control, and a tested LSL EEG adapter. It preserves the existing sliding-window API for old diagnostics. EEGNet inference, per-Trial predictions, event logging, and replay evaluation are connected in `scripts/run_online_replay.py`. The task scheduler produces balanced class cues and can record CSV markers or publish them through optional LSL. The MSFS objective, fine tuner, LOSO experiment runner, summaries, and plots are implemented in `src/transfer/`.

The full production-epoch LOSO experiment has run and is saved under `results/transfer_learning/loso_full_20261214/`. It includes 9 target subjects, four calibration sizes, and four comparison methods. Existing `results/transfer_learning/summary.json` reports chance-level values from an earlier diagnostic run and was preserved. The A01 inference checkpoint is subject-specific. Real EEG hardware input remains unavailable, so LSL is implemented as an optional adapter and cannot be hardware-validated here. The full run was created just before source per-epoch curves were added to the CSV logger. Its source checkpoints and `source_pretraining_summary.csv` retain each selected source validation result. New runs record source curves in `training_history.csv`.
\n