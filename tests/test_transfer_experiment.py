import csv

import numpy as np

from src.transfer.experiment import run_transfer_experiment
from scripts.export_source_pretraining_summary import export as export_source_summary


def test_transfer_experiment_runs_one_loso_smoke_fold(tmp_path):
    rng = np.random.default_rng(13)
    processed = tmp_path / "processed"
    processed.mkdir()
    for subject_index in range(1, 10):
        y = np.repeat(np.arange(4), 5)
        X = rng.normal(size=(len(y), 22, 1000)).astype(np.float32)
        np.savez_compressed(
            processed / f"A{subject_index:02d}T_processed.npz",
            X=X,
            y=y,
            sfreq=np.asarray(250.0),
            ch_names=np.asarray([f"C{i}" for i in range(22)]),
        )
    output = tmp_path / "experiment"
    rows, summary = run_transfer_experiment(
        processed, output, subjects=["A01"],
        shots=[1], source_epochs=1, finetune_epochs=1, batch_size=16,
        seed=3, device="cpu", loss_min=10.0,
    )
    assert len(rows) == 4
    assert {row["method"] for row in rows} == {
        "zero_shot", "standard_finetune", "msfs_finetune", "target_only"
    }
    assert (output / "checkpoints/A01_source.pth").is_file()
    assert (output / "subject_results.csv").is_file()
    assert (output / "summary_results.csv").is_file()
    history = list(csv.DictReader((output / "training_history.csv").open(encoding="utf-8")))
    assert any(row["method"] == "source_pretrain" for row in history)
    assert any(row["method"] == "msfs_finetune" for row in history)
    saved = list(csv.DictReader((output / "subject_results.csv").open(encoding="utf-8")))
    assert len(saved) == 4
    assert summary
    source_row = next(row for row in saved if row["method"] == "zero_shot")
    assert int(source_row["source_total_trials"]) == 8 * 20
    assert int(source_row["source_fit_trials"]) + int(source_row["source_validation_trials"]) == 8 * 20
    paired = next(row for row in summary if row["method"] == "msfs_minus_standard")
    assert paired.get("wilcoxon_p") is None
    exported = export_source_summary(output / "checkpoints", output / "source_summary.csv")
    assert len(exported) == 1
    assert exported[0]["target_subject"] == "A01"
\n