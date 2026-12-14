from __future__ import annotations

import argparse
import csv
from pathlib import Path

import torch


def export(checkpoint_dir: Path, output_path: Path):
    rows = []
    for path in sorted(checkpoint_dir.glob("*_source.pth")):
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        metadata = checkpoint.get("metadata", {})
        fit_count = metadata.get("source_fit_trials")
        validation_count = metadata.get("source_validation_trials")
        rows.append({
            "target_subject": metadata.get("target_subject_excluded", path.stem.split("_")[0]),
            "source_subjects": ",".join(metadata.get("source_subjects", [])),
            "source_total_trials": (fit_count + validation_count) if fit_count is not None and validation_count is not None else "",
            "source_fit_trials": fit_count if fit_count is not None else "",
            "source_validation_trials": validation_count if validation_count is not None else "",
            "selected_epoch": checkpoint.get("epoch", ""),
            "best_source_validation_macro_f1": checkpoint.get("best_metric", ""),
            "checkpoint": str(path),
        })
    if not rows:
        raise FileNotFoundError(f"No *_source.pth checkpoints found in {checkpoint_dir}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def main():
    parser = argparse.ArgumentParser(description="Export LOSO source checkpoint selection metadata")
    parser.add_argument("checkpoint_dir", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = export(args.checkpoint_dir, args.output)
    print(f"Exported {len(rows)} source checkpoints to {args.output}")


if __name__ == "__main__":
    main()

\n