from __future__ import annotations

import argparse
from pathlib import Path

from src.transfer.experiment import run_transfer_experiment


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description="Run LOSO few-shot EEGNet transfer and MSFS experiments")
    parser.add_argument("--processed-dir", type=Path, default=ROOT / "data/processed")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/transfer_learning/run")
    parser.add_argument("--subjects", nargs="+", default=[f"A{i:02d}" for i in range(1, 10)])
    parser.add_argument("--shots", nargs="+", type=int, default=[5, 10, 20, 40])
    parser.add_argument("--source-epochs", type=int, default=300)
    parser.add_argument("--finetune-epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--loss-min", type=float, default=0.5)
    parser.add_argument("--msfs-weight", type=float, default=1.0)
    args = parser.parse_args()
    rows, summary = run_transfer_experiment(
        args.processed_dir, args.output_dir, args.subjects, args.shots,
        args.source_epochs, args.finetune_epochs, args.batch_size,
        args.seed, args.device, args.loss_min, args.msfs_weight,
    )
    print(f"Saved {len(rows)} subject-method results and {len(summary)} summary rows under {args.output_dir}")


if __name__ == "__main__":
    main()

\n