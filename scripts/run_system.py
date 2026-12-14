from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
from scripts.run_online_replay import run as run_replay
from src.paradigm.marker_publisher import LSLMarkerPublisher, RecordingMarkerPublisher
from src.paradigm.task import ParadigmConfig, TaskParadigm
from src.transfer.experiment import run_transfer_experiment


def main():
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument("--config", type=Path, default=ROOT / "configs/system.json")
    config_args, _ = pre_parser.parse_known_args()
    config_path = config_args.config
    if not config_path.is_absolute():
        config_path = ROOT / config_path
    with config_path.open(encoding="utf-8") as stream:
        config = json.load(stream)
    online_config = config["online"]
    paradigm_config = config["paradigm"]
    transfer_config = config["transfer"]

    parser = argparse.ArgumentParser(description="Unified entry point for MI online system modes")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/system.json")
    parser.add_argument("--mode", choices=("replay", "paradigm", "transfer"), required=True)
    parser.add_argument("--gdf", type=Path, default=ROOT / online_config["gdf"])
    parser.add_argument("--checkpoint", type=Path, default=ROOT / online_config["checkpoint"])
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--realtime", action="store_true")
    parser.add_argument("--lsl", action="store_true")
    parser.add_argument("--trials", type=int, default=paradigm_config["trials"])
    parser.add_argument("--processed-dir", type=Path, default=ROOT / transfer_config["processed_dir"])
    parser.add_argument("--subjects", nargs="+", default=transfer_config["subjects"])
    parser.add_argument("--shots", nargs="+", type=int, default=transfer_config["shots"])
    parser.add_argument("--source-epochs", type=int, default=transfer_config["source_epochs"])
    parser.add_argument("--finetune-epochs", type=int, default=transfer_config["finetune_epochs"])
    parser.add_argument("--device", default=online_config["device"])
    parser.add_argument("--replay-speed", type=float, default=online_config["replay_speed"])
    args = parser.parse_args()

    if args.mode == "replay":
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output = args.output_dir or ROOT / online_config["output_dir"] / f"replay_{stamp}"
        paths, result = run_replay(
            args.gdf, args.checkpoint, output,
            chunk_size=online_config["chunk_size"], device=args.device,
            replay_speed=args.replay_speed, online_config=online_config,
        )
        print(f"Report saved to {paths['report']}. Incomplete trials: {len(result['incomplete_trials'])}")
    elif args.mode == "paradigm":
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output = args.output_dir or ROOT / "results/paradigm" / f"markers_{stamp}.csv"
        publisher = LSLMarkerPublisher() if args.lsl else RecordingMarkerPublisher(output)
        task_config = ParadigmConfig(
            trials=args.trials,
            preparation_seconds=paradigm_config["preparation_seconds"],
            imagery_seconds=paradigm_config["imagery_seconds"],
            rest_seconds=paradigm_config["rest_seconds"],
            seed=paradigm_config["seed"],
        )
        events = TaskParadigm(publisher, task_config).run(realtime=args.realtime)
        print(f"Produced {len(events)} markers" + (" to LSL" if args.lsl else f" at {output}"))
    else:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output = args.output_dir or ROOT / transfer_config["output_dir"] / f"run_{stamp}"
        rows, _ = run_transfer_experiment(
            args.processed_dir, output, args.subjects, args.shots,
            args.source_epochs, args.finetune_epochs,
            batch_size=transfer_config["batch_size"], seed=transfer_config["seed"],
            device=args.device, loss_min=transfer_config["msfs_loss_min"],
            msfs_weight=transfer_config["msfs_weight"],
        )
        print(f"Completed {len(rows)} result rows at {output}")


if __name__ == "__main__":
    main()

\n