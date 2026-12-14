from __future__ import annotations

import argparse
from pathlib import Path

from src.paradigm.marker_publisher import LSLMarkerPublisher, RecordingMarkerPublisher
from src.paradigm.task import ParadigmConfig, TaskParadigm


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description="Run a balanced four-class MI cue task")
    parser.add_argument("--trials", type=int, default=72)
    parser.add_argument("--preparation", type=float, default=2.0)
    parser.add_argument("--imagery", type=float, default=4.0)
    parser.add_argument("--rest", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=ROOT / "results/paradigm/markers.csv")
    parser.add_argument("--realtime", action="store_true")
    parser.add_argument("--lsl", action="store_true", help="publish markers to an LSL outlet")
    args = parser.parse_args()
    publisher = LSLMarkerPublisher() if args.lsl else RecordingMarkerPublisher(args.output)
    config = ParadigmConfig(args.trials, args.preparation, args.imagery, args.rest, args.seed)
    events = TaskParadigm(publisher, config).run(realtime=args.realtime)
    if not args.lsl:
        print(f"Recorded {len(events)} markers to {args.output}")


if __name__ == "__main__":
    main()

\n