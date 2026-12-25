from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

from src.data.neuracle_source import NeuracleSource
from src.models.subject_model_manager import SubjectModelManager
from src.online.experiment_logger import ExperimentLogger
from src.online.feedback import ConsoleFeedback
from src.online.online_pipeline import OnlinePipeline


def run(config_path, subject_id, models_root, output_dir, device="auto"):
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    source = NeuracleSource.from_jellyfish(
        host=config.get("host", "127.0.0.1"), port=config.get("port", 8712),
        sfreq=float(config.get("input_sfreq", 1000)),
        output_sfreq=float(config.get("output_sfreq", 250)),
        buffer_seconds=float(config.get("buffer_seconds", 5)),
        ch_names=config.get("eeg_channels"), trigger_index=config.get("trigger_index"),
        trigger_name=config.get("trigger_name"),
        event_mapping={int(k): int(v) for k, v in config["event_mapping"].items()},
        read_timeout=float(config.get("read_timeout", 10)),
    )
    engine = SubjectModelManager(models_root, device=device).load(
        subject_id, ch_names=source.ch_names, sfreq=source.sfreq
    )
    pipeline = OnlinePipeline(n_channels=len(source.ch_names), sfreq=source.sfreq,
                              window_seconds=float(config.get("epoch_seconds", 4.0)),
                              subject_id=subject_id)
    logger = ExperimentLogger(metadata={"subject_id": subject_id,
                                        "source": "Neuracle/Jellyfish",
                                        "input_sfreq": source.input_sfreq,
                                        "output_sfreq": source.sfreq,
                                        "channel_names": source.ch_names,
                                        "checkpoint_metadata": engine.checkpoint_metadata,
                                        "inference_timing_scope": "model forward pass and softmax"})
    feedback = ConsoleFeedback()
    try:
        while (chunk := source.read_chunk()) is not None:
            for event in chunk["all_events"]:
                logger.log_event(event)
            result = pipeline.process_chunk(chunk)
            for epoch in result["epochs"]:
                prediction = engine.predict(epoch)
                row = logger.log_prediction(epoch, prediction)
                feedback.show(row["trial_id"], prediction)
    except KeyboardInterrupt:
        pass
    finally:
        logger.metadata["stream_result"] = pipeline.finish()
        paths = logger.save(output_dir)
        source.close()
    return paths


def main():
    parser = argparse.ArgumentParser(description="Run subject-specific Neuracle online MI inference")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--subject-id", required=True)
    parser.add_argument("--models-root", type=Path, default=Path("models/subjects"))
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    output = args.output_dir or Path("results/online") / f"neuracle_{datetime.now():%Y%m%d_%H%M%S}"
    paths = run(args.config, args.subject_id, args.models_root, output, args.device)
    print(f"Saved online report: {paths['report']}")
    print(f"Predictions: {paths['predictions']}")


if __name__ == "__main__":
    main()
