from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

from src.online.experiment_logger import ExperimentLogger
from src.online.feedback import ConsoleFeedback
from src.online.gdf_replay import GDFReplaySource
from src.online.inference_engine import OnlineInferenceEngine
from src.online.online_pipeline import OnlinePipeline
from src.models.subject_model_manager import SubjectModelManager


ROOT = Path(__file__).resolve().parents[1]


def run(gdf_path, checkpoint_path, output_dir, chunk_size=250, device="auto", replay_speed=0.0, online_config=None, warmup_runs=3, subject_id=None, models_root="models/subjects"):
    source = GDFReplaySource(gdf_path, chunk_size=chunk_size, replay_speed=replay_speed)
    subject_id = subject_id or source.file_path.stem[:3]
    pipeline_options = dict(online_config or {})
    pipeline_options.pop("chunk_size", None)
    pipeline_options.pop("replay_speed", None)
    pipeline_options.pop("device", None)
    pipeline_options.pop("gdf", None)
    pipeline_options.pop("checkpoint", None)
    pipeline_options.pop("output_dir", None)
    pipeline_options.pop("n_channels", None)
    pipeline_options.pop("sfreq", None)
    pipeline_options.pop("epoch_seconds", None)
    pipeline = OnlinePipeline(
        n_channels=source.n_channels,
        sfreq=source.sfreq,
        window_seconds=float((online_config or {}).get("epoch_seconds", 4.0)),
        subject_id=subject_id,
        **pipeline_options,
    )
    if subject_id:
        inference = SubjectModelManager(models_root, device=device).load(
            subject_id, ch_names=source.ch_names, sfreq=source.sfreq
        )
        inference.warmup_runs = int(warmup_runs)
        inference.checkpoint_metadata = {
            **inference.checkpoint_metadata,
            "subject_id": subject_id,
        }
    else:
        inference = OnlineInferenceEngine(checkpoint_path, device=device, warmup_runs=warmup_runs)
    feedback = ConsoleFeedback()
    logger = ExperimentLogger(metadata={
        "checkpoint": str(checkpoint_path),
        "checkpoint_config": inference.checkpoint_config,
        "checkpoint_metadata": inference.checkpoint_metadata,
        "warmup_runs": inference.warmup_runs,
        "timing_method": inference.timing_method,
        "inference_timing_scope": "model forward pass and softmax; excludes NumPy-to-Tensor conversion and host-to-device transfer",
        "subject_id": subject_id,
        "evaluation_scope": (
            "A01 diagnostic checkpoint was fit using 232 A01 trials and selected using 56 A01 validation trials. "
            "A01T replay metrics cover those same 288 trials and are not an independent test estimate."
            if subject_id == "A01" and inference.checkpoint_metadata.get("experiment") == "A01_single_subject_diagnostic"
            else "Replay predictions are compared with GDF labels. Confirm the checkpoint training data are independent before interpreting metrics as held-out performance."
        ),
    })
    try:
        while (chunk := source.read_chunk()) is not None:
            for event in chunk["all_events"]:
                logger.log_event(event)
            result = pipeline.process_chunk(chunk)
            for epoch in result["epochs"]:
                prediction = inference.predict(epoch)
                row = logger.log_prediction(epoch, prediction)
                feedback.show(row["trial_id"], prediction)
        stream_result = pipeline.finish()
        logger.metadata["stream_result"] = stream_result
        paths = logger.save(output_dir)
    finally:
        source.close()
    return paths, stream_result


def main():
    parser = argparse.ArgumentParser(description="Run event-driven EEGNet inference on a GDF replay")
    parser.add_argument("--gdf", type=Path, default=ROOT / "data/raw/BCICIV_2a_gdf/A01T.gdf")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "results/diagnostics/a01_eegnet/a01_eegnet_best.pth")
    parser.add_argument("--subject-id", help="load models/subjects/<subject_id>/best_model.pth")
    parser.add_argument("--models-root", type=Path, default=ROOT / "models/subjects")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--chunk-size", type=int, default=250)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--warmup-runs", type=int, default=3)
    parser.add_argument("--replay-speed", type=float, default=0.0, help="0 for maximum speed, 1 for real-time")
    args = parser.parse_args()
    output_dir = args.output_dir or ROOT / "results/online" / f"replay_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    paths, status = run(args.gdf, args.checkpoint, output_dir, args.chunk_size, args.device, args.replay_speed, warmup_runs=args.warmup_runs, subject_id=args.subject_id, models_root=args.models_root)
    print(f"\nSaved online report: {paths['report']}")
    print(f"Predictions: {paths['predictions']}")
    if status["incomplete_trials"]:
        print(f"Incomplete trials: {status['incomplete_trials']}")


if __name__ == "__main__":
    main()
