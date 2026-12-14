from __future__ import annotations

import csv
import json
from pathlib import Path

from src.training.metrics import calculate_metrics


class ExperimentLogger:
    """Collect per-trial events and predictions, then persist metrics and CSV."""

    def __init__(self, metadata=None):
        self.events = []
        self.predictions = []
        self.metadata = dict(metadata or {})

    def log_event(self, event):
        self.events.append(dict(event))

    def log_prediction(self, epoch, prediction):
        row = {
            "trial_id": int(epoch.trial_id),
            "subject_id": epoch.subject_id,
            "run_id": epoch.run_id,
            "true_label": int(epoch.label),
            "true_class": ("Left Hand", "Right Hand", "Both Feet", "Tongue")[int(epoch.label)],
            "start_sample": int(epoch.start_sample),
            "end_sample": int(epoch.end_sample),
            "timestamp": float(epoch.timestamp),
            **prediction,
        }
        if any(item["trial_id"] == row["trial_id"] for item in self.predictions):
            raise ValueError(f"duplicate prediction for trial {row['trial_id']}")
        self.predictions.append(row)
        return row

    def save(self, output_dir):
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        predictions_path = output_dir / "predictions.csv"
        events_path = output_dir / "events.json"
        report_path = output_dir / "report.json"
        if any(path.exists() for path in (predictions_path, events_path, report_path)):
            raise FileExistsError(f"refusing to overwrite existing experiment files in {output_dir}")

        if self.predictions:
            with predictions_path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(self.predictions[0]))
                writer.writeheader()
                writer.writerows(self.predictions)
            metrics = calculate_metrics(
                [row["true_label"] for row in self.predictions],
                [row["predicted_label"] for row in self.predictions],
            )
        else:
            metrics = {"trial_count": 0}
        events_path.write_text(json.dumps(self.events, ensure_ascii=False, indent=2), encoding="utf-8")
        report = {
            "metrics": metrics,
            "prediction_count": len(self.predictions),
            "unique_trial_count": len({row["trial_id"] for row in self.predictions}),
            "metadata": self.metadata,
        }
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        return {"predictions": predictions_path, "events": events_path, "report": report_path}

\n