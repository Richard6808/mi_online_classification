from __future__ import annotations


class ConsoleFeedback:
    """Display user-facing prediction feedback for one completed MI trial."""

    def __init__(self, display=print):
        self.display = display

    def show(self, trial_id, prediction):
        self.display(
            f"Trial {int(trial_id):03d} prediction={prediction['predicted_class']} "
            f"confidence={float(prediction['confidence']):.3f} "
            f"inference={float(prediction['inference_ms']):.2f} ms"
        )

\n