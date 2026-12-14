from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
)


def calculate_metrics(y_true, y_pred, num_classes: int = 4) -> dict:
    """Calculate standard multiclass MI-BCI metrics.

    Labels are expected to be integer class IDs in [0, num_classes).
    """
    y_true = np.asarray(y_true, dtype=np.int64).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=np.int64).reshape(-1)

    if y_true.size == 0:
        raise ValueError("Cannot calculate metrics for an empty target array.")
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred must have the same shape.")

    labels = list(range(num_classes))
    if np.unique(y_true).size == 1 and np.unique(y_pred).size == 1:
        kappa = 0.0
    else:
        kappa = float(cohen_kappa_score(y_true, y_pred, labels=labels))
        if np.isnan(kappa):
            kappa = 0.0
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(
            y_true, y_pred, labels=labels, average="macro", zero_division=0
        )),
        "kappa": kappa,
        "confusion_matrix": confusion_matrix(
            y_true, y_pred, labels=labels
        ).tolist(),
        "classification_report": classification_report(
            y_true,
            y_pred,
            labels=labels,
            output_dict=True,
            zero_division=0,
        ),
    }
