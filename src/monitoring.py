"""Utilities for storing prediction data for ML monitoring."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
PREDICTIONS_PATH = ROOT_DIR / "data" / "predictions.csv"

PREDICTION_COLUMNS = [
    "timestamp",
    "Sex",
    "Length",
    "Diameter",
    "Height",
    "Whole_weight",
    "Shucked_weight",
    "Viscera_weight",
    "Shell_weight",
    "predicted_rings",
]


def log_prediction(features: dict[str, object], predicted_rings: float) -> None:
    """Append one prediction request and result to the monitoring dataset."""
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        **features,
        "predicted_rings": predicted_rings,
    }

    row = pd.DataFrame(
        [record],
        columns=pd.Index(PREDICTION_COLUMNS),
    )

    if PREDICTIONS_PATH.exists():
        row.to_csv(PREDICTIONS_PATH, mode="a", header=False, index=False)
    else:
        row.to_csv(PREDICTIONS_PATH, mode="w", header=True, index=False)
