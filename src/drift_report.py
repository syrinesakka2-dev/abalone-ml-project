"""Generate an Evidently data drift report for Abalone predictions."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset


ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT_DIR / "data" / "abalone.csv"
PREDICTIONS_PATH = ROOT_DIR / "data" / "predictions.csv"
REPORT_PATH = ROOT_DIR / "reports" / "drift_report.html"
SUMMARY_PATH = ROOT_DIR / "reports" / "drift_summary.json"

FEATURE_COLUMNS = [
    "Sex",
    "Length",
    "Diameter",
    "Height",
    "Whole_weight",
    "Shucked_weight",
    "Viscera_weight",
    "Shell_weight",
]
DRIFT_THRESHOLD = 0.5


def should_retrain(drift_share: float) -> bool:
    """Return True when the share of drifting features reaches the threshold."""
    return drift_share >= DRIFT_THRESHOLD


def generate_drift_report() -> Path:
    """Generate and save an Evidently data drift report."""
    if not DATA_PATH.is_file():
        raise FileNotFoundError(f"Reference dataset not found: {DATA_PATH}")

    if not PREDICTIONS_PATH.is_file():
        raise FileNotFoundError(
            f"Prediction log not found: {PREDICTIONS_PATH}. "
            "Run predictions through the API first."
        )

    reference_data = pd.read_csv(DATA_PATH)
    current_data = pd.read_csv(PREDICTIONS_PATH)

    reference_features: Any = reference_data[FEATURE_COLUMNS]
    current_features: Any = current_data[FEATURE_COLUMNS]

    report = Report([DataDriftPreset()])
    result = report.run(
        current_data=current_features,
        reference_data=reference_features,
    )

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    result.save_html(str(REPORT_PATH))

    return REPORT_PATH
