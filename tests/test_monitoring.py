"""Tests for prediction monitoring utilities."""

from pathlib import Path

import pandas as pd

from src import monitoring


def valid_features() -> dict[str, object]:
    """Return valid Abalone features."""
    return {
        "Sex": "M",
        "Length": 0.455,
        "Diameter": 0.365,
        "Height": 0.095,
        "Whole_weight": 0.514,
        "Shucked_weight": 0.2245,
        "Viscera_weight": 0.101,
        "Shell_weight": 0.15,
    }


def test_log_prediction_creates_csv(tmp_path: Path, monkeypatch) -> None:
    """A first prediction creates the monitoring CSV."""
    output_path = tmp_path / "predictions.csv"
    monkeypatch.setattr(monitoring, "PREDICTIONS_PATH", output_path)

    monitoring.log_prediction(valid_features(), 9.25)

    assert output_path.exists()

    data = pd.read_csv(output_path)

    assert len(data) == 1
    assert data.loc[0, "Sex"] == "M"
    assert data.loc[0, "Length"] == 0.455
    assert data.loc[0, "predicted_rings"] == 9.25
    assert pd.notna(data.loc[0, "timestamp"])


def test_log_prediction_appends_to_existing_csv(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """A later prediction is appended to the monitoring CSV."""
    output_path = tmp_path / "predictions.csv"
    monkeypatch.setattr(monitoring, "PREDICTIONS_PATH", output_path)

    monitoring.log_prediction(valid_features(), 9.25)
    monitoring.log_prediction(valid_features(), 11.5)

    data = pd.read_csv(output_path)

    assert len(data) == 2
    assert list(data["predicted_rings"]) == [9.25, 11.5]
