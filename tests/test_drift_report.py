"""Tests for Evidently drift report generation."""

from pathlib import Path

import pandas as pd
import pytest

from src import drift_report
from src.drift_report import DRIFT_THRESHOLD, should_retrain


def test_should_retrain_below_threshold() -> None:
    """Retraining should not be recommended below the drift threshold."""
    assert should_retrain(DRIFT_THRESHOLD - 0.01) is False


def test_should_retrain_at_threshold() -> None:
    """Retraining should be recommended at the drift threshold."""
    assert should_retrain(DRIFT_THRESHOLD) is True


def test_should_retrain_above_threshold() -> None:
    """Retraining should be recommended above the drift threshold."""
    assert should_retrain(DRIFT_THRESHOLD + 0.01) is True


def test_get_drift_share() -> None:
    """Extract the drift share from an Evidently result."""

    class FakeResult:
        """Minimal Evidently result representation for testing."""

        def dict(self) -> dict[str, list[dict[str, object]]]:
            return {
                "metrics": [
                    {
                        "metric_name": "DriftedColumnsCount",
                        "value": {"share": 0.75},
                    }
                ]
            }

    assert drift_report._get_drift_share(FakeResult()) == 0.75


def test_generate_drift_report(tmp_path: Path, monkeypatch) -> None:
    """Generate an HTML drift report and retraining summary."""
    reference_path = tmp_path / "abalone.csv"
    predictions_path = tmp_path / "predictions.csv"
    report_path = tmp_path / "reports" / "drift_report.html"
    summary_path = tmp_path / "reports" / "drift_summary.json"

    reference_data = pd.DataFrame(
        [
            {
                "Sex": sex,
                "Length": 0.40 + index * 0.01,
                "Diameter": 0.30 + index * 0.01,
                "Height": 0.08 + index * 0.002,
                "Whole_weight": 0.45 + index * 0.02,
                "Shucked_weight": 0.20 + index * 0.01,
                "Viscera_weight": 0.09 + index * 0.004,
                "Shell_weight": 0.13 + index * 0.006,
                "Rings": 8 + index,
            }
            for index, sex in enumerate(
                ["M", "F", "I", "M", "F", "I", "M", "F", "I", "M"]
            )
        ]
    )

    current_data = reference_data.drop(columns=["Rings"]).copy()
    current_data["predicted_rings"] = [
        10.0,
        11.0,
        9.0,
        12.0,
        10.5,
        8.5,
        11.0,
        9.5,
        10.0,
        12.5,
    ]
    current_data["timestamp"] = "2026-10-06T20:00:00+00:00"

    reference_data.to_csv(reference_path, index=False)
    current_data.to_csv(predictions_path, index=False)

    monkeypatch.setattr(drift_report, "DATA_PATH", reference_path)
    monkeypatch.setattr(
        drift_report,
        "PREDICTIONS_PATH",
        predictions_path,
    )
    monkeypatch.setattr(drift_report, "REPORT_PATH", report_path)
    monkeypatch.setattr(drift_report, "SUMMARY_PATH", summary_path)
    monkeypatch.setattr(
        drift_report,
        "_get_drift_share",
        lambda result: 0.6,
    )

    result = drift_report.generate_drift_report()

    assert result == report_path
    assert report_path.exists()
    assert report_path.stat().st_size > 0

    assert summary_path.exists()

    summary = summary_path.read_text(encoding="utf-8")
    assert '"drift_share": 0.6' in summary
    assert '"drift_threshold": 0.5' in summary
    assert '"retraining_recommended": true' in summary
    assert '"analyzed_features": 8' in summary


def test_generate_drift_report_requires_reference_data(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Raise an error when the reference dataset is missing."""
    monkeypatch.setattr(
        drift_report,
        "DATA_PATH",
        tmp_path / "missing.csv",
    )
    monkeypatch.setattr(
        drift_report,
        "PREDICTIONS_PATH",
        tmp_path / "predictions.csv",
    )

    with pytest.raises(FileNotFoundError, match="Reference dataset not found"):
        drift_report.generate_drift_report()


def test_generate_drift_report_requires_predictions(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Raise an error when prediction logs are missing."""
    reference_path = tmp_path / "abalone.csv"

    pd.DataFrame(
        [
            {
                "Sex": "M",
                "Length": 0.455,
                "Diameter": 0.365,
                "Height": 0.095,
                "Whole_weight": 0.514,
                "Shucked_weight": 0.2245,
                "Viscera_weight": 0.101,
                "Shell_weight": 0.15,
                "Rings": 15,
            }
        ]
    ).to_csv(reference_path, index=False)

    monkeypatch.setattr(drift_report, "DATA_PATH", reference_path)
    monkeypatch.setattr(
        drift_report,
        "PREDICTIONS_PATH",
        tmp_path / "missing_predictions.csv",
    )

    with pytest.raises(FileNotFoundError, match="Prediction log not found"):
        drift_report.generate_drift_report()
