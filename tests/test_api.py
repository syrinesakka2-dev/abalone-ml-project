
"""Tests for the Abalone REST API."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.dummy import DummyRegressor

from src import api as api_module


client = TestClient(api_module.app)


def valid_payload() -> dict[str, object]:
    """Return a valid prediction request."""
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


def test_health_endpoint() -> None:
    """The health endpoint should report that the API is healthy."""
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_predict_returns_prediction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A valid request should return a prediction."""
    model = DummyRegressor(strategy="constant", constant=11.18)
    model.fit(np.array([[0.0], [1.0]]), np.array([11.18, 11.18]))

    model_path = tmp_path / "model.joblib"
    joblib.dump(model, model_path)
    monkeypatch.setattr(api_module, "MODEL_PATH", model_path)

    response = client.post("/predict", json=valid_payload())

    assert response.status_code == 200
    assert response.json() == {"predicted_rings": 11.18}


def test_predict_rejects_invalid_sex() -> None:
    """An invalid Sex value should be rejected."""
    payload = valid_payload()
    payload["Sex"] = "X"

    response = client.post("/predict", json=payload)

    assert response.status_code == 422


def test_predict_rejects_invalid_length() -> None:
    """A Length value greater than 1 should be rejected."""
    payload = valid_payload()
    payload["Length"] = 1.5

    response = client.post("/predict", json=payload)

    assert response.status_code == 422


def test_predict_without_model_returns_503(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Prediction should fail with 503 when the model does not exist."""
    missing_model = tmp_path / "missing.joblib"
    monkeypatch.setattr(api_module, "MODEL_PATH", missing_model)

    response = client.post("/predict", json=valid_payload())

    assert response.status_code == 503
    assert response.json()["detail"] == "Model not found. Run POST /train first."


def test_predict_handles_model_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Prediction should return 500 when loading the model fails."""
    model_path = tmp_path / "bad_model.joblib"
    model_path.write_text("not a valid joblib model", encoding="utf-8")
    monkeypatch.setattr(api_module, "MODEL_PATH", model_path)

    response = client.post("/predict", json=valid_payload())

    assert response.status_code == 500
    assert response.json()["detail"] == "Prediction failed."


def test_train_endpoint_returns_metrics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The training endpoint should return training metrics."""
    metrics = {
        "train_rows": 3341,
        "test_rows": 836,
        "mae": 1.58,
        "rmse": 2.25,
    }

    monkeypatch.setattr(api_module, "train", lambda: metrics)

    response = client.post("/train")

    assert response.status_code == 200
    assert response.json() == metrics


def test_train_endpoint_handles_invalid_data(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The training endpoint should return 400 for invalid data."""

    def failing_train() -> dict[str, float]:
        raise ValueError("Invalid training data")

    monkeypatch.setattr(api_module, "train", failing_train)

    response = client.post("/train")

    assert response.status_code == 400
    assert response.json()["detail"] == "Invalid training data"


def test_train_endpoint_handles_missing_file(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The training endpoint should return 400 when data is missing."""

    def failing_train() -> dict[str, float]:
        raise FileNotFoundError("Dataset not found")

    monkeypatch.setattr(api_module, "train", failing_train)

    response = client.post("/train")

    assert response.status_code == 400
    assert response.json()["detail"] == "Dataset not found"


def test_predict_logs_prediction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Prediction endpoint logs the input and prediction."""
    logged: dict[str, object] = {}

    class FakeModel:
        """Fake model used to test prediction logging."""

        def predict(self, input_data: pd.DataFrame) -> list[float]:
            """Return a fixed prediction."""
            return [12.5]

    def fake_load_model(_: object) -> FakeModel:
        """Return the fake model instead of loading it."""
        return FakeModel()

    def fake_log_prediction(
        features: dict[str, object],
        predicted_rings: float,
    ) -> None:
        """Store the logged prediction for assertions."""
        logged["features"] = features
        logged["predicted_rings"] = predicted_rings

    model_path = tmp_path / "model.joblib"
    model_path.touch()

    monkeypatch.setattr(api_module, "MODEL_PATH", model_path)
    monkeypatch.setattr(api_module.joblib, "load", fake_load_model)
    monkeypatch.setattr(api_module, "log_prediction", fake_log_prediction)

    response = client.post("/predict", json=valid_payload())

    assert response.status_code == 200
    assert logged["features"] == valid_payload()
    assert logged["predicted_rings"] == 12.5


def test_drift_endpoint_returns_summary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The drift endpoint should return the saved summary."""
    summary_path = tmp_path / "drift_summary.json"
    summary = {
        "drift_share": 0.75,
        "drift_threshold": 0.5,
        "retraining_recommended": True,
        "analyzed_features": 8,
    }
    summary_path.write_text(
        json.dumps(summary),
        encoding="utf-8",
    )
    monkeypatch.setattr(api_module, "SUMMARY_PATH", summary_path)

    response = client.get("/drift")

    assert response.status_code == 200
    assert response.json() == summary


def test_drift_endpoint_without_summary_returns_404(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The drift endpoint should return 404 if no summary exists."""
    summary_path = tmp_path / "missing_summary.json"
    monkeypatch.setattr(api_module, "SUMMARY_PATH", summary_path)

    response = client.get("/drift")

    assert response.status_code == 404
    assert response.json()["detail"] == (
        "Drift summary not found. Generate the drift report first."
    )


def test_drift_endpoint_with_invalid_json_returns_500(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The drift endpoint should return 500 for invalid summary JSON."""
    summary_path = tmp_path / "invalid_summary.json"
    summary_path.write_text("{invalid json", encoding="utf-8")
    monkeypatch.setattr(api_module, "SUMMARY_PATH", summary_path)

    response = client.get("/drift")

    assert response.status_code == 500
    assert response.json()["detail"] == "Could not read the drift summary."
