
"""REST API for training and predicting Abalone ring counts."""

from __future__ import annotations

import json
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.drift_report import SUMMARY_PATH
from src.monitoring import log_prediction
from src.train import ARTIFACT_DIR, train


app = FastAPI(
    title="Abalone ML API",
    description="Train a regression model and predict Abalone ring counts.",
    version="1.0.0",
)

MODEL_PATH = ARTIFACT_DIR / "model.joblib"


class AbaloneFeatures(BaseModel):
    """Input measurements for one abalone."""

    Sex: str = Field(pattern="^[MFI]$")
    Length: float = Field(gt=0, le=1)
    Diameter: float = Field(gt=0, le=1)
    Height: float = Field(gt=0, le=1)
    Whole_weight: float = Field(gt=0)
    Shucked_weight: float = Field(gt=0)
    Viscera_weight: float = Field(gt=0)
    Shell_weight: float = Field(gt=0)


class PredictionResponse(BaseModel):
    """Predicted ring count."""

    predicted_rings: float


@app.get("/health")
def health() -> dict[str, str]:
    """Report API health."""
    return {"status": "ok"}


@app.post("/train")
def train_model() -> dict[str, Any]:
    """Train the model and return evaluation metrics."""
    try:
        return train()
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/predict", response_model=PredictionResponse)
def predict(features: AbaloneFeatures) -> PredictionResponse:
    """Predict the ring count for one abalone."""
    if not MODEL_PATH.is_file():
        raise HTTPException(
            status_code=503,
            detail="Model not found. Run POST /train first.",
        )

    try:
        model = joblib.load(MODEL_PATH)
        input_data = pd.DataFrame([features.model_dump()])
        prediction = float(model.predict(input_data)[0])
        log_prediction(features.model_dump(), prediction)
    except (ValueError, OSError, KeyError) as exc:
        raise HTTPException(
            status_code=500,
            detail="Prediction failed.",
        ) from exc

    return PredictionResponse(predicted_rings=prediction)


@app.get("/drift")
def get_drift_status() -> dict[str, Any]:
    """Return the latest saved data drift summary."""
    if not SUMMARY_PATH.is_file():
        raise HTTPException(
            status_code=404,
            detail="Drift summary not found. Generate the drift report first.",
        )

    try:
        return json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise HTTPException(
            status_code=500,
            detail="Could not read the drift summary.",
        ) from exc
