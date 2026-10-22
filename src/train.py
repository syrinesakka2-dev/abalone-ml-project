"""Train and track a regression model on the Abalone dataset."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
import os

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT_DIR / "data" / "abalone.csv"
ARTIFACT_DIR = ROOT_DIR / "artifacts"
MLFLOW_DIR = ROOT_DIR / "mlruns"
MLFLOW_TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    MLFLOW_DIR.resolve().as_uri(),
)
EXPERIMENT_NAME = "abalone-rings-regression"
TARGET = "Rings"

NUMERIC_FEATURES = [
    "Length",
    "Diameter",
    "Height",
    "Whole_weight",
    "Shucked_weight",
    "Viscera_weight",
    "Shell_weight",
]


def load_data(path: Path) -> pd.DataFrame:
    """Load and validate the Abalone CSV."""
    data = pd.read_csv(path)

    required_columns = NUMERIC_FEATURES + ["Sex", TARGET]
    missing = sorted(set(required_columns) - set(data.columns))

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    if data.empty:
        raise ValueError("Dataset is empty.")

    if data[required_columns].isnull().to_numpy().any():
        raise ValueError("Dataset contains missing values.")

    return data


def build_pipeline() -> Pipeline:
    """Create a preprocessing and regression pipeline."""
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", "passthrough", NUMERIC_FEATURES),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                ["Sex"],
            ),
        ]
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "model",
                RandomForestRegressor(
                    n_estimators=100,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def train() -> dict[str, Any]:
    """Train, evaluate, track, and save the regression model."""
    data = load_data(DATA_PATH)

    features = data.drop(columns=[TARGET])
    target = data[TARGET]

    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=0.2,
        random_state=42,
    )

    pipeline = build_pipeline()

    with mlflow.start_run(experiment_id=_get_experiment_id()):
        pipeline.fit(x_train, y_train)
        predictions = pipeline.predict(x_test)

        metrics: dict[str, Any] = {
            "model": "RandomForestRegressor",
            "target": TARGET,
            "train_rows": len(x_train),
            "test_rows": len(x_test),
            "mae": float(mean_absolute_error(y_test, predictions)),
            "rmse": float(root_mean_squared_error(y_test, predictions)),
        }

        mlflow.log_params(
            {
                "model_type": "RandomForestRegressor",
                "target": TARGET,
                "n_estimators": 100,
                "random_state": 42,
                "test_size": 0.2,
                "training_rows": len(x_train),
                "testing_rows": len(x_test),
            }
        )

        mlflow.log_metrics(
            {
                "mae": metrics["mae"],
                "rmse": metrics["rmse"],
            }
        )

        mlflow.log_dict(metrics, "metrics.json")

        # MLflow's sklearn module does not currently expose complete
        # type information to Pyright.
        mlflow.sklearn.log_model(  # pyright: ignore[reportPrivateImportUsage]
            sk_model=pipeline,
            artifact_path="model",
            registered_model_name="abalone-rings-regressor",
        )

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, ARTIFACT_DIR / "model.joblib")

    (ARTIFACT_DIR / "metrics.json").write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8",
    )

    return metrics


def _get_experiment_id() -> str:
    """Get or create the MLflow experiment."""
    if MLFLOW_TRACKING_URI.startswith(("http://", "https://")):
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    else:
        tracking_path = MLFLOW_DIR.resolve()
        tracking_path.mkdir(parents=True, exist_ok=True)
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

    experiment = mlflow.set_experiment(EXPERIMENT_NAME)
    return experiment.experiment_id
