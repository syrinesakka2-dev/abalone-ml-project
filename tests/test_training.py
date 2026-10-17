"""Tests for the Abalone training pipeline."""

import json
from pathlib import Path

import pandas as pd
import pytest

from src import train as train_module
from src.train import build_pipeline, load_data

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT_DIR / "data" / "abalone.csv"


def test_dataset_has_expected_shape() -> None:
    """The dataset should have 4177 rows and 9 columns."""
    data = pd.read_csv(DATA_PATH)
    assert data.shape == (4177, 9)


def test_load_data_returns_valid_dataset() -> None:
    """A valid dataset should load successfully."""
    data = load_data(DATA_PATH)
    assert not data.empty
    assert "Rings" in data.columns


def test_load_data_rejects_missing_columns(tmp_path: Path) -> None:
    """Loading an incomplete dataset should raise a clear error."""
    path = tmp_path / "invalid.csv"
    pd.DataFrame({"Sex": ["M"]}).to_csv(path, index=False)

    with pytest.raises(ValueError, match="Missing required columns"):
        load_data(path)


def test_load_data_rejects_empty_dataset(tmp_path: Path) -> None:
    """An empty dataset should be rejected."""
    path = tmp_path / "empty.csv"
    pd.DataFrame(
        columns=pd.Index(
            [
                "Sex",
                "Length",
                "Diameter",
                "Height",
                "Whole_weight",
                "Shucked_weight",
                "Viscera_weight",
                "Shell_weight",
                "Rings",
            ]
        )
    ).to_csv(path, index=False)

    with pytest.raises(ValueError, match="Dataset is empty"):
        load_data(path)


def test_load_data_rejects_missing_values(tmp_path: Path) -> None:
    """Rows with missing required values should be rejected."""
    data = pd.read_csv(DATA_PATH)
    data.loc[0, "Height"] = float("nan")
    path = tmp_path / "missing_values.csv"
    data.to_csv(path, index=False)

    with pytest.raises(ValueError, match="Dataset contains missing values"):
        load_data(path)


def test_pipeline_can_be_created() -> None:
    """The pipeline should contain preprocessing and a model."""
    pipeline = build_pipeline()
    assert "preprocessor" in pipeline.named_steps
    assert "model" in pipeline.named_steps


def test_pipeline_can_train_and_predict() -> None:
    """The pipeline should train and produce valid predictions."""
    data = pd.read_csv(DATA_PATH).sample(n=200, random_state=42)
    features = data.drop(columns=["Rings"])
    target = data["Rings"]

    pipeline = build_pipeline()
    pipeline.fit(features, target)
    predictions = pipeline.predict(features)

    assert len(predictions) == len(target)
    assert all(prediction > 0 for prediction in predictions)


def test_train_saves_model_and_metrics(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Training should save the model and evaluation metrics."""
    artifact_dir = tmp_path / "artifacts"
    monkeypatch.setattr(train_module, "DATA_PATH", DATA_PATH)
    monkeypatch.setattr(train_module, "ARTIFACT_DIR", artifact_dir)

    metrics = train_module.train()

    assert (artifact_dir / "model.joblib").is_file()
    metrics_path = artifact_dir / "metrics.json"
    assert metrics_path.is_file()

    saved_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert saved_metrics == metrics
    assert metrics["train_rows"] + metrics["test_rows"] == 4177
    assert metrics["mae"] >= 0
    assert metrics["rmse"] >= 0


def test_load_data_rejects_unreadable_path(tmp_path: Path) -> None:
    """Loading a nonexistent file should raise an error."""
    with pytest.raises(FileNotFoundError):
        load_data(tmp_path / "does_not_exist.csv")
