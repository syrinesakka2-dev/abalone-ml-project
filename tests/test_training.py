
"""Tests for the Abalone training pipeline."""

from pathlib import Path

import pandas as pd
import pytest

from src.train import build_pipeline, load_data

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT_DIR / "data" / "abalone.csv"


def test_dataset_has_expected_shape() -> None:
    """The dataset should have 4177 rows and 9 columns."""
    data = pd.read_csv(DATA_PATH)

    assert data.shape == (4177, 9)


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
        columns=[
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
    data = pd.read_csv(DATA_PATH).sample(
        n=200,
        random_state=42,
    )
    features = data.drop(columns=["Rings"])
    target = data["Rings"]

    pipeline = build_pipeline()
    pipeline.fit(features, target)
    predictions = pipeline.predict(features)

    assert len(predictions) == len(target)
    assert all(prediction > 0 for prediction in predictions)