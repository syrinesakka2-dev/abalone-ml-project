# Abalone Ring Prediction ML Project

Machine learning project for predicting the number of rings of an abalone using the UCI Abalone dataset.

The project demonstrates a complete ML workflow including data preprocessing, model training, MLflow experiment tracking and model registry, REST API prediction, prediction monitoring, Evidently drift detection, Streamlit visualization, automated testing, Docker deployment, and GitHub Actions CI.

## 1. Project Objective

The objective is to build a machine learning system that predicts the number of rings of an abalone from physical measurements.

The project also includes monitoring to detect changes in incoming data. When the share of drifting features reaches the configured threshold, the system recommends model retraining to help prevent performance degradation caused by changing input data.

## 2. Dataset

The project uses the **UCI Abalone dataset**.

Dataset source:

https://archive.ics.uci.edu/dataset/1/abalone

The dataset contains physical measurements of abalone specimens.

### Input features

- `Sex`
- `Length`
- `Diameter`
- `Height`
- `Whole_weight`
- `Shucked_weight`
- `Viscera_weight`
- `Shell_weight`

### Target

- `Rings`

The target is a numerical value, so this project treats the task as a **regression problem**.

The dataset contains 4,177 observations.

## 3. Machine Learning Pipeline

The training pipeline performs the following steps:

1. Load the Abalone dataset.
2. Validate the required columns.
3. Separate input features and target.
4. Split the data into training and test sets.
5. Encode the categorical `Sex` feature using `OneHotEncoder`.
6. Keep numerical features as numerical values.
7. Train a `RandomForestRegressor`.
8. Evaluate the model using MAE and RMSE.
9. Log parameters and metrics to MLflow.
10. Register the trained model in the MLflow Model Registry.
11. Save the trained model as a local artifact.

The main training code is located in:

```text
src/train.py
```

## 4. Model

The project uses:

```text
RandomForestRegressor
```

with:

- 100 trees
- random state: 42
- parallel training using available CPU cores

The preprocessing and model are combined into a scikit-learn pipeline.

## 5. Model Evaluation

The current model was evaluated on a test set containing 836 observations.

Example evaluation results:

| Metric | Value |
|---|---:|
| Train rows | 3341 |
| Test rows | 836 |
| MAE | 1.585 |
| RMSE | 2.256 |

MAE (Mean Absolute Error) measures the average absolute difference between the predicted and actual number of rings.

RMSE (Root Mean Squared Error) gives greater weight to larger prediction errors.

## 6. MLflow Tracking and Model Registry

MLflow is used to track experiments and register trained models.

The training process logs:

- model parameters
- training/test dataset sizes
- MAE
- RMSE
- trained model
- metrics JSON file

The MLflow experiment is:

```text
abalone-rings-regression
```

The registered model is:

```text
abalone-rings-regressor
```

MLflow local tracking data is stored in:

```text
mlruns/
```

The trained model artifact is stored in:

```text
artifacts/model.joblib
```

## 7. REST API

The project provides a FastAPI REST API.

The API is implemented in:

```text
src/api.py
```

### Health check

```text
GET /health
```

Returns the current API status.

### Train model

```text
POST /train
```

Trains the model and returns the evaluation metrics.

### Predict

```text
POST /predict
```

Accepts the eight abalone input features and returns the predicted number of rings.

Example request:

```json
{
  "Sex": "M",
  "Length": 0.455,
  "Diameter": 0.365,
  "Height": 0.095,
  "Whole_weight": 0.514,
  "Shucked_weight": 0.2245,
  "Viscera_weight": 0.101,
  "Shell_weight": 0.15
}
```

Example response:

```json
{
  "predicted_rings": 12.88
}
```

## 8. Prediction Monitoring

Every prediction made through the API is logged to:

```text
data/predictions.csv
```

The log contains:

- timestamp
- input features
- predicted number of rings

This prediction history is used by the monitoring and drift detection components.

## 9. Evidently Drift Detection

Evidently is used to compare the distribution of incoming prediction data with the original reference dataset.

The drift detection code is located in:

```text
src/drift_report.py
```

The monitored features are:

```text
Sex
Length
Diameter
Height
Whole_weight
Shucked_weight
Viscera_weight
Shell_weight
```

The configured drift threshold is:

```text
50%
```

If at least 50% of the monitored features are detected as drifting, the system recommends retraining the model.

The monitoring process produces:

```text
reports/drift_report.html
reports/drift_summary.json
```

The HTML report provides a detailed Evidently drift analysis.

The JSON summary contains the drift share and whether retraining is recommended.

## 10. Automatic Retraining Decision

The monitoring process contains a decision rule:

```text
drift share >= 0.5
```

When this condition is met:

```text
retraining_recommended = true
```

This provides an automatic mechanism for identifying when the model should be retrained.

The current implementation recommends retraining rather than silently retraining the model automatically because production ground-truth labels are not available in the prediction log.

## 11. Streamlit Dashboard

A Streamlit dashboard is included for monitoring and demonstrating the ML system.

The dashboard provides access to:

- model training
- prediction
- prediction history
- drift monitoring

The Streamlit application is:

```text
streamlit_app.py
```

## 12. Docker

The project can be run using Docker and Docker Compose.

The Docker configuration contains:

```text
Dockerfile
docker-compose.yml
.dockerignore
```

The system contains two services:

```text
api
dashboard
```

The API is available on:

```text
http://localhost:8000
```

The Streamlit dashboard is available on:

```text
http://localhost:8501
```

Start the complete application with:

```powershell
docker compose up --build
```

After the image has already been built, it can also be started with:

```powershell
docker compose up
```

Stop the services with:

```powershell
docker compose down
```

## 13. Installation Without Docker

Create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install the dependencies:

```powershell
python -m pip install -r requirements.txt
```

Run the training pipeline:

```powershell
python -m src.train
```

Start the API:

```powershell
uvicorn src.api:app --reload
```

Start Streamlit separately:

```powershell
streamlit run streamlit_app.py
```

## 14. Testing

The project uses `pytest`.

Run the tests:

```powershell
python -m pytest -q
```

Run the tests with coverage:

```powershell
python -m pytest -q --cov=src --cov-report=term-missing --cov-fail-under=95
```

The current test suite contains 28 tests and achieves approximately 99% coverage of the `src/` package.

## 15. Code Quality

The project uses:

- Flake8
- Pyright
- pre-commit

Run Flake8:

```powershell
flake8 src tests --max-line-length=120
```

Run Pyright:

```powershell
pyright src tests
```

Run all pre-commit checks:

```powershell
pre-commit run --all-files
```

The project follows PEP 8 style guidelines and uses Python type hints.

## 16. GitHub Actions CI

GitHub Actions automatically runs the project's quality checks.

The workflow is located at:

```text
.github/workflows/ci.yml
```

The CI pipeline checks:

1. Python installation
2. Dependency installation
3. Unit tests
4. Test coverage
5. Flake8
6. Pyright

The required test coverage threshold is 95%.

## 17. Git Workflow

Development is organized using feature branches.

Example:

```text
main
   |
   +-- feature/model-training
   |
   +-- feature/api-and-testing
   |
   +-- feature/evidently-monitoring
   |
   +-- feature/docker-compose
```

Features are developed on separate branches and merged into `main` through pull requests.

## 18. Project Structure

```text
abalone-ml-project/
│
├── .github/
│   └── workflows/
│       └── ci.yml
│
├── .dvc/
│
├── data/
│   ├── abalone.csv
│   └── abalone.csv.dvc
│
├── src/
│   ├── __init__.py
│   ├── api.py
│   ├── drift_report.py
│   ├── monitoring.py
│   └── train.py
│
├── tests/
│   ├── test_api.py
│   ├── test_drift_report.py
│   ├── test_monitoring.py
│   └── test_train.py
│
├── artifacts/
├── reports/
│
├── Dockerfile
├── docker-compose.yml
├── .dockerignore
├── .gitignore
├── .pre-commit-config.yaml
├── .gitattributes
├── requirements.txt
├── streamlit_app.py
└── README.md
```

## 19. Monitoring Workflow

The complete monitoring workflow is:

```text
Abalone input
     |
     v
REST API
     |
     v
ML model
     |
     v
Prediction
     |
     +------> data/predictions.csv
                    |
                    v
             Evidently analysis
                    |
                    v
              Drift detected?
                /       \
              No         Yes
              |           |
              v           v
          Continue    Recommend
                     retraining
```

This workflow supports automatic detection of changes in the input data distribution and helps prevent model performance degradation.

## 20. Dataset Attribution

The Abalone dataset is provided by the UCI Machine Learning Repository and is licensed under CC BY 4.0.

Dataset:

https://archive.ics.uci.edu/dataset/1/abalone

## 21. Repository

GitHub repository:

https://github.com/syrinesakka2-dev/abalone-ml-project


## AI Assistance

Claude was used as an AI assistance tool during the development of this project. It helped with understanding project requirements, discussing implementation approaches, troubleshooting errors, improving documentation, and preparing testing and deployment steps.
