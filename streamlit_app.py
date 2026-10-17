"""Streamlit dashboard for Abalone model monitoring."""

from pathlib import Path

import pandas as pd
import streamlit as st


ROOT_DIR = Path(__file__).resolve().parent
PREDICTIONS_PATH = ROOT_DIR / "data" / "predictions.csv"
REPORT_PATH = ROOT_DIR / "reports" / "drift_report.html"


st.set_page_config(
    page_title="Abalone ML Monitoring",
    page_icon="🐚",
    layout="wide",
)

st.title("Abalone ML Monitoring Dashboard")
st.write("Monitor model predictions and data drift.")


if not PREDICTIONS_PATH.is_file():
    st.warning(
        "No prediction log found. Run predictions through the API first."
    )
else:
    predictions = pd.read_csv(PREDICTIONS_PATH)

    st.subheader("Prediction Overview")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Predictions", len(predictions))

    with col2:
        st.metric(
            "Average predicted rings",
            f"{predictions['predicted_rings'].mean():.2f}",
        )

    with col3:
        st.metric(
            "Maximum predicted rings",
            f"{predictions['predicted_rings'].max():.2f}",
        )

    st.subheader("Prediction History")
    st.dataframe(predictions, width="stretch")

    st.subheader("Prediction Distribution")
    st.bar_chart(predictions["predicted_rings"].value_counts().sort_index())


st.subheader("Evidently Drift Report")

if REPORT_PATH.is_file():
    st.success("Drift report is available.")

    with REPORT_PATH.open("r", encoding="utf-8") as report_file:
        report_html = report_file.read()

    st.html(report_html)
else:
    st.info(
        "No Evidently report found. Generate the drift report first."
    )
