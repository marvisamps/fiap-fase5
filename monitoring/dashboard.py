"""Streamlit dashboard for model monitoring and drift detection."""

import streamlit as st
import pandas as pd
import numpy as np
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.train import load_model
from src.utils import get_project_root, load_prediction_logs
from monitoring.drift_detector import detect_drift, get_drift_severity


def load_training_data() -> pd.DataFrame:
    """Load training data for drift comparison."""
    try:
        from src.feature_engineering import get_engineered_features
        X_train, _ = get_engineered_features(select_k=20)
        return X_train
    except Exception:
        return pd.DataFrame()


def build_production_dataframe(logs: list[dict], feature_names: list[str]) -> pd.DataFrame:
    """Build a DataFrame from production prediction logs."""
    if not logs:
        return pd.DataFrame()
    inputs = [r.get("input", {}) for r in logs]
    df = pd.DataFrame(inputs)

    from src.feature_engineering import engineer_features
    from src.preprocessing import impute_missing_values
    df = engineer_features(df)
    df = impute_missing_values(df)

    common = [f for f in feature_names if f in df.columns]
    return df[common] if common else pd.DataFrame()


def main():
    """Main Streamlit dashboard."""
    st.set_page_config(
        page_title="Passos Magicos ML Monitoring",
        page_icon="📊",
        layout="wide"
    )

    st.title("📊 Passos Magicos ML Monitoring Dashboard")
    st.markdown("---")

    # --- Model Information ---
    col1, col2 = st.columns(2)

    with col1:
        st.header("Model Information")
        try:
            artifact = load_model()

            st.metric("Model Version", artifact.get("version", "Unknown"))
            training_date = artifact.get("training_date", "Unknown")
            st.metric("Training Date", training_date[:10] if isinstance(training_date, str) else "Unknown")

            metrics = artifact.get("metrics", {})
            st.metric("Model Name", metrics.get("model_name", "Unknown"))

            col_a, col_b, col_c = st.columns(3)
            with col_a:
                st.metric("F1 Score", f"{metrics.get('f1_macro', 0):.4f}")
            with col_b:
                st.metric("Accuracy", f"{metrics.get('accuracy', 0):.4f}")
            with col_c:
                st.metric("ROC-AUC", f"{metrics.get('roc_auc', 0):.4f}")

        except Exception as e:
            st.error(f"Could not load model: {e}")

    # --- Prediction Statistics ---
    with col2:
        st.header("Prediction Statistics")

        logs = load_prediction_logs()

        if logs:
            log_df = pd.DataFrame(logs)
            total_predictions = len(log_df)
            at_risk_count = int((log_df["prediction"] == 1).sum())
            avg_confidence = log_df["confidence"].mean()

            st.metric("Total Predictions", total_predictions)
            col_d, col_e = st.columns(2)
            with col_d:
                st.metric("At Risk", at_risk_count)
            with col_e:
                st.metric("Not at Risk", total_predictions - at_risk_count)
            st.metric("Avg Confidence", f"{avg_confidence:.2%}")
        else:
            st.info("No predictions logged yet. Make predictions via the API to see statistics here.")
            log_df = pd.DataFrame()

    st.markdown("---")

    # --- Drift Detection ---
    st.header("Drift Detection")

    training_data = load_training_data()

    if not training_data.empty and logs and len(logs) >= 10:
        feature_names = list(training_data.columns)
        production_data = build_production_dataframe(logs, feature_names)

        if not production_data.empty:
            common_features = [f for f in feature_names if f in production_data.columns]
            results = detect_drift(training_data[common_features], production_data[common_features])

            col3, col4 = st.columns(2)

            with col3:
                st.subheader("Feature Drift Summary")

                drift_data = []
                for name, r in sorted(results.items(), key=lambda x: -x[1].psi_score):
                    drift_data.append({
                        "Feature": r.feature_name,
                        "PSI": round(r.psi_score, 4),
                        "KS Statistic": round(r.ks_statistic, 4),
                        "KS p-value": round(r.ks_pvalue, 4),
                        "Severity": r.severity.upper(),
                        "Drift": "YES" if r.drift_detected else "NO"
                    })
                st.dataframe(pd.DataFrame(drift_data), use_container_width=True)

                drifted_count = sum(1 for r in results.values() if r.drift_detected)
                if drifted_count > 0:
                    st.warning(f"⚠️ Drift detected in {drifted_count}/{len(results)} features")
                else:
                    st.success("✅ No drift detected - model is stable")

            with col4:
                st.subheader("PSI Scores by Feature")
                psi_df = pd.DataFrame({
                    "Feature": [r.feature_name for r in results.values()],
                    "PSI": [r.psi_score for r in results.values()]
                }).set_index("Feature").sort_values("PSI", ascending=True)
                st.bar_chart(psi_df)

                st.markdown("**PSI Interpretation:**")
                st.markdown("""
                - PSI < 0.1: No significant change
                - PSI 0.1-0.2: Low drift
                - PSI 0.2-0.25: Moderate drift
                - PSI > 0.25: High drift (retrain recommended)
                """)
        else:
            st.info("Could not engineer features from production data for drift comparison.")
    elif not training_data.empty and logs and len(logs) < 10:
        st.info(f"Need at least 10 predictions for drift detection. Currently have {len(logs)}.")
    else:
        st.info("Drift detection requires training data and prediction logs. Make predictions via the API first.")

    st.markdown("---")

    # --- Prediction Distribution Over Time ---
    if not log_df.empty and "timestamp" in log_df.columns:
        st.header("Prediction Distribution Over Time")

        log_df["timestamp"] = pd.to_datetime(log_df["timestamp"])
        log_df["date"] = log_df["timestamp"].dt.date

        daily_stats = log_df.groupby("date").agg(
            count=("prediction", "count"),
            risk_rate=("prediction", "mean"),
            avg_confidence=("confidence", "mean")
        ).reset_index()

        col5, col6 = st.columns(2)
        with col5:
            st.subheader("Daily Risk Rate")
            st.line_chart(daily_stats.set_index("date")["risk_rate"])
            st.caption("Proportion of at-risk predictions per day")

        with col6:
            st.subheader("Daily Prediction Volume")
            st.bar_chart(daily_stats.set_index("date")["count"])
            st.caption("Number of predictions per day")

    st.markdown("---")

    # --- Recent Predictions ---
    st.header("Recent Predictions")

    if not log_df.empty:
        display_df = log_df[["timestamp", "prediction", "risk_label", "confidence"]].tail(20).iloc[::-1]
        st.dataframe(
            display_df.style.format({"confidence": "{:.2%}"}),
            use_container_width=True
        )
    else:
        st.info("No predictions to display yet.")

    st.markdown("---")

    # --- Alerts ---
    st.header("System Status")

    col7, col8 = st.columns(2)
    with col7:
        try:
            load_model()
            st.success("✅ Model loaded successfully")
        except Exception:
            st.error("❌ Model could not be loaded")

    with col8:
        if logs:
            last_ts = logs[-1].get("timestamp", "Unknown")
            st.info(f"ℹ️ Last prediction: {last_ts}")
        else:
            st.info("ℹ️ No predictions made yet")


if __name__ == "__main__":
    main()
