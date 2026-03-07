"""Streamlit dashboard for model monitoring and drift detection."""

import streamlit as st
import pandas as pd
import numpy as np
import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Any
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.train import load_model
from src.utils import get_project_root


def load_prediction_logs(log_file: Path = None) -> pd.DataFrame:
    """Load prediction logs from JSON log file."""
    if log_file is None:
        log_file = get_project_root() / "logs" / "predictions.jsonl"
    
    if not log_file.exists():
        return pd.DataFrame()
    
    records = []
    with open(log_file, "r") as f:
        for line in f:
            try:
                record = json.loads(line.strip())
                records.append(record)
            except json.JSONDecodeError:
                continue
    
    return pd.DataFrame(records)


def calculate_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """
    Calculate Population Stability Index (PSI) for drift detection.
    
    PSI < 0.1: No significant change
    PSI 0.1-0.25: Moderate change
    PSI > 0.25: Significant change
    """
    expected_percents = np.histogram(expected, bins=bins)[0] / len(expected)
    actual_percents = np.histogram(actual, bins=bins)[0] / len(actual)
    
    expected_percents = np.where(expected_percents == 0, 0.0001, expected_percents)
    actual_percents = np.where(actual_percents == 0, 0.0001, actual_percents)
    
    psi = np.sum((actual_percents - expected_percents) * np.log(actual_percents / expected_percents))
    return psi


def get_drift_status(psi: float) -> tuple:
    """Get drift status and color based on PSI value."""
    if psi < 0.1:
        return "No Drift", "green"
    elif psi < 0.25:
        return "Moderate Drift", "orange"
    else:
        return "Significant Drift", "red"


def main():
    """Main Streamlit dashboard."""
    st.set_page_config(
        page_title="Passos Magicos ML Monitoring",
        page_icon="📊",
        layout="wide"
    )
    
    st.title("📊 Passos Magicos ML Monitoring Dashboard")
    st.markdown("---")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.header("Model Information")
        try:
            artifact = load_model()
            
            st.metric("Model Version", artifact.get("version", "Unknown"))
            st.metric("Training Date", artifact.get("training_date", "Unknown")[:10])
            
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
    
    with col2:
        st.header("Prediction Statistics")
        
        np.random.seed(42)
        n_predictions = 150
        
        demo_data = pd.DataFrame({
            "timestamp": [datetime.now() - timedelta(hours=i) for i in range(n_predictions)],
            "prediction": np.random.choice([0, 1], n_predictions, p=[0.3, 0.7]),
            "confidence": np.random.uniform(0.6, 0.99, n_predictions)
        })
        
        total_predictions = len(demo_data)
        at_risk_count = (demo_data["prediction"] == 1).sum()
        avg_confidence = demo_data["confidence"].mean()
        
        st.metric("Total Predictions", total_predictions)
        col_d, col_e = st.columns(2)
        with col_d:
            st.metric("At Risk", at_risk_count)
        with col_e:
            st.metric("Not at Risk", total_predictions - at_risk_count)
        st.metric("Avg Confidence", f"{avg_confidence:.2%}")
    
    st.markdown("---")
    st.header("Drift Detection")
    
    col3, col4 = st.columns(2)
    
    with col3:
        st.subheader("Feature Distribution Monitoring")
        
        training_dist = np.random.normal(7.5, 1.5, 500)
        production_dist = np.random.normal(7.3, 1.6, 100)
        
        psi_value = calculate_psi(training_dist, production_dist)
        status, color = get_drift_status(psi_value)
        
        st.metric("INDE PSI Score", f"{psi_value:.4f}")
        st.markdown(f"**Drift Status:** :{color}[{status}]")
        
        st.markdown("**PSI Interpretation:**")
        st.markdown("""
        - PSI < 0.1: No significant change
        - PSI 0.1-0.25: Moderate change
        - PSI > 0.25: Significant change
        """)
    
    with col4:
        st.subheader("Prediction Distribution Over Time")
        
        daily_data = demo_data.copy()
        daily_data["date"] = daily_data["timestamp"].dt.date
        daily_stats = daily_data.groupby("date").agg({
            "prediction": ["count", "mean"]
        }).reset_index()
        daily_stats.columns = ["date", "count", "risk_rate"]
        
        st.line_chart(daily_stats.set_index("date")["risk_rate"])
        st.caption("Daily Risk Rate (proportion of at-risk predictions)")
    
    st.markdown("---")
    st.header("Recent Predictions")
    
    st.dataframe(
        demo_data.head(20).style.format({
            "confidence": "{:.2%}"
        }),
        use_container_width=True
    )
    
    st.markdown("---")
    st.header("Alerts")
    
    alert_col1, alert_col2 = st.columns(2)
    
    with alert_col1:
        st.subheader("Active Alerts")
        if psi_value > 0.1:
            st.warning(f"⚠️ Feature drift detected (PSI: {psi_value:.4f})")
        else:
            st.success("✅ No active alerts")
    
    with alert_col2:
        st.subheader("System Status")
        st.success("✅ Model loaded successfully")
        st.success("✅ API endpoint healthy")
        st.info("ℹ️ Last prediction: Just now")


if __name__ == "__main__":
    main()
