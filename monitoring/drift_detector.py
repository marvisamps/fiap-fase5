"""Drift detection utilities for model monitoring."""

import numpy as np
import pandas as pd
from scipy import stats
from typing import Dict, List, Tuple, Any
from dataclasses import dataclass

from src.utils import setup_logging

logger = setup_logging()


@dataclass
class DriftResult:
    """Result of drift detection analysis."""
    feature_name: str
    psi_score: float
    ks_statistic: float
    ks_pvalue: float
    drift_detected: bool
    severity: str


def calculate_psi(
    expected: np.ndarray,
    actual: np.ndarray,
    bins: int = 10
) -> float:
    """
    Calculate Population Stability Index (PSI).
    
    PSI measures how much a distribution has shifted over time.
    
    Args:
        expected: Training/baseline distribution
        actual: Current/production distribution
        bins: Number of bins for histogram
    
    Returns:
        PSI score (lower is better, >0.25 indicates significant drift)
    """
    min_val = min(expected.min(), actual.min())
    max_val = max(expected.max(), actual.max())
    bin_edges = np.linspace(min_val, max_val, bins + 1)
    
    expected_counts = np.histogram(expected, bins=bin_edges)[0]
    actual_counts = np.histogram(actual, bins=bin_edges)[0]
    
    expected_percents = expected_counts / len(expected)
    actual_percents = actual_counts / len(actual)
    
    expected_percents = np.where(expected_percents == 0, 0.0001, expected_percents)
    actual_percents = np.where(actual_percents == 0, 0.0001, actual_percents)
    
    psi = np.sum((actual_percents - expected_percents) * np.log(actual_percents / expected_percents))
    
    return psi


def calculate_ks_statistic(
    expected: np.ndarray,
    actual: np.ndarray
) -> Tuple[float, float]:
    """
    Calculate Kolmogorov-Smirnov statistic for drift detection.
    
    Args:
        expected: Training/baseline distribution
        actual: Current/production distribution
    
    Returns:
        Tuple of (KS statistic, p-value)
    """
    statistic, pvalue = stats.ks_2samp(expected, actual)
    return statistic, pvalue


def get_drift_severity(psi: float) -> str:
    """Get drift severity based on PSI value."""
    if psi < 0.1:
        return "none"
    elif psi < 0.2:
        return "low"
    elif psi < 0.25:
        return "moderate"
    else:
        return "high"


def detect_drift(
    training_data: pd.DataFrame,
    production_data: pd.DataFrame,
    feature_columns: List[str] = None,
    psi_threshold: float = 0.2,
    ks_alpha: float = 0.05
) -> Dict[str, DriftResult]:
    """
    Detect drift across multiple features.
    
    Args:
        training_data: Training dataset
        production_data: Production/current dataset
        feature_columns: Columns to analyze (all numeric if None)
        psi_threshold: PSI threshold for drift detection
        ks_alpha: Significance level for KS test
    
    Returns:
        Dictionary mapping feature names to DriftResult objects
    """
    if feature_columns is None:
        feature_columns = training_data.select_dtypes(include=[np.number]).columns.tolist()
    
    results = {}
    
    for col in feature_columns:
        if col not in training_data.columns or col not in production_data.columns:
            continue
        
        training_values = training_data[col].dropna().values
        production_values = production_data[col].dropna().values
        
        if len(training_values) < 10 or len(production_values) < 10:
            continue
        
        psi = calculate_psi(training_values, production_values)
        ks_stat, ks_pvalue = calculate_ks_statistic(training_values, production_values)
        
        drift_detected = psi > psi_threshold or ks_pvalue < ks_alpha
        severity = get_drift_severity(psi)
        
        results[col] = DriftResult(
            feature_name=col,
            psi_score=psi,
            ks_statistic=ks_stat,
            ks_pvalue=ks_pvalue,
            drift_detected=drift_detected,
            severity=severity
        )
        
        if drift_detected:
            logger.warning(f"Drift detected in {col}: PSI={psi:.4f}, KS p-value={ks_pvalue:.4f}")
    
    return results


def generate_drift_report(results: Dict[str, DriftResult]) -> str:
    """Generate a human-readable drift report."""
    lines = ["=" * 60, "DRIFT DETECTION REPORT", "=" * 60, ""]
    
    drifted = [r for r in results.values() if r.drift_detected]
    stable = [r for r in results.values() if not r.drift_detected]
    
    lines.append(f"Total features analyzed: {len(results)}")
    lines.append(f"Features with drift: {len(drifted)}")
    lines.append(f"Stable features: {len(stable)}")
    lines.append("")
    
    if drifted:
        lines.append("FEATURES WITH DRIFT:")
        lines.append("-" * 40)
        for r in sorted(drifted, key=lambda x: -x.psi_score):
            lines.append(f"  {r.feature_name}:")
            lines.append(f"    PSI: {r.psi_score:.4f} ({r.severity})")
            lines.append(f"    KS: {r.ks_statistic:.4f} (p={r.ks_pvalue:.4f})")
        lines.append("")
    
    if stable:
        lines.append("STABLE FEATURES:")
        lines.append("-" * 40)
        for r in stable:
            lines.append(f"  {r.feature_name}: PSI={r.psi_score:.4f}")
    
    return "\n".join(lines)


if __name__ == "__main__":
    np.random.seed(42)
    
    training = pd.DataFrame({
        "feature_a": np.random.normal(10, 2, 1000),
        "feature_b": np.random.normal(5, 1, 1000),
        "feature_c": np.random.uniform(0, 1, 1000)
    })
    
    production = pd.DataFrame({
        "feature_a": np.random.normal(10.5, 2.5, 200),
        "feature_b": np.random.normal(5, 1, 200),
        "feature_c": np.random.uniform(0.2, 1.2, 200)
    })
    
    results = detect_drift(training, production)
    print(generate_drift_report(results))
