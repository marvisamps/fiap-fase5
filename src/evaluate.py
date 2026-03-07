"""Model evaluation module for Passos Magicos ML pipeline."""

import pandas as pd
import numpy as np
from typing import Dict, Any, List, Tuple
from sklearn.metrics import (
    classification_report, confusion_matrix, f1_score,
    accuracy_score, precision_score, recall_score, roc_auc_score,
    precision_recall_curve, roc_curve
)

from .utils import setup_logging
from .train import load_model

logger = setup_logging()


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray = None
) -> Dict[str, Any]:
    """Compute comprehensive evaluation metrics."""
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "f1_macro": f1_score(y_true, y_pred, average="macro"),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted"),
        "f1_binary": f1_score(y_true, y_pred, average="binary"),
        "precision_macro": precision_score(y_true, y_pred, average="macro"),
        "precision_weighted": precision_score(y_true, y_pred, average="weighted"),
        "recall_macro": recall_score(y_true, y_pred, average="macro"),
        "recall_weighted": recall_score(y_true, y_pred, average="weighted"),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "classification_report": classification_report(y_true, y_pred),
        "support": {
            "class_0": int((y_true == 0).sum()),
            "class_1": int((y_true == 1).sum())
        }
    }
    
    if y_proba is not None:
        metrics["roc_auc"] = roc_auc_score(y_true, y_proba)
    
    return metrics


def get_confusion_matrix_stats(cm: List[List[int]]) -> Dict[str, int]:
    """Extract statistics from confusion matrix."""
    tn, fp = cm[0]
    fn, tp = cm[1]
    
    return {
        "true_negatives": tn,
        "false_positives": fp,
        "false_negatives": fn,
        "true_positives": tp,
        "total_samples": tn + fp + fn + tp,
        "correct_predictions": tn + tp,
        "incorrect_predictions": fp + fn
    }


def evaluate_model_fairness(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    sensitive_feature: np.ndarray = None
) -> Dict[str, Any]:
    """Evaluate model fairness across different groups."""
    if sensitive_feature is None:
        return {"message": "No sensitive feature provided for fairness evaluation"}
    
    unique_groups = np.unique(sensitive_feature)
    group_metrics = {}
    
    for group in unique_groups:
        mask = sensitive_feature == group
        if mask.sum() > 0:
            group_metrics[str(group)] = {
                "f1_score": f1_score(y_true[mask], y_pred[mask], average="binary"),
                "accuracy": accuracy_score(y_true[mask], y_pred[mask]),
                "support": int(mask.sum())
            }
    
    return {"group_metrics": group_metrics}


def print_evaluation_report(metrics: Dict[str, Any]) -> None:
    """Print a formatted evaluation report."""
    print("\n" + "=" * 60)
    print("MODEL EVALUATION REPORT")
    print("=" * 60)
    
    print(f"\nOverall Performance:")
    print(f"  Accuracy:           {metrics['accuracy']:.4f}")
    print(f"  F1 Score (macro):   {metrics['f1_macro']:.4f}")
    print(f"  F1 Score (weighted):{metrics['f1_weighted']:.4f}")
    print(f"  Precision (macro):  {metrics['precision_macro']:.4f}")
    print(f"  Recall (macro):     {metrics['recall_macro']:.4f}")
    
    if "roc_auc" in metrics:
        print(f"  ROC-AUC Score:      {metrics['roc_auc']:.4f}")
    
    print(f"\nConfusion Matrix:")
    cm_stats = get_confusion_matrix_stats(metrics['confusion_matrix'])
    print(f"  True Negatives:  {cm_stats['true_negatives']}")
    print(f"  False Positives: {cm_stats['false_positives']}")
    print(f"  False Negatives: {cm_stats['false_negatives']}")
    print(f"  True Positives:  {cm_stats['true_positives']}")
    
    print(f"\nClassification Report:")
    print(metrics['classification_report'])


def is_model_production_ready(
    metrics: Dict[str, Any],
    min_f1: float = 0.70,
    min_accuracy: float = 0.70,
    min_recall: float = 0.65
) -> Tuple[bool, List[str]]:
    """
    Check if model meets production readiness criteria.
    
    Returns:
        is_ready: Boolean indicating production readiness
        reasons: List of reasons for pass/fail
    """
    reasons = []
    is_ready = True
    
    if metrics["f1_macro"] >= min_f1:
        reasons.append(f"[PASS] F1 Score ({metrics['f1_macro']:.4f}) >= {min_f1}")
    else:
        reasons.append(f"[FAIL] F1 Score ({metrics['f1_macro']:.4f}) < {min_f1}")
        is_ready = False
    
    if metrics["accuracy"] >= min_accuracy:
        reasons.append(f"[PASS] Accuracy ({metrics['accuracy']:.4f}) >= {min_accuracy}")
    else:
        reasons.append(f"[FAIL] Accuracy ({metrics['accuracy']:.4f}) < {min_accuracy}")
        is_ready = False
    
    if metrics["recall_macro"] >= min_recall:
        reasons.append(f"[PASS] Recall ({metrics['recall_macro']:.4f}) >= {min_recall}")
    else:
        reasons.append(f"[FAIL] Recall ({metrics['recall_macro']:.4f}) < {min_recall}")
        is_ready = False
    
    return is_ready, reasons


if __name__ == "__main__":
    print("Model Evaluation Module")
    print("Loading saved model...")
    
    try:
        artifact = load_model()
        metrics = artifact.get("metrics", {})
        
        print(f"\nModel: {metrics.get('model_name', 'Unknown')}")
        print(f"Version: {artifact.get('version', 'Unknown')}")
        print(f"Training Date: {artifact.get('training_date', 'Unknown')}")
        print(f"Features: {len(artifact.get('feature_names', []))} features used")
        
        print_evaluation_report(metrics)
        
        is_ready, reasons = is_model_production_ready(metrics)
        print("\n" + "=" * 60)
        print("PRODUCTION READINESS CHECK")
        print("=" * 60)
        for reason in reasons:
            print(f"  {reason}")
        print(f"\nProduction Ready: {'YES' if is_ready else 'NO'}")
        
    except Exception as e:
        print(f"Error loading model: {e}")
        print("Run training first: python -m src.train")
