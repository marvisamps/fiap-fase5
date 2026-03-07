"""Unit tests for evaluation module."""

import pytest
import numpy as np
from src.evaluate import (
    compute_metrics,
    get_confusion_matrix_stats,
    is_model_production_ready,
    print_evaluation_report
)


class TestComputeMetrics:
    """Tests for compute_metrics function."""
    
    def test_returns_all_metrics(self):
        y_true = np.array([0, 0, 1, 1, 1])
        y_pred = np.array([0, 0, 1, 1, 0])
        
        metrics = compute_metrics(y_true, y_pred)
        
        assert "accuracy" in metrics
        assert "f1_macro" in metrics
        assert "f1_weighted" in metrics
        assert "precision_macro" in metrics
        assert "recall_macro" in metrics
        assert "confusion_matrix" in metrics
    
    def test_perfect_predictions(self):
        y_true = np.array([0, 0, 1, 1, 1])
        y_pred = np.array([0, 0, 1, 1, 1])
        
        metrics = compute_metrics(y_true, y_pred)
        
        assert metrics["accuracy"] == 1.0
        assert metrics["f1_macro"] == 1.0
    
    def test_with_probabilities(self):
        y_true = np.array([0, 0, 1, 1, 1])
        y_pred = np.array([0, 0, 1, 1, 1])
        y_proba = np.array([0.1, 0.2, 0.8, 0.9, 0.7])
        
        metrics = compute_metrics(y_true, y_pred, y_proba)
        
        assert "roc_auc" in metrics
        assert 0 <= metrics["roc_auc"] <= 1


class TestGetConfusionMatrixStats:
    """Tests for get_confusion_matrix_stats function."""
    
    def test_extracts_correct_values(self):
        cm = [[50, 5], [3, 42]]
        
        stats = get_confusion_matrix_stats(cm)
        
        assert stats["true_negatives"] == 50
        assert stats["false_positives"] == 5
        assert stats["false_negatives"] == 3
        assert stats["true_positives"] == 42
    
    def test_calculates_totals(self):
        cm = [[50, 5], [3, 42]]
        
        stats = get_confusion_matrix_stats(cm)
        
        assert stats["total_samples"] == 100
        assert stats["correct_predictions"] == 92
        assert stats["incorrect_predictions"] == 8


class TestIsModelProductionReady:
    """Tests for is_model_production_ready function."""
    
    def test_passes_with_good_metrics(self):
        metrics = {
            "f1_macro": 0.85,
            "accuracy": 0.90,
            "recall_macro": 0.80
        }
        
        is_ready, reasons = is_model_production_ready(metrics)
        
        assert is_ready is True
        assert len(reasons) == 3
        assert all("[PASS]" in r for r in reasons)
    
    def test_fails_with_poor_f1(self):
        metrics = {
            "f1_macro": 0.50,
            "accuracy": 0.90,
            "recall_macro": 0.80
        }
        
        is_ready, reasons = is_model_production_ready(metrics)
        
        assert is_ready is False
        assert any("[FAIL]" in r and "F1" in r for r in reasons)
    
    def test_fails_with_poor_accuracy(self):
        metrics = {
            "f1_macro": 0.85,
            "accuracy": 0.50,
            "recall_macro": 0.80
        }
        
        is_ready, reasons = is_model_production_ready(metrics)
        
        assert is_ready is False
        assert any("[FAIL]" in r and "Accuracy" in r for r in reasons)
    
    def test_fails_with_poor_recall(self):
        metrics = {
            "f1_macro": 0.85,
            "accuracy": 0.80,
            "recall_macro": 0.50
        }
        
        is_ready, reasons = is_model_production_ready(metrics)
        
        assert is_ready is False
        assert any("[FAIL]" in r and "Recall" in r for r in reasons)
    
    def test_custom_thresholds(self):
        metrics = {
            "f1_macro": 0.60,
            "accuracy": 0.60,
            "recall_macro": 0.55
        }
        
        is_ready, _ = is_model_production_ready(
            metrics, min_f1=0.50, min_accuracy=0.50, min_recall=0.50
        )
        
        assert is_ready is True


class TestPrintEvaluationReport:
    """Tests for print_evaluation_report function."""
    
    def test_prints_without_error(self, capsys):
        metrics = {
            "accuracy": 0.95,
            "f1_macro": 0.93,
            "f1_weighted": 0.94,
            "precision_macro": 0.92,
            "recall_macro": 0.91,
            "roc_auc": 0.98,
            "confusion_matrix": [[50, 5], [3, 42]],
            "classification_report": "test report"
        }
        
        print_evaluation_report(metrics)
        
        captured = capsys.readouterr()
        assert "0.95" in captured.out or "Accuracy" in captured.out
    
    def test_prints_without_roc_auc(self, capsys):
        metrics = {
            "accuracy": 0.95,
            "f1_macro": 0.93,
            "f1_weighted": 0.94,
            "precision_macro": 0.92,
            "recall_macro": 0.91,
            "confusion_matrix": [[50, 5], [3, 42]],
            "classification_report": "test report"
        }
        
        print_evaluation_report(metrics)
        
        captured = capsys.readouterr()
        assert "Accuracy" in captured.out or "0.95" in captured.out
