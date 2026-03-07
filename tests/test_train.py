"""Unit tests for training module."""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import tempfile
import joblib

from src.train import (
    prepare_data,
    get_models,
    train_and_evaluate_model,
    train_all_models,
    save_model,
    load_model,
    run_training_pipeline
)


class TestPrepareData:
    """Tests for prepare_data function."""
    
    def test_returns_correct_types(self):
        X_train, X_test, y_train, y_test, feature_names = prepare_data(
            test_size=0.2, select_k_features=10
        )
        
        assert isinstance(X_train, pd.DataFrame)
        assert isinstance(X_test, pd.DataFrame)
        assert isinstance(y_train, pd.Series)
        assert isinstance(y_test, pd.Series)
        assert isinstance(feature_names, list)
    
    def test_correct_split_ratio(self):
        X_train, X_test, y_train, y_test, _ = prepare_data(
            test_size=0.2, select_k_features=10
        )
        
        total = len(X_train) + len(X_test)
        test_ratio = len(X_test) / total
        
        assert abs(test_ratio - 0.2) < 0.05
    
    def test_stratified_split(self):
        X_train, X_test, y_train, y_test, _ = prepare_data(
            test_size=0.2, select_k_features=10
        )
        
        train_ratio = y_train.mean()
        test_ratio = y_test.mean()
        
        assert abs(train_ratio - test_ratio) < 0.1


class TestGetModels:
    """Tests for get_models function."""
    
    def test_returns_dict(self):
        models = get_models()
        assert isinstance(models, dict)
    
    def test_contains_expected_models(self):
        models = get_models()
        
        assert "logistic_regression" in models
        assert "random_forest" in models
        assert "gradient_boosting" in models
    
    def test_models_have_fit_method(self):
        models = get_models()
        
        for name, model in models.items():
            assert hasattr(model, "fit")
            assert hasattr(model, "predict")


class TestTrainAndEvaluateModel:
    """Tests for train_and_evaluate_model function."""
    
    @pytest.fixture
    def training_data(self):
        """Get training data for tests."""
        return prepare_data(test_size=0.2, select_k_features=10)
    
    def test_returns_metrics_dict(self, training_data):
        X_train, X_test, y_train, y_test, _ = training_data
        models = get_models()
        
        metrics = train_and_evaluate_model(
            models["logistic_regression"],
            X_train, X_test, y_train, y_test,
            "logistic_regression"
        )
        
        assert isinstance(metrics, dict)
        assert "accuracy" in metrics
        assert "f1_macro" in metrics
        assert "confusion_matrix" in metrics
    
    def test_metrics_in_valid_range(self, training_data):
        X_train, X_test, y_train, y_test, _ = training_data
        models = get_models()
        
        metrics = train_and_evaluate_model(
            models["logistic_regression"],
            X_train, X_test, y_train, y_test,
            "logistic_regression"
        )
        
        assert 0 <= metrics["accuracy"] <= 1
        assert 0 <= metrics["f1_macro"] <= 1
        assert 0 <= metrics["precision_macro"] <= 1
        assert 0 <= metrics["recall_macro"] <= 1


class TestTrainAllModels:
    """Tests for train_all_models function."""
    
    def test_returns_best_model_and_metrics(self):
        X_train, X_test, y_train, y_test, _ = prepare_data(
            test_size=0.2, select_k_features=10
        )
        
        best_model, all_metrics = train_all_models(X_train, X_test, y_train, y_test)
        
        assert best_model is not None
        assert hasattr(best_model, "predict")
        assert isinstance(all_metrics, dict)
        assert len(all_metrics) == 3


class TestSaveAndLoadModel:
    """Tests for save_model and load_model functions."""
    
    def test_save_and_load_model(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = Path(tmpdir)
            
            X_train, X_test, y_train, y_test, feature_names = prepare_data(
                test_size=0.2, select_k_features=10
            )
            
            models = get_models()
            model = models["logistic_regression"]
            model.fit(X_train, y_train)
            
            metrics = {"accuracy": 0.95, "f1_macro": 0.93}
            
            save_path = save_model(model, feature_names, metrics, model_path)
            
            assert save_path.exists()
            
            loaded = load_model(save_path)
            
            assert "model" in loaded
            assert "feature_names" in loaded
            assert "metrics" in loaded
            assert "version" in loaded
            assert "training_date" in loaded


class TestRunTrainingPipeline:
    """Tests for run_training_pipeline function."""
    
    def test_pipeline_completes_successfully(self):
        best_model, all_metrics = run_training_pipeline(select_k_features=10)
        
        assert best_model is not None
        assert len(all_metrics) == 3
        
        for model_name, metrics in all_metrics.items():
            assert "accuracy" in metrics
            assert "f1_macro" in metrics
            assert metrics["f1_macro"] > 0.5
