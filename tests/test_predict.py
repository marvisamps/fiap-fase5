"""Unit tests for predict module."""

import pytest
import pandas as pd
import numpy as np
from src.predict import (
    predict,
    predict_batch,
    get_model_info,
    get_model_artifact,
    reload_model,
    prepare_input
)
from src.train import load_model


@pytest.fixture
def sample_student():
    """Sample student data for testing."""
    return {
        "fase": 2,
        "idade": 12,
        "inde": 7.5,
        "ranking_geral": 300,
        "ranking_fase": 50,
        "ranking_turma": 10,
        "num_avaliacoes": 3,
        "iaa": 8.0,
        "ieg": 7.5,
        "ips": 7.0,
        "ida": 6.5,
        "ipv": 7.0,
        "nota_mat": 7.0,
        "nota_port": 7.5,
        "indicado_bolsa": 0,
        "ponto_virada": 0,
        "pedra_encoded": 2,
        "anos_no_programa": 3
    }


class TestGetModelArtifact:
    """Tests for get_model_artifact function."""
    
    def test_returns_artifact_dict(self):
        artifact = get_model_artifact()
        
        assert isinstance(artifact, dict)
        assert "model" in artifact
        assert "feature_names" in artifact
        assert "metrics" in artifact


class TestReloadModel:
    """Tests for reload_model function."""
    
    def test_reloads_model(self):
        artifact = reload_model()
        
        assert artifact is not None
        assert "model" in artifact


class TestPrepareInput:
    """Tests for prepare_input function."""
    
    def test_returns_dataframe(self, sample_student):
        artifact = get_model_artifact()
        feature_names = artifact["feature_names"]
        
        result = prepare_input(sample_student, feature_names)
        
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 1
    
    def test_has_correct_columns(self, sample_student):
        artifact = get_model_artifact()
        feature_names = artifact["feature_names"]
        
        result = prepare_input(sample_student, feature_names)
        
        assert list(result.columns) == feature_names


class TestPredict:
    """Tests for predict function."""
    
    def test_returns_prediction_dict(self, sample_student):
        result = predict(sample_student)
        
        assert isinstance(result, dict)
        assert "prediction" in result
        assert "risk_label" in result
        assert "probability_not_at_risk" in result
        assert "probability_at_risk" in result
        assert "confidence" in result
    
    def test_prediction_is_binary(self, sample_student):
        result = predict(sample_student)
        
        assert result["prediction"] in [0, 1]
    
    def test_probabilities_sum_to_one(self, sample_student):
        result = predict(sample_student)
        
        prob_sum = result["probability_not_at_risk"] + result["probability_at_risk"]
        assert abs(prob_sum - 1.0) < 0.01
    
    def test_confidence_matches_max_probability(self, sample_student):
        result = predict(sample_student)
        
        max_prob = max(result["probability_not_at_risk"], result["probability_at_risk"])
        assert abs(result["confidence"] - max_prob) < 0.01


class TestPredictBatch:
    """Tests for predict_batch function."""
    
    def test_returns_list(self, sample_student):
        results = predict_batch([sample_student, sample_student])
        
        assert isinstance(results, list)
        assert len(results) == 2
    
    def test_each_result_has_prediction(self, sample_student):
        results = predict_batch([sample_student, sample_student])
        
        for result in results:
            assert "prediction" in result
            assert "risk_label" in result


class TestGetModelInfo:
    """Tests for get_model_info function."""
    
    def test_returns_info_dict(self):
        info = get_model_info()
        
        assert isinstance(info, dict)
        assert "version" in info
        assert "training_date" in info
        assert "num_features" in info
        assert "feature_names" in info
        assert "metrics" in info
    
    def test_metrics_has_required_fields(self):
        info = get_model_info()
        
        assert "model_name" in info["metrics"]
        assert "f1_macro" in info["metrics"]
        assert "accuracy" in info["metrics"]
