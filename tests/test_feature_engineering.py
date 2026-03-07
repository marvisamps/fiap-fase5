"""Unit tests for feature engineering module."""

import pytest
import pandas as pd
import numpy as np
from src.feature_engineering import (
    create_indicator_composite,
    create_academic_features,
    create_ranking_features,
    create_engagement_features,
    create_age_phase_features,
    engineer_features,
    select_features_kbest,
    get_engineered_features,
    compute_correlation_matrix,
    remove_leaky_features
)


@pytest.fixture
def sample_features():
    """Create sample feature DataFrame for testing."""
    return pd.DataFrame({
        "fase": [2, 3, 1, 4],
        "idade": [12, 14, 10, 15],
        "inde": [7.5, 8.0, 6.0, 9.0],
        "ranking_geral": [100, 50, 200, 25],
        "ranking_fase": [20, 10, 40, 5],
        "ranking_turma": [5, 2, 10, 1],
        "num_avaliacoes": [3, 4, 2, 4],
        "iaa": [8.0, 7.5, 6.5, 9.0],
        "ieg": [7.5, 8.0, 5.5, 8.5],
        "ips": [7.0, 7.5, 6.0, 8.0],
        "ida": [6.5, 7.0, 5.0, 8.0],
        "ipv": [7.0, 7.5, 5.5, 9.0],
        "ian": [8.0, 8.5, 6.0, 9.5],
        "nota_mat": [7.0, 7.5, 5.5, 8.5],
        "nota_port": [7.5, 8.0, 6.0, 8.0],
        "indicado_bolsa": [0, 1, 0, 1],
        "ponto_virada": [0, 0, 0, 1],
        "pedra_encoded": [2, 2, 1, 3],
        "anos_no_programa": [3, 4, 2, 5]
    })


class TestCreateIndicatorComposite:
    """Tests for create_indicator_composite function."""
    
    def test_creates_composite_features(self, sample_features):
        result = create_indicator_composite(sample_features)
        
        assert "indicator_mean" in result.columns
        assert "indicator_std" in result.columns
        assert "indicator_min" in result.columns
        assert "indicator_max" in result.columns
        assert "indicator_range" in result.columns
    
    def test_indicator_mean_calculation(self, sample_features):
        result = create_indicator_composite(sample_features)
        
        indicators = ["iaa", "ieg", "ips", "ida", "ipv", "ian"]
        expected_mean = sample_features[indicators].mean(axis=1)
        
        pd.testing.assert_series_equal(
            result["indicator_mean"].reset_index(drop=True),
            expected_mean.reset_index(drop=True),
            check_names=False
        )


class TestCreateAcademicFeatures:
    """Tests for create_academic_features function."""
    
    def test_creates_academic_features(self, sample_features):
        result = create_academic_features(sample_features)
        
        assert "nota_media" in result.columns
        assert "nota_diff" in result.columns
        assert "inde_above_mean" in result.columns
    
    def test_nota_media_calculation(self, sample_features):
        result = create_academic_features(sample_features)
        
        expected = (sample_features["nota_mat"] + sample_features["nota_port"]) / 2
        
        pd.testing.assert_series_equal(
            result["nota_media"].reset_index(drop=True),
            expected.reset_index(drop=True),
            check_names=False
        )


class TestCreateRankingFeatures:
    """Tests for create_ranking_features function."""
    
    def test_creates_ranking_percentages(self, sample_features):
        result = create_ranking_features(sample_features)
        
        assert "ranking_geral_pct" in result.columns
        assert "ranking_fase_pct" in result.columns
        assert "ranking_turma_pct" in result.columns
    
    def test_percentages_in_range(self, sample_features):
        result = create_ranking_features(sample_features)
        
        assert (result["ranking_geral_pct"] >= 0).all()
        assert (result["ranking_geral_pct"] <= 1).all()


class TestCreateEngagementFeatures:
    """Tests for create_engagement_features function."""
    
    def test_creates_engagement_features(self, sample_features):
        result = create_engagement_features(sample_features)
        
        assert "high_performer" in result.columns
        assert "veteran" in result.columns
    
    def test_high_performer_logic(self, sample_features):
        result = create_engagement_features(sample_features)
        
        expected = ((sample_features["ponto_virada"] == 1) | 
                    (sample_features["indicado_bolsa"] == 1)).astype(int)
        
        pd.testing.assert_series_equal(
            result["high_performer"].reset_index(drop=True),
            expected.reset_index(drop=True),
            check_names=False
        )


class TestCreateAgePhaseFeatures:
    """Tests for create_age_phase_features function."""
    
    def test_creates_age_phase_features(self, sample_features):
        result = create_age_phase_features(sample_features)
        
        assert "expected_phase" in result.columns
        assert "phase_age_diff" in result.columns


class TestRemoveLeakyFeatures:
    """Tests for remove_leaky_features function."""
    
    def test_removes_leaky_columns(self, sample_features):
        df = create_age_phase_features(sample_features)
        result = remove_leaky_features(df)
        
        assert "ian" not in result.columns
        assert "phase_age_diff" not in result.columns
        assert "expected_phase" not in result.columns


class TestEngineerFeatures:
    """Tests for engineer_features function."""
    
    def test_adds_new_features(self, sample_features):
        result = engineer_features(sample_features)
        
        assert len(result.columns) > len(sample_features.columns)
    
    def test_preserves_original_features(self, sample_features):
        result = engineer_features(sample_features)
        
        for col in sample_features.columns:
            assert col in result.columns


class TestSelectFeaturesKbest:
    """Tests for select_features_kbest function."""
    
    def test_selects_k_features(self, sample_features):
        target = pd.Series([1, 0, 1, 0])
        
        X_selected, selected_features, scores = select_features_kbest(
            sample_features, target, k=5
        )
        
        assert len(selected_features) == 5
        assert len(X_selected.columns) == 5
        assert len(scores) == len(sample_features.columns)
    
    def test_returns_sorted_scores(self, sample_features):
        target = pd.Series([1, 0, 1, 0])
        
        _, _, scores = select_features_kbest(sample_features, target, k=5)
        
        score_values = list(scores.values())
        assert score_values == sorted(score_values, reverse=True)


class TestGetEngineeredFeatures:
    """Tests for get_engineered_features function."""
    
    def test_returns_features_and_target(self):
        features, target = get_engineered_features(select_k=15)
        
        assert isinstance(features, pd.DataFrame)
        assert isinstance(target, pd.Series)
        assert len(features.columns) == 15
    
    def test_removes_leakage_by_default(self):
        features, _ = get_engineered_features()
        
        assert "ian" not in features.columns
        assert "phase_age_diff" not in features.columns


class TestComputeCorrelationMatrix:
    """Tests for compute_correlation_matrix function."""
    
    def test_returns_correlation_matrix(self, sample_features):
        corr = compute_correlation_matrix(sample_features)
        
        assert isinstance(corr, pd.DataFrame)
        assert corr.shape[0] == corr.shape[1]
    
    def test_diagonal_is_one(self, sample_features):
        corr = compute_correlation_matrix(sample_features)
        
        for i in range(len(corr)):
            assert abs(corr.iloc[i, i] - 1.0) < 0.001
