"""Unit tests for preprocessing module."""

import pytest
import pandas as pd
import numpy as np
from src.preprocessing import (
    clean_numeric_column,
    encode_pedra,
    encode_boolean_column,
    extract_phase_number,
    create_risk_target,
    preprocess_primary_dataset,
    impute_missing_values,
    scale_features,
    get_preprocessed_data
)


class TestCleanNumericColumn:
    """Tests for clean_numeric_column function."""
    
    def test_comma_decimal_separator(self):
        series = pd.Series(["7,5", "8,25", "9,0"])
        result = clean_numeric_column(series)
        assert result.tolist() == [7.5, 8.25, 9.0]
    
    def test_already_numeric(self):
        series = pd.Series([7.5, 8.25, 9.0])
        result = clean_numeric_column(series)
        assert result.tolist() == [7.5, 8.25, 9.0]
    
    def test_invalid_values(self):
        series = pd.Series(["7,5", "invalid", "9,0"])
        result = clean_numeric_column(series)
        assert result.iloc[0] == 7.5
        assert pd.isna(result.iloc[1])
        assert result.iloc[2] == 9.0


class TestEncodePedra:
    """Tests for encode_pedra function."""
    
    def test_encode_standard_order(self):
        series = pd.Series(["Quartzo", "Ágata", "Ametista", "Topázio"])
        result = encode_pedra(series)
        assert result.tolist() == [0, 1, 2, 3]
    
    def test_encode_legacy_order(self):
        series = pd.Series(["Quartzo", "Agata", "Ametista", "Topázio"])
        result = encode_pedra(series, legacy=True)
        assert result.tolist() == [0, 1, 2, 3]
    
    def test_missing_values(self):
        series = pd.Series(["Quartzo", None, "Topázio"])
        result = encode_pedra(series)
        assert result.iloc[0] == 0
        assert pd.isna(result.iloc[1])
        assert result.iloc[2] == 3


class TestEncodeBooleanColumn:
    """Tests for encode_boolean_column function."""
    
    def test_sim_nao(self):
        series = pd.Series(["Sim", "Não", "Sim"])
        result = encode_boolean_column(series)
        assert result.tolist() == [1, 0, 1]
    
    def test_mixed_formats(self):
        series = pd.Series(["S", "N", "Yes", "No", 1, 0])
        result = encode_boolean_column(series)
        assert result.tolist() == [1, 0, 1, 0, 1, 0]
    
    def test_missing_values(self):
        series = pd.Series(["Sim", None, "Não"])
        result = encode_boolean_column(series)
        assert result.iloc[1] == 0


class TestExtractPhaseNumber:
    """Tests for extract_phase_number function."""
    
    def test_text_format(self):
        series = pd.Series(["Fase 2 (5º e 6º ano)", "Fase 3 (7º e 8º ano)"])
        result = extract_phase_number(series)
        assert result.tolist() == [2.0, 3.0]
    
    def test_short_format(self):
        series = pd.Series(["2H", "3F", "1A"])
        result = extract_phase_number(series)
        assert result.tolist() == [2.0, 3.0, 1.0]
    
    def test_numeric_input(self):
        series = pd.Series([2.0, 3.0, 1.0])
        result = extract_phase_number(series)
        assert result.tolist() == [2.0, 3.0, 1.0]


class TestCreateRiskTarget:
    """Tests for create_risk_target function."""
    
    def test_binary_classification(self):
        defasagem = pd.Series([-2, -1, 0, 1, 2])
        result = create_risk_target(defasagem, binary=True)
        assert result.tolist() == [1, 1, 0, 0, 0]
    
    def test_multiclass_classification(self):
        defasagem = pd.Series([-3, -2, -1, 0, 1])
        result = create_risk_target(defasagem, binary=False)
        assert result.tolist() == [2, 2, 1, 0, 0]


class TestImputeMissingValues:
    """Tests for impute_missing_values function."""
    
    def test_median_imputation(self):
        df = pd.DataFrame({
            "a": [1.0, 2.0, np.nan, 4.0],
            "b": [10.0, np.nan, 30.0, 40.0]
        })
        result = impute_missing_values(df, strategy="median")
        assert result["a"].iloc[2] == 2.0
        assert result["b"].iloc[1] == 30.0
    
    def test_mean_imputation(self):
        df = pd.DataFrame({
            "a": [1.0, 2.0, np.nan, 4.0]
        })
        result = impute_missing_values(df, strategy="mean")
        expected_mean = (1.0 + 2.0 + 4.0) / 3
        assert abs(result["a"].iloc[2] - expected_mean) < 0.001


class TestScaleFeatures:
    """Tests for scale_features function."""
    
    def test_scaling(self):
        df = pd.DataFrame({
            "a": [1.0, 2.0, 3.0, 4.0, 5.0],
            "b": [10.0, 20.0, 30.0, 40.0, 50.0]
        })
        result, scaler = scale_features(df)
        assert abs(result["a"].mean()) < 0.001
        assert abs(result["b"].mean()) < 0.001
    
    def test_exclude_columns(self):
        df = pd.DataFrame({
            "a": [1.0, 2.0, 3.0, 4.0, 5.0],
            "b": [0.0, 1.0, 0.0, 1.0, 0.0]
        })
        result, _ = scale_features(df, exclude_cols=["b"])
        assert result["b"].tolist() == [0.0, 1.0, 0.0, 1.0, 0.0]


class TestGetPreprocessedData:
    """Tests for get_preprocessed_data function."""
    
    def test_returns_features_and_target(self):
        features, target = get_preprocessed_data(scale=False)
        assert isinstance(features, pd.DataFrame)
        assert isinstance(target, pd.Series)
        assert len(features) == len(target)
    
    def test_no_missing_values(self):
        features, _ = get_preprocessed_data(scale=False)
        assert features.isnull().sum().sum() == 0
    
    def test_target_is_binary(self):
        _, target = get_preprocessed_data(scale=False)
        unique_values = target.unique()
        assert set(unique_values).issubset({0, 1})
