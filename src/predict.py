"""Prediction module for Passos Magicos ML pipeline."""

import pandas as pd
import numpy as np
from typing import Dict, Any, List, Union
from pathlib import Path

from .utils import setup_logging, get_models_path
from .train import load_model
from .feature_engineering import engineer_features
from .preprocessing import impute_missing_values

logger = setup_logging()

_model_artifact = None


def get_model_artifact() -> Dict[str, Any]:
    """Get cached model artifact or load from disk."""
    global _model_artifact
    if _model_artifact is None:
        _model_artifact = load_model()
    return _model_artifact


def reload_model() -> Dict[str, Any]:
    """Force reload model from disk."""
    global _model_artifact
    _model_artifact = load_model()
    return _model_artifact


def prepare_input(data: Dict[str, Any], feature_names: List[str]) -> pd.DataFrame:
    """
    Prepare input data for prediction.
    
    Args:
        data: Dictionary with student data
        feature_names: Expected feature names from training
    
    Returns:
        DataFrame ready for prediction
    """
    df = pd.DataFrame([data])
    
    df = engineer_features(df)
    df = impute_missing_values(df)
    
    for col in feature_names:
        if col not in df.columns:
            df[col] = 0
    
    df = df[feature_names]
    
    return df


def predict(data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Make prediction for a single student.
    
    Args:
        data: Dictionary with student features
    
    Returns:
        Dictionary with prediction and probability
    """
    artifact = get_model_artifact()
    model = artifact["model"]
    feature_names = artifact["feature_names"]
    
    X = prepare_input(data, feature_names)
    
    prediction = model.predict(X)[0]
    
    probabilities = model.predict_proba(X)[0]
    
    result = {
        "prediction": int(prediction),
        "risk_label": "at_risk" if prediction == 1 else "not_at_risk",
        "probability_not_at_risk": float(probabilities[0]),
        "probability_at_risk": float(probabilities[1]),
        "confidence": float(max(probabilities))
    }
    
    logger.info(f"Prediction made: {result['risk_label']} (confidence: {result['confidence']:.2f})")
    
    return result


def predict_batch(data_list: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Make predictions for multiple students.
    
    Args:
        data_list: List of dictionaries with student features
    
    Returns:
        List of prediction results
    """
    return [predict(data) for data in data_list]


def get_model_info() -> Dict[str, Any]:
    """Get information about the loaded model."""
    artifact = get_model_artifact()
    
    return {
        "version": artifact.get("version", "unknown"),
        "training_date": artifact.get("training_date", "unknown"),
        "num_features": len(artifact.get("feature_names", [])),
        "feature_names": artifact.get("feature_names", []),
        "metrics": {
            "model_name": artifact.get("metrics", {}).get("model_name", "unknown"),
            "f1_macro": artifact.get("metrics", {}).get("f1_macro", 0),
            "accuracy": artifact.get("metrics", {}).get("accuracy", 0),
            "roc_auc": artifact.get("metrics", {}).get("roc_auc", 0)
        }
    }


if __name__ == "__main__":
    print("Prediction Module Test")
    print("=" * 60)
    
    sample_student = {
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
        "ian": 8.0,
        "nota_mat": 7.0,
        "nota_port": 7.5,
        "indicado_bolsa": 0,
        "ponto_virada": 0,
        "pedra_encoded": 2,
        "anos_no_programa": 3
    }
    
    try:
        result = predict(sample_student)
        print(f"\nSample prediction:")
        print(f"  Risk: {result['risk_label']}")
        print(f"  Confidence: {result['confidence']:.2%}")
        print(f"  P(not at risk): {result['probability_not_at_risk']:.2%}")
        print(f"  P(at risk): {result['probability_at_risk']:.2%}")
        
        info = get_model_info()
        print(f"\nModel Info:")
        print(f"  Version: {info['version']}")
        print(f"  Training Date: {info['training_date']}")
        print(f"  Features: {info['num_features']}")
        print(f"  F1 Score: {info['metrics']['f1_macro']:.4f}")
        
    except Exception as e:
        print(f"Error: {e}")
        print("Run training first: python -m src.train")
