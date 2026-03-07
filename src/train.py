"""Model training module for Passos Magicos ML pipeline."""

import pandas as pd
import numpy as np
import joblib
from datetime import datetime
from pathlib import Path
from typing import Tuple, Dict, Any, List

from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    classification_report, confusion_matrix, f1_score,
    accuracy_score, precision_score, recall_score, roc_auc_score
)

from .utils import setup_logging, get_models_path
from .feature_engineering import get_engineered_features

logger = setup_logging()


def prepare_data(
    test_size: float = 0.2,
    random_state: int = 42,
    select_k_features: int = None
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, List[str]]:
    """
    Prepare train/test split data.
    
    Returns:
        X_train, X_test, y_train, y_test, feature_names
    """
    X, y = get_engineered_features(select_k=select_k_features)
    feature_names = list(X.columns)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    logger.info(f"Train size: {len(X_train)}, Test size: {len(X_test)}")
    logger.info(f"Train target distribution: {y_train.value_counts().to_dict()}")
    logger.info(f"Test target distribution: {y_test.value_counts().to_dict()}")
    
    return X_train, X_test, y_train, y_test, feature_names


def get_models() -> Dict[str, Any]:
    """Get dictionary of models to train."""
    return {
        "logistic_regression": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(
                random_state=42, max_iter=1000, class_weight="balanced"
            ))
        ]),
        "random_forest": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", RandomForestClassifier(
                n_estimators=100, random_state=42, class_weight="balanced", n_jobs=-1
            ))
        ]),
        "gradient_boosting": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", GradientBoostingClassifier(
                n_estimators=100, random_state=42, max_depth=5
            ))
        ])
    }


def train_and_evaluate_model(
    model: Any,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    model_name: str
) -> Dict[str, Any]:
    """Train a model and compute evaluation metrics."""
    logger.info(f"Training {model_name}...")
    
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None
    
    metrics = {
        "model_name": model_name,
        "accuracy": accuracy_score(y_test, y_pred),
        "f1_macro": f1_score(y_test, y_pred, average="macro"),
        "f1_weighted": f1_score(y_test, y_pred, average="weighted"),
        "precision_macro": precision_score(y_test, y_pred, average="macro"),
        "recall_macro": recall_score(y_test, y_pred, average="macro"),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "classification_report": classification_report(y_test, y_pred)
    }
    
    if y_pred_proba is not None:
        metrics["roc_auc"] = roc_auc_score(y_test, y_pred_proba)
    
    cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring="f1_macro")
    metrics["cv_f1_mean"] = cv_scores.mean()
    metrics["cv_f1_std"] = cv_scores.std()
    
    logger.info(f"{model_name} - F1 (macro): {metrics['f1_macro']:.4f}, "
                f"CV F1: {metrics['cv_f1_mean']:.4f} (+/- {metrics['cv_f1_std']:.4f})")
    
    return metrics


def train_all_models(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series
) -> Tuple[Dict[str, Any], Dict[str, Dict]]:
    """Train all models and return best model with all metrics."""
    models = get_models()
    all_metrics = {}
    trained_models = {}
    
    for name, model in models.items():
        metrics = train_and_evaluate_model(
            model, X_train, X_test, y_train, y_test, name
        )
        all_metrics[name] = metrics
        trained_models[name] = model
    
    best_model_name = max(all_metrics, key=lambda x: all_metrics[x]["f1_macro"])
    logger.info(f"Best model: {best_model_name} with F1 (macro): {all_metrics[best_model_name]['f1_macro']:.4f}")
    
    return trained_models[best_model_name], all_metrics


def save_model(
    model: Any,
    feature_names: List[str],
    metrics: Dict[str, Any],
    model_path: Path = None
) -> Path:
    """Save model and metadata to disk."""
    if model_path is None:
        model_path = get_models_path()
    
    model_path.mkdir(parents=True, exist_ok=True)
    
    artifact = {
        "model": model,
        "feature_names": feature_names,
        "metrics": metrics,
        "training_date": datetime.now().isoformat(),
        "version": "1.0.0"
    }
    
    model_file = model_path / "model.joblib"
    joblib.dump(artifact, model_file)
    logger.info(f"Model saved to {model_file}")
    
    return model_file


def load_model(model_path: Path = None) -> Dict[str, Any]:
    """Load model and metadata from disk."""
    if model_path is None:
        model_path = get_models_path() / "model.joblib"
    
    artifact = joblib.load(model_path)
    logger.info(f"Model loaded from {model_path}")
    return artifact


def run_training_pipeline(select_k_features: int = 20) -> Tuple[Any, Dict]:
    """Run the complete training pipeline."""
    logger.info("Starting training pipeline")
    
    X_train, X_test, y_train, y_test, feature_names = prepare_data(
        select_k_features=select_k_features
    )
    
    best_model, all_metrics = train_all_models(X_train, X_test, y_train, y_test)
    
    best_model_name = max(all_metrics, key=lambda x: all_metrics[x]["f1_macro"])
    best_metrics = all_metrics[best_model_name]
    
    model_path = save_model(best_model, feature_names, best_metrics)
    
    return best_model, all_metrics


if __name__ == "__main__":
    print("Model Training Pipeline")
    print("=" * 60)
    
    best_model, all_metrics = run_training_pipeline(select_k_features=20)
    
    print("\n" + "=" * 60)
    print("Training Results Summary")
    print("=" * 60)
    
    for name, metrics in all_metrics.items():
        print(f"\n{name.upper()}")
        print("-" * 40)
        print(f"  Accuracy:      {metrics['accuracy']:.4f}")
        print(f"  F1 (macro):    {metrics['f1_macro']:.4f}")
        print(f"  F1 (weighted): {metrics['f1_weighted']:.4f}")
        print(f"  Precision:     {metrics['precision_macro']:.4f}")
        print(f"  Recall:        {metrics['recall_macro']:.4f}")
        if "roc_auc" in metrics:
            print(f"  ROC-AUC:       {metrics['roc_auc']:.4f}")
        print(f"  CV F1 (5-fold): {metrics['cv_f1_mean']:.4f} (+/- {metrics['cv_f1_std']:.4f})")
        print(f"\nConfusion Matrix:")
        cm = metrics['confusion_matrix']
        print(f"  [[TN={cm[0][0]:4d}, FP={cm[0][1]:4d}]")
        print(f"   [FN={cm[1][0]:4d}, TP={cm[1][1]:4d}]]")
    
    best_name = max(all_metrics, key=lambda x: all_metrics[x]["f1_macro"])
    print(f"\n{'='*60}")
    print(f"BEST MODEL: {best_name.upper()}")
    print(f"F1 Score (macro): {all_metrics[best_name]['f1_macro']:.4f}")
    print(f"{'='*60}")
    
    print("\nClassification Report (Best Model):")
    print(all_metrics[best_name]['classification_report'])
    
    print("\nModel saved to: models/model.joblib")
    print("\nTraining pipeline complete!")
