"""Feature engineering module for Passos Magicos ML pipeline."""

import pandas as pd
import numpy as np
from typing import Tuple, List, Dict
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif

from .utils import setup_logging
from .preprocessing import get_preprocessed_data

logger = setup_logging()


def create_indicator_composite(df: pd.DataFrame) -> pd.DataFrame:
    """Create composite features from educational indicators."""
    df = df.copy()
    
    indicator_cols = ["iaa", "ieg", "ips", "ida", "ipv", "ian"]
    existing_cols = [c for c in indicator_cols if c in df.columns]
    
    if existing_cols:
        df["indicator_mean"] = df[existing_cols].mean(axis=1)
        df["indicator_std"] = df[existing_cols].std(axis=1)
        df["indicator_min"] = df[existing_cols].min(axis=1)
        df["indicator_max"] = df[existing_cols].max(axis=1)
        df["indicator_range"] = df["indicator_max"] - df["indicator_min"]
    
    return df


def create_academic_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create features related to academic performance."""
    df = df.copy()
    
    if "nota_mat" in df.columns and "nota_port" in df.columns:
        df["nota_media"] = (df["nota_mat"] + df["nota_port"]) / 2
        df["nota_diff"] = abs(df["nota_mat"] - df["nota_port"])
    
    if "inde" in df.columns:
        inde_mean = df["inde"].mean()
        df["inde_above_mean"] = (df["inde"] > inde_mean).astype(int)
    
    return df


def create_ranking_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create features from ranking information."""
    df = df.copy()
    
    if all(c in df.columns for c in ["ranking_geral", "ranking_fase", "ranking_turma"]):
        max_geral = df["ranking_geral"].max()
        max_fase = df["ranking_fase"].max()
        max_turma = df["ranking_turma"].max()
        
        df["ranking_geral_pct"] = df["ranking_geral"] / max_geral if max_geral > 0 else 0
        df["ranking_fase_pct"] = df["ranking_fase"] / max_fase if max_fase > 0 else 0
        df["ranking_turma_pct"] = df["ranking_turma"] / max_turma if max_turma > 0 else 0
    
    return df


def create_engagement_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create features related to student engagement."""
    df = df.copy()
    
    if "ponto_virada" in df.columns and "indicado_bolsa" in df.columns:
        df["high_performer"] = ((df["ponto_virada"] == 1) | (df["indicado_bolsa"] == 1)).astype(int)
    
    if "anos_no_programa" in df.columns:
        df["veteran"] = (df["anos_no_programa"] >= 3).astype(int)
    
    return df


def create_age_phase_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create features relating age to educational phase."""
    df = df.copy()
    
    if "idade" in df.columns and "fase" in df.columns:
        expected_phase_by_age = {
            7: 0, 8: 0, 9: 1, 10: 1, 11: 2, 12: 2,
            13: 3, 14: 4, 15: 5, 16: 6, 17: 7, 18: 7,
            19: 7, 20: 7, 21: 7
        }
        df["expected_phase"] = df["idade"].map(expected_phase_by_age).fillna(df["fase"])
        df["phase_age_diff"] = df["fase"] - df["expected_phase"]
    
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Apply all feature engineering transformations."""
    logger.info("Starting feature engineering")
    
    df = create_indicator_composite(df)
    df = create_academic_features(df)
    df = create_ranking_features(df)
    df = create_engagement_features(df)
    df = create_age_phase_features(df)
    
    logger.info(f"Feature engineering complete. New shape: {df.shape}")
    return df


def select_features_kbest(
    X: pd.DataFrame, 
    y: pd.Series, 
    k: int = 15,
    score_func=f_classif
) -> Tuple[pd.DataFrame, List[str], Dict[str, float]]:
    """
    Select top K features using statistical tests.
    
    Returns:
        X_selected: DataFrame with selected features
        selected_features: List of selected feature names
        feature_scores: Dictionary mapping feature names to scores
    """
    selector = SelectKBest(score_func=score_func, k=min(k, X.shape[1]))
    selector.fit(X, y)
    
    feature_scores = dict(zip(X.columns, selector.scores_))
    sorted_features = sorted(feature_scores.items(), key=lambda x: x[1], reverse=True)
    
    mask = selector.get_support()
    selected_features = X.columns[mask].tolist()
    X_selected = X[selected_features]
    
    return X_selected, selected_features, dict(sorted_features)


def get_feature_importance_report(feature_scores: Dict[str, float]) -> str:
    """Generate a readable feature importance report."""
    lines = ["Feature Importance Ranking:", "-" * 40]
    for i, (feature, score) in enumerate(feature_scores.items(), 1):
        lines.append(f"{i:2d}. {feature:<25} {score:>10.4f}")
    return "\n".join(lines)


def remove_leaky_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove features that may cause data leakage.
    
    IAN (Indicador de Adequação ao Nível) and related features are removed
    because they directly measure level adequacy, which is conceptually
    identical to defasagem (the target variable).
    """
    leaky_cols = [
        "ian",  # Directly measures level adequacy
        "phase_age_diff",  # Derived from age/phase relationship
        "expected_phase",  # Part of phase_age_diff calculation
    ]
    
    cols_to_drop = [c for c in leaky_cols if c in df.columns]
    if cols_to_drop:
        logger.info(f"Removing leaky features: {cols_to_drop}")
        df = df.drop(columns=cols_to_drop)
    
    return df


def get_engineered_features(
    select_k: int = None,
    remove_leakage: bool = True
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Get fully engineered and optionally selected features.
    
    Args:
        select_k: If provided, select top K features
        remove_leakage: If True, remove features that cause data leakage
    
    Returns:
        features: Engineered feature DataFrame
        target: Target series
    """
    features, target = get_preprocessed_data(scale=False)
    features = engineer_features(features)
    
    if remove_leakage:
        features = remove_leaky_features(features)
    
    if select_k is not None:
        features, selected, scores = select_features_kbest(features, target, k=select_k)
        logger.info(f"Selected {len(selected)} features")
    
    return features, target


def compute_correlation_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Compute correlation matrix for numeric features."""
    numeric_df = df.select_dtypes(include=[np.number])
    return numeric_df.corr()


if __name__ == "__main__":
    print("Feature Engineering Validation...")
    
    features, target = get_preprocessed_data(scale=False)
    print(f"\nOriginal features: {features.shape[1]}")
    
    features_engineered = engineer_features(features)
    print(f"Engineered features: {features_engineered.shape[1]}")
    print(f"New features: {set(features_engineered.columns) - set(features.columns)}")
    
    X_selected, selected_features, scores = select_features_kbest(
        features_engineered, target, k=15
    )
    
    print(f"\n{'='*60}")
    print("Feature Selection Results")
    print(f"{'='*60}")
    print(get_feature_importance_report(scores))
    
    print(f"\nTop 15 selected features: {selected_features}")
    
    corr_matrix = compute_correlation_matrix(features_engineered)
    print(f"\nCorrelation with target (via proxy features):")
    high_corr_pairs = []
    for i, col1 in enumerate(corr_matrix.columns):
        for col2 in corr_matrix.columns[i+1:]:
            corr_val = abs(corr_matrix.loc[col1, col2])
            if corr_val > 0.8:
                high_corr_pairs.append((col1, col2, corr_val))
    
    if high_corr_pairs:
        print("Highly correlated feature pairs (>0.8):")
        for col1, col2, corr_val in sorted(high_corr_pairs, key=lambda x: -x[2])[:10]:
            print(f"  {col1} <-> {col2}: {corr_val:.3f}")
    else:
        print("No highly correlated pairs found.")
    
    print("\nFeature Engineering validation complete!")
