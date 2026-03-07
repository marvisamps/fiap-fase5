"""Data preprocessing module for Passos Magicos ML pipeline."""

import pandas as pd
import numpy as np
from typing import Tuple, List
from sklearn.preprocessing import LabelEncoder, StandardScaler, OrdinalEncoder
from sklearn.impute import SimpleImputer

from .utils import setup_logging
from .data_loader import load_primary_dataset

logger = setup_logging()


PEDRA_ORDER = ["Quartzo", "Ágata", "Ametista", "Topázio"]
PEDRA_ORDER_LEGACY = ["Quartzo", "Agata", "Ametista", "Topázio"]

NUMERIC_INDICATORS = [
    "IAA", "IEG", "IPS", "IDA", "IPV", "IAN"
]

NUMERIC_INDICATORS_2022 = [
    "INDE_2022", "IAA_2022", "IEG_2022", "IPS_2022", 
    "IDA_2022", "IPP_2022", "IPV_2022", "IAN_2022"
]


def clean_numeric_column(series: pd.Series) -> pd.Series:
    """Convert numeric columns that may have comma as decimal separator."""
    if series.dtype == "object":
        series = series.astype(str).str.replace(",", ".")
        series = pd.to_numeric(series, errors="coerce")
    return series


def encode_pedra(series: pd.Series, legacy: bool = False) -> pd.Series:
    """Encode PEDRA classification as ordinal (0-3)."""
    order = PEDRA_ORDER_LEGACY if legacy else PEDRA_ORDER
    mapping = {stone: i for i, stone in enumerate(order)}
    return series.map(mapping)


def encode_boolean_column(series: pd.Series) -> pd.Series:
    """Encode boolean-like columns (Sim/Não) to 0/1."""
    mapping = {
        "Sim": 1, "Não": 0, "sim": 1, "não": 0,
        "SIM": 1, "NÃO": 0, "S": 1, "N": 0,
        "Yes": 1, "No": 0, True: 1, False: 0,
        1: 1, 0: 0, "1": 1, "0": 0
    }
    return series.map(mapping).fillna(0).astype(int)


def extract_phase_number(series: pd.Series) -> pd.Series:
    """Extract numeric phase from text like 'Fase 2 (5º e 6º ano)' or '2H'."""
    if series.dtype == "object":
        numeric = series.astype(str).str.extract(r"(\d+)", expand=False)
        return pd.to_numeric(numeric, errors="coerce")
    return series


def create_risk_target(defasagem: pd.Series, binary: bool = True) -> pd.Series:
    """
    Create the target variable for risk classification.
    
    Args:
        defasagem: The defasagem values (negative = behind, 0 = on track, positive = ahead)
        binary: If True, create binary target (at_risk=1, not_at_risk=0)
                If False, create multi-class (0=ahead/on_track, 1=moderate_lag, 2=severe_lag)
    """
    defasagem = pd.to_numeric(defasagem, errors="coerce")
    
    if binary:
        return (defasagem < 0).astype(int)
    else:
        conditions = [
            defasagem >= 0,
            (defasagem < 0) & (defasagem >= -1),
            defasagem < -1
        ]
        choices = [0, 1, 2]
        return pd.Series(np.select(conditions, choices, default=0), index=defasagem.index)


def preprocess_primary_dataset(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Preprocess the 2024 primary dataset.
    
    Returns:
        features: Preprocessed feature DataFrame
        target: Target series (risk classification)
    """
    logger.info("Preprocessing primary dataset (2024)")
    df = df.copy()
    
    column_mapping = {
        "Fase": "fase",
        "Turma": "turma",
        "Idade 22": "idade",
        "Gênero": "genero",
        "Ano ingresso": "ano_ingresso",
        "Instituição de ensino": "instituicao",
        "Pedra 22": "pedra",
        "INDE 22": "inde",
        "Cg": "ranking_geral",
        "Cf": "ranking_fase",
        "Ct": "ranking_turma",
        "Nº Av": "num_avaliacoes",
        "IAA": "iaa",
        "IEG": "ieg",
        "IPS": "ips",
        "IDA": "ida",
        "IPV": "ipv",
        "IAN": "ian",
        "Matem": "nota_mat",
        "Portug": "nota_port",
        "Inglês": "nota_ing",
        "Indicado": "indicado_bolsa",
        "Atingiu PV": "ponto_virada",
        "Fase ideal": "fase_ideal",
        "Defas": "defasagem",
    }
    
    df_renamed = df.rename(columns=column_mapping)
    
    target = create_risk_target(df_renamed["defasagem"], binary=True)
    
    feature_cols = [
        "fase", "idade", "ano_ingresso", "pedra", "inde",
        "ranking_geral", "ranking_fase", "ranking_turma", "num_avaliacoes",
        "iaa", "ieg", "ips", "ida", "ipv", "ian",
        "nota_mat", "nota_port", "indicado_bolsa", "ponto_virada"
    ]
    
    features = df_renamed[feature_cols].copy()
    
    for col in ["inde", "iaa", "ieg", "ips", "ida", "ipv", "ian", "nota_mat", "nota_port"]:
        if col in features.columns:
            features[col] = clean_numeric_column(features[col])
    
    features["pedra_encoded"] = encode_pedra(features["pedra"], legacy=False)
    features = features.drop(columns=["pedra"])
    
    features["indicado_bolsa"] = encode_boolean_column(features["indicado_bolsa"])
    features["ponto_virada"] = encode_boolean_column(features["ponto_virada"])
    
    current_year = 2024
    features["anos_no_programa"] = current_year - features["ano_ingresso"]
    features = features.drop(columns=["ano_ingresso"])
    
    logger.info(f"Features shape: {features.shape}, Target shape: {target.shape}")
    logger.info(f"Target distribution:\n{target.value_counts()}")
    
    return features, target


def impute_missing_values(df: pd.DataFrame, strategy: str = "median") -> pd.DataFrame:
    """Impute missing values in numeric columns."""
    df = df.copy()
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    
    if len(numeric_cols) > 0:
        imputer = SimpleImputer(strategy=strategy)
        df[numeric_cols] = imputer.fit_transform(df[numeric_cols])
    
    return df


def scale_features(df: pd.DataFrame, exclude_cols: List[str] = None) -> Tuple[pd.DataFrame, StandardScaler]:
    """Scale numeric features using StandardScaler."""
    df = df.copy()
    exclude_cols = exclude_cols or []
    
    numeric_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c not in exclude_cols]
    
    scaler = StandardScaler()
    df[numeric_cols] = scaler.fit_transform(df[numeric_cols])
    
    return df, scaler


def get_preprocessed_data(scale: bool = False) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Load and preprocess the primary dataset.
    
    Returns ready-to-use features and target.
    """
    df = load_primary_dataset()
    features, target = preprocess_primary_dataset(df)
    features = impute_missing_values(features)
    
    if scale:
        binary_cols = ["indicado_bolsa", "ponto_virada"]
        features, _ = scale_features(features, exclude_cols=binary_cols)
    
    return features, target


if __name__ == "__main__":
    print("Preprocessing validation...")
    
    features, target = get_preprocessed_data(scale=False)
    
    print(f"\n{'='*60}")
    print("Preprocessing Results")
    print(f"{'='*60}")
    print(f"Features shape: {features.shape}")
    print(f"Target shape: {target.shape}")
    print(f"\nFeature columns:\n{list(features.columns)}")
    print(f"\nFeature dtypes:\n{features.dtypes}")
    print(f"\nMissing values per column:\n{features.isnull().sum()}")
    print(f"\nTarget distribution:")
    print(f"  0 (not at risk): {(target == 0).sum()}")
    print(f"  1 (at risk): {(target == 1).sum()}")
    print(f"\nFeature statistics:")
    print(features.describe())
    
    print("\nPreprocessing validation complete!")
