"""Data loading module for Passos Magicos datasets."""

import pandas as pd
from pathlib import Path
from typing import Tuple

from .utils import setup_logging, get_data_path

logger = setup_logging()


def load_xlsx_dataset(file_path: Path | str) -> pd.DataFrame:
    """Load the 2024 PEDE dataset from Excel file."""
    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"Dataset not found: {file_path}")
    
    logger.info(f"Loading Excel dataset from {file_path}")
    df = pd.read_excel(file_path, engine="openpyxl")
    logger.info(f"Loaded {len(df)} rows and {len(df.columns)} columns")
    return df


def load_csv_dataset(file_path: Path | str, delimiter: str = ";") -> pd.DataFrame:
    """Load the legacy CSV dataset."""
    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"Dataset not found: {file_path}")
    
    logger.info(f"Loading CSV dataset from {file_path}")
    df = pd.read_csv(file_path, delimiter=delimiter)
    logger.info(f"Loaded {len(df)} rows and {len(df.columns)} columns")
    return df


def load_primary_dataset() -> pd.DataFrame:
    """Load the primary 2024 PEDE dataset."""
    data_path = get_data_path()
    xlsx_path = data_path / "BASE DE DADOS PEDE 2024 - DATATHON.xlsx"
    return load_xlsx_dataset(xlsx_path)


def load_legacy_dataset() -> pd.DataFrame:
    """Load the legacy 2020-2022 dataset."""
    data_path = get_data_path()
    csv_path = data_path / "Bases antigas" / "PEDE_PASSOS_DATASET_FIAP.csv"
    return load_csv_dataset(csv_path)


def load_all_datasets() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load both primary and legacy datasets."""
    primary_df = load_primary_dataset()
    legacy_df = load_legacy_dataset()
    return primary_df, legacy_df


def get_dataset_info(df: pd.DataFrame, name: str = "Dataset") -> dict:
    """Get summary information about a dataset."""
    info = {
        "name": name,
        "rows": len(df),
        "columns": len(df.columns),
        "column_names": list(df.columns),
        "dtypes": df.dtypes.astype(str).to_dict(),
        "missing_values": df.isnull().sum().to_dict(),
        "memory_usage_mb": df.memory_usage(deep=True).sum() / 1024 / 1024
    }
    return info


def print_dataset_summary(df: pd.DataFrame, name: str = "Dataset") -> None:
    """Print a summary of the dataset."""
    info = get_dataset_info(df, name)
    print(f"\n{'='*60}")
    print(f"Dataset: {info['name']}")
    print(f"{'='*60}")
    print(f"Shape: {info['rows']} rows x {info['columns']} columns")
    print(f"Memory usage: {info['memory_usage_mb']:.2f} MB")
    print(f"\nColumns ({info['columns']}):")
    for col in info['column_names']:
        missing = info['missing_values'].get(col, 0)
        dtype = info['dtypes'].get(col, 'unknown')
        print(f"  - {col}: {dtype} (missing: {missing})")


if __name__ == "__main__":
    print("Loading datasets...")
    
    try:
        primary_df = load_primary_dataset()
        print_dataset_summary(primary_df, "PEDE 2024 (Primary)")
    except FileNotFoundError as e:
        print(f"Warning: {e}")
    
    try:
        legacy_df = load_legacy_dataset()
        print_dataset_summary(legacy_df, "PEDE 2020-2022 (Legacy)")
    except FileNotFoundError as e:
        print(f"Warning: {e}")
    
    print("\nData loading validation complete!")
