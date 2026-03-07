"""Unit tests for data loader module."""

import pytest
import pandas as pd
from pathlib import Path
from src.data_loader import (
    load_xlsx_dataset,
    load_csv_dataset,
    load_primary_dataset,
    load_legacy_dataset,
    load_all_datasets,
    get_dataset_info,
    print_dataset_summary
)
from src.utils import get_data_path


class TestLoadXlsxDataset:
    """Tests for load_xlsx_dataset function."""
    
    def test_loads_excel_file(self):
        data_path = get_data_path()
        xlsx_path = data_path / "BASE DE DADOS PEDE 2024 - DATATHON.xlsx"
        
        df = load_xlsx_dataset(xlsx_path)
        
        assert isinstance(df, pd.DataFrame)
        assert len(df) > 0
    
    def test_raises_error_for_missing_file(self):
        with pytest.raises(FileNotFoundError):
            load_xlsx_dataset(Path("nonexistent.xlsx"))


class TestLoadCsvDataset:
    """Tests for load_csv_dataset function."""
    
    def test_loads_csv_file(self):
        data_path = get_data_path()
        csv_path = data_path / "Bases antigas" / "PEDE_PASSOS_DATASET_FIAP.csv"
        
        df = load_csv_dataset(csv_path)
        
        assert isinstance(df, pd.DataFrame)
        assert len(df) > 0
    
    def test_raises_error_for_missing_file(self):
        with pytest.raises(FileNotFoundError):
            load_csv_dataset(Path("nonexistent.csv"))


class TestLoadPrimaryDataset:
    """Tests for load_primary_dataset function."""
    
    def test_loads_primary_dataset(self):
        df = load_primary_dataset()
        
        assert isinstance(df, pd.DataFrame)
        assert "Defas" in df.columns or "defas" in df.columns.str.lower()


class TestLoadLegacyDataset:
    """Tests for load_legacy_dataset function."""
    
    def test_loads_legacy_dataset(self):
        df = load_legacy_dataset()
        
        assert isinstance(df, pd.DataFrame)
        assert "NOME" in df.columns


class TestLoadAllDatasets:
    """Tests for load_all_datasets function."""
    
    def test_returns_two_dataframes(self):
        primary_df, legacy_df = load_all_datasets()
        
        assert isinstance(primary_df, pd.DataFrame)
        assert isinstance(legacy_df, pd.DataFrame)


class TestGetDatasetInfo:
    """Tests for get_dataset_info function."""
    
    def test_returns_info_dict(self):
        df = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, None]})
        
        info = get_dataset_info(df, "test")
        
        assert "name" in info
        assert info["name"] == "test"
        assert "rows" in info
        assert info["rows"] == 3
        assert "columns" in info
        assert info["columns"] == 2
        assert "column_names" in info
        assert "dtypes" in info
        assert "missing_values" in info


class TestPrintDatasetSummary:
    """Tests for print_dataset_summary function."""
    
    def test_prints_without_error(self, capsys):
        df = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
        
        print_dataset_summary(df, "test")
        
        captured = capsys.readouterr()
        assert "test" in captured.out
        assert "rows" in captured.out.lower() or "3" in captured.out
