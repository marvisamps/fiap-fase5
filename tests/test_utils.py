"""Unit tests for utils module."""

import pytest
import logging
from pathlib import Path
from src.utils import (
    setup_logging,
    get_project_root,
    get_data_path,
    get_models_path,
    JSONFormatter
)


class TestSetupLogging:
    """Tests for setup_logging function."""
    
    def test_returns_logger(self):
        logger = setup_logging()
        
        assert isinstance(logger, logging.Logger)
    
    def test_logger_has_handlers(self):
        logger = setup_logging()
        
        assert len(logger.handlers) > 0
    
    def test_json_format(self):
        logger = setup_logging(json_format=True)
        
        has_json_formatter = any(
            isinstance(h.formatter, JSONFormatter)
            for h in logger.handlers
        )
        assert has_json_formatter


class TestJSONFormatter:
    """Tests for JSONFormatter class."""
    
    def test_formats_to_json(self):
        formatter = JSONFormatter()
        record = logging.LogRecord(
            name="test",
            level=logging.INFO,
            pathname="test.py",
            lineno=1,
            msg="Test message",
            args=(),
            exc_info=None
        )
        
        result = formatter.format(record)
        
        assert "{" in result
        assert "}" in result
        assert "Test message" in result


class TestGetProjectRoot:
    """Tests for get_project_root function."""
    
    def test_returns_path(self):
        root = get_project_root()
        
        assert isinstance(root, Path)
    
    def test_path_exists(self):
        root = get_project_root()
        
        assert root.exists()


class TestGetDataPath:
    """Tests for get_data_path function."""
    
    def test_returns_path(self):
        data_path = get_data_path()
        
        assert isinstance(data_path, Path)
    
    def test_path_contains_datathon(self):
        data_path = get_data_path()
        
        assert "DATATHON" in str(data_path)


class TestGetModelsPath:
    """Tests for get_models_path function."""
    
    def test_returns_path(self):
        models_path = get_models_path()
        
        assert isinstance(models_path, Path)
    
    def test_path_contains_models(self):
        models_path = get_models_path()
        
        assert "models" in str(models_path)
