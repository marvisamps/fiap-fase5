"""Utility functions and logging configuration."""

import logging
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class JSONFormatter(logging.Formatter):
    """JSON formatter for structured logging."""

    def format(self, record: logging.LogRecord) -> str:
        log_entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "message": record.getMessage(),
            "module": record.module,
            "function": record.funcName,
            "line": record.lineno,
        }
        if record.exc_info:
            log_entry["exception"] = self.formatException(record.exc_info)
        if hasattr(record, "extra_data"):
            log_entry["data"] = record.extra_data
        return json.dumps(log_entry)


def setup_logging(
    level: int = logging.INFO,
    json_format: bool = False,
    log_file: str | None = None
) -> logging.Logger:
    """Configure logging for the application."""
    logger = logging.getLogger("passos_magicos")
    logger.setLevel(level)
    
    if logger.handlers:
        logger.handlers.clear()
    
    if json_format:
        formatter = JSONFormatter()
    else:
        formatter = logging.Formatter(
            "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
        )
    
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    if log_file:
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger


def get_project_root() -> Path:
    """Get the project root directory."""
    return Path(__file__).parent.parent


def get_data_path() -> Path:
    """Get the data directory path."""
    return get_project_root() / "docs" / "DATATHON"


def get_models_path() -> Path:
    """Get the models directory path."""
    return get_project_root() / "models"


def get_logs_path() -> Path:
    """Get the logs directory path."""
    path = get_project_root() / "logs"
    path.mkdir(parents=True, exist_ok=True)
    return path


def log_prediction(input_data: dict, result: dict) -> None:
    """Log a prediction to the JSONL predictions log file."""
    log_file = get_logs_path() / "predictions.jsonl"
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "input": input_data,
        "prediction": result.get("prediction"),
        "risk_label": result.get("risk_label"),
        "confidence": result.get("confidence"),
        "probability_at_risk": result.get("probability_at_risk"),
        "probability_not_at_risk": result.get("probability_not_at_risk"),
    }
    with open(log_file, "a") as f:
        f.write(json.dumps(entry) + "\n")


def load_prediction_logs() -> list[dict]:
    """Load prediction logs from JSONL file."""
    log_file = get_logs_path() / "predictions.jsonl"
    if not log_file.exists():
        return []
    records = []
    with open(log_file, "r") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return records


def log_with_data(logger: logging.Logger, level: int, message: str, data: dict[str, Any]) -> None:
    """Log a message with additional structured data."""
    record = logger.makeRecord(
        logger.name, level, "", 0, message, (), None
    )
    record.extra_data = data
    logger.handle(record)
