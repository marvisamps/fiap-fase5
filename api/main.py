"""FastAPI application for Passos Magicos ML model."""

import sys
from pathlib import Path
from contextlib import asynccontextmanager
from datetime import datetime
from typing import List
import logging

import pandas as pd
import numpy as np

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware

sys.path.insert(0, str(Path(__file__).parent.parent))

from api.schemas import (
    StudentData, PredictionResponse, BatchPredictionRequest,
    BatchPredictionResponse, HealthResponse, ModelInfoResponse, ErrorResponse
)
from src.predict import predict, predict_batch, get_model_info, get_model_artifact
from src.utils import setup_logging, log_prediction, load_prediction_logs
from monitoring.drift_detector import detect_drift, get_drift_severity
from api.dashboard import router as dashboard_router

logger = setup_logging(json_format=True)

model_artifact = None
training_data = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model and training data on startup."""
    global model_artifact, training_data
    logger.info("Loading model on startup...")
    try:
        model_artifact = get_model_artifact()
        logger.info("Model loaded successfully")
    except Exception as e:
        logger.error(f"Failed to load model: {e}")

    try:
        from src.feature_engineering import get_engineered_features
        X_train, _ = get_engineered_features(select_k=20)
        training_data = X_train
        logger.info(f"Training data loaded for drift detection: {training_data.shape}")
    except Exception as e:
        logger.warning(f"Could not load training data for drift detection: {e}")

    yield
    logger.info("Shutting down...")


app = FastAPI(
    title="Passos Magicos ML API",
    description="""
    API for predicting student school lag risk (defasagem escolar).

    This API is part of the Passos Magicos ML pipeline, which helps identify
    students at risk of falling behind in their educational development.

    ## Endpoints

    - **GET /health** - Health check
    - **POST /predict** - Predict risk for a single student
    - **POST /predict/batch** - Predict risk for multiple students
    - **GET /model-info** - Get model metadata and performance metrics
    - **GET /monitoring/drift** - Drift detection report
    - **GET /monitoring/predictions** - Prediction log statistics
    - **GET /dashboard** - Visual dashboard (non-technical)
    """,
    version="1.0.0",
    lifespan=lifespan
)

app.include_router(dashboard_router)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """Handle unexpected exceptions."""
    logger.error(f"Unexpected error: {exc}")
    return JSONResponse(
        status_code=500,
        content={"error": "Internal server error", "detail": str(exc)}
    )


@app.get("/", include_in_schema=False)
async def root():
    """Root endpoint redirect to docs."""
    return {"message": "Passos Magicos ML API", "docs": "/docs"}


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """
    Health check endpoint.

    Returns the service status and whether the model is loaded.
    """
    global model_artifact
    return HealthResponse(
        status="healthy",
        model_loaded=model_artifact is not None,
        version="1.0.0"
    )


@app.post("/predict", response_model=PredictionResponse, tags=["Predictions"])
async def predict_single(student: StudentData):
    """
    Predict school lag risk for a single student.

    Returns the prediction (0=not at risk, 1=at risk), probabilities,
    and confidence score.
    """
    try:
        student_dict = student.model_dump()

        logger.info(f"Prediction request received for student")

        result = predict(student_dict)

        log_prediction(student_dict, result)

        logger.info(f"Prediction: {result['risk_label']} (confidence: {result['confidence']:.2f})")

        return PredictionResponse(**result)

    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict/batch", response_model=BatchPredictionResponse, tags=["Predictions"])
async def predict_multiple(request: BatchPredictionRequest):
    """
    Predict school lag risk for multiple students.

    Accepts up to 100 students in a single request.
    Returns predictions for all students along with summary statistics.
    """
    try:
        students_data = [s.model_dump() for s in request.students]

        logger.info(f"Batch prediction request for {len(students_data)} students")

        results = predict_batch(students_data)

        for student_dict, result in zip(students_data, results):
            log_prediction(student_dict, result)

        predictions = [PredictionResponse(**r) for r in results]
        at_risk_count = sum(1 for p in predictions if p.prediction == 1)

        logger.info(f"Batch prediction complete: {at_risk_count}/{len(predictions)} at risk")

        return BatchPredictionResponse(
            predictions=predictions,
            total_count=len(predictions),
            at_risk_count=at_risk_count,
            not_at_risk_count=len(predictions) - at_risk_count
        )

    except Exception as e:
        logger.error(f"Batch prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/model-info", response_model=ModelInfoResponse, tags=["Model"])
async def model_info():
    """
    Get model information and performance metrics.

    Returns version, training date, features used, and evaluation metrics.
    """
    try:
        info = get_model_info()
        return ModelInfoResponse(**info)

    except Exception as e:
        logger.error(f"Model info error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/monitoring/predictions", tags=["Monitoring"])
async def monitoring_predictions():
    """
    Get prediction log statistics.

    Returns summary of all predictions made, including counts,
    risk distribution, and average confidence.
    """
    logs = load_prediction_logs()

    if not logs:
        return {
            "total_predictions": 0,
            "message": "No predictions logged yet"
        }

    at_risk = sum(1 for r in logs if r.get("prediction") == 1)
    confidences = [r.get("confidence", 0) for r in logs]

    return {
        "total_predictions": len(logs),
        "at_risk_count": at_risk,
        "not_at_risk_count": len(logs) - at_risk,
        "at_risk_rate": round(at_risk / len(logs), 4),
        "avg_confidence": round(sum(confidences) / len(confidences), 4),
        "first_prediction": logs[0].get("timestamp"),
        "last_prediction": logs[-1].get("timestamp"),
        "recent_predictions": logs[-10:]
    }


@app.get("/monitoring/drift", tags=["Monitoring"])
async def monitoring_drift():
    """
    Run drift detection comparing training data with production inputs.

    Compares the distribution of features from logged predictions
    against the original training data using PSI and KS tests.
    """
    global training_data

    if training_data is None:
        raise HTTPException(status_code=503, detail="Training data not loaded for drift comparison")

    logs = load_prediction_logs()

    if len(logs) < 10:
        return {
            "status": "insufficient_data",
            "message": f"Need at least 10 predictions for drift detection, currently have {len(logs)}",
            "predictions_count": len(logs)
        }

    production_inputs = pd.DataFrame([r["input"] for r in logs])
    feature_names = list(training_data.columns)

    from src.feature_engineering import engineer_features
    from src.preprocessing import impute_missing_values
    production_engineered = engineer_features(production_inputs)
    production_engineered = impute_missing_values(production_engineered)

    common_features = [f for f in feature_names if f in production_engineered.columns]

    if not common_features:
        return {"status": "error", "message": "No common features found between training and production data"}

    results = detect_drift(
        training_data[common_features],
        production_engineered[common_features],
        feature_columns=common_features
    )

    drift_report = {
        "status": "completed",
        "predictions_analyzed": len(logs),
        "features_analyzed": len(results),
        "features_with_drift": sum(1 for r in results.values() if r.drift_detected),
        "features": {}
    }

    for name, result in results.items():
        drift_report["features"][name] = {
            "psi_score": round(result.psi_score, 4),
            "ks_statistic": round(result.ks_statistic, 4),
            "ks_pvalue": round(result.ks_pvalue, 4),
            "drift_detected": result.drift_detected,
            "severity": result.severity
        }

    overall_drift = any(r.drift_detected for r in results.values())
    drift_report["overall_drift_detected"] = overall_drift
    drift_report["recommendation"] = (
        "Model retraining recommended - drift detected in production data"
        if overall_drift
        else "Model is stable - no significant drift detected"
    )

    return drift_report


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
