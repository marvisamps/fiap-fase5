"""FastAPI application for Passos Magicos ML model."""

import sys
from pathlib import Path
from contextlib import asynccontextmanager
from datetime import datetime
from typing import List
import logging

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware

sys.path.insert(0, str(Path(__file__).parent.parent))

from api.schemas import (
    StudentData, PredictionResponse, BatchPredictionRequest,
    BatchPredictionResponse, HealthResponse, ModelInfoResponse, ErrorResponse
)
from src.predict import predict, predict_batch, get_model_info, get_model_artifact
from src.utils import setup_logging

logger = setup_logging(json_format=True)

model_artifact = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model on startup."""
    global model_artifact
    logger.info("Loading model on startup...")
    try:
        model_artifact = get_model_artifact()
        logger.info("Model loaded successfully")
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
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
    """,
    version="1.0.0",
    lifespan=lifespan
)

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


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
