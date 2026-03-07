"""Pydantic schemas for API request/response validation."""

from pydantic import BaseModel, Field
from typing import Optional, List


class StudentData(BaseModel):
    """Input schema for student prediction request."""
    
    fase: int = Field(..., ge=0, le=8, description="Student phase (0-8)")
    idade: int = Field(..., ge=5, le=25, description="Student age")
    inde: float = Field(..., ge=0, le=10, description="Educational Development Index")
    ranking_geral: int = Field(..., ge=1, description="General ranking")
    ranking_fase: int = Field(..., ge=1, description="Phase ranking")
    ranking_turma: int = Field(..., ge=1, description="Class ranking")
    num_avaliacoes: int = Field(..., ge=1, le=10, description="Number of evaluations")
    iaa: float = Field(..., ge=0, le=10, description="Self-evaluation indicator")
    ieg: float = Field(..., ge=0, le=10, description="Engagement indicator")
    ips: float = Field(..., ge=0, le=10, description="Psychosocial indicator")
    ida: float = Field(..., ge=0, le=10, description="Learning indicator")
    ipv: float = Field(..., ge=0, le=10, description="Turning point indicator")
    nota_mat: Optional[float] = Field(None, ge=0, le=10, description="Math grade")
    nota_port: Optional[float] = Field(None, ge=0, le=10, description="Portuguese grade")
    indicado_bolsa: int = Field(0, ge=0, le=1, description="Scholarship indicated (0/1)")
    ponto_virada: int = Field(0, ge=0, le=1, description="Reached turning point (0/1)")
    pedra_encoded: int = Field(..., ge=0, le=3, description="Stone classification (0-3)")
    anos_no_programa: int = Field(..., ge=0, le=15, description="Years in program")
    
    model_config = {
        "json_schema_extra": {
            "examples": [
                {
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
                    "nota_mat": 7.0,
                    "nota_port": 7.5,
                    "indicado_bolsa": 0,
                    "ponto_virada": 0,
                    "pedra_encoded": 2,
                    "anos_no_programa": 3
                }
            ]
        }
    }


class PredictionResponse(BaseModel):
    """Output schema for prediction response."""
    
    prediction: int = Field(..., description="Prediction (0=not at risk, 1=at risk)")
    risk_label: str = Field(..., description="Human-readable risk label")
    probability_not_at_risk: float = Field(..., ge=0, le=1, description="P(not at risk)")
    probability_at_risk: float = Field(..., ge=0, le=1, description="P(at risk)")
    confidence: float = Field(..., ge=0, le=1, description="Prediction confidence")


class BatchPredictionRequest(BaseModel):
    """Input schema for batch prediction request."""
    
    students: List[StudentData] = Field(..., min_length=1, max_length=100)


class BatchPredictionResponse(BaseModel):
    """Output schema for batch prediction response."""
    
    predictions: List[PredictionResponse]
    total_count: int
    at_risk_count: int
    not_at_risk_count: int


class HealthResponse(BaseModel):
    """Health check response."""
    
    status: str = Field(..., description="Service status")
    model_loaded: bool = Field(..., description="Whether model is loaded")
    version: str = Field(..., description="API version")


class ModelInfoResponse(BaseModel):
    """Model information response."""
    
    version: str = Field(..., description="Model version")
    training_date: str = Field(..., description="Training date")
    num_features: int = Field(..., description="Number of features")
    feature_names: List[str] = Field(..., description="List of feature names")
    metrics: dict = Field(..., description="Model performance metrics")


class ErrorResponse(BaseModel):
    """Error response schema."""
    
    error: str = Field(..., description="Error message")
    detail: Optional[str] = Field(None, description="Detailed error information")
