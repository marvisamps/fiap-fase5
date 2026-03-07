"""Unit tests for FastAPI application."""

import pytest
import httpx
from api.main import app


@pytest.fixture
def sample_student_data():
    """Sample student data for testing."""
    return {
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


@pytest.fixture
def async_client():
    """Create async test client."""
    transport = httpx.ASGITransport(app=app)
    return httpx.AsyncClient(transport=transport, base_url="http://testserver")


class TestHealthEndpoint:
    """Tests for /health endpoint."""
    
    @pytest.mark.asyncio
    async def test_health_returns_200(self, async_client):
        async with async_client as client:
            response = await client.get("/health")
            assert response.status_code == 200
    
    @pytest.mark.asyncio
    async def test_health_response_structure(self, async_client):
        async with async_client as client:
            response = await client.get("/health")
            data = response.json()
            
            assert "status" in data
            assert "model_loaded" in data
            assert "version" in data
    
    @pytest.mark.asyncio
    async def test_health_status_is_healthy(self, async_client):
        async with async_client as client:
            response = await client.get("/health")
            data = response.json()
            
            assert data["status"] == "healthy"


class TestPredictEndpoint:
    """Tests for /predict endpoint."""
    
    @pytest.mark.asyncio
    async def test_predict_returns_200(self, async_client, sample_student_data):
        async with async_client as client:
            response = await client.post("/predict", json=sample_student_data)
            assert response.status_code == 200
    
    @pytest.mark.asyncio
    async def test_predict_response_structure(self, async_client, sample_student_data):
        async with async_client as client:
            response = await client.post("/predict", json=sample_student_data)
            data = response.json()
            
            assert "prediction" in data
            assert "risk_label" in data
            assert "probability_not_at_risk" in data
            assert "probability_at_risk" in data
            assert "confidence" in data
    
    @pytest.mark.asyncio
    async def test_prediction_is_binary(self, async_client, sample_student_data):
        async with async_client as client:
            response = await client.post("/predict", json=sample_student_data)
            data = response.json()
            
            assert data["prediction"] in [0, 1]
    
    @pytest.mark.asyncio
    async def test_probabilities_sum_to_one(self, async_client, sample_student_data):
        async with async_client as client:
            response = await client.post("/predict", json=sample_student_data)
            data = response.json()
            
            prob_sum = data["probability_not_at_risk"] + data["probability_at_risk"]
            assert abs(prob_sum - 1.0) < 0.01
    
    @pytest.mark.asyncio
    async def test_risk_label_matches_prediction(self, async_client, sample_student_data):
        async with async_client as client:
            response = await client.post("/predict", json=sample_student_data)
            data = response.json()
            
            expected_label = "at_risk" if data["prediction"] == 1 else "not_at_risk"
            assert data["risk_label"] == expected_label
    
    @pytest.mark.asyncio
    async def test_invalid_data_returns_422(self, async_client):
        invalid_data = {"fase": "invalid"}
        async with async_client as client:
            response = await client.post("/predict", json=invalid_data)
            assert response.status_code == 422
    
    @pytest.mark.asyncio
    async def test_missing_required_field_returns_422(self, async_client):
        incomplete_data = {"fase": 2, "idade": 12}
        async with async_client as client:
            response = await client.post("/predict", json=incomplete_data)
            assert response.status_code == 422


class TestBatchPredictEndpoint:
    """Tests for /predict/batch endpoint."""
    
    @pytest.mark.asyncio
    async def test_batch_predict_returns_200(self, async_client, sample_student_data):
        request = {"students": [sample_student_data, sample_student_data]}
        async with async_client as client:
            response = await client.post("/predict/batch", json=request)
            assert response.status_code == 200
    
    @pytest.mark.asyncio
    async def test_batch_response_structure(self, async_client, sample_student_data):
        request = {"students": [sample_student_data, sample_student_data]}
        async with async_client as client:
            response = await client.post("/predict/batch", json=request)
            data = response.json()
            
            assert "predictions" in data
            assert "total_count" in data
            assert "at_risk_count" in data
            assert "not_at_risk_count" in data
    
    @pytest.mark.asyncio
    async def test_batch_counts_are_correct(self, async_client, sample_student_data):
        request = {"students": [sample_student_data] * 5}
        async with async_client as client:
            response = await client.post("/predict/batch", json=request)
            data = response.json()
            
            assert data["total_count"] == 5
            assert data["at_risk_count"] + data["not_at_risk_count"] == 5


class TestModelInfoEndpoint:
    """Tests for /model-info endpoint."""
    
    @pytest.mark.asyncio
    async def test_model_info_returns_200(self, async_client):
        async with async_client as client:
            response = await client.get("/model-info")
            assert response.status_code == 200
    
    @pytest.mark.asyncio
    async def test_model_info_response_structure(self, async_client):
        async with async_client as client:
            response = await client.get("/model-info")
            data = response.json()
            
            assert "version" in data
            assert "training_date" in data
            assert "num_features" in data
            assert "feature_names" in data
            assert "metrics" in data
    
    @pytest.mark.asyncio
    async def test_model_info_metrics(self, async_client):
        async with async_client as client:
            response = await client.get("/model-info")
            data = response.json()
            
            assert "model_name" in data["metrics"]
            assert "f1_macro" in data["metrics"]
            assert "accuracy" in data["metrics"]


class TestRootEndpoint:
    """Tests for / endpoint."""

    @pytest.mark.asyncio
    async def test_root_returns_200(self, async_client):
        async with async_client as client:
            response = await client.get("/")
            assert response.status_code == 200

    @pytest.mark.asyncio
    async def test_root_contains_message(self, async_client):
        async with async_client as client:
            response = await client.get("/")
            data = response.json()

            assert "message" in data
            assert "Passos Magicos" in data["message"]


class TestMonitoringPredictionsEndpoint:
    """Tests for /monitoring/predictions endpoint."""

    @pytest.mark.asyncio
    async def test_monitoring_predictions_returns_200(self, async_client):
        async with async_client as client:
            response = await client.get("/monitoring/predictions")
            assert response.status_code == 200

    @pytest.mark.asyncio
    async def test_monitoring_predictions_has_total(self, async_client):
        async with async_client as client:
            response = await client.get("/monitoring/predictions")
            data = response.json()
            assert "total_predictions" in data

    @pytest.mark.asyncio
    async def test_monitoring_predictions_after_predict(self, async_client, sample_student_data):
        async with async_client as client:
            await client.post("/predict", json=sample_student_data)
            response = await client.get("/monitoring/predictions")
            data = response.json()
            assert data["total_predictions"] >= 1


class TestMonitoringDriftEndpoint:
    """Tests for /monitoring/drift endpoint."""

    @pytest.mark.asyncio
    async def test_monitoring_drift_without_training_data(self, async_client):
        async with async_client as client:
            response = await client.get("/monitoring/drift")
            assert response.status_code in [200, 503]

    @pytest.mark.asyncio
    async def test_monitoring_drift_returns_json(self, async_client):
        async with async_client as client:
            response = await client.get("/monitoring/drift")
            data = response.json()
            assert isinstance(data, dict)
