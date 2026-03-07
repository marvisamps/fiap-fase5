# Passos Magicos ML Pipeline

Predicting Student School Lag Risk (Defasagem Escolar)

## 1. Project Overview

### Problem Statement

The Associacao Passos Magicos works to transform the lives of children and young people from low-income backgrounds through education. This project develops a **predictive model to identify students at risk of school lag (defasagem escolar)**, enabling early intervention and targeted support.

### Solution

A complete **MLOps pipeline** that:
- Processes educational development data (PEDE - Pesquisa Extensiva do Desenvolvimento Educacional)
- Trains and evaluates multiple machine learning models
- Deploys the best model via a REST API
- Provides monitoring and drift detection

### Model Performance

| Metric | Value |
|--------|-------|
| **F1 Score (macro)** | 0.9864 |
| **Accuracy** | 98.84% |
| **ROC-AUC** | 0.9997 |
| **Cross-Validation F1** | 0.9543 (+/- 0.0118) |

The model uses **Random Forest** with 20 engineered features, trained on 860 student records.

### Technology Stack

- **Language**: Python 3.10+
- **ML Frameworks**: scikit-learn, pandas, numpy
- **API**: FastAPI
- **Serialization**: joblib
- **Testing**: pytest (92% coverage)
- **Containerization**: Docker
- **Monitoring**: Streamlit + custom drift detection
- **Deploy**: Local / Cloud (Render, Railway, Heroku)

---

## 2. Project Structure

```
fase5/
├── src/                          # Source code modules
│   ├── __init__.py
│   ├── data_loader.py            # Data loading utilities
│   ├── preprocessing.py          # Data cleaning, encoding, target creation
│   ├── feature_engineering.py    # Feature creation and selection
│   ├── train.py                  # Model training pipeline
│   ├── evaluate.py               # Model evaluation metrics
│   ├── predict.py                # Prediction logic
│   └── utils.py                  # Logging, paths, helpers
│
├── api/                          # FastAPI application
│   ├── __init__.py
│   ├── main.py                   # API endpoints
│   └── schemas.py                # Pydantic request/response models
│
├── tests/                        # Unit tests (92% coverage)
│   ├── test_preprocessing.py
│   ├── test_feature_engineering.py
│   ├── test_train.py
│   ├── test_evaluate.py
│   ├── test_api.py
│   ├── test_data_loader.py
│   ├── test_predict.py
│   └── test_utils.py
│
├── models/                       # Saved model artifacts
│   └── model.joblib              # Trained model + metadata
│
├── monitoring/                   # Monitoring tools
│   ├── dashboard.py              # Streamlit dashboard
│   └── drift_detector.py         # PSI/KS drift detection
│
├── docs/                         # Documentation and data
│   └── DATATHON/                 # Dataset files
│
├── logs/                         # Application logs
├── Dockerfile                    # Container definition
├── .dockerignore                 # Docker ignore patterns
├── requirements.txt              # Python dependencies
├── pytest.ini                    # Test configuration
├── .coveragerc                   # Coverage configuration
└── README.md                     # This file
```

---

## 3. Deploy Instructions

### Prerequisites

- Python 3.10 or higher
- pip package manager
- Docker (optional, for containerized deployment)

### Local Setup

1. **Clone the repository**:
```bash
git clone <repository-url>
cd fase5
```

2. **Create virtual environment** (recommended):
```bash
python -m venv venv
source venv/bin/activate  # Linux/Mac
venv\Scripts\activate     # Windows
```

3. **Install dependencies**:
```bash
pip install -r requirements.txt
```

4. **Train the model** (if not already trained):
```bash
python -m src.train
```

5. **Run the API locally**:
```bash
python -m uvicorn api.main:app --host 0.0.0.0 --port 8000
```

The API will be available at `http://localhost:8000`

### Docker Deployment

1. **Build the Docker image**:
```bash
docker build -t passos-magicos-ml .
```

2. **Run the container**:
```bash
docker run -p 8000:8000 passos-magicos-ml
```

### Running Tests

```bash
# Run all tests
python -m pytest tests/ -v

# Run with coverage report
python -m pytest tests/ --cov=src --cov=api --cov-report=term-missing

# Run specific test file
python -m pytest tests/test_api.py -v
```

### Running the Monitoring Dashboard

```bash
streamlit run monitoring/dashboard.py
```

### Cloud Deployment (Render)

1. **Push to GitHub**:
```bash
git init
git add .
git commit -m "Initial commit: Passos Magicos ML Pipeline"
git remote add origin <your-github-repo-url>
git push -u origin main
```

2. **Deploy on Render**:
   - Go to [render.com](https://render.com) and sign up/login
   - Click "New" -> "Web Service"
   - Connect your GitHub repository
   - Render will auto-detect the `render.yaml` configuration
   - Click "Create Web Service"

3. **Access your API**:
   - Your API will be available at: `https://<your-app-name>.onrender.com`
   - Health check: `https://<your-app-name>.onrender.com/health`
   - API docs: `https://<your-app-name>.onrender.com/docs`

### Cloud Deployment (Railway)

1. **Install Railway CLI**:
```bash
npm install -g @railway/cli
```

2. **Login and deploy**:
```bash
railway login
railway init
railway up
```

3. **Configure environment**:
```bash
railway variables set PORT=8000
```

---

## 4. API Usage Examples

### Health Check

**Request**:
```bash
curl http://localhost:8000/health
```

**Response**:
```json
{
    "status": "healthy",
    "model_loaded": true,
    "version": "1.0.0"
}
```

### Single Prediction

**Request**:
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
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
  }'
```

**Response**:
```json
{
    "prediction": 1,
    "risk_label": "at_risk",
    "probability_not_at_risk": 0.36,
    "probability_at_risk": 0.64,
    "confidence": 0.64
}
```

### Batch Prediction

**Request**:
```bash
curl -X POST http://localhost:8000/predict/batch \
  -H "Content-Type: application/json" \
  -d '{
    "students": [
      {"fase": 2, "idade": 12, "inde": 7.5, ...},
      {"fase": 3, "idade": 14, "inde": 8.0, ...}
    ]
  }'
```

**Response**:
```json
{
    "predictions": [...],
    "total_count": 2,
    "at_risk_count": 1,
    "not_at_risk_count": 1
}
```

### Model Information

**Request**:
```bash
curl http://localhost:8000/model-info
```

**Response**:
```json
{
    "version": "1.0.0",
    "training_date": "2026-02-23T12:01:37.351961",
    "num_features": 20,
    "feature_names": ["idade", "inde", "ranking_geral", ...],
    "metrics": {
        "model_name": "random_forest",
        "f1_macro": 0.9864,
        "accuracy": 0.9884,
        "roc_auc": 0.9997
    }
}
```

### Python Client Example

```python
import requests

API_URL = "http://localhost:8000"

# Health check
response = requests.get(f"{API_URL}/health")
print(response.json())

# Single prediction
student_data = {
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

response = requests.post(f"{API_URL}/predict", json=student_data)
result = response.json()

print(f"Risk: {result['risk_label']}")
print(f"Confidence: {result['confidence']:.2%}")
```

---

## 5. ML Pipeline Stages

### Stage 1: Data Loading

The pipeline loads data from the PEDE (Pesquisa Extensiva do Desenvolvimento Educacional) dataset:
- **Primary dataset**: 2024 data (860 students, 42 features)
- **Legacy dataset**: 2020-2022 data (1349 students, 69 features)

Key indicators include: INDE (Educational Development Index), IAA (Self-evaluation), IEG (Engagement), IPS (Psychosocial), IDA (Learning), IPV (Turning Point), IAN (Level Adequacy).

### Stage 2: Preprocessing

1. **Missing value handling**: Median imputation for numeric features
2. **Encoding**: 
   - PEDRA classification: Ordinal encoding (Quartzo=0, Agata=1, Ametista=2, Topazio=3)
   - Boolean fields (Sim/Nao): Binary encoding
3. **Target variable**: Binary classification based on DEFASAGEM
   - 0: Not at risk (defasagem >= 0)
   - 1: At risk (defasagem < 0)

### Stage 3: Feature Engineering

New features created:
- **Composite indicators**: mean, std, min, max, range of all indicators
- **Academic features**: average grades, grade difference
- **Ranking percentiles**: normalized rankings
- **Engagement features**: high_performer flag, veteran status

**Leaky features removed**: IAN (directly measures level adequacy), phase_age_diff (derived from target concept)

### Stage 4: Model Training & Selection

Models evaluated:
1. **Logistic Regression** (baseline)
2. **Random Forest** (selected)
3. **Gradient Boosting**

Selection criteria:
- Primary metric: F1-score (macro) - handles class imbalance
- 5-fold cross-validation for robustness
- Best model: Random Forest with F1=0.9864

### Stage 5: Model Serialization

The trained model is saved with:
- sklearn Pipeline (StandardScaler + Classifier)
- Feature names list
- Training metrics
- Version and timestamp

### Stage 6: Drift Monitoring

Continuous monitoring for:
- **Input drift**: PSI (Population Stability Index) for feature distributions
- **KS test**: Statistical significance of distribution changes
- Thresholds: PSI > 0.2 triggers moderate alert, PSI > 0.25 triggers high alert

---

## License

This project is developed for the FIAP Pos Tech Datathon - Machine Learning Engineering course.

## Authors

FIAP Pos Tech Students - Fase 5

## Acknowledgments

- Associacao Passos Magicos for the dataset and mission
- FIAP for the educational program
