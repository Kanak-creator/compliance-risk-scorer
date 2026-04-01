# GDPR Compliance Risk Scorer

An end-to-end machine learning API that predicts compliance risk for data subject requests under GDPR and CCPA regulations — and explains *why* a request is high risk using SHAP explainability.

Built by a Privacy Engineering practitioner with hands-on experience processing Data Subject Rights (DSR) requests at enterprise scale.

---

## Problem Statement

Organizations receiving data subject requests (access, deletion, rectification) under GDPR/CCPA face compliance risk when:
- Requests aren't fulfilled within the 30-day deadline (Article 12)
- PII is shared without masking in access requests (Article 15)
- Identity verification or acknowledgement steps are missed
- Multiple downstream systems are involved, increasing breach surface

This API scores that risk automatically and explains which specific regulatory obligation is at risk.

---

## Architecture
```
Request (JSON)
     │
     ▼
FastAPI /predict endpoint
     │
     ▼
Feature Engineering (16 GDPR-aware features)
     │
     ▼
Random Forest Classifier (ROC-AUC: 0.9991)
     │
     ▼
SHAP Explainer (TreeExplainer)
     │
     ▼
Response: Risk Label + Probability + Top 5 GDPR Risk Factors + Recommendation
```

---

## Tech Stack

| Layer | Technology |
|---|---|
| API Framework | FastAPI + Uvicorn |
| ML Model | Scikit-learn Random Forest |
| Explainability | SHAP (TreeExplainer) |
| Data Processing | Pandas, NumPy |
| Containerization | Docker, Docker Compose |
| Testing | pytest-style tests via FastAPI TestClient |
| Language | Python 3.11 |

---

## Project Structure
```
compliance-risk-scorer/
├── data/
│   ├── generate_data.py          # Synthetic GDPR dataset generator
│   └── compliance_data.csv       # Generated dataset (1000 records)
├── src/
│   ├── eda.py                    # Exploratory data analysis
│   ├── feature_engineering.py   # GDPR-aware feature creation
│   ├── train.py                  # Model training + evaluation
│   ├── explainability.py         # SHAP explainability
│   ├── api.py                    # FastAPI application
│   └── models/                   # Saved model + encoders
│       ├── risk_model.pkl
│       ├── shap_explainer.pkl
│       ├── le_request.pkl
│       ├── le_status.pkl
│       └── le_region.pkl
├── tests/
│   └── test_api.py               # 9 API tests
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```

---

## Quickstart

### Run locally
```bash
# Clone the repo
git clone https://github.com/Kanak-creator/compliance-risk-scorer.git
cd compliance-risk-scorer

# Create virtual environment
python -m venv env
env\Scripts\activate       # Windows
source env/bin/activate    # Mac/Linux

# Install dependencies
pip install -r requirements.txt

# Generate dataset and train model
python data/generate_data.py
python src/feature_engineering.py
python src/train.py
python src/explainability.py

# Start the API
uvicorn src.api:app --reload --port 8000
```

### Run with Docker
```bash
docker-compose up
```

API available at: `http://localhost:8000`
Interactive docs: `http://localhost:8000/docs`

---

## API Endpoints

### `POST /predict`

Scores a data subject request for compliance risk.

**Request body:**
```json
{
  "request_type": "access",
  "days_to_fulfill": 35,
  "acknowledged_within_72hrs": 0,
  "systems_involved": 12,
  "data_masked": 0,
  "identity_verified": 1,
  "repeat_request_count": 2,
  "request_status": "pending",
  "user_region": "EU"
}
```

**Response:**
```json
{
  "risk_label": "HIGH RISK",
  "risk_probability": 1.0,
  "risk_score_percent": "100.0%",
  "top_risk_factors": [
    {
      "factor": "GDPR Art. 12 — Request overdue and still pending",
      "value": 1,
      "shap_value": 0.1015,
      "direction": "INCREASES risk"
    },
    {
      "factor": "GDPR Art. 12 — 30-day fulfillment deadline breached",
      "value": 1,
      "shap_value": 0.0921,
      "direction": "INCREASES risk"
    }
  ],
  "recommendation": "Immediate action required: fulfill request within GDPR 30-day window or notify user of delay."
}
```

### `GET /health`
Returns API health status.

### `GET /docs`
Interactive Swagger UI for testing all endpoints.

---

## Model Performance

| Metric | Logistic Regression | Random Forest |
|---|---|---|
| Accuracy | 94% | 98% |
| ROC-AUC | 0.9935 | 0.9991 |
| High Risk Precision | 0.97 | 0.99 |
| High Risk Recall | 0.86 | 0.96 |
| CV Mean AUC (5-fold) | — | 0.9968 |

---

## Key Features Engineered

| Feature | GDPR Article | Description |
|---|---|---|
| `deadline_breached` | Art. 12 | Request exceeded 30-day fulfillment window |
| `days_over_deadline` | Art. 12 | Days past the regulatory deadline |
| `unmasked_access` | Art. 15 | Access request fulfilled without PII masking |
| `verification_failure` | Art. 12 | Identity or 72hr acknowledgement failure |
| `overdue_pending` | Art. 12 | Request still pending past 20 days |
| `regulated_region` | GDPR/CCPA | User located in EU or California |
| `high_system_exposure` | Art. 17 | More than 8 systems hold user data |

---

## Explainability

Every prediction includes SHAP values that explain which GDPR obligation is driving the risk score. This makes the model auditable and transparent — critical for compliance use cases.

---

## Note on Dataset

The dataset is synthetically generated using realistic GDPR/CCPA risk logic — mirroring real data subject rights obligations under Articles 12, 15, and 17. The risk scoring rules are based on actual regulatory requirements, not arbitrary thresholds.

---
## Run these to train the model once you have cloned the repo
python data/generate_data.py
python src/feature_engineering.py
python src/train.py
python src/explainability.py

## Author

**Kanak Lata** — Senior Software Development Engineer  
10+ years experience in Banking and FinTech  
Privacy Engineering @ JPMorgan Chase  
[GitHub](https://github.com/Kanak-creator) | [LinkedIn](https://linkedin.com/in/your-profile)