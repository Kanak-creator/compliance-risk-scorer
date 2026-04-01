from fastapi.testclient import TestClient
import sys
import os
sys.path.insert(0, os.path.abspath("."))
from src.api import app

client = TestClient(app)

# --- Helper payloads ---
HIGH_RISK_PAYLOAD = {
    "request_type": "access",
    "days_to_fulfill": 45,
    "acknowledged_within_72hrs": 0,
    "systems_involved": 12,
    "data_masked": 0,
    "identity_verified": 0,
    "repeat_request_count": 5,
    "request_status": "pending",
    "user_region": "EU"
}

LOW_RISK_PAYLOAD = {
    "request_type": "deletion",
    "days_to_fulfill": 10,
    "acknowledged_within_72hrs": 1,
    "systems_involved": 2,
    "data_masked": 1,
    "identity_verified": 1,
    "repeat_request_count": 0,
    "request_status": "completed",
    "user_region": "APAC"
}

# --- Health check ---
def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"
    print("PASS test_health")

# --- Root endpoint ---
def test_root():
    response = client.get("/")
    assert response.status_code == 200
    assert "GDPR Compliance Risk Scorer" in response.json()["service"]
    print("PASS test_root")

# --- High risk prediction ---
def test_predict_high_risk():
    response = client.post("/predict", json=HIGH_RISK_PAYLOAD)
    assert response.status_code == 200
    data = response.json()
    assert data["risk_label"] == "HIGH RISK"
    assert data["risk_probability"] >= 0.5
    assert len(data["top_risk_factors"]) == 5
    assert data["recommendation"] != ""
    print(f"PASS test_predict_high_risk — probability: {data['risk_score_percent']}")

# --- Low risk prediction ---
def test_predict_low_risk():
    response = client.post("/predict", json=LOW_RISK_PAYLOAD)
    assert response.status_code == 200
    data = response.json()
    assert data["risk_label"] == "LOW RISK"
    assert data["risk_probability"] < 0.5
    print(f"PASS test_predict_low_risk — probability: {data['risk_score_percent']}")

# --- SHAP factors present ---
def test_shap_factors_present():
    response = client.post("/predict", json=HIGH_RISK_PAYLOAD)
    data = response.json()
    factors = data["top_risk_factors"]
    assert all("shap_value" in f for f in factors)
    assert all("direction" in f for f in factors)
    assert all("factor" in f for f in factors)
    print("PASS test_shap_factors_present")

# --- Input validation: invalid request type ---
def test_invalid_request_type():
    bad_payload = HIGH_RISK_PAYLOAD.copy()
    bad_payload["request_type"] = "unknown_type"
    response = client.post("/predict", json=bad_payload)
    assert response.status_code == 422
    print("PASS test_invalid_request_type")

# --- Input validation: days out of range ---
def test_invalid_days():
    bad_payload = HIGH_RISK_PAYLOAD.copy()
    bad_payload["days_to_fulfill"] = -5
    response = client.post("/predict", json=bad_payload)
    assert response.status_code == 422
    print("PASS test_invalid_days")

# --- Input validation: missing field ---
def test_missing_field():
    bad_payload = HIGH_RISK_PAYLOAD.copy()
    del bad_payload["user_region"]
    response = client.post("/predict", json=bad_payload)
    assert response.status_code == 422
    print("PASS test_missing_field")

# --- EU region increases risk ---
def test_eu_region_higher_risk():
    # EU region with borderline fulfillment time increases risk
    # compared to non-regulated region with same profile
    eu_payload = {
        "request_type": "access",
        "days_to_fulfill": 28,
        "acknowledged_within_72hrs": 0,
        "systems_involved": 9,
        "data_masked": 0,
        "identity_verified": 1,
        "repeat_request_count": 2,
        "request_status": "pending",
        "user_region": "EU"
    }
    other_payload = eu_payload.copy()
    other_payload["user_region"] = "US-OTHER"

    eu_prob    = client.post("/predict", json=eu_payload).json()["risk_probability"]
    other_prob = client.post("/predict", json=other_payload).json()["risk_probability"]
    assert eu_prob >= other_prob
    print(f"PASS test_eu_region_higher_risk — EU: {eu_prob:.4f} vs OTHER: {other_prob:.4f}")

if __name__ == "__main__":
    test_health()
    test_root()
    test_predict_high_risk()
    test_predict_low_risk()
    test_shap_factors_present()
    test_invalid_request_type()
    test_invalid_days()
    test_missing_field()
    test_eu_region_higher_risk()
    print("\nAll tests passed!")