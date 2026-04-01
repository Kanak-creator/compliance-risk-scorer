import pandas as pd
import numpy as np
import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, validator
from typing import Literal
import uvicorn

# --- Load model and encoders ---
rf        = joblib.load("src/models/risk_model.pkl")
explainer = joblib.load("src/models/shap_explainer.pkl")
le_request = joblib.load("src/models/le_request.pkl")
le_status  = joblib.load("src/models/le_status.pkl")
le_region  = joblib.load("src/models/le_region.pkl")

app = FastAPI(
    title="GDPR Compliance Risk Scorer",
    description="Predicts compliance risk for data subject requests and explains which GDPR/CCPA obligations are at risk.",
    version="1.0.0"
)

FEATURES = [
    "days_to_fulfill",
    "deadline_breached",
    "days_over_deadline",
    "acknowledged_within_72hrs",
    "systems_involved",
    "data_masked",
    "identity_verified",
    "repeat_request_count",
    "regulated_region",
    "unmasked_access",
    "verification_failure",
    "high_system_exposure",
    "overdue_pending",
    "request_type_enc",
    "request_status_enc",
    "user_region_enc",
]

GDPR_LABELS = {
    "deadline_breached":         "GDPR Art. 12 — 30-day fulfillment deadline breached",
    "days_over_deadline":        "GDPR Art. 12 — Days past the deadline",
    "days_to_fulfill":           "GDPR Art. 12 — Total days taken to fulfill",
    "overdue_pending":           "GDPR Art. 12 — Request overdue and still pending",
    "unmasked_access":           "GDPR Art. 15 — Access request fulfilled without data masking",
    "verification_failure":      "GDPR Art. 12 — Identity or acknowledgement failure",
    "acknowledged_within_72hrs": "GDPR Art. 12 — Request not acknowledged within 72 hours",
    "identity_verified":         "GDPR Art. 12 — Identity verification status",
    "data_masked":               "GDPR Art. 15 — Data masking before sharing",
    "systems_involved":          "GDPR Art. 17 — Number of systems holding user data",
    "regulated_region":          "GDPR/CCPA — User in regulated jurisdiction",
    "request_status_enc":        "Request fulfillment status",
    "request_type_enc":          "Type of data subject request",
    "user_region_enc":           "User geographic region",
    "repeat_request_count":      "Repeated requests from same user",
    "high_system_exposure":      "GDPR Art. 17 — High number of systems involved (>8)",
}

# --- Request schema ---
class ComplianceRequest(BaseModel):
    request_type: Literal["deletion", "access", "rectification"] = Field(
        ..., example="deletion"
    )
    days_to_fulfill: int = Field(..., ge=1, le=365, example=35)
    acknowledged_within_72hrs: int = Field(..., ge=0, le=1, example=0)
    systems_involved: int = Field(..., ge=1, le=50, example=12)
    data_masked: int = Field(..., ge=0, le=1, example=0)
    identity_verified: int = Field(..., ge=0, le=1, example=1)
    repeat_request_count: int = Field(..., ge=0, le=100, example=2)
    request_status: Literal["completed", "pending", "rejected"] = Field(
        ..., example="pending"
    )
    user_region: Literal["EU", "US-CA", "US-OTHER", "APAC"] = Field(
        ..., example="EU"
    )

    @validator("days_to_fulfill")
    def validate_days(cls, v):
        if v <= 0:
            raise ValueError("days_to_fulfill must be greater than 0")
        return v

# --- Response schema ---
class RiskFactor(BaseModel):
    factor: str
    value: float
    shap_value: float
    direction: str

class ComplianceResponse(BaseModel):
    risk_label: str
    risk_probability: float
    risk_score_percent: str
    top_risk_factors: list[RiskFactor]
    recommendation: str

# --- Feature engineering (mirrors src/feature_engineering.py) ---
def engineer_features(req: ComplianceRequest) -> pd.DataFrame:
    deadline_breached    = int(req.days_to_fulfill > 30)
    days_over_deadline   = max(req.days_to_fulfill - 30, 0)
    regulated_region     = int(req.user_region in ["EU", "US-CA"])
    unmasked_access      = int(req.request_type == "access" and req.data_masked == 0)
    verification_failure = int(
        req.identity_verified == 0 or req.acknowledged_within_72hrs == 0
    )
    high_system_exposure = int(req.systems_involved > 8)
    overdue_pending      = int(
        req.request_status != "completed" and req.days_to_fulfill > 20
    )

    request_type_enc    = int(le_request.transform([req.request_type])[0])
    request_status_enc  = int(le_status.transform([req.request_status])[0])
    user_region_enc     = int(le_region.transform([req.user_region])[0])

    features = {
        "days_to_fulfill":           req.days_to_fulfill,
        "deadline_breached":         deadline_breached,
        "days_over_deadline":        days_over_deadline,
        "acknowledged_within_72hrs": req.acknowledged_within_72hrs,
        "systems_involved":          req.systems_involved,
        "data_masked":               req.data_masked,
        "identity_verified":         req.identity_verified,
        "repeat_request_count":      req.repeat_request_count,
        "regulated_region":          regulated_region,
        "unmasked_access":           unmasked_access,
        "verification_failure":      verification_failure,
        "high_system_exposure":      high_system_exposure,
        "overdue_pending":           overdue_pending,
        "request_type_enc":          request_type_enc,
        "request_status_enc":        request_status_enc,
        "user_region_enc":           user_region_enc,
    }
    return pd.DataFrame([features], columns=FEATURES)

# --- Recommendation logic ---
def get_recommendation(risk_label: str, factors: list[RiskFactor]) -> str:
    if risk_label == "LOW RISK":
        return "Request appears compliant. Continue standard processing."
    top = factors[0].factor if factors else ""
    if "Art. 12" in top and "deadline" in top.lower():
        return "Immediate action required: fulfill request within GDPR 30-day window or notify user of delay."
    if "Art. 15" in top:
        return "Ensure all PII fields are masked before sharing data with the requestor (GDPR Art. 15)."
    if "Art. 17" in top:
        return "Verify all downstream systems have processed the deletion request (GDPR Art. 17)."
    return "Review request manually — multiple compliance obligations may be at risk."

# --- Routes ---
@app.get("/")
def root():
    return {
        "service": "GDPR Compliance Risk Scorer",
        "version": "1.0.0",
        "endpoints": ["/predict", "/health", "/docs"]
    }

@app.get("/health")
def health():
    return {"status": "healthy", "model": "RandomForestClassifier", "version": "1.0.0"}

@app.post("/predict", response_model=ComplianceResponse)
def predict(request: ComplianceRequest):
    try:
        # Engineer features
        X = engineer_features(request)

        # Predict
        prob        = rf.predict_proba(X)[0][1]
        risk_label  = "HIGH RISK" if prob >= 0.5 else "LOW RISK"

        # SHAP explanation
        shap_values = explainer.shap_values(X)
        if isinstance(shap_values, list):
            shap_high = shap_values[1][0]
        else:
            shap_high = shap_values[0, :, 1]

        # Build risk factors
        factors = []
        for feature, value, shap_val in zip(FEATURES, X.values[0], shap_high):
            factors.append(RiskFactor(
                factor    = GDPR_LABELS.get(feature, feature),
                value     = float(value),
                shap_value= round(float(shap_val), 4),
                direction = "INCREASES risk" if shap_val > 0 else "DECREASES risk"
            ))

        # Sort by absolute SHAP value, keep top 5
        top_factors = sorted(factors, key=lambda x: abs(x.shap_value), reverse=True)[:5]

        recommendation = get_recommendation(risk_label, top_factors)

        return ComplianceResponse(
            risk_label         = risk_label,
            risk_probability   = round(float(prob), 4),
            risk_score_percent = f"{prob * 100:.1f}%",
            top_risk_factors   = top_factors,
            recommendation     = recommendation
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run("src.api:app", host="0.0.0.0", port=8000, reload=True)