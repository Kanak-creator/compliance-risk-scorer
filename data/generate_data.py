import pandas as pd
import numpy as np

np.random.seed(42)
n = 1000

data = pd.DataFrame({
    # Identity
    "request_id": [f"REQ-{i:04d}" for i in range(n)],

    # Request type — GDPR Article 17 (deletion), 15 (access), 16 (rectification)
    "request_type": np.random.choice(["deletion", "access", "rectification"], n, p=[0.5, 0.3, 0.2]),

    # Days taken to fulfill — GDPR mandates 30 days max
    "days_to_fulfill": np.random.randint(1, 60, n),

    # Was the request acknowledged within 72 hours?
    "acknowledged_within_72hrs": np.random.choice([1, 0], n, p=[0.75, 0.25]),

    # Number of downstream systems that need to delete/update data
    "systems_involved": np.random.randint(1, 15, n),

    # Was data masked before sharing in access requests?
    "data_masked": np.random.choice([1, 0], n, p=[0.70, 0.30]),

    # Was user identity verified before fulfilling?
    "identity_verified": np.random.choice([1, 0], n, p=[0.85, 0.15]),

    # Number of previous requests from same user (repeated requests = risk signal)
    "repeat_request_count": np.random.randint(0, 10, n),

    # Was the request completed or still pending/rejected
    "request_status": np.random.choice(["completed", "pending", "rejected"], n, p=[0.65, 0.25, 0.10]),

    # Region — GDPR applies to EU, CCPA to US-CA
    "user_region": np.random.choice(["EU", "US-CA", "US-OTHER", "APAC"], n, p=[0.35, 0.25, 0.25, 0.15]),
})

# --- Generate risk label based on real GDPR/CCPA logic ---
def compute_risk(row):
    score = 0

    # Breach of 30-day GDPR fulfillment deadline
    if row["days_to_fulfill"] > 30:
        score += 3

    # No acknowledgement within 72 hrs is a compliance red flag
    if row["acknowledged_within_72hrs"] == 0:
        score += 2

    # Data shared without masking in access requests
    if row["request_type"] == "access" and row["data_masked"] == 0:
        score += 3

    # Identity not verified — serious risk
    if row["identity_verified"] == 0:
        score += 2

    # Many systems involved increases breach surface
    if row["systems_involved"] > 10:
        score += 1

    # Pending/rejected requests that are overdue
    if row["request_status"] != "completed" and row["days_to_fulfill"] > 20:
        score += 2

    # EU/CCPA regions have stricter obligations
    if row["user_region"] in ["EU", "US-CA"]:
        score += 1

    return 1 if score >= 5 else 0  # 1 = HIGH RISK, 0 = LOW RISK

data["high_risk"] = data.apply(compute_risk, axis=1)

data.to_csv("data/compliance_data.csv", index=False)
print(f"Dataset created: {len(data)} records")
print(f"Risk distribution:\n{data['high_risk'].value_counts()}")
print(f"\nSample:\n{data.head(3)}")