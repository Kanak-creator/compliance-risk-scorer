import pandas as pd
from sklearn.preprocessing import LabelEncoder
import joblib
import os

df = pd.read_csv("data/compliance_data.csv")

print("=== Starting Feature Engineering ===")

# --- Feature 1: Breach of GDPR 30-day deadline ---
df["deadline_breached"] = (df["days_to_fulfill"] > 30).astype(int)

# --- Feature 2: How many days over/under the deadline ---
df["days_over_deadline"] = (df["days_to_fulfill"] - 30).clip(lower=0)

# --- Feature 3: Is this a regulated region (GDPR/CCPA applies) ---
df["regulated_region"] = df["user_region"].isin(["EU", "US-CA"]).astype(int)

# --- Feature 4: Access request with no masking (direct GDPR violation) ---
df["unmasked_access"] = (
    (df["request_type"] == "access") & (df["data_masked"] == 0)
).astype(int)

# --- Feature 5: Combined identity + acknowledgement failure ---
df["verification_failure"] = (
    (df["identity_verified"] == 0) | (df["acknowledged_within_72hrs"] == 0)
).astype(int)

# --- Feature 6: High system exposure (many systems = high breach surface) ---
df["high_system_exposure"] = (df["systems_involved"] > 8).astype(int)

# --- Feature 7: Overdue pending request ---
df["overdue_pending"] = (
    (df["request_status"] != "completed") & (df["days_to_fulfill"] > 20)
).astype(int)

# --- Encode categorical columns ---
le_request = LabelEncoder()
le_status  = LabelEncoder()
le_region  = LabelEncoder()

df["request_type_enc"] = le_request.fit_transform(df["request_type"])
df["request_status_enc"] = le_status.fit_transform(df["request_status"])
df["user_region_enc"] = le_region.fit_transform(df["user_region"])

# --- Save encoders for use in FastAPI later ---
os.makedirs("src/models", exist_ok=True)
joblib.dump(le_request, "src/models/le_request.pkl")
joblib.dump(le_status,  "src/models/le_status.pkl")
joblib.dump(le_region,  "src/models/le_region.pkl")

# --- Define final feature set ---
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

X = df[FEATURES]
y = df["high_risk"]

# --- Save processed dataset ---
df.to_csv("data/compliance_data_featured.csv", index=False)

print(f"\nFeatures created: {len(FEATURES)}")
print(f"\nFeature set:\n{X.head()}")
print(f"\nClass distribution:\n{y.value_counts()}")
print(f"\nCorrelation with high_risk (top 8):")
print(df[FEATURES + ["high_risk"]].corr()["high_risk"].sort_values(ascending=False).head(8))

print("\nFeature engineering complete. Files saved to data/ and src/models/")