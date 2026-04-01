import pandas as pd
import numpy as np
import shap
import joblib
import matplotlib.pyplot as plt

# --- Load model and data ---
rf    = joblib.load("src/models/risk_model.pkl")
df    = pd.read_csv("data/compliance_data_featured.csv")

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

# --- Build SHAP explainer ---
print("Building SHAP explainer (may take 30 seconds)...")
explainer   = shap.TreeExplainer(rf)
shap_values = explainer.shap_values(X)

# Handle both old and new SHAP output formats
if isinstance(shap_values, list):
    shap_high_risk = shap_values[1]  # old format: list of arrays
else:
    shap_high_risk = shap_values[..., 1]  # new format: 3D array

print("SHAP values computed successfully!")

# --- Plot 1: Global feature importance (beeswarm) ---
print("\nGenerating beeswarm plot...")
shap.summary_plot(
    shap_high_risk, X,
    plot_type="dot",
    show=False
)
plt.title("SHAP Feature Impact on High Risk Prediction")
plt.tight_layout()
plt.savefig("data/shap_beeswarm.png", bbox_inches="tight")
plt.close()
print("Saved: data/shap_beeswarm.png")

# --- Plot 2: Bar plot (mean absolute SHAP values) ---
print("\nGenerating bar plot...")
shap.summary_plot(
    shap_high_risk, X,
    plot_type="bar",
    show=False
)
plt.title("Mean SHAP Value per Feature")
plt.tight_layout()
plt.savefig("data/shap_bar.png", bbox_inches="tight")
plt.close()
print("Saved: data/shap_bar.png")

# --- Plot 3: Single prediction explanation ---
print("\nGenerating single prediction waterfall...")
sample_idx   = df[df["high_risk"] == 1].index[0]
sample       = X.iloc[sample_idx]
shap_sample  = shap_high_risk[sample_idx]

# Print human-readable explanation
print(f"\n=== Explaining Request: REQ-{sample_idx:04d} ===")
print(f"Actual Risk Label     : {'HIGH RISK' if df.iloc[sample_idx]['high_risk'] == 1 else 'LOW RISK'}")
print(f"Model Prediction      : {'HIGH RISK' if rf.predict([sample])[0] == 1 else 'LOW RISK'}")
print(f"Risk Probability      : {rf.predict_proba([sample])[0][1]:.2%}")
print(f"\nTop contributing factors:")

explanation = pd.DataFrame({
    "feature":    FEATURES,
    "value":      sample.values,
    "shap_value": shap_sample
}).sort_values("shap_value", ascending=False)

# Map feature names to human readable GDPR labels
labels = {
    "deadline_breached":          "GDPR 30-day deadline breached",
    "days_over_deadline":         "Days past deadline",
    "days_to_fulfill":            "Total days to fulfill",
    "overdue_pending":            "Request overdue and still pending",
    "unmasked_access":            "Access request — data not masked (Art. 15)",
    "verification_failure":       "Identity or acknowledgement failure",
    "acknowledged_within_72hrs":  "Acknowledged within 72 hours",
    "identity_verified":          "Identity verified",
    "data_masked":                "Data masked before sharing",
    "systems_involved":           "Number of systems involved",
    "regulated_region":           "User in regulated region (EU/CCPA)",
    "request_status_enc":         "Request status",
    "request_type_enc":           "Request type",
    "user_region_enc":            "User region",
    "repeat_request_count":       "Repeat request count",
    "high_system_exposure":       "High system exposure (>8 systems)",
}

for _, row in explanation.head(5).iterrows():
    direction = "INCREASES" if row["shap_value"] > 0 else "DECREASES"
    label     = labels.get(row["feature"], row["feature"])
    print(f"  {direction} risk | {label}: {row['value']} (SHAP: {row['shap_value']:+.4f})")

# --- Save explainer for FastAPI ---
joblib.dump(explainer, "src/models/shap_explainer.pkl")
print("\nSHAP explainer saved to src/models/shap_explainer.pkl")
print("\nExplainability complete!")