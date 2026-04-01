import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, ConfusionMatrixDisplay
)
import matplotlib.pyplot as plt
import joblib
import os

# --- Load featured dataset ---
df = pd.read_csv("data/compliance_data_featured.csv")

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

# --- Train/test split ---
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Train size: {len(X_train)} | Test size: {len(X_test)}")

# --- Model 1: Logistic Regression (baseline) ---
print("\n=== Logistic Regression ===")
lr = LogisticRegression(max_iter=1000, random_state=42)
lr.fit(X_train, y_train)
lr_preds = lr.predict(X_test)
print(classification_report(y_test, lr_preds, target_names=["Low Risk", "High Risk"]))
print(f"ROC-AUC: {roc_auc_score(y_test, lr.predict_proba(X_test)[:,1]):.4f}")

# --- Model 2: Random Forest (main model) ---
print("\n=== Random Forest ===")
rf = RandomForestClassifier(
    n_estimators=100,
    max_depth=8,
    min_samples_leaf=5,
    random_state=42,
    class_weight="balanced"
)
rf.fit(X_train, y_train)
rf_preds = rf.predict(X_test)
print(classification_report(y_test, rf_preds, target_names=["Low Risk", "High Risk"]))
print(f"ROC-AUC: {roc_auc_score(y_test, rf.predict_proba(X_test)[:,1]):.4f}")

# --- Cross validation ---
print("\n=== Cross Validation (Random Forest, 5-fold) ===")
cv_scores = cross_val_score(rf, X, y, cv=5, scoring="roc_auc")
print(f"AUC scores: {cv_scores.round(4)}")
print(f"Mean AUC: {cv_scores.mean():.4f} | Std: {cv_scores.std():.4f}")

# --- Feature importance ---
print("\n=== Top 10 Feature Importances ===")
importances = pd.Series(rf.feature_importances_, index=FEATURES)
importances = importances.sort_values(ascending=False)
print(importances.head(10))

# --- Confusion matrix plot ---
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
ConfusionMatrixDisplay.from_predictions(
    y_test, lr_preds,
    display_labels=["Low Risk", "High Risk"],
    ax=axes[0], colorbar=False
)
axes[0].set_title("Logistic Regression")

ConfusionMatrixDisplay.from_predictions(
    y_test, rf_preds,
    display_labels=["Low Risk", "High Risk"],
    ax=axes[1], colorbar=False
)
axes[1].set_title("Random Forest")
plt.tight_layout()
plt.savefig("data/confusion_matrix.png")
plt.show()

# --- Feature importance plot ---
plt.figure(figsize=(8, 5))
importances.head(10).sort_values().plot(kind="barh", color="steelblue")
plt.title("Top 10 Feature Importances (Random Forest)")
plt.tight_layout()
plt.savefig("data/feature_importance.png")
plt.show()

# --- Save best model ---
os.makedirs("src/models", exist_ok=True)
joblib.dump(rf, "src/models/risk_model.pkl")
print("\nModel saved to src/models/risk_model.pkl")
print("Training complete!")