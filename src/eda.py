import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load data
df = pd.read_csv("data/compliance_data.csv")

print("=== Dataset Shape ===")
print(df.shape)

print("\n=== First 5 Rows ===")
print(df.head())

print("\n=== Null Values ===")
print(df.isnull().sum())

print("\n=== Risk Distribution ===")
print(df["high_risk"].value_counts())
print(f"High risk %: {df['high_risk'].mean() * 100:.1f}%")

print("\n=== Days to Fulfill Stats ===")
print(df.groupby("high_risk")["days_to_fulfill"].describe())

print("\n=== Risk by Request Type ===")
print(pd.crosstab(df["request_type"], df["high_risk"], normalize="index").round(2))

print("\n=== Risk by Region ===")
print(pd.crosstab(df["user_region"], df["high_risk"], normalize="index").round(2))

# Plot 1 — Risk distribution
plt.figure(figsize=(5, 3))
df["high_risk"].value_counts().plot(kind="bar", color=["steelblue", "tomato"])
plt.xticks([0, 1], ["Low Risk", "High Risk"], rotation=0)
plt.title("Risk Distribution")
plt.tight_layout()
plt.savefig("data/risk_distribution.png")
plt.show()

# Plot 2 — Days to fulfill vs risk
plt.figure(figsize=(6, 3))
sns.histplot(data=df, x="days_to_fulfill", hue="high_risk", bins=30)
plt.axvline(x=30, color="red", linestyle="--", label="GDPR 30-day limit")
plt.legend(labels=["GDPR limit", "Low Risk", "High Risk"])
plt.title("Days to Fulfill vs Risk")
plt.tight_layout()
plt.savefig("data/days_vs_risk.png")
plt.show()

# Plot 3 — Risk by request type
plt.figure(figsize=(6, 3))
sns.countplot(data=df, x="request_type", hue="high_risk")
plt.title("Risk by Request Type")
plt.tight_layout()
plt.savefig("data/risk_by_type.png")
plt.show()

print("\nEDA complete. Charts saved to data/")