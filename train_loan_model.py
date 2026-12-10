import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split

rng = np.random.default_rng(42)
n = 5000

df = pd.DataFrame({
    "ApplicantIncome": rng.integers(1500, 15000, size=n),
    "CoapplicantIncome": rng.integers(0, 6000, size=n),
    "LoanAmount": rng.integers(50, 500, size=n),
    "Loan_Amount_Term": rng.choice([180, 240, 360], size=n, p=[0.1, 0.1, 0.8]),
    "Credit_History": rng.choice([1, 0], size=n, p=[0.82, 0.18]),
    "Education_Graduate": rng.choice([1, 0], size=n, p=[0.75, 0.25]),
    "Self_Employed": rng.choice([0, 1], size=n, p=[0.85, 0.15]),
    "Property_Urban": rng.choice([1, 0], size=n, p=[0.4, 0.6]),
})

# Realistic loan approval rule + some noise
score = (
    (df["Credit_History"] * 2.5)
    + ((df["ApplicantIncome"] + df["CoapplicantIncome"]) / 5000.0)
    - (df["LoanAmount"] / 250.0)
    + (df["Education_Graduate"] * 0.3)
    + rng.normal(0, 0.45, size=n)
)
df["Loan_Status"] = (score > 2.4).astype(int)

X = df.drop(columns=["Loan_Status"])
y = df["Loan_Status"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

model = RandomForestClassifier(n_estimators=120, max_depth=10, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)

preds = model.predict(X_test)
probs = model.predict_proba(X_test)[:, 1]
print(f"Accuracy: {accuracy_score(y_test, preds):.4f} | ROC-AUC: {roc_auc_score(y_test, probs):.4f}")

joblib.dump({"model": model, "features": list(X.columns)}, "model.joblib")
print("Saved model.joblib successfully!")