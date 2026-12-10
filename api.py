from datetime import datetime
from pathlib import Path
import joblib
import pandas as pd
import shap
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="Explainable Loan Risk API")

bundle = joblib.load("model.joblib")
model = bundle["model"]
features = bundle["features"]
explainer = shap.TreeExplainer(model)
LOG_FILE = Path("prediction_logs.csv")


class LoanApplication(BaseModel):
    ApplicantIncome: int = 5000
    CoapplicantIncome: int = 1500
    LoanAmount: int = 150
    Loan_Amount_Term: int = 360
    Credit_History: int = 1
    Education_Graduate: int = 1
    Self_Employed: int = 0
    Property_Urban: int = 1


@app.post("/predict")
def predict_loan(data: LoanApplication):
    row = pd.DataFrame([data.model_dump()])[features]
    prob = float(model.predict_proba(row)[0][1])
    decision = "Approved" if prob >= 0.5 else "Rejected"

    # SHAP reason codes for class 1 (Approved)
    sv = explainer.shap_values(row)
    if isinstance(sv, list):
        class1_sv = sv[1][0]
    elif getattr(sv, "ndim", 2) == 3:
        class1_sv = sv[0, :, 1]
    else:
        class1_sv = sv[0]

    reasons = sorted(
        [
            {"feature": f, "impact": round(float(val), 4)}
            for f, val in zip(features, class1_sv)
        ],
        key=lambda x: abs(x["impact"]),
        reverse=True,
    )[:3]

    # Log prediction for drift monitoring
    log_row = row.copy()
    log_row["decision"] = decision
    log_row["approval_prob"] = round(prob, 4)
    log_row["timestamp"] = datetime.now().isoformat(timespec="seconds")
    log_row.to_csv(LOG_FILE, mode="a", header=not LOG_FILE.exists(), index=False)

    return {
        "decision": decision,
        "approval_probability": round(prob, 4),
        "top_reasons": reasons,
    }