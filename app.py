import json
import urllib.request
from pathlib import Path
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Explainable Loan Risk Dashboard", layout="wide")
st.title("Explainable Loan Risk & SHAP Dashboard")

col1, col2 = st.columns(2)
with col1:
    app_income = st.number_input("Applicant Income", 1000, 30000, 5000, step=500)
    co_income = st.number_input("Coapplicant Income", 0, 15000, 1500, step=500)
    loan_amt = st.number_input("Loan Amount (in thousands)", 20, 700, 150, step=10)
    loan_term = st.selectbox("Loan Term (Months)", [180, 240, 360], index=2)

with col2:
    credit = st.selectbox("Credit History (1 = Good, 0 = Bad)", [1, 0], index=0)
    grad = st.selectbox("Graduate? (1 = Yes, 0 = No)", [1, 0], index=0)
    self_emp = st.selectbox("Self Employed? (1 = Yes, 0 = No)", [0, 1], index=0)
    urban = st.selectbox("Urban Property? (1 = Yes, 0 = No)", [1, 0], index=0)

if st.button("Predict & Explain", type="primary"):
    payload = {
        "ApplicantIncome": app_income,
        "CoapplicantIncome": co_income,
        "LoanAmount": loan_amt,
        "Loan_Amount_Term": loan_term,
        "Credit_History": credit,
        "Education_Graduate": grad,
        "Self_Employed": self_emp,
        "Property_Urban": urban,
    }
    req = urllib.request.Request(
        "http://127.0.0.1:8000/predict",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req) as resp:
        result = json.loads(resp.read().decode("utf-8"))

    if result["decision"] == "Approved":
        st.success(f"Decision: APPROVED (Probability: {result['approval_probability']*100:.1f}%)")
    else:
        st.error(f"Decision: REJECTED (Probability: {result['approval_probability']*100:.1f}%)")

    st.subheader("Top SHAP Reasons (Impact on Approval)")
    reasons_df = pd.DataFrame(result["top_reasons"]).set_index("feature")
    st.bar_chart(reasons_df["impact"])

log_path = Path("prediction_logs.csv")
if log_path.exists():
    st.subheader("Recent Prediction Logs (Drift & Audit Trail)")
    st.dataframe(pd.read_csv(log_path).tail(5), use_container_width=True)