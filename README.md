# Explainable Loan Risk API & SHAP Dashboard

A production-style credit risk scoring service built with **FastAPI, Scikit-learn, SHAP (Explainable AI), Streamlit, and Docker**.

## Features
- **ML Model (`train_loan_model.py`)**: Random Forest Classifier trained on loan applicant features (**Accuracy: 0.9310 | ROC-AUC: 0.9772**).
- **REST API (`api.py`)**: FastAPI `/predict` endpoint returning approval decision, probability, and **top 3 SHAP reason codes**, while logging inputs to `prediction_logs.csv` for drift monitoring.
- **Interactive UI (`app.py`)**: Streamlit dashboard with live sliders, SHAP feature-impact bar chart, and recent audit logs.
- **Containerized**: Ready to run via `Dockerfile`.

## Quick Start
```powershell
pip install -r requirements.txt
python train_loan_model.py
python -m uvicorn api:app --reload
# In a second terminal:
python -m streamlit run app.py