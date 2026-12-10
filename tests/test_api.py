from fastapi.testclient import TestClient
import api


def test_predict_valid_response(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "LOG_FILE", tmp_path / "test_logs.csv")
    client = TestClient(api.app)

    payload = {
        "ApplicantIncome": 6500,
        "CoapplicantIncome": 2000,
        "LoanAmount": 120,
        "Loan_Amount_Term": 360,
        "Credit_History": 1,
        "Education_Graduate": 1,
        "Self_Employed": 0,
        "Property_Urban": 1,
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200

    body = response.json()
    assert body["decision"] in ("Approved", "Rejected")
    assert 0.0 <= body["approval_probability"] <= 1.0
    assert len(body["top_reasons"]) == 3


def test_shap_reason_codes_format(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "LOG_FILE", tmp_path / "test_logs.csv")
    client = TestClient(api.app)

    response = client.post("/predict", json={})
    assert response.status_code == 200

    reasons = response.json()["top_reasons"]
    for item in reasons:
        assert "feature" in item and item["feature"] in api.features
        assert "impact" in item and isinstance(item["impact"], float)


def test_credit_history_impact(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "LOG_FILE", tmp_path / "test_logs.csv")
    client = TestClient(api.app)

    good = client.post("/predict", json={"Credit_History": 1}).json()
    bad = client.post("/predict", json={"Credit_History": 0}).json()
    assert good["approval_probability"] > bad["approval_probability"]


def test_prediction_audit_logging(tmp_path, monkeypatch):
    log_path = tmp_path / "test_logs.csv"
    monkeypatch.setattr(api, "LOG_FILE", log_path)
    client = TestClient(api.app)

    client.post("/predict", json={"ApplicantIncome": 5000})
    assert log_path.exists()
    lines = log_path.read_text().strip().splitlines()
    assert len(lines) == 2  # header + 1 prediction row