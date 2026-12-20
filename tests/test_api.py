"""API layer tests with a stub predictor (no trained artifact needed)."""

import pandas as pd
from fastapi.testclient import TestClient

from churn_prediction import api


class StubPredictor:
    def predict(self, customers, threshold=0.5):
        return pd.DataFrame(
            [{"churn_probability": 0.9, "predicted_churn": 1, "risk_tier": "High"}] * len(customers)
        )


def test_health():
    assert TestClient(api.app).get("/health").json()["status"] == "healthy"


def test_predict_batch_capped(monkeypatch):
    monkeypatch.setattr(api, "_predictor", lambda: StubPredictor())
    client = TestClient(api.app)
    ok = client.post("/predict", json={"customers": [{"tenure": 1}]})
    assert ok.status_code == 200
    assert ok.json()["predictions"][0]["risk_tier"] == "High"
    too_many = client.post("/predict", json={"customers": [{}] * 101})
    assert too_many.status_code == 422
    bad_threshold = client.post("/predict", json={"customers": [{}], "threshold": 2})
    assert bad_threshold.status_code == 422
