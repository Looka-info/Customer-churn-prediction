"""FastAPI serving layer for churn prediction.

Run: uvicorn churn_prediction.api:app --port 8000
Requires the trained artifact from `python train.py`; /health works without it,
/predict returns 503 until the model exists. No fake predictions.
"""

from functools import lru_cache
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from churn_prediction.predict import ChurnPredictor

app = FastAPI(title="Customer Churn Prediction API", version="1.0.0")


class PredictRequest(BaseModel):
    customers: list[dict[str, Any]] = Field(..., min_length=1, max_length=100)
    threshold: float = Field(default=0.5, ge=0.0, le=1.0)


@lru_cache(maxsize=1)
def _predictor() -> ChurnPredictor:
    return ChurnPredictor()


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "healthy", "service": "Customer Churn Prediction"}


@app.post("/predict")
def predict(request: PredictRequest) -> dict[str, Any]:
    try:
        predictor = _predictor()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    try:
        result = predictor.predict(request.customers, threshold=request.threshold)
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"predictions": result.to_dict(orient="records")}
