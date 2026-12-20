"""Regression tests for code-review fixes (2026-12-20)."""
import numpy as np
import pandas as pd
import pytest


class _StubPipeline:
    classes_ = np.array([1, 0])  # positive class first: old [:, 1] inverted this

    def predict_proba(self, df):
        return np.tile([0.9, 0.1], (len(df), 1))


def _row():
    from churn_prediction.predict import REQUIRED_FEATURES
    row = {c: "Yes" for c in REQUIRED_FEATURES}
    row.update({"SeniorCitizen": 0, "tenure": 12, "MonthlyCharges": 50.0, "TotalCharges": 600.0})
    return row


def _predictor():
    from churn_prediction.predict import ChurnPredictor
    p = ChurnPredictor.__new__(ChurnPredictor)
    from churn_prediction.config import get_config
    p.config = get_config()
    p.pipeline = _StubPipeline()
    return p


def test_positive_class_column_resolved_by_label():
    out = _predictor().predict(_row())
    assert out.iloc[0]["churn_probability"] == pytest.approx(0.9)


def test_threshold_out_of_range_rejected():
    with pytest.raises(ValueError):
        _predictor().predict(_row(), threshold=1.5)


def test_negative_tenure_rejected():
    row = _row(); row["tenure"] = -1
    with pytest.raises(ValueError):
        _predictor().predict(row)


def test_empty_input_rejected():
    with pytest.raises(ValueError):
        _predictor().predict(pd.DataFrame())
