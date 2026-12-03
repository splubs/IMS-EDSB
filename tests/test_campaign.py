"""Minimal checks for the campaign ranking and contact capacity."""
import json
from pathlib import Path
import sys

import pandas as pd
from catboost import CatBoostClassifier

SPACE = Path(__file__).resolve().parents[1] / "space"
sys.path.insert(0, str(SPACE))
from campaign import score_customers, make_chart

INFO = json.loads((SPACE / "model_info.json").read_text(encoding="utf-8"))
MODEL = CatBoostClassifier()
MODEL.load_model(str(SPACE / "best_model.cbm"))


def test_top10_count_and_order():
    customers = pd.read_csv(SPACE / "demo_customers.csv", keep_default_na=False)
    result, count, population = score_customers(customers, 10, MODEL, INFO)
    assert population == len(customers)
    assert count == 10
    assert len(result) == 10
    assert result["Estimated churn risk (%)"].is_monotonic_decreasing


def test_churned_customers_are_rejected():
    customers = pd.read_csv(SPACE / "demo_customers.csv", keep_default_na=False)
    customers["Customer Status"] = "Stayed"
    customers.loc[0, "Customer Status"] = "Churned"
    try:
        score_customers(customers, 10, MODEL, INFO)
        assert False, "The function must reject an ineligible customer."
    except ValueError as error:
        assert "active" in str(error)


def test_chart_and_holdout_metrics():
    figure, measured = make_chart(10)
    assert len(figure.data) == 3
    assert 0 <= measured["Precision at K"] <= 1
    assert measured["Lift at K"] >= 0
