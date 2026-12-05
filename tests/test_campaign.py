"""Campaign tab: ranking, capacity and the expected-loss option."""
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


def test_top10_count():
    customers = pd.read_csv(SPACE / "demo_customers.csv", keep_default_na=False)
    result, count, population = score_customers(customers, 10, MODEL, INFO)
    assert population == len(customers)
    assert count == 10
    assert len(result) == 10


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


def test_cltv_switches_to_expected_loss():
    customers = pd.read_csv(SPACE / "demo_customers.csv", keep_default_na=False)
    result, _, _ = score_customers(customers, 20, MODEL, INFO)
    assert result["Expected loss (USD)"].is_monotonic_decreasing


def test_without_cltv_ranks_by_risk():
    customers = pd.read_csv(SPACE / "demo_customers.csv", keep_default_na=False).drop(columns="CLTV")
    result, _, _ = score_customers(customers, 20, MODEL, INFO)
    assert "Expected loss (USD)" not in result
    assert result["Estimated churn risk (%)"].is_monotonic_decreasing


def test_evidence_matches_the_ordering_used():
    _, by_risk = make_chart(10, "Churn risk")
    _, by_loss = make_chart(10, "Expected loss")
    assert by_risk["Ranking"] == "Churn risk" and by_loss["Ranking"] == "Expected loss"
    assert 0 <= by_loss["Churned CLTV reached"] <= 1
