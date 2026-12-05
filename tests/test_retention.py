"""Budget and expected-loss logic on a tiny hand-made portfolio."""
import pandas as pd

from src import retention


def portfolio():
    return pd.DataFrame({
        "Customer ID": ["a", "b", "c", "d"],
        "Churn_Prob": [0.9, 0.6, 0.3, 0.05],
        "CLTV": [1000, 6000, 5000, 4000],
        "Actual_Churn": [1, 1, 0, 0],
        "Churn Score": [95, 70, 40, 10],
    })


def test_expected_loss_can_beat_pure_risk():
    s = retention.add_priority(portfolio())
    assert s.sort_values("Expected_Loss", ascending=False)["Customer ID"].iloc[0] == "b"


def test_best_k_respects_budget():
    s = retention.add_priority(portfolio(), base=0.5)
    curve = retention.net_value_curve(s, "Expected_Gain")
    free, capped = retention.best_k(curve, budget=60, cost=30)
    assert capped <= 2
    assert capped <= free


def test_lower_save_rate_for_near_certain():
    rates = retention.save_rate(pd.Series([0.9, 0.5]), 0.1, lower_if_near_certain=True)
    assert list(rates) == [0.05, 0.1]


def test_grid_cost_and_rate_do_not_reorder_the_list():
    # with one save rate for everyone, cost and rate change how many we call, not who
    grid = retention.sensitivity_grid(portfolio(), budget=60)
    assert (grid["Share_same_as_base_list"] == 1).all()
    assert (grid["Contacts_planned"] <= grid["Contacts_paid_by_budget"]).all()
    assert (grid["Contacts_planned"] <= grid["Worth_contacting"]).all()
