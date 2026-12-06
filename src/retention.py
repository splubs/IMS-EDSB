"""From churn probabilities to a contact list: expected loss, budget and segment actions.

Reads reports/results/holdout_scores.csv (written by src.train_models), so every number
here is computed on the 1,318 test customers the model never saw.
"""
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data import ROOT

matplotlib.use("Agg")
RESULTS = ROOT / "reports" / "results"

# Business assumptions. None of these is in the data; change them here and rerun.
CONTACT_COST = 30          # USD per contacted customer (agent time + small incentive)
BUDGET = 4_000             # USD for the 1,318 test customers, about 10% of them at $30
SAVE_RATES = [0.10, 0.20, 0.30]   # share of would-be churners kept after a contact
BASE_SAVE_RATE = 0.10
NEAR_CERTAIN = 0.80        # above this probability we halve the save rate in one scenario

# Sensitivity grid: does the contact list change when cost or save rate change?
GRID_COSTS = [10, 20, 30, 50]
GRID_SAVE_RATES = [0.10, 0.15, 0.20, 0.25, 0.30]

RISK_BINS = [0, 0.20, 0.50, 1.0]
RISK_LABELS = ["Low", "Medium", "High"]

ACTIONS = {
    ("High", "High"): "Call from a retention agent; offer a 1-2 year contract with a discount",
    ("High", "Low"): "Low-cost digital offer (SMS/e-mail) to move to a longer contract",
    ("Medium", "High"): "Proactive service check: tech support or security add-on at no cost",
    ("Medium", "Low"): "Automated e-mail campaign only if budget is left",
    ("Low", "High"): "No retention spend; loyalty or upsell programme",
    ("Low", "Low"): "No action",
}


def save_rate(prob, base, lower_if_near_certain=False):
    """Assumed chance that a contact keeps a would-be churner."""
    rate = np.full(len(prob), base, dtype=float)
    if lower_if_near_certain:
        rate[np.asarray(prob) >= NEAR_CERTAIN] = base / 2
    return rate


def add_priority(scores, base=BASE_SAVE_RATE, lower_if_near_certain=False):
    s = scores.copy()
    s["Expected_Loss"] = s["Churn_Prob"] * s["CLTV"]
    s["Save_Rate"] = save_rate(s["Churn_Prob"], base, lower_if_near_certain)
    s["Expected_Gain"] = s["Expected_Loss"] * s["Save_Rate"] - CONTACT_COST
    return s


def net_value_curve(scores, order_by):
    """Cumulative expected net value when contacting customers in `order_by` order."""
    s = scores.sort_values(order_by, ascending=False, kind="stable").reset_index(drop=True)
    return pd.DataFrame({
        "Contacts": np.arange(1, len(s) + 1),
        "Expected_Net_USD": s["Expected_Gain"].cumsum(),
        "Churned_CLTV_Reached": (s["Actual_Churn"] * s["CLTV"]).cumsum(),
    })


def best_k(curve, budget=BUDGET, cost=CONTACT_COST):
    """Contacts that maximise expected net value, with and without the budget cap."""
    unconstrained = int(curve["Expected_Net_USD"].idxmax()) + 1
    cap = min(int(budget // cost), len(curve))
    return unconstrained, min(unconstrained, cap)


def observed_value(top, base, lower_if_near_certain=False):
    """Net value on the test set if a share of the churners we reached is kept."""
    rate = save_rate(top["Churn_Prob"], base, lower_if_near_certain)
    return float((top["Actual_Churn"] * top["CLTV"] * rate).sum() - CONTACT_COST * len(top))


def compare_rankings(scores, k):
    """Same number of contacts, different ordering rules, judged on real test outcomes."""
    ibm = scores["Churn Score"] / 100
    orders = {
        "Model risk only": scores["Churn_Prob"],
        "Model expected loss (P x CLTV)": scores["Churn_Prob"] * scores["CLTV"],
        "Expected gain, lower save rate if P >= 0.8":
            add_priority(scores, lower_if_near_certain=True)["Expected_Gain"],
        "IBM Churn Score only": ibm,
        "IBM Churn Score x CLTV": ibm * scores["CLTV"],
    }
    churned_cltv = (scores["Actual_Churn"] * scores["CLTV"]).sum()
    rows = []
    for name, key in orders.items():
        top = scores.loc[key.sort_values(ascending=False, kind="stable").index[:k]]
        rows.append({
            "Ranking": name,
            "Contacts": k,
            "Churners_Reached": int(top["Actual_Churn"].sum()),
            "Churned_CLTV_Reached_USD": float((top["Actual_Churn"] * top["CLTV"]).sum()),
            "Share_of_Churned_CLTV": float((top["Actual_Churn"] * top["CLTV"]).sum() / churned_cltv),
            "Share_P_above_0.8": float((top["Churn_Prob"] >= NEAR_CERTAIN).mean()),
            "Observed_Net_USD_at_10pct_save": observed_value(top, BASE_SAVE_RATE),
            "Observed_Net_USD_lower_save_if_P>=0.8": observed_value(top, BASE_SAVE_RATE, True),
        })
    rows.append({
        "Ranking": "Random (expected)", "Contacts": k,
        "Churners_Reached": round(scores["Actual_Churn"].mean() * k),
        "Churned_CLTV_Reached_USD": float(churned_cltv * k / len(scores)),
        "Share_of_Churned_CLTV": k / len(scores),
    })
    return pd.DataFrame(rows)


def sensitivity_grid(scores, budget=BUDGET):
    """Contact cost x save rate: how many to contact, the expected value, and the list.

    The base list is the plan in run(): the top budget/$30 customers by P x CLTV.
    Share_same_as_base_list compares each cell's top list of that size with it.
    """
    base_k = int(budget // CONTACT_COST)
    expected_loss = scores["Churn_Prob"] * scores["CLTV"]
    base_ids = set(scores.loc[expected_loss.sort_values(ascending=False, kind="stable").index[:base_k],
                              "Customer ID"])
    rows = []
    for cost in GRID_COSTS:
        for rate in GRID_SAVE_RATES:
            gain = expected_loss * rate - cost
            order = gain.sort_values(ascending=False, kind="stable").index
            paid = min(int(budget // cost), len(scores))
            worth = int((gain > 0).sum())
            k = min(paid, worth)
            same = set(scores.loc[order[:base_k], "Customer ID"]) & base_ids
            rows.append({
                "Contact_cost_USD": cost, "Save_rate": rate,
                "Contacts_paid_by_budget": paid, "Worth_contacting": worth,
                "Contacts_planned": k,
                "Expected_Net_USD": float(gain.loc[order[:k]].sum()),
                "Churners_in_plan": int(scores.loc[order[:k], "Actual_Churn"].sum()),
                "Share_same_as_base_list": len(same) / base_k,
            })
    return pd.DataFrame(rows)


def segments(scores, contacted_ids):
    s = scores.copy()
    s["Risk"] = pd.cut(s["Churn_Prob"], RISK_BINS, labels=RISK_LABELS, include_lowest=True)
    s["Value"] = np.where(s["CLTV"] >= s["CLTV"].median(), "High", "Low")
    s["Contacted"] = s["Customer ID"].isin(contacted_ids)
    churners = s[s["Actual_Churn"].eq(1)]
    main_reason = churners.groupby(["Risk", "Value"], observed=True)["Churn Category"] \
        .agg(lambda c: c.value_counts().index[0] if len(c) else "")
    table = s.groupby(["Risk", "Value"], observed=True).agg(
        Customers=("Customer ID", "size"),
        Mean_Churn_Prob=("Churn_Prob", "mean"),
        Mean_CLTV=("CLTV", "mean"),
        Expected_Loss_USD=("Expected_Loss", "sum"),
        Month_to_Month=("Contract", lambda c: c.eq("Month-to-Month").mean()),
        Fiber=("Internet Type", lambda c: c.eq("Fiber Optic").mean()),
        Median_Tenure=("Tenure in Months", "median"),
        Observed_Churn=("Actual_Churn", "mean"),
        Contacted_in_Plan=("Contacted", "sum"),
    )
    table["Main_Reason_Among_Leavers"] = main_reason
    table["Action"] = [ACTIONS[idx] for idx in table.index]
    return table.reset_index().sort_values(["Risk", "Value"], ascending=False)


def plot_budget(curves, budget_k):
    fig, ax = plt.subplots(figsize=(7, 4))
    for label, curve in curves.items():
        ax.plot(curve["Contacts"], curve["Expected_Net_USD"] / 1000, label=label)
    ax.axvline(budget_k, linestyle="--", color="grey")
    ax.text(budget_k + 10, ax.get_ylim()[0] * 0.9 if ax.get_ylim()[0] < 0 else 1,
            f"budget: {budget_k} contacts", fontsize=8, color="grey")
    ax.axhline(0, color="black", linewidth=0.6)
    ax.set(xlabel="Customers contacted (ordered by expected loss)",
           ylabel="Expected net value (USD thousands)",
           title="Where extra contacts stop paying off")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS / "budget_curve.png", dpi=160)
    plt.close(fig)


def run():
    scores = pd.read_csv(RESULTS / "holdout_scores.csv", keep_default_na=False)
    scores["Churn Category"] = scores["Churn Category"].replace("", np.nan)
    budget_k = int(BUDGET // CONTACT_COST)

    scenarios, curves = [], {}
    for rate in SAVE_RATES:
        for lower in (False, True):
            s = add_priority(scores, rate, lower)
            curve = net_value_curve(s, "Expected_Gain")
            k_free, k_budget = best_k(curve)
            label = f"save rate {rate:.0%}" + (", halved if P >= 0.8" if lower else "")
            if not lower:
                curves[label] = curve
            scenarios.append({
                "Scenario": label,
                "Break_even_P_x_CLTV_USD": CONTACT_COST / rate,
                "Best_k_no_budget": k_free,
                "Net_at_best_k_USD": float(curve.loc[k_free - 1, "Expected_Net_USD"]),
                "k_within_budget": k_budget,
                "Net_within_budget_USD": float(curve.loc[k_budget - 1, "Expected_Net_USD"]),
            })
    scenarios = pd.DataFrame(scenarios)
    scenarios.to_csv(RESULTS / "retention_scenarios.csv", index=False)
    plot_budget(curves, budget_k)

    ranking = compare_rankings(scores, budget_k)
    ranking.to_csv(RESULTS / "ranking_comparison.csv", index=False)

    grid = sensitivity_grid(scores)
    grid.to_csv(RESULTS / "sensitivity_grid.csv", index=False)

    plan = add_priority(scores).sort_values("Expected_Gain", ascending=False).head(budget_k)
    plan.to_csv(RESULTS / "contact_list.csv", index=False)
    table = segments(add_priority(scores), set(plan["Customer ID"]))
    table.to_csv(RESULTS / "segment_actions.csv", index=False)

    pd.set_option("display.width", 200)
    print(scenarios.round(0).to_string(index=False))
    print(ranking.round(3).to_string(index=False))
    print(table.drop(columns="Action").round(2).to_string(index=False))
    print(grid.round(2).to_string(index=False))
    return scenarios, ranking, table, grid


if __name__ == "__main__":
    run()
