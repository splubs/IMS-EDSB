"""Write the two small CSV files the Gradio campaign tab reads.

- space/campaign_metrics.csv: precision, recall and lift on the test set for 1-100% capacity
- space/demo_customers.csv: 100 test-set customers with new IDs, used as the example upload
"""
import numpy as np
import pandas as pd

from src.data import ROOT, load_core_population
from src.features import FEATURES
SEED = 42  # same seed as src.train_models

RESULTS = ROOT / "reports" / "results"
SPACE = ROOT / "space"


# The app sorts by churn risk, or by expected loss (P x CLTV) when the file has CLTV,
# so the holdout evidence is written for both orderings.
RANKINGS = {
    "Churn risk": lambda s: s["Churn_Prob"],
    "Expected loss": lambda s: s["Churn_Prob"] * s["CLTV"],
}


def capacity_metrics(scores):
    rows = []
    for ranking, key in RANKINGS.items():
        s = scores.loc[key(scores).sort_values(ascending=False, kind="stable").index]
        y = s["Actual_Churn"].to_numpy()
        lost_cltv = (s["Actual_Churn"] * s["CLTV"]).to_numpy()
        base = y.mean()
        for pct in range(1, 101):
            k = int(np.ceil(len(y) * pct / 100))
            precision = y[:k].mean()
            rows.append({"Ranking": ranking, "Capacity (%)": pct, "Contacts": k,
                         "Precision at K": precision, "Recall at K": y[:k].sum() / y.sum(),
                         "Lift at K": precision / base, "Random benchmark": base,
                         "Churned CLTV reached": lost_cltv[:k].sum() / lost_cltv.sum()})
    return pd.DataFrame(rows)


def demo_customers(scores, n=100):
    test_ids = scores["Customer ID"].sample(n, random_state=SEED)
    df = load_core_population().set_index("Customer ID").loc[test_ids].reset_index()
    demo = df[["City"] + FEATURES + ["CLTV"]].copy()
    demo.insert(0, "Customer ID", [f"DEMO-{i:04d}" for i in range(1, n + 1)])
    return demo


if __name__ == "__main__":
    scores = pd.read_csv(RESULTS / "holdout_scores.csv", keep_default_na=False)
    capacity_metrics(scores).to_csv(SPACE / "campaign_metrics.csv", index=False)
    demo_customers(scores).to_csv(SPACE / "demo_customers.csv", index=False)
    print("Wrote space/campaign_metrics.csv and space/demo_customers.csv")
