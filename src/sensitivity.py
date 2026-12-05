"""Add excluded column groups back one at a time and see what validation PR-AUC does.

Uses the training/validation split only; the test set stays untouched.
"""
import pandas as pd

from src.data import ROOT, load_core_population
from src.features import CATEGORICAL, CATEGORICAL_EXTRAS, VARIANTS, make_xy
from src.train_models import evaluate, fit_predict, split

MODEL = "CatBoost_depth4"


def run():
    df = load_core_population()
    rows = []
    for label, extra in {"Selected 24 features": [], **VARIANTS}.items():
        X, y = make_xy(df, extra)
        X_train, X_val, _, y_train, y_val, *_ = split(X, y)
        categorical = CATEGORICAL + [c for c in extra if c in CATEGORICAL_EXTRAS]
        _, prob, _ = fit_predict(MODEL, X_train, y_train, X_val, categorical)
        rows.append({"Variant": label, "Added": ", ".join(extra), **evaluate(y_val, prob)})
        print(label, round(rows[-1]["PR_AUC"], 4), flush=True)
    out = pd.DataFrame(rows)[["Variant", "Added", "PR_AUC", "ROC_AUC", "Brier", "Precision_at_10pct"]]
    out.to_csv(ROOT / "reports" / "results" / "sensitivity.csv", index=False)
    return out


if __name__ == "__main__":
    print(run().round(4).to_string(index=False))
