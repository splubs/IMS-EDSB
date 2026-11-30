"""Small checks for the inference model used by the Gradio Space."""
from pathlib import Path
import json

import pandas as pd
from catboost import CatBoostClassifier

SPACE = Path(__file__).resolve().parents[1] / "space"
INFO = json.loads((SPACE / "model_info.json").read_text(encoding="utf-8"))


def example_customer():
    # A synthetic row, built from the saved input defaults.
    return {name: INFO["defaults"][name]["default"] for name in INFO["features"]}


def test_model_inputs_match_saved_schema():
    model = CatBoostClassifier()
    model.load_model(str(SPACE / "best_model.cbm"))
    assert model.feature_names_ == INFO["features"]


def test_probability_is_valid():
    # The saved model should return two complementary probabilities.
    model = CatBoostClassifier()
    model.load_model(str(SPACE / "best_model.cbm"))
    row = pd.DataFrame([example_customer()], columns=INFO["features"])
    probability = model.predict_proba(row)[0]
    assert len(probability) == 2
    assert 0 <= probability[1] <= 1
    assert abs(float(probability.sum()) - 1) < 1e-8


def test_city_is_not_a_model_input():
    assert "City" not in INFO["features"]


def test_no_target_leakage_in_inputs():
    # Direct targets and post-churn fields must stay outside the model.
    forbidden = {"Churn Label", "Churn Value", "Customer Status",
                 "Churn Score", "Churn Category", "Churn Reason", "Satisfaction Score"}
    assert not forbidden.intersection(INFO["features"])
