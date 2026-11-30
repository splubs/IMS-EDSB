"""Compare churn classifiers and evaluate the selected model on a reserved holdout."""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from catboost import CatBoostClassifier
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, roc_auc_score, brier_score_loss,
    precision_recall_curve, roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data import ROOT, load_core_population
from src.features import NUMERIC, CATEGORICAL, make_xy

import keras

SEED = 42
RESULTS = ROOT / "reports" / "results"
MODELS = ROOT / "models"


def evaluate(y, prob, fraction=0.10):
    """ Evaluate both probability quality and the top contact group"""
    y = np.asarray(y, dtype=int)
    prob = np.asarray(prob, dtype=float).reshape(-1)
    n = max(1, int(np.ceil(len(y) * fraction)))
    top = np.argsort(-prob, kind="stable")[:n]
    hit_rate = y[top].mean()
    return {
        "PR_AUC": average_precision_score(y, prob),
        "ROC_AUC": roc_auc_score(y, prob),
        "Brier": brier_score_loss(y, prob),
        "Precision_at_10pct": hit_rate,
        "Recall_at_10pct": y[top].sum() / y.sum(),
        "Lift_at_10pct": hit_rate / y.mean(),
        "Contacted": n,
        "Churned_in_top10": int(y[top].sum()),
    }


def build_preprocess():
    """Fit imputations and encoding only on the training data"""
    return ColumnTransformer([
        ("numeric", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]), NUMERIC),
        ("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), CATEGORICAL),
    ])


def prepare_catboost(X, medians):
    """CatBoost reads text categories directly"""
    X = X.copy()
    X[CATEGORICAL] = X[CATEGORICAL].fillna("Missing").astype(str)
    for col in NUMERIC:
        X[col] = pd.to_numeric(X[col], errors="coerce").fillna(medians[col])
    return X


def build_keras(n_features):
    """ Small dense network suited to a limited tabular dataset """
    model = keras.Sequential([
        keras.layers.Input(shape=(n_features,)),
        keras.layers.Dense(32, activation="relu"),
        keras.layers.Dropout(0.20),
        keras.layers.Dense(16, activation="relu"),
        keras.layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.001),
                  loss="binary_crossentropy")
    return model


def fit_keras(X_train, y_train, X_val, seed=SEED):
    """ Early stopping uses part of training, not the external validation set """
    keras.utils.set_random_seed(seed)
    model = build_keras(X_train.shape[1])
    history = model.fit(
        np.asarray(X_train, dtype="float32"), np.asarray(y_train, dtype="float32"),
        validation_split=0.20, epochs=55, batch_size=64, verbose=0,
        callbacks=[keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=7, restore_best_weights=True
        )],
    )
    prob = model.predict(np.asarray(X_val, dtype="float32"), verbose=0).ravel()
    return model, prob, history.history


def run():
    """ Customer-level 60/20/20 split; test stays unused until model selection """
    RESULTS.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    df = load_core_population()
    X, y = make_xy(df)
    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=SEED
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_dev, y_dev, test_size=0.25, stratify=y_dev, random_state=SEED
    )

    # Shared preprocessing makes logistic, forest and Keras comparable
    prep = build_preprocess()
    prep.fit(X_train)
    train_ready = prep.transform(X_train)
    val_ready = prep.transform(X_val)

    print("Starting model comparison", flush=True)
    candidates = {}
    candidate_results = []

    # Baseline: logistic regression with two regularization strengths
    for c in [0.3, 1.0]:
        model = LogisticRegression(C=c, max_iter=1500, random_state=SEED)
        model.fit(train_ready, y_train)
        name = f"LogisticRegression_C{c}"
        prob = model.predict_proba(val_ready)[:, 1]
        candidates[name] = ("sklearn", model, prob)

    print("Logistic regression complete", flush=True)
    # Nonlinear baseline: forest with two leaf-size settings
    for leaf in [3, 8]:
        model = RandomForestClassifier(
            n_estimators=180, min_samples_leaf=leaf, max_features="sqrt",
            random_state=SEED, n_jobs=-1
        )
        model.fit(train_ready, y_train)
        name = f"RandomForest_leaf{leaf}"
        prob = model.predict_proba(val_ready)[:, 1]
        candidates[name] = ("sklearn", model, prob)

    print("Random forest complete", flush=True)
    # CatBoost handles text categories without one-hot encoding
    train_medians = X_train[NUMERIC].median()
    train_cat = prepare_catboost(X_train, train_medians)
    val_cat = prepare_catboost(X_val, train_medians)
    for depth in [4, 6]:
        model = CatBoostClassifier(
            iterations=350, depth=depth, learning_rate=0.04,
            loss_function="Logloss", verbose=False,
            random_seed=SEED, thread_count=2, allow_writing_files=False,
        )
        model.fit(train_cat, y_train, cat_features=CATEGORICAL)
        name = f"CatBoost_depth{depth}"
        prob = model.predict_proba(val_cat)[:, 1]
        candidates[name] = ("catboost", model, prob)

    print("CatBoost complete", flush=True)
    # Keras uses the same encoded features as the scikit-learn baselines
    neural, neural_prob, history = fit_keras(train_ready, y_train, val_ready)
    candidates["NeuralNetwork_Keras"] = ("keras", neural, neural_prob)
    pd.DataFrame(history).to_csv(RESULTS / "keras_training.csv", index_label="Epoch")
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(history["loss"], label="Train loss")
    ax.plot(history["val_loss"], label="Validation loss")
    ax.set(xlabel="Epoch", ylabel="Binary cross-entropy", title="Neural Network training")
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "keras_learning_curve.png", dpi=160)
    plt.close(fig)

    print("Keras complete", flush=True)
    # Select by validation PR-AUC; top-10% precision breaks close ties
    for name, (_, _, prob) in candidates.items():
        scores = evaluate(y_val, prob)
        candidate_results.append({"Model": name, **scores})
    comparison = pd.DataFrame(candidate_results).sort_values(
        ["PR_AUC", "Precision_at_10pct"], ascending=False
    )
    comparison.to_csv(RESULTS / "validation_models.csv", index=False)
    winner = comparison.iloc[0]["Model"]
    family = candidates[winner][0]
    print("Validation ranking:\n", comparison.to_string(index=False, float_format=lambda a: f"{a:.4f}"))
    print("\nSelected model:", winner)

    # Refit only the selected architecture on the full development sample
    if family == "sklearn":
        final_preprocess = build_preprocess()
        X_dev_ready = final_preprocess.fit_transform(X_dev)
        X_test_ready = final_preprocess.transform(X_test)
        if winner.startswith("LogisticRegression"):
            c = float(winner.split("_C")[-1])
            final_model = LogisticRegression(C=c, max_iter=1500, random_state=SEED)
        else:
            leaf = int(winner.split("leaf")[-1])
            final_model = RandomForestClassifier(
                n_estimators=180, min_samples_leaf=leaf, max_features="sqrt",
                random_state=SEED, n_jobs=-1
            )
        final_model.fit(X_dev_ready, y_dev)
        probability = final_model.predict_proba(X_test_ready)[:, 1]
        joblib.dump({"preprocess": final_preprocess, "model": final_model}, MODELS / "best_model.joblib")
    elif family == "catboost":
        depth = int(winner.split("depth")[-1])
        final_model = CatBoostClassifier(
            iterations=350, depth=depth, learning_rate=0.04,
            loss_function="Logloss", verbose=False,
            random_seed=SEED, thread_count=2, allow_writing_files=False,
        )
        dev_medians = X_dev[NUMERIC].median()
        final_model.fit(prepare_catboost(X_dev, dev_medians), y_dev, cat_features=CATEGORICAL)
        probability = final_model.predict_proba(prepare_catboost(X_test, dev_medians))[:, 1]
        final_model.save_model(str(MODELS / "best_model.cbm"))
        importance = pd.DataFrame({
            "Feature": X.columns, "Importance": final_model.get_feature_importance()
        }).sort_values("Importance", ascending=False)
        importance.to_csv(RESULTS / "feature_importance.csv", index=False)
    else:
        final_preprocess = build_preprocess()
        X_dev_ready = final_preprocess.fit_transform(X_dev)
        X_test_ready = final_preprocess.transform(X_test)
        final_model, probability, _ = fit_keras(X_dev_ready, y_dev, X_test_ready)
        final_model.save(MODELS / "best_model.keras")
        joblib.dump(final_preprocess, MODELS / "best_preprocess.joblib")

    # This is the only evaluation of the final holdout
    final_scores = evaluate(y_test, probability)
    holdout = pd.DataFrame([{"Model": winner, **final_scores}])
    holdout.to_csv(RESULTS / "holdout_selected_model.csv", index=False)
    print("\nReserved holdout:\n", holdout.to_string(index=False, float_format=lambda a: f"{a:.4f}"))

    # Keep reproducible customer-level scores for the retention simulation
    scored = df.loc[X_test.index, ["Customer ID", "Monthly Charge", "Contract", "Internet Type"]].copy()
    scored["Actual_Churn"] = y_test
    scored["Churn_Risk"] = probability
    scored = scored.sort_values("Churn_Risk", ascending=False)
    scored.to_csv(RESULTS / "holdout_scores.csv", index=False)

    # Business scenarios make the assumptions visible, not causal claims
    top = scored.head(int(np.ceil(0.10 * len(scored))))
    scenarios = []
    for save_rate in [0.05, 0.10, 0.20]:
        # Assumptions: three extra months, 40% gross margin, $5 contact cost
        margin = 0.40
        months = 3
        contact_cost = 5
        gross = (top["Churn_Risk"] * save_rate * top["Monthly Charge"] * months * margin).sum()
        net = gross - len(top) * contact_cost
        scenarios.append({"Assumed_Save_Rate": save_rate, "Customers_Contacted": len(top),
                          "Expected_Gross_Value_USD": gross, "Contact_Cost_USD": len(top) * contact_cost,
                          "Scenario_Net_Value_USD": net})
    pd.DataFrame(scenarios).to_csv(RESULTS / "retention_scenarios.csv", index=False)

    # Two compact plots for the final presentation
    fpr, tpr, _ = roc_curve(y_test, probability)
    precision, recall, _ = precision_recall_curve(y_test, probability)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(fpr, tpr, label=f"ROC-AUC = {final_scores['ROC_AUC']:.3f}")
    axes[0].plot([0, 1], [0, 1], "--", alpha=0.5)
    axes[0].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curve")
    axes[0].legend()
    axes[1].plot(recall, precision, label=f"PR-AUC = {final_scores['PR_AUC']:.3f}")
    axes[1].axhline(y_test.mean(), linestyle="--", alpha=0.5)
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Precision-recall curve")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "holdout_curves.png", dpi=160)
    plt.close(fig)

    # Record the setup and the selected model for reproducibility
    import keras
    metadata = {
        "selected_model": winner, "keras_backend": keras.backend.backend(),
        "train_rows": len(X_train), "validation_rows": len(X_val),
        "test_rows": len(X_test), "seed": SEED, "features": list(X.columns),
        "snapshot_limitation": "Retrospective Q3 classification only; no temporal validation",
    }
    (RESULTS / "run_info.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return winner, comparison, holdout


if __name__ == "__main__":
    run()
