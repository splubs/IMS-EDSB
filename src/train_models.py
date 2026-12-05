"""Compare churn classifiers, pick one on validation PR-AUC, score the reserved test set once."""
from pathlib import Path
import json

import joblib
import keras
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, roc_auc_score, brier_score_loss,
    precision_recall_curve, roc_curve,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data import ROOT, load_core_population
from src.features import NUMERIC, CATEGORICAL, make_xy

matplotlib.use("Agg")
SEED = 42
RESULTS = ROOT / "reports" / "results"
MODELS = ROOT / "models"

# name -> (family, hyperparameters). Two settings per family, kept small on purpose.
CANDIDATES = {
    "LogisticRegression_C0.3": ("logistic", {"C": 0.3}),
    "LogisticRegression_C1.0": ("logistic", {"C": 1.0}),
    "RandomForest_leaf3": ("forest", {"min_samples_leaf": 3}),
    "RandomForest_leaf8": ("forest", {"min_samples_leaf": 8}),
    "CatBoost_depth4": ("catboost", {"depth": 4}),
    "CatBoost_depth6": ("catboost", {"depth": 6}),
    "NeuralNetwork_Keras": ("keras", {}),
}


def evaluate(y, prob, fraction=0.10):
    """Probability quality plus what happens if we only contact the top `fraction`."""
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


def split(X, y):
    """60/20/20 stratified split at customer level (one row = one customer)."""
    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=SEED)
    X_train, X_val, y_train, y_val = train_test_split(
        X_dev, y_dev, test_size=0.25, stratify=y_dev, random_state=SEED)
    return X_train, X_val, X_test, y_train, y_val, y_test, X_dev, y_dev


def build_preprocess(numeric=NUMERIC, categorical=CATEGORICAL):
    return ColumnTransformer([
        ("numeric", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]), numeric),
        ("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), categorical),
    ])


def prepare_catboost(X, medians, categorical=CATEGORICAL):
    X = X.copy()
    X[categorical] = X[categorical].fillna("Missing").astype(str)
    for col in X.columns.difference(categorical):
        X[col] = pd.to_numeric(X[col], errors="coerce").fillna(medians[col])
    return X


def build_keras(n_features):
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


def fit_keras(X_fit, y_fit, X_new, seed=SEED):
    # early stopping looks at 20% of the fitting rows, never at the validation/test set
    keras.utils.set_random_seed(seed)
    model = build_keras(X_fit.shape[1])
    history = model.fit(
        np.asarray(X_fit, dtype="float32"), np.asarray(y_fit, dtype="float32"),
        validation_split=0.20, epochs=55, batch_size=64, verbose=0,
        callbacks=[keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=7, restore_best_weights=True)],
    )
    prob = model.predict(np.asarray(X_new, dtype="float32"), verbose=0).ravel()
    return model, prob, history.history


def fit_predict(name, X_fit, y_fit, X_new, categorical=CATEGORICAL):
    """Fit candidate `name` on X_fit and return (fitted objects, P(churn) for X_new, history)."""
    family, params = CANDIDATES[name]
    numeric = [c for c in X_fit.columns if c not in categorical]
    if family == "catboost":
        medians = X_fit[numeric].median()
        model = CatBoostClassifier(
            iterations=350, learning_rate=0.04, loss_function="Logloss", verbose=False,
            random_seed=SEED, thread_count=2, allow_writing_files=False, **params)
        model.fit(prepare_catboost(X_fit, medians, categorical), y_fit, cat_features=categorical)
        prob = model.predict_proba(prepare_catboost(X_new, medians, categorical))[:, 1]
        return model, prob, None

    prep = build_preprocess(numeric, categorical)
    A = prep.fit_transform(X_fit)
    B = prep.transform(X_new)
    if family == "keras":
        model, prob, history = fit_keras(A, y_fit, B)
        return (prep, model), prob, history
    if family == "logistic":
        model = LogisticRegression(max_iter=1500, random_state=SEED, **params)
    else:
        model = RandomForestClassifier(n_estimators=180, max_features="sqrt",
                                       random_state=SEED, n_jobs=-1, **params)
    model.fit(A, y_fit)
    return (prep, model), model.predict_proba(B)[:, 1], None


def fit_calibrator(name, X_dev, y_dev, folds=5):
    """Isotonic calibration fitted on out-of-fold predictions of the development set."""
    oof = np.zeros(len(y_dev))
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=SEED)
    for fit_idx, new_idx in cv.split(X_dev, y_dev):
        _, oof[new_idx], _ = fit_predict(name, X_dev.iloc[fit_idx], y_dev.iloc[fit_idx],
                                         X_dev.iloc[new_idx])
    return IsotonicRegression(out_of_bounds="clip").fit(oof, y_dev), oof


def save_model(winner, fitted, X):
    family = CANDIDATES[winner][0]
    if family == "catboost":
        fitted.save_model(str(MODELS / "best_model.cbm"))
        pd.DataFrame({"Feature": X.columns, "Importance": fitted.get_feature_importance()}) \
            .sort_values("Importance", ascending=False) \
            .to_csv(RESULTS / "feature_importance.csv", index=False)
    elif family == "keras":
        fitted[1].save(MODELS / "best_model.keras")
        joblib.dump(fitted[0], MODELS / "best_preprocess.joblib")
    else:
        joblib.dump({"preprocess": fitted[0], "model": fitted[1]}, MODELS / "best_model.joblib")


def plot_keras(history):
    pd.DataFrame(history).to_csv(RESULTS / "keras_training.csv", index_label="Epoch")
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(history["loss"], label="Train loss")
    ax.plot(history["val_loss"], label="Early-stopping loss")
    ax.set(xlabel="Epoch", ylabel="Binary cross-entropy", title="Keras training")
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "keras_learning_curve.png", dpi=160)
    plt.close(fig)


def plot_comparison(comparison):
    # message in the title, one colour, values on the bars, no gridlines
    data = comparison.sort_values("PR_AUC")
    fig, ax = plt.subplots(figsize=(7, 4))
    colors = ["#126574" if i == len(data) - 1 else "#A8B3BB" for i in range(len(data))]
    ax.barh(data["Model"], data["PR_AUC"], color=colors)
    for i, v in enumerate(data["PR_AUC"]):
        ax.text(v + 0.005, i, f"{v:.3f}", va="center", fontsize=9)
    ax.set(xlim=(0.7, 0.92), xlabel="Validation PR-AUC",
           title=f"{data['Model'].iloc[-1]} ranks churners best on validation")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(RESULTS / "model_comparison.png", dpi=160)
    plt.close(fig)


def plot_holdout(y_test, curves):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for label, prob in curves.items():
        fpr, tpr, _ = roc_curve(y_test, prob)
        precision, recall, _ = precision_recall_curve(y_test, prob)
        axes[0].plot(fpr, tpr, label=f"{label} (AUC {roc_auc_score(y_test, prob):.3f})")
        axes[1].plot(recall, precision, label=f"{label} (AP {average_precision_score(y_test, prob):.3f})")
    axes[0].plot([0, 1], [0, 1], "--", color="grey", alpha=0.5)
    axes[0].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC, test set")
    axes[1].axhline(np.mean(y_test), linestyle="--", color="grey", alpha=0.5)
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Precision-recall, test set")
    for ax in axes:
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS / "holdout_curves.png", dpi=160)
    plt.close(fig)


def plot_calibration(y_test, curves):
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], "--", color="grey", alpha=0.6)
    for label, prob in curves.items():
        observed, predicted = calibration_curve(y_test, prob, n_bins=10, strategy="quantile")
        ax.plot(predicted, observed, marker="o", label=label)
    ax.set(xlabel="Predicted churn probability", ylabel="Observed churn rate",
           title="Calibration on the test set")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS / "calibration_curve.png", dpi=160)
    plt.close(fig)


def run():
    RESULTS.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    df = load_core_population()
    X, y = make_xy(df)
    X_train, X_val, X_test, y_train, y_val, y_test, X_dev, y_dev = split(X, y)

    rows = []
    for name in CANDIDATES:
        print("Fitting", name, flush=True)
        _, prob, history = fit_predict(name, X_train, y_train, X_val)
        if history is not None:
            plot_keras(history)
        rows.append({"Model": name, **evaluate(y_val, prob)})
    comparison = pd.DataFrame(rows).sort_values(["PR_AUC", "Precision_at_10pct"], ascending=False)
    comparison.to_csv(RESULTS / "validation_models.csv", index=False)
    plot_comparison(comparison)
    winner = comparison.iloc[0]["Model"]
    print(comparison.to_string(index=False, float_format=lambda a: f"{a:.4f}"))
    print("\nSelected:", winner)

    # refit on train + validation, then the one and only look at the test set
    fitted, prob_test, _ = fit_predict(winner, X_dev, y_dev, X_test)
    save_model(winner, fitted, X)
    holdout = pd.DataFrame([{"Model": winner, **evaluate(y_test, prob_test)}])
    holdout.to_csv(RESULTS / "holdout_selected_model.csv", index=False)

    # Is the raw probability good enough to multiply by CLTV? Compare with isotonic.
    calibrator, _ = fit_calibrator(winner, X_dev, y_dev)
    prob_cal = calibrator.predict(prob_test)

    # The IBM SPSS score already exists in the data, so our model has to beat it.
    ibm = df.loc[X_test.index, "Churn Score"].astype(float) / 100
    benchmark = pd.DataFrame([
        {"Model": winner, **evaluate(y_test, prob_test)},
        {"Model": winner + " + isotonic", **evaluate(y_test, prob_cal)},
        {"Model": "IBM Churn Score / 100", **evaluate(y_test, ibm)},
    ])
    benchmark.to_csv(RESULTS / "holdout_vs_ibm.csv", index=False)
    print("\nTest set:\n", benchmark.to_string(index=False, float_format=lambda a: f"{a:.4f}"))

    plot_holdout(y_test, {winner: prob_test, "IBM Churn Score": ibm})
    plot_calibration(y_test, {winner + " (raw)": prob_test, winner + " + isotonic": prob_cal,
                              "IBM Churn Score / 100": ibm})

    keep = ["Customer ID", "Contract", "Internet Type", "Tenure in Months", "Monthly Charge",
            "Offer", "CLTV", "Churn Score", "Churn Category"]
    scored = df.loc[X_test.index, keep].copy()
    scored["Actual_Churn"] = y_test
    scored["Churn_Prob"] = prob_test
    scored["Churn_Prob_Isotonic"] = prob_cal
    scored.sort_values("Churn_Prob", ascending=False).to_csv(
        RESULTS / "holdout_scores.csv", index=False)

    (RESULTS / "run_info.json").write_text(json.dumps({
        "selected_model": winner, "keras_backend": keras.backend.backend(),
        "keras_version": keras.__version__,
        "train_rows": len(X_train), "validation_rows": len(X_val), "test_rows": len(X_test),
        "seed": SEED, "features": list(X.columns),
    }, indent=2), encoding="utf-8")
    return winner, comparison, benchmark


if __name__ == "__main__":
    run()
