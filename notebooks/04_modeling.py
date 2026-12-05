# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
# ---

# %% [markdown]
# # 04 | Modeling and evaluation
# Training code is in `src/train_models.py`; this notebook reads its outputs.

# %%
from pathlib import Path
import json
import pandas as pd
from IPython.display import display, Image

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / 'src' / 'data.py').exists())
RESULTS = ROOT / 'reports' / 'results'
print(json.loads((RESULTS / 'run_info.json').read_text())['keras_backend'], 'backend')

display(pd.read_csv(RESULTS / 'validation_models.csv').round(3))

# %% [markdown]
# CatBoost depth 4 wins on validation PR-AUC. Keras (32-16 ReLU, dropout 0.2, early stopping)
# ends up level with logistic regression.

# %%
display(Image(filename=str(RESULTS / 'keras_learning_curve.png')))

# %% [markdown]
# ## Test set, and the IBM score we have to beat
# The data already ships with an IBM SPSS churn score. If our model can't beat it, a
# better ranking is not where we add value.

# %%
display(pd.read_csv(RESULTS / 'holdout_vs_ibm.csv').round(3))
display(Image(filename=str(RESULTS / 'holdout_curves.png')))

# %% [markdown]
# Ranking quality is a tie: PR-AUC 0.884 vs 0.876, ROC-AUC 0.940 vs 0.941, and both get 132 of
# 132 right in the top 10%. The difference is the Brier score (0.086 vs 0.214): the IBM score is a
# 0-100 ranking, not a probability. We need a probability to compute expected loss in 05.

# %%
display(Image(filename=str(RESULTS / 'calibration_curve.png')))

# %% [markdown]
# CatBoost's raw probabilities already sit close to the diagonal. Isotonic calibration (fitted
# on out-of-fold predictions of train + validation) does not improve the Brier score and creates
# ties in the ranking, so we use the raw probabilities.

# %%
importance = RESULTS / 'feature_importance.csv'
if importance.exists():
    display(pd.read_csv(importance).head(10).round(2))

# %% [markdown]
# Tenure and Contract dominate. Number of Dependents comes third, which surprised us: customers
# with dependents churn at 7%, against 35% for those without.
