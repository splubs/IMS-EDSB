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
# # 03 | Data Preparation
# All models use the same target, customer rows and 60/20/20 stratified split.

# %%
# Load only the selected features
from pathlib import Path
import sys
import pandas as pd
from IPython.display import display
from sklearn.model_selection import train_test_split

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / 'src' / 'data.py').exists())
sys.path.insert(0, str(ROOT))
from src.data import load_core_population
from src.features import NUMERIC, CATEGORICAL, EXCLUDED, make_xy
from src.train_models import SEED

df = load_core_population()
X, y = make_xy(df)
print('Selected features:', X.shape[1])
print('Missing values:', int(X.isna().sum().sum()))
print('Excluded examples:', EXCLUDED[:9])

# %%
# Keep a separate holdout until model choice is frozen
X_dev, X_test, y_dev, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=SEED
)
X_train, X_val, y_train, y_val = train_test_split(
    X_dev, y_dev, test_size=0.25, stratify=y_dev, random_state=SEED
)
display(pd.DataFrame({
    'Rows': [len(y_train), len(y_val), len(y_test)],
    'Churn (%)': [round(y_train.mean() * 100, 2), round(y_val.mean() * 100, 2),
                  round(y_test.mean() * 100, 2)]
}, index=['Train', 'Validation', 'Test']))

# %% [markdown]
# ## Choices
# - Numerical columns are scaled for Logistic Regression and Keras; categorical variables are one-hot encoded.
# - CatBoost uses its own categorical handling.
# - Preprocessing is fitted on training data only, never on validation or test rows.
# - No resampling was applied. Class balance is about 28% churn and PR-AUC is our main metric.
# - These are attributes recorded at quarter-end; a true prospective model needs earlier snapshots.
