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
# # 01 | Data Audit
# Check the source files, merge keys, missing values and target definition.

# %%
from pathlib import Path
import sys
import pandas as pd
from IPython.display import display

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / 'src' / 'data.py').exists())
sys.path.insert(0, str(ROOT))
from src.data import load_tables, validate_tables, load_customers, load_core_population

# %%
tables = load_tables()
validate_tables(tables)
display(pd.DataFrame({name: [len(data), len(data.columns)] for name, data in tables.items()},
                     index=['Rows', 'Columns']).T)

full = load_customers()
core = load_core_population()
print('Joined dataset:', full.shape)
print('Model population:', core.shape)
display(full['Customer Status'].value_counts())

# %%
# 'None' must survive the import (keep_default_na=False in src/data.py)
display(tables['services']['Offer'].value_counts())
display(tables['services']['Internet Type'].value_counts())

# %%
# pandas does not count empty strings as missing
display(core[['Churn Category', 'Churn Reason']].eq('').sum().to_frame('Empty strings'))
print('Duplicate customer IDs:', core['Customer ID'].duplicated().sum())
print('Pandas null values:', int(core.isna().sum().sum()))

# %%
display(pd.crosstab(core['Satisfaction Score'], core['Customer Status']))
print('Churn Value matches status:',
      core['Churn Value'].eq(core['Customer Status'].eq('Churned').astype(int)).all())

# %% [markdown]
# ## What we found
# - 7,043 customers after the joins, one row each. 6,589 are Stayed or Churned; 1,869 of them churned (28.4%).
# - The empty Churn Category / Reason values all belong to Stayed customers, as expected.
# - `Churn Value` is the target itself.
# - Satisfaction 1-2 only appears for Churned and 4-5 only for Stayed, so the score is excluded.
