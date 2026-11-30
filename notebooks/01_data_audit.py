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
# Load the project functions
from pathlib import Path
import sys
import pandas as pd
from IPython.display import display

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / 'src' / 'data.py').exists())
sys.path.insert(0, str(ROOT))
from src.data import load_tables, validate_tables, load_customers, load_core_population

# %%
# Check the raw files and the customer-level join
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
# Preserve 'None' as a real category, not as missing data
display(tables['services']['Offer'].value_counts())
display(tables['services']['Internet Type'].value_counts())

# %%
# Empty strings are not reported as missing values by pandas
display(core[['Churn Category', 'Churn Reason']].eq('').sum().to_frame('Empty strings'))
print('Duplicate customer IDs:', core['Customer ID'].duplicated().sum())
print('Pandas null values:', int(core.isna().sum().sum()))

# %%
# Review fields that are too close to the target
display(pd.crosstab(core['Satisfaction Score'], core['Customer Status']))
print('Churn Value matches status:',
      core['Churn Value'].eq(core['Customer Status'].eq('Churned').astype(int)).all())

# %% [markdown]
# ## Key findings
# - **7,043** unique customers were joined; **6,589** are eligible (Stayed/Churned).
# - **1,869** churned, a **28.37%** churn rate in the eligible sample.
# - The empty churn-reason fields are expected for Stayed customers, not a parsing error.
# - `Churn Value` is the target itself. `Satisfaction Score` is unusually close to the target.
# - Data describe a **single end-of-quarter snapshot**; future prediction is not directly validated.
