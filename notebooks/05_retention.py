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
# # 05 | Retention Management
# Translate churn scores into a contact priority list. Business impact remains hypothetical.

# %%
# Read the model's holdout scores
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display
import math

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / 'src' / 'data.py').exists())
RESULTS = ROOT / 'reports' / 'results'
scores = pd.read_csv(RESULTS / 'holdout_scores.csv').sort_values('Churn_Risk', ascending=False)

# %%
# Contact the highest-risk 10% of the sample
#n = int((len(scores) * 0.10) + 0.9999)
n = math.ceil(len(scores) * 0.10)
top = scores.head(n)
print('Contact capacity:', n)
print('Observed churn cases in top group:', top['Actual_Churn'].sum())
print('Churn cases in full test set:', scores['Actual_Churn'].sum())
display(top['Contract'].value_counts().to_frame('Top group'))

# %%
# Examine the sensitivity to uncertain intervention effectiveness
scenarios = pd.read_csv(RESULTS / 'retention_scenarios.csv')
display(scenarios.round(2))
scenarios.plot(x='Assumed_Save_Rate', y='Scenario_Net_Value_USD',
               marker='o', legend=False, title='Illustrative net value by assumed save rate')
plt.axhline(0, linestyle='--', alpha=0.5)
plt.xlabel('Assumed save rate')
plt.ylabel('Net value (USD)')
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Proposed decision rule
# - Score existing eligible customers and sort by estimated churn risk.
# - Start with the top 10% as a **capacity scenario**, not a universal threshold.
# - Pilot alternative interventions with randomized control groups.
# - Measure actual save rate, contact costs, incremental margin and fairness before deployment.
# - High churn risk does **not** imply a large treatment effect.


# %% [markdown]
# ## Interactive demo
# The Gradio app is in `space/app.py`. It loads the selected CatBoost model once,
# collects the same 24 predictors and displays the score and a contract what-if.
# City is for context only; it is not a predictor. These are retrospective scores.
