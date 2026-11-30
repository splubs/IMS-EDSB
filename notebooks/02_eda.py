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
# # 02 | Exploratory Data Analysis
# Goal: find business patterns associated with churn. Associations do not establish cause and effect.

# %%
# Load the eligible population
from pathlib import Path
import sys
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / 'src' / 'data.py').exists())
sys.path.insert(0, str(ROOT))
from src.data import load_core_population

df = load_core_population()
df['Churn'] = df['Customer Status'].eq('Churned').astype(int)
print(f"Customers: {len(df)} | Churn: {df['Churn'].mean():.2%}")

# %%
# Reuse one short summary for categorical and grouped variables
def churn_rate(group):
    result = df.groupby(group, observed=True)['Churn'].agg(['size', 'mean'])
    result.columns = ['Customers', 'Churn rate']
    result['Churn rate'] = (result['Churn rate'] * 100).round(1)
    return result

# %% [markdown]
# ## Contract and tenure
# Contracts and customer tenure are prominent associations, not proven retention treatments.

# %%
# Compare churn rate by contract type
contract = churn_rate('Contract').sort_values('Churn rate', ascending=False)
display(contract)
contract['Churn rate'].plot.bar(rot=0, ylabel='Churn (%)', title='Churn by contract')
plt.tight_layout()
plt.show()

# %%
# Group customer tenure into interpretable periods
period = pd.cut(df['Tenure in Months'], [0, 6, 12, 24, 48, 72],
                labels=['1–6', '7–12', '13–24', '25–48', '49–72'])
tenure = churn_rate(period)
display(tenure)
tenure['Churn rate'].plot.bar(rot=0, ylabel='Churn (%)', title='Churn by tenure')
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Monthly charge and subscribed internet services

# %%
# Compare five billing bands of similar size
charge_band = pd.qcut(df['Monthly Charge'], q=5, duplicates='drop')
charges = churn_rate(charge_band)
display(charges)
charges['Churn rate'].plot.bar(rot=25, ylabel='Churn (%)', title='Churn by monthly charge')
plt.tight_layout()
plt.show()

# %%
# 'None' means no internet subscription in this field
display(churn_rate('Internet Type').sort_values('Churn rate', ascending=False))
display(churn_rate('Payment Method').sort_values('Churn rate', ascending=False))

# %%
# Check whether the contract association varies across internet types
rate_table = pd.pivot_table(df, values='Churn', index='Contract',
                            columns='Internet Type', aggfunc='mean')
display((rate_table * 100).round(1))
display(pd.crosstab(df['Contract'], df['Internet Type']))

# %% [markdown]
# ## Customer profile and reported reasons
# Churn reasons are available only after leaving and must never become model inputs.

# %%
# Compare age groups descriptively
age_band = pd.cut(df['Age'], [0, 29, 44, 59, 74, 120],
                  labels=['<30', '30–44', '45–59', '60–74', '75+'])
display(churn_rate(age_band))
display(df.loc[df['Churn'].eq(1), 'Churn Category'].value_counts())

# %%
# Check the unusual relationship between satisfaction and the label
display(pd.crosstab(df['Satisfaction Score'], df['Customer Status']))
display(df[['Churn Category', 'Churn Reason']].eq('').sum().to_frame('Empty strings'))

# %% [markdown]
# ## Findings
# - Month-to-month: **51.7% churn**; one-year: **10.9%**; two-year: **2.6%**.
# - Tenure 1–6 months: **77.2% churn**, compared with **9.5%** for 49–72 months.
# - Fiber optic: **42.1% churn**; DSL: **20.0%**; no internet: **8.4%**.
# - Customers with high monthly charges tend to show more churn, but the highest quintile is not monotonic.
# - The most common stated reason among leavers is **Competitor** (841 customers).
# - `Satisfaction Score` nearly separates Stayed and Churned; its measurement timing is unknown.
# - These are Q3 associations, not evidence that changing a contract will cause retention.
#
# **Modeling:** exclude target-derived fields, post-churn reasons, existing IBM Churn Score,
# Satisfaction Score and cumulative billing fields with uncertain timing.
