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
def churn_rate(group):
    result = df.groupby(group, observed=True)['Churn'].agg(['size', 'mean'])
    result.columns = ['Customers', 'Churn rate']
    result['Churn rate'] = (result['Churn rate'] * 100).round(1)
    return result

# %% [markdown]
# ## Contract and tenure

# %%
contract = churn_rate('Contract').sort_values('Churn rate', ascending=False)
display(contract)
contract['Churn rate'].plot.bar(rot=0, ylabel='Churn (%)', title='Churn by contract')
plt.tight_layout()
plt.show()

# %%
period = pd.cut(df['Tenure in Months'], [0, 6, 12, 24, 48, 72],
                labels=['1-6', '7-12', '13-24', '25-48', '49-72'])
tenure = churn_rate(period)
display(tenure)
tenure['Churn rate'].plot.bar(rot=0, ylabel='Churn (%)', title='Churn by tenure')
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Monthly charge and subscribed internet services

# %%
# quintiles of Monthly Charge
charge_band = pd.qcut(df['Monthly Charge'], q=5, duplicates='drop')
charges = churn_rate(charge_band)
display(charges)
charges['Churn rate'].plot.bar(rot=25, ylabel='Churn (%)', title='Churn by monthly charge')
plt.tight_layout()
plt.show()

# %%
display(churn_rate('Internet Type').sort_values('Churn rate', ascending=False))
display(churn_rate('Payment Method').sort_values('Churn rate', ascending=False))

# %%
# is the fiber effect just a contract effect?
rate_table = pd.pivot_table(df, values='Churn', index='Contract',
                            columns='Internet Type', aggfunc='mean')
display((rate_table * 100).round(1))
display(pd.crosstab(df['Contract'], df['Internet Type']))

# %% [markdown]
# ## Customer profile and reported reasons
# Churn reasons only exist after the customer left, so we use them to design actions, never as inputs.

# %%
age_band = pd.cut(df['Age'], [0, 29, 44, 59, 74, 120],
                  labels=['<30', '30-44', '45-59', '60-74', '75+'])
display(churn_rate(age_band))
display(df.loc[df['Churn'].eq(1), 'Churn Category'].value_counts())

# %%
display(pd.crosstab(df['Satisfaction Score'], df['Customer Status']))

# %%
# Offer is left out of the model (see 03) but it matters when choosing actions
display(churn_rate('Offer'))

# %% [markdown]
# ## Findings
# - Month-to-month 51.7% churn, one-year 10.9%, two-year 2.6%.
# - Tenure 1-6 months: 77.2% churn, against 9.5% for 49-72 months.
# - Fiber 42.1%, DSL 20.0%, no internet 8.4%. Fiber is still worse than DSL inside every contract type.
# - Churn rises with monthly charge up to the 4th quintile and drops slightly in the 5th.
# - Competitor is the most common reason for leaving (841 of 1,869).
# - Offer E customers churn at 68%, Offer A at 7%. We can't tell whether the offer came before or
#   after the decision to leave, so Offer stays out of the model (03 shows it adds almost nothing).
