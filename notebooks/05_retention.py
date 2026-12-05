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
# # 05 | Retention plan
# Who to contact with a fixed budget, in what order, and with which action.
# Numbers come from `python -m src.retention`, on the 1,318 test customers.

# %%
from pathlib import Path
import sys
import pandas as pd
from IPython.display import display, Image

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / 'src' / 'data.py').exists())
sys.path.insert(0, str(ROOT))
from src import retention

RESULTS = ROOT / 'reports' / 'results'
print('Contact cost: $', retention.CONTACT_COST, '| Budget: $', retention.BUDGET,
      '| Base save rate:', retention.BASE_SAVE_RATE)

# %% [markdown]
# ## Ranking rule
# Expected loss = P(churn) x CLTV. Contacting a customer is worth it when
# P x CLTV x save rate > contact cost. With the same 133 contacts we compare five orderings
# on what actually happened in the test set.

# %%
display(pd.read_csv(RESULTS / 'ranking_comparison.csv').round(3))

# %% [markdown]
# - Ordering by expected loss reaches 9 fewer churners than ordering by risk, but those churners
#   are worth more: 38.9% of the churned CLTV instead of 35.0%.
# - If customers above P = 0.8 are half as easy to save (we don't know, it is an assumption),
#   the best list changes: it moves towards medium-risk, high-value customers.

# %% [markdown]
# ## How many to contact

# %%
display(pd.read_csv(RESULTS / 'retention_scenarios.csv').round(0))
display(Image(filename=str(RESULTS / 'budget_curve.png')))

# %% [markdown]
# With CLTV around $4,500 and a $30 contact, the break-even P x CLTV is only $100-300 (save
# rate 30% to 10%), so the economic optimum would be 790-970 contacts. The budget (133 contacts) is the real limit:
# every extra contact inside the budget still adds value, so spend all of it on the top of the list.

# %% [markdown]
# ## Sensitivity: do cost and save rate change the list?
# Contact cost ($10-50) x save rate (10-30%). `Share_same_as_base_list` compares each list
# with the base plan ($30, 10%).

# %%
grid = pd.read_csv(RESULTS / 'sensitivity_grid.csv')
display(grid.pivot_table(index='Contact_cost_USD', columns='Save_rate', values='Contacts_planned'))
print('Share of the base list kept:', grid['Share_same_as_base_list'].min(), '-',
      grid['Share_same_as_base_list'].max())

# %% [markdown]
# - Cost and save rate never change who is on the list: with one save rate for everyone the
#   order by expected loss stays the same. They only change how many contacts the budget pays for.
# - The budget is the limit in every cell: far more customers are worth a call than we can pay for.
# - What does change the list is a save rate that differs by customer, e.g. lower for near-certain
#   churners (see the ranking table above).

# %% [markdown]
# ## Segments and actions

# %%
display(pd.read_csv(RESULTS / 'segment_actions.csv').round(2))

# %% [markdown]
# - High risk is almost all month-to-month (95%+), mostly fiber, median tenure under a year.
#   The obvious lever is a longer contract; Competitor is the main reason given by leavers.
# - The plan spends most of the budget on High risk / High value (91 of 133 contacts).
# - Medium risk customers get nothing under this budget. They are the first place to go if the
#   pilot shows that very-high-risk customers are hard to save.
# - Before rolling this out: a pilot with a random control group, to measure the real save rate.
