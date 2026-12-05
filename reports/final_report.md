# Telco Customer Churn: Who to Contact First

NOVA IMS, Enterprise Data Science Bootcamp 2026, Project D

| Name | Student number |
| --- | --- |
| Luís Pisco | 20251632 |
| Artur Dias | 20251642 |
| Bernardo Narciso | 20250297 |
| Fernando Correia | 20221087 |

## Summary

The Head of Customer Retention can only pay for a small number of retention contacts. We built a
churn model on the Q3 customer snapshot and turned its output into a contact list ordered by
expected loss, the churn probability times the customer's lifetime value (CLTV).

- Our CatBoost model ranks churners as well as the IBM Churn Score that already comes with the
  data (test PR-AUC 0.884 vs 0.876), but it also gives a probability that matches observed churn
  (Brier 0.086 vs 0.214). That probability is what makes the expected-loss list possible.
- With 133 contacts, the expected-loss list reaches 38.9% of the CLTV that actually churned in the
  test set, against 35.0% when ordering by risk alone or by the IBM score.
- With $30 per contact and a $4,000 budget, the budget is the limit: between 790 and 969 test
  customers would be worth a call, and the budget pays for 133.
- Contact cost and save rate change how many customers we can call, not who is at the top of the
  list. The order only changes if some customers are harder to save than others, which is why
  we recommend a pilot with a control group before a full rollout.

## 1. The business problem

A churn prediction on its own does not tell the retention team what to do. The decision is:
which existing customers do we contact, in what order, and with what offer, when the budget
does not cover everyone.

Two things shaped our approach:

1. Customers are not worth the same. Losing a customer with a high lifetime value costs more than
   losing one with a low value, so the list should weigh both risk and value.
2. The data only tell us who churned, not who would have stayed after a call. A high churn risk
   does not mean a call will help. We treat the effect of a call (the save rate) as an assumption
   and say how the decision changes when it changes.

## 2. Data and preparation

The five course tables are joined on `Customer ID`, and the population table is joined on
`Zip Code`. `src/data.py` stops if a key is duplicated, if the four customer tables do not hold
the same customers, or if a join changes the number of rows.

| Check | Result |
| --- | ---: |
| Customers after the joins | 7,043 |
| Stayed / Churned / Joined | 4,720 / 1,869 / 454 |
| Customers used for modelling (Joined excluded) | 6,589 |
| Churn rate | 28.4% |
| `None` kept as a category in Offer / Internet Type | 3,877 / 1,526 |

Joined customers are new in the quarter and have no outcome yet, so they are out of the model.
`None` is a real value (no offer, no internet) and is read as text, not as a missing value.

### Which columns go into the model

The joined table has 53 columns. Every one of them has a recorded decision in
`src/features.py` (exported to `reports/column_decisions.md`), and a test fails if a new column
appears without one. We use 24 demographic, service and billing columns. The decisions that
needed judgement:

- **Satisfaction Score** is left out. Scores of 1 and 2 only occur for churned customers and 4 and
  5 only for customers who stayed. Adding it raises validation PR-AUC from 0.884 to 0.987, which
  is a leak, not a better model.
- **Churn Score** is the output of an existing IBM model. We use it as the benchmark to beat.
- **CLTV** is not a predictor. We use it as the value side of the contact list.
- **Churn Category and Churn Reason** are only filled in after a customer leaves. We use them
  to choose actions, never as inputs.
- **Offer, the cumulative billing totals and the geography columns** were added back one group
  at a time on the validation set (`src/sensitivity.py`). PR-AUC moved by about 0.001, so leaving
  them out costs nothing. Offer also has unclear timing: Offer E customers churn at 68% and we
  cannot tell whether the offer came before or after the decision to leave.
- **Total Charges** is almost exactly Tenure times Monthly Charge (correlation 0.9995), so we keep
  Tenure and drop the total.
- **Derived flags** (Under 30, Senior Citizen, Dependents, Referred a Friend, Total Revenue,
  Lat Long) are exact functions of columns we already use. A test checks this.

## 3. What is associated with churn

| Segment | Customers | Churn rate |
| --- | ---: | ---: |
| Month-to-month contract | 3,202 | 51.7% |
| One-year contract | 1,526 | 10.9% |
| Two-year contract | 1,861 | 2.6% |
| Tenure 1-6 months | 1,016 | 77.2% |
| Tenure 49-72 months | 2,239 | 9.5% |
| Fiber optic | 2,934 | 42.1% |
| DSL | 1,537 | 20.0% |
| No internet | 1,344 | 8.4% |

- Contract and tenure show the clearest pattern. Customers on month-to-month contracts in their
  first months are the most likely to leave.
- Fiber is not only a contract effect: among month-to-month customers, fiber churns at 61.6%
  against 38.5% for DSL, and the gap holds for one- and two-year contracts too.
- Customers with dependents churn at 6.9%, against 35.0% for those without.
- Competitor is the most common reason given by customers who left (841 of 1,869).

These are associations in one quarter, not causes. They guide the choice of actions in section 6.

## 4. Modelling

We split the 6,589 customers 60/20/20 (3,953 train, 1,318 validation, 1,318 test), stratified
on churn, with seed 42. Imputation, scaling and one-hot encoding are fitted on the training rows
only. We compared seven candidates: logistic regression, random forest and CatBoost with two
settings each, plus a small Keras network (two hidden layers, dropout, early stopping on part of
the training data).

We chose the model on validation PR-AUC. With 28% churn, accuracy would reward a model that
predicts "stays" too often, and PR-AUC measures how well churners are found at the top of the
list, which is what the retention team uses. Precision in the top 10% breaks ties.

| Model | PR-AUC | ROC-AUC | Brier | Precision top 10% |
| --- | ---: | ---: | ---: | ---: |
| CatBoost depth 4 | 0.884 | 0.937 | 0.086 | 100.0% |
| CatBoost depth 6 | 0.880 | 0.936 | 0.087 | 99.2% |
| Random forest, min leaf 3 | 0.861 | 0.925 | 0.096 | 98.5% |
| Random forest, min leaf 8 | 0.859 | 0.926 | 0.098 | 97.7% |
| Keras network | 0.808 | 0.913 | 0.106 | 90.2% |
| Logistic regression, C = 1.0 | 0.805 | 0.907 | 0.109 | 90.9% |
| Logistic regression, C = 0.3 | 0.803 | 0.906 | 0.110 | 90.9% |

The tree models lead. The Keras network ends up level with logistic regression: on 24 tabular
columns it has no advantage. CatBoost depth 4 was refitted on train and validation together and
scored once on the test set.

The most important inputs are Tenure in Months, Contract, Number of Dependents and Number of
Referrals. This is how much the model relies on each column, not a causal effect.

## 5. Test results and the IBM benchmark

The data already contain IBM's Churn Score, so our model has to justify itself against it.

| Test set, 1,318 customers | PR-AUC | ROC-AUC | Brier | Precision top 10% |
| --- | ---: | ---: | ---: | ---: |
| CatBoost depth 4 | 0.884 | 0.940 | 0.086 | 100% (132 of 132) |
| CatBoost depth 4 with isotonic calibration | 0.873 | 0.939 | 0.086 | 100% |
| IBM Churn Score / 100 | 0.876 | 0.941 | 0.214 | 100% (132 of 132) |

On ranking alone the two are level. The difference is the Brier score: our probabilities match
the churn rates we observe (`reports/results/calibration_curve.png`), while the IBM score is a
0-100 ranking and not a probability. Isotonic calibration did not improve the Brier score and
slightly lowered PR-AUC, so we kept the raw probabilities. A probability we can trust is what
lets us multiply by CLTV in the next section.

## 6. Who to contact

### The rule

Expected loss = P(churn) x CLTV. We order customers by expected loss and contact them from the
top until the budget runs out. A contact pays for itself when P x CLTV x save rate is above the
cost of the contact.

### Assumptions

Neither the brief nor the data give costs, budgets or the effect of a contact, so these are our
assumptions. They are set at the top of `src/retention.py`.

| Assumption | Value used | Range tested |
| --- | --- | --- |
| Cost per contact | $30 | $10-50 |
| Budget for the 1,318 test customers | $4,000, which pays for 133 contacts (about 10%) | Fixed |
| Save rate (share of would-be churners kept after a contact) | 10% | 10-30% |
| Customers with P >= 0.8 | Same save rate | Half the save rate |
| Value of a saved customer | CLTV | - |

### Ordering by expected loss against the alternatives

Same 133 contacts, judged on what actually happened in the test set:

| Ordering | Churners reached | Churned CLTV reached | Share of all churned CLTV | Net value at 10% save rate |
| --- | ---: | ---: | ---: | ---: |
| Random (expected) | 38 | $159k | 10.1% | - |
| IBM Churn Score | 133 | $553k | 35.0% | $51.3k |
| Our churn probability | 133 | $554k | 35.0% | $51.4k |
| Our expected loss (P x CLTV) | 124 | $614k | 38.9% | $57.4k |

Ordering by expected loss reaches nine fewer churners, but the churners it reaches are worth
more. Net value here is the churned CLTV kept at a 10% save rate minus $30 per call.

### How many customers to contact

At $30 per contact the break-even expected loss is $300 with a 10% save rate and $100 with 30%.
The average CLTV in the test set is $4,487, so most customers with a real churn risk clear that
bar. Between 790 and 969 test customers would be worth a call (`reports/results/budget_curve.png`),
but the budget pays for 133. The budget is the binding limit, and every contact inside it adds
expected value. The expected net value of the 133 contacts is $57k at a 10% save rate, $118k at
20% and $179k at 30%.

### Sensitivity: does the list change?

We varied the contact cost ($10, 20, 30, 50) and the save rate (10% to 30% in steps of 5 points),
20 combinations in total (`reports/results/sensitivity_grid.csv`).

| Cost per contact | Contacts the budget pays for | Customers worth a call (10% to 30% save rate) | Same list as the base plan |
| --- | ---: | ---: | ---: |
| $10 | 400 | 969-1,126 | 100% |
| $20 | 200 | 857-1,028 | 100% |
| $30 | 133 | 790-969 | 100% |
| $50 | 80 | 688-892 | 100% |

- Cost and save rate never change who is at the top of the list. With one save rate for everyone,
  the order by expected loss stays the same; only the number of contacts changes.
- The budget is the limit in all 20 combinations.
- The list does change if some customers are harder to save. If customers with P >= 0.8 are only
  half as likely to be saved, the best list moves towards medium-risk, high-value customers. In
  that case the IBM ordering does better than ours on the test set ($39k against $31k). We do not
  know which is true, and that is the first thing a pilot should measure.

### Segments and actions

Risk tiers (P below 0.2, 0.2 to 0.5, above 0.5) crossed with CLTV above or below the median:

| Risk / value | Customers | Month-to-month | Median tenure (months) | Observed churn | In the plan | Proposed action |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| High / High | 127 | 96% | 8 | 78% | 91 | Call from a retention agent, 1-2 year contract with a discount |
| High / Low | 202 | 97% | 6 | 84% | 42 | Low-cost digital offer to move to a longer contract |
| Medium / High | 106 | 69% | 35 | 38% | 0 | Free tech support or security add-on |
| Medium / Low | 133 | 77% | 23 | 28% | 0 | Automated e-mail if budget is left |
| Low / High | 427 | 16% | 57 | 4% | 0 | Loyalty or upsell, no retention spend |
| Low / Low | 323 | 26% | 36 | 3% | 0 | No action |

The high-risk groups are almost all month-to-month, mostly fiber, and in their first year, and
their leavers mostly name competitors. A longer contract at a better price is the natural offer.
98.5% of the 133 planned contacts are month-to-month customers. These actions are proposals to
test, not measured effects.

## 7. Deployment

The model runs in a Gradio app (`space/`) with three tabs:

- **Retention campaign planner:** upload a file of active customers and a contact capacity, and
  download the list to call first. If the file has a CLTV column the list is ordered by expected
  loss, otherwise by churn probability. The app shows what the same rule achieved on the test
  set: with expected loss at 10% capacity, 93.2% of the contacted customers had churned and the
  list held 38.6% of the churned CLTV.
- **Customer prediction:** churn probability for one customer, and the same customer under each
  contract type. This is what the model predicts, not the effect of changing the contract.
- **Model evidence:** the validation table, the main inputs, and our model next to the IBM score.

The repository runs 19 tests (data checks, retention logic, the app's model and the planner).
On every push, GitHub Actions tests the published model and runs a quality gate: the model file
must match the SHA-256 hash recorded in `space/model_info.json`, test PR-AUC must be at least
0.60 and lift in the top 10% at least 1.20. A version tag publishes the app to Hugging Face. The
raw Excel files and row-level scores are never committed; the app contains the model, aggregate
metrics and 100 example customers with new IDs.

## 8. Recommendations

1. Use the expected-loss list for the next campaign, with the budget as the cut-off.
2. Run it as a pilot: inside each segment, keep a random group of customers who are not
   contacted. Comparing the two groups measures the real save rate, and shows whether
   near-certain churners are harder to save. That answer decides whether the ranking should move
   towards medium-risk, high-value customers.
3. Agree with Finance that CLTV is the right value of a saved customer, since the whole list
   depends on it.
4. Keep monthly snapshots so the model can be tested on a later quarter.
5. Before any operational use, check results by age and gender, which are model inputs.

## 9. Limitations

- One end-of-Q3 snapshot. The test set is a random split of the same quarter, so it shows how
  well the model separates churners within that quarter, not how well it predicts the next one.
  All inputs are end-of-quarter values.
- Contact cost, budget and save rate are assumptions. Nothing in the data measures the effect
  of a contact, and a high churn risk does not mean a contact will work.
- CLTV comes from a company formula we cannot inspect.
- The segments and actions come from associations in the data and need to be tested.

## 10. Use of AI

We used AI assistants (ChatGPT and Claude) for code, documentation and the text of this report.
Every number in this report comes from our scripts run on the course data, and the business
assumptions were chosen by the group. The details are in `reports/ai_usage_log.md`.

## 11. Reproducing the results

`README.md` lists the commands in order. `reports/results/run_info.json` records the seed, the
split sizes and the Keras backend (TensorFlow). The whole pipeline runs in about a minute on a
laptop.
