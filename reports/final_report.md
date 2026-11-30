# Telco Customer Churn — Retention Management

## 1. Business problem

The Head of Customer Retention needs to prioritize customer outreach with a limited contact capacity. The aim is not just to assign a churn score, but to use estimated risk to rank existing customers for a potential intervention. We illustrate a contact capacity of 10% of customers.

**Key distinction:** a churn classifier predicts observed churn status; it does **not** estimate which customers can actually be persuaded to stay.

## 2. Data and target

The course supplied five Excel tables: demographics, location, population, services and status. We joined the four customer tables on `Customer ID` and population on `Zip Code`, maintaining one record per customer.

| Check | Result |
|---|---:|
| Customer records after joins | 7,043 |
| Eligible customers (Churned or Stayed) | 6,589 |
| Churned | 1,869 |
| Stayed | 4,720 |
| Joined (excluded) | 454 |
| Churn rate among eligible | 28.37% |
| Duplicate Customer IDs | 0 |
| Pandas null values after import | 0 |

`Churn Category` and `Churn Reason` are empty strings for the 4,720 stayed customers, rather than true null values. In `Offer` and `Internet Type`, `None` is a real category. Data quality and key checks are implemented in `src/data.py` and `tests/test_data.py`.

## 3. What the EDA shows

| Segment | Customers | Observed churn rate |
|---|---:|---:|
| Month-to-Month contract | 3,202 | 51.69% |
| One Year contract | 1,526 | 10.88% |
| Two Year contract | 1,861 | 2.58% |
| Tenure 1–6 months | 1,016 | 77.17% |
| Tenure 49–72 months | 2,239 | 9.51% |
| Fiber Optic | 2,934 | 42.13% |
| DSL | 1,537 | 19.97% |
| No internet (`None`) | 1,344 | 8.41% |

The most common churn category among customers who left is **Competitor** (841 of 1,869). The results suggest useful segments for investigation, especially recent customers with month-to-month contracts. However, these associations do not prove that changing contract terms or internet technology prevents churn.

### Potential leakage

The source contains direct labels (`Churn Value`, `Churn Label`, `Customer Status`), post-event reasons (`Churn Category`, `Churn Reason`) and an existing IBM `Churn Score`. None were used as inputs. `Satisfaction Score` nearly separates the target and was also removed. CLTV and cumulative billing variables were left out because their construction or point-in-time availability is unclear.

Even the retained features are end-of-quarter measurements. The course does not provide earlier dated snapshots. The evaluation below is therefore **retrospective**, not a validation of future performance.

## 4. Modeling approach

- 24 selected predictors, kept constant across model families.
- Stratified 60/20/20 training, validation and test split at customer level, seed 42.
- Training preprocessing fitted without looking at validation/test.
- Logistic Regression (`C=0.3, 1.0`), Random Forest (minimum leaf size 3, 8), CatBoost (tree depth 4, 6), Keras Neural Network.
- Keras architecture: 32 ReLU neurons, Dropout 0.20, 16 ReLU neurons, sigmoid output; Adam, binary cross-entropy and early stopping.
- Selection uses **validation PR-AUC**, which rewards identifying churned customers in an imbalanced binary task.
- The highest-ranking model is refitted on the 80% development sample; only this model is evaluated on the reserved 20% test sample.

### Validation results

| Candidate | PR-AUC | ROC-AUC | Precision at top 10% |
|---|---:|---:|---:|
| CatBoost depth 4 | **0.884** | **0.937** | **100.0%** |
| CatBoost depth 6 | 0.880 | 0.936 | 99.2% |
| Random Forest, leaf 3 | 0.861 | 0.925 | 98.5% |
| Random Forest, leaf 8 | 0.859 | 0.926 | 97.7% |
| Neural Network (Keras) | 0.807 | 0.909 | 90.9% |
| Logistic Regression C=1.0 | 0.805 | 0.907 | 90.9% |
| Logistic Regression C=0.3 | 0.803 | 0.906 | 90.9% |

The Keras model was trained with the **JAX backend** in the reference environment; the packaged project defaults to TensorFlow on the team's machines. A TensorFlow rerun is required for environment-specific replication.

### Final held-out results — CatBoost depth 4

| Metric | Result |
|---|---:|
| Test customers | 1,318 |
| PR-AUC | **0.884** |
| ROC-AUC | **0.940** |
| Brier score | **0.086** |
| Precision at 10% capacity | **100.0%** |
| Recall at 10% capacity | **35.3%** |
| Lift at 10% capacity | **3.52×** |

At 10% test-set capacity, **132 of the 132 highest-risk customers** were observed to have churned. These 132 cases represent 35.3% of all 374 churn cases in the test set. Although this is a striking result, it should **not be extrapolated to future campaigns**: the test is a random split within the same snapshot, not a later quarter. It also cannot prove the customers could have been saved. All 132 selected customers have a month-to-month contract in this split, a useful observation for an operational pilot but also a warning about concentration of the risk score.

The top CatBoost importance values were `Tenure in Months` (30.8), `Contract` (18.4), `Number of Dependents` (15.8), and `Number of Referrals` (13.9). Importance indicates model reliance, not a causal effect or a recommendation to target by demographic group.

## 5. Retention decision and economic scenarios

Suggested **pilot decision rule:** score eligible customers, order by estimated churn probability and select the highest-risk 10% within the available contact capacity. Evaluate cost and response before adopting that rule more broadly.

For illustration only, we assumed:

- Contact cost = **$5 per contacted customer**.
- Extra retained lifetime = **3 months**.
- Gross margin = **40% of monthly charge**.
- Churn prevention probability for would-be leavers = **5%, 10% or 20%**, assumed rather than measured.

Expected scenario value is calculated as:

`Σ(churn_probability × assumed_save_rate × monthly_charge × 3 × 0.40) − (contacted_customers × $5)`.

For **132 contacts in the test-set top decile**:

| Assumed save rate | Expected net scenario value |
|---|---:|
| 5% | **−$149** |
| 10% | **+$362** |
| 20% | **+$1,383** |

These estimates are not actual ROI, uplift or realized savings. There are no historical intervention outcomes or randomized offers in the dataset. At the 5% assumed save rate, the scenario is loss-making, showing why a high classifier score alone does not justify a campaign.

## 6. Recommendations

1. **Pilot before deployment:** choose the capacity and eligibility rules in consultation with Retention Operations, and use random assignment to estimate true incremental impact.
2. **Collect time-stamped features:** monthly records captured before each decision and later churn labels, enabling temporal holdout validation.
3. **Measure intervention value:** actual offer acceptance, net revenue retained, cost per outreach, and margins, rather than only model classification metrics.
4. **Check fairness and stability:** validate performance across demographic and customer groups before using risk scores operationally.
5. **Keep the simpler model as a benchmark:** CatBoost wins here, but future data could favor a calibrated, more interpretable model.

## 7. Limitations and reproducibility

- All rows come from one Q3 snapshot; the calendar year is not supplied.
- The split is random and stratified, as required by the course, not out-of-time.
- Churn risk is not causal treatment uplift.
- Some predictor values might have changed during or after the quarter.
- Business savings rely entirely on stated assumptions.
- Small validation differences, particularly for the Keras model, can change between backends or environments.

Run `python -m src.train_models` to reproduce the metrics and figures. `reports/results/run_info.json` records the seed, variables, split sizes and Keras backend used for this packaged run.

**Main reference:** NOVA IMS, *EDSB 2026 Student Project Guide — Telco Customer Churn: Retention Management*, provided in `references/project_guide.pdf`.


## 8. Reporting and interactive demonstration

**Decision message:** the fitted CatBoost model supports risk-based prioritization *within the Q3 sample*, but prospective validation and a controlled intervention test are required before operational retention decisions.

The chart `reports/results/model_comparison.png` compares validation PR-AUC using consistent bars and explicit values. It follows the course's IBCS principles: a message-first title, few colours, no visual decoration, and comparable measures.

A Gradio demonstration is provided in `space/` for Hugging Face Spaces. It lets users edit customer characteristics, returns a CatBoost risk score, and compares contract alternatives while keeping other model inputs constant. The City field is **contextual only**, because the selected model does not include it. The contract comparison is not a causal estimate.

The app carries a copy of the fitted CatBoost model, its feature definitions and aggregate validation/test metrics, but no customer-level data. `tests/test_space.py` validates inference and `src/check_quality.py` checks the model's SHA-256 hash and saved metrics. The GitHub workflow does not retrain without the original source files. The Space should be tested online after deployment; the packaged project alone does not constitute a live deployment.

**Course materials used for adaptation:** Deployment Pipeline I (W8), Deployment Pipeline II (W9), Deployment Pipeline III (W10), Reporting with IBCS (W8). See `reports/lab_review.md`.
