# Telco Customer Churn: Retention Management

NOVA IMS | Enterprise Data Science Bootcamp 2026 | Project D

We classify existing customers as Churned or Stayed on the course's Q3 snapshot and use the
result to decide who the retention team should contact first when the budget only covers a
small part of the base. The list is ordered by expected loss (churn probability x CLTV), not by
churn probability alone.

## Team

| Name | Student number |
| --- | --- |
| Luís Pisco | 20251632 |
| Artur Dias | 20251642 |
| Bernardo Narciso | 20250297 |
| Fernando Correia | 20221087 |

## Results in one table (test set, 1,318 customers)

| | PR-AUC | ROC-AUC | Brier | Precision top 10% |
|---|---:|---:|---:|---:|
| CatBoost depth 4 (ours) | 0.884 | 0.940 | 0.086 | 100% |
| IBM Churn Score (already in the data) | 0.876 | 0.941 | 0.214 | 100% |

Ranking quality is level with the IBM score. What our model adds is a usable probability,
which lets us rank by expected loss: with the same 133 contacts that reaches 38.9% of the
churned CLTV instead of 35.0%. Details in `reports/final_report.md`.

## Project structure

```text
IMS-EDSB/
├── .github/workflows/         # CI checks and tag-based Space publishing
├── data/raw/                  # Five course Excel files (ignored by Git)
├── notebooks/                 # 01-05, Jupytext .py files
├── src/
│   ├── data.py                # Read, validate and join the five tables
│   ├── features.py            # Model inputs and the decision for every other column
│   ├── sensitivity.py         # Add excluded column groups back, compare on validation
│   ├── train_models.py        # Model comparison, test set, IBM benchmark, calibration
│   ├── retention.py           # Expected loss, budget, sensitivity grid, segments
│   ├── make_space_data.py     # CSV files used by the Gradio campaign tab
│   ├── update_space_model.py  # Copy a retrained model into space/
│   ├── check_quality.py       # Release gate: model hash and metrics
│   └── make_profile.py        # Optional profiling HTML
├── space/                     # Gradio app for Hugging Face Spaces
├── tests/
├── models/                    # Fitted model (ignored by Git)
├── reports/
│   ├── final_report.md
│   ├── column_decisions.md    # Generated from src/features.py
│   ├── results/               # Metrics, figures and scoring tables
│   └── ai_usage_log.md
└── references/project_guide.pdf
```

## Running it (Windows PowerShell)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q tests
.\.venv\Scripts\python.exe -m src.features          # reports/column_decisions.md
.\.venv\Scripts\python.exe -m src.sensitivity
.\.venv\Scripts\python.exe -m src.train_models
.\.venv\Scripts\python.exe -m src.retention
.\.venv\Scripts\python.exe -m src.make_space_data
.\.venv\Scripts\python.exe -m src.update_space_model
```

`train_models` must run before `retention` and `make_space_data`, which read
`reports/results/holdout_scores.csv`. Keras uses the TensorFlow backend.

Notebooks are stored as Jupytext `.py` files. To open one as a notebook:

```powershell
.\.venv\Scripts\python.exe -m jupytext --sync notebooks/02_eda.py
```

## Method

- Population: Churned and Stayed only (6,589 customers, 28.4% churn). Joined is excluded.
- Inputs: 24 demographic, service and billing columns. Every other column and the reason it
  is out are listed in `reports/column_decisions.md`; a test fails if a new column shows up
  without a decision.
- Split: stratified 60/20/20 at customer level, seed 42. Preprocessing fitted on training rows.
- Selection: validation PR-AUC (ties broken by precision in the top 10%). The winner is refitted
  on train + validation and scored once on the test set.
- Retention: expected loss = P(churn) x CLTV, where CLTV is the value of keeping a customer.
  Contact cost ($30), budget ($4,000) and save rate (10%, tested 10-30%) are assumptions set
  at the top of `src/retention.py`; `reports/results/sensitivity_grid.csv` shows how many
  contacts each cost and save rate would justify.

The data is one end-of-Q3 snapshot with no earlier quarters, so the test set measures how well
we separate churners within that quarter, not how well we would predict next quarter.

## Gradio app

Gradio and Plotly are in `requirements.txt`, so the app runs from the same environment:

```powershell
.\.venv\Scripts\python.exe space/app.py
```

Then open http://127.0.0.1:7860.

Deployment steps are in `reports/deployment_guide.md`. CI checks the saved model; training
runs locally because the Excel files are not on GitHub.

## Optional profiling report

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-profiling.txt
.\.venv\Scripts\python.exe -m src.make_profile
```
