# Telco Customer Churn — Retention Management

**NOVA IMS | Enterprise Data Science Bootcamp 2026**

This project classifies existing customers as **Churned / Stayed** using the course's Q3 snapshot. The business objective is to **prioritize retention contacts** when capacity is limited.

## Team

| Name | Student number |
| --- | --- |
| Luís Pisco | 20251632 |
| Artur Dias | 20251642 |
| Bernardo Narciso | 20250297 |
| Fernando Correia | 20221087 |

The five original workbooks come from the course materials. The analysis excludes `Joined` customers. There are 7,043 records in the joined dataset and 6,589 in the modeling population.

## Project structure

```text
IMS-EDSB/
├── .github/workflows/         # CI checks and tag-based Space publishing
├── data/raw/                  # Five original Excel files (not tracked by Git)
├── notebooks/                 # 01–05 notebooks: .py (Jupytext) and local .ipynb
├── src/
│   ├── data.py                # Read, validate and join the data
│   ├── features.py            # Chosen model inputs
│   ├── train_models.py        # Models, evaluation and contact scenarios
│   ├── update_space_model.py  # Copy a retrained model into space/
│   ├── check_quality.py       # Release gate: model hash and metrics
│   └── make_profile.py        # Optional automated profiling HTML
├── space/                     # Gradio app for Hugging Face Spaces
├── tests/
│   ├── test_data.py           # Data checks (need the raw files)
│   └── test_space.py          # Checks on the deployed model
├── models/                    # Selected fitted model (not tracked by Git)
├── reports/
│   ├── final_report.md        # Findings and interpretation
│   ├── deployment_guide.md    # How to publish the Space
│   ├── results/               # Metrics, figures and scoring tables
│   ├── ai_usage_log.md        # Team-maintained assistance record
│   └── generated/             # Optional profiling HTML (not tracked)
├── references/project_guide.pdf
├── requirements.txt
└── requirements-profiling.txt
```

## Run in VS Code (Windows PowerShell)

From the repository folder:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q tests
.\.venv\Scripts\python.exe -m src.data
.\.venv\Scripts\python.exe -m src.train_models
```

The last command trains Logistic Regression, Random Forest, CatBoost and a small **Keras Neural Network**, selects the model using validation **PR-AUC**, then evaluates the selected model on the test set. It also writes model scores, metrics, plots and three hypothetical business scenarios in `reports/results/`.

**Keras backend:** installing `tensorflow` in `requirements.txt` makes TensorFlow the default backend for Keras on the student's machine. The reference run packaged here used **Keras with the JAX backend** because TensorFlow could not be installed in the analysis environment. The same Keras architecture runs on TensorFlow, but NN metrics can differ on retraining. Use the TensorFlow default for the final classroom run and update the saved results if the winning model changes.

## Notebooks

The notebooks are paired using **Jupytext**, as in Class 3. For each notebook, the `.py` file is the version intended for GitHub, while `.ipynb` allows interactive outputs in VS Code.

```powershell
.\.venv\Scripts\python.exe -m jupytext --sync notebooks/02_eda.ipynb
```

The sequence is `01_data_audit`, `02_eda`, `03_preparation`, `04_modeling`, `05_retention`.

## Modeling method

- **Population:** only `Churned` and `Stayed`; positive target = `Churned`.
- **Inputs:** 24 selected demographic, subscription and billing fields, common across model families. Exclude identifiers, target duplicates, Churn Score, post-churn reasons, Satisfaction Score, CLTV and cumulative billing fields.
- **Split:** stratified 60% training, 20% validation and 20% reserved test, `random_state=42`.
- **Preprocessing:** fitted on training data only. CatBoost handles categorical strings directly; other models use imputation, scaling and one-hot encoding.
- **Comparison:** validation PR-AUC first, Precision@10% to resolve ties; ROC-AUC, Brier, recall, lift also reported.
- **Final evaluation:** refit the selected model on 80% development data, evaluate the reserved 20% once.
- **Business:** contact capacity = highest-risk 10% and sensitivity scenarios, **not measured campaign ROI**.

## Important limitation

The dataset is a **single end-of-Q3 snapshot without a known calendar year**. Most predictors are also observed at the end of that quarter. The experiment measures retrospective classification; it does not establish that these features would have been available before the churn decision or that targeting reduces churn. A real deployment requires earlier customer snapshots, temporal validation and a randomized retention pilot.

## Team workflow

Work in feature branches, open a Pull Request to `main`, and review notebook changes in the `.py` versions. Do not commit the `.venv`, raw Excel datasets, generated HTML profiles or model binaries. The original raw workbooks are included in this handoff ZIP so it is reproducible, but `.gitignore` excludes them from Git.

**Course reference:** `references/project_guide.pdf`. Other folders and deliverables are team-added decisions rather than mandatory outputs specified in the guide.

## Optional automatic EDA

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-profiling.txt
.\.venv\Scripts\python.exe -m src.make_profile
```

This uses the newer `data_profiling` module (`fg-data-profiling`), replacing the deprecated `ydata_profiling`. The HTML is ignored by Git.


## Gradio app and class deployment labs

The new `space/` folder contains a standalone Gradio demo for Hugging Face Spaces (code, fitted model and input schema). It does **not** contain customer-level data. The interface updates the churn score when fields change, shows a contract what-if and explicitly labels City as context only.

```powershell
.\.venv\Scripts\python.exe -m pip install gradio -r space/requirements.txt
.\.venv\Scripts\python.exe space/app.py
```

Deployment steps: `reports/deployment_guide.md`. Lab-by-lab notes: `reports/lab_review.md`.

CI checks the saved model and its schema without requiring the raw workbooks. The original five-table joins and training are still tested and run **locally**, where the source Excel files are available.

The app is an academic retrospective demonstration, **not** a deployed customer retention decision system.

After local retraining, use `python -m src.update_space_model` and rerun the Space tests before publishing.
