# Lab review — what we used

The course labs are separate projects. We adapted only practices that suit this Telco classification task.

| Source | Teaching example | Application |
|---|---|---|
| W8 Deployment I | Four blocks: imports, load once, prediction function, Gradio UI | `space/app.py`; the CatBoost binary is loaded once |
| W9 Deployment II | Test, train, quality gate, artifacts and release | `tests/test_data.py`, `tests/test_space.py`, `src/check_quality.py`, GitHub Actions |
| W10 Deployment III | Model version and Hugging Face Space deployment | Space bundle and optional tag-triggered deployment workflow |
| W8 IBCS Reporting | Message first, explicit units, clear bars, avoid gauges / decoration | Model comparison chart, dashboard's simple percentage and reference bars |

## Deliberate differences from the labs

- The house-price example is **regression** (MAE); our task is **classification** (PR-AUC, ROC-AUC, Lift@10%).
- Raw customer Excel files remain local and are ignored by Git. The GitHub CI checks the **saved model**, its inputs and its documented evaluation; **it does not retrain** in the hosted runner. Local training remains `python -m src.train_models`.
- The W10 lesson demonstrates a tagged model release on Hugging Face. Here the deployed Space carries the small CatBoost model directly, to avoid an additional remote model repository.
- The release gate uses saved metrics and a hash; it is an artifact-consistency check and not an independent temporal evaluation. Its thresholds are **future release policy**, not benchmarks chosen before the original experiment.
- The dashboard includes City only as contextual information. It is not among the selected model features.
- No customer row-level data are uploaded to Spaces.

## Remaining modeling limitation

The data reflect a single end-of-quarter Q3 snapshot. Even with good holdout metrics, deployment to predict **future** churn requires pre-outcome feature snapshots, a temporal test and a retention pilot. The app is an educational demonstration.
