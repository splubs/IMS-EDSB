---
title: Telco Retention Intelligence
emoji: 📡
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 6.5.1
app_file: app.py
python_version: "3.12"
short_description: Interactive churn classification demo for the EDSB course
---

# Telco Retention Intelligence

Gradio demonstration for the NOVA IMS Enterprise Data Science Bootcamp Telco project.

- Uses the fitted CatBoost model (`best_model.cbm`), loaded once.
- All 24 model inputs are available. City is context only and does **not** affect the score.
- Shows a model-based risk estimate, global importance and contract what-if comparisons.
- Model evidence is from a **single retrospective Q3 snapshot**; it is **not** validated for predicting future churn.
- No original customer-level data are included in this Space.
- What-if comparisons are associations produced by the fitted model, **not causal effects**.

Training, notebook analysis, and limitations are documented in the main GitHub project.
