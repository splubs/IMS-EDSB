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

Gradio demo for our NOVA IMS EDSB 2026 Telco churn project.

- Campaign tab: upload active customers, set the contact capacity and get the list to call
  first. If the file has a CLTV column the list is ordered by expected loss (P(churn) x CLTV).
- Customer tab: churn probability for one profile, plus the same profile under each contract type.
- Evidence tab: validation results, feature importance and the test set against the IBM Churn Score.

The model was trained and tested on one Q3 snapshot, so it is not a forecast of future churn,
and the contract comparison is what the model predicts, not a causal effect. City is shown
but not used. No customer-level data from the course files is stored here apart from the
100 anonymized example rows.
