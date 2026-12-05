# Assistance / AI use log

This record should be completed and validated by the group in line with the course's academic integrity rules. It is not a substitute for understanding or reviewing the work.

| Date | Tool | Scope | Required group review |
|---|---|---|---|
| 2026-10-15 | ChatGPT | Starter repository, data loader, early exploratory checks | Confirm merges, outputs and feature exclusions |
| 2026-10-20 | ChatGPT | Initial EDA notebook and automated profiling suggestions | Check charts and interpret conclusions |
| 2026-11-13 | ChatGPT | Code revision, modeling pipeline, Keras network, metrics and report draft | Rerun on team machines; challenge modeling assumptions, reproduce results and edit final deliverables |
| 2026-11-26 | ChatGPT; W8–W10 course labs supplied by the group | Gradio Space, simplified test/release workflows, and IBCS-informed model comparison | Review the Space code, verify actual HF deployment, agree on thresholds and complete documentation under the course policy |
| 2026-12-05 | Claude (Anthropic) | Review of the project against the brief, then implementation: column decision table and test, sensitivity check (`src/sensitivity.py`), IBM Churn Score benchmark and calibration check, expected-loss prioritisation with budget curve and segment actions (`src/retention.py`), scripts for the app CSV files, CLTV ranking in the Gradio campaign tab, rewritten notebooks 03-05, README and a draft of `final_report.md`; removal of assistant-written team instructions | Rerun everything; check the business assumptions in `src/retention.py`; rewrite `final_report.md` in the group's own words; be able to explain every change |
| 2026-12-05 | Claude (Anthropic) | Second pass: planner evidence matched to the list ordering, error messages in the app, cost x save-rate sensitivity grid, app libraries added to `requirements.txt`, README and code clean-up, and the final text of `final_report.md` | Check every number in the report against `reports/results/`; confirm the CLTV-only choice and the business assumptions; be able to explain the report in our own words |
