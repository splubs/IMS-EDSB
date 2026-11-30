# Team workflow

Use one private GitHub repository. Keep `main` stable and work in branches for EDA, modeling, and reporting. Open a Pull Request for review. Commit `.py` Jupytext versions; generated `.ipynb` outputs are optional local working copies and ignored by Git.

One possible team split for four people:

- Data ingestion and audit.
- EDA and business context.
- Model training and validation.
- Retention scenarios, reporting and final review.

Every member should review the decisions and be able to explain the full pipeline. Do not include raw course workbooks or trained models in Git without agreement; these are included only in the handoff ZIP.
