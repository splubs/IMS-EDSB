# Deploy the Gradio app on Hugging Face Spaces

The `space/` folder is the standalone Space project. Upload its contents (not the parent directory):

```text
space/
  README.md
  requirements.txt
  app.py
  campaign.py
  best_model.cbm
  model_info.json
  feature_importance.csv
  validation_models.csv
  holdout_selected_model.csv
  holdout_vs_ibm.csv
  campaign_metrics.csv
  demo_customers.csv
```

## After retraining the model locally

If you retrain and CatBoost remains the selected model, refresh the small deployable copy before publishing:

```powershell
.\.venv\Scripts\python.exe -m src.train_models
.\.venv\Scripts\python.exe -m src.make_space_data
.\.venv\Scripts\python.exe -m src.update_space_model
.\.venv\Scripts\python.exe -m pytest -q tests/test_space.py
.\.venv\Scripts\python.exe -m src.check_quality
```

The update script checks feature compatibility and copies the new model, hash and metrics. If a different model family wins, the Gradio inference code must be adjusted first.

## Quick route (browser)

1. Sign in at https://huggingface.co and open https://huggingface.co/new-space.
2. Choose **Gradio SDK**, a name such as `telco-retention-edsb`, and a Space visibility.
3. Choose the hardware. On a free account we could only pick ZeroGPU; the app runs on CPU anyway (see the comment at the top of `app.py`).
4. Upload the **contents** of this folder in the Files tab, including the `.cbm` file and the YAML-frontmatter README.
5. Check the **Build Logs** and the app tab, then change the inputs and verify predictions.
6. Share the URL once the outputs look right.

Do not upload original Excel files or row-level scores. No HF token is needed inside the app to load its bundled model.

## Local check

Install Gradio separately on your computer, plus the Space requirements:

```powershell
.\.venv\Scripts\python.exe -m pip install -r space/requirements.txt gradio
.\.venv\Scripts\python.exe space/app.py
```

Open http://127.0.0.1:7860. The Space itself should also be checked after upload.

## Optional GitHub deployment (W10 pattern)

- Create the Space first in your Hugging Face account.
- Set the repository **secret** `HF_TOKEN` to a write-enabled token, and the GitHub Actions **variable** `HF_SPACE_ID` to `your-username/your-space-name`.
- `.github/workflows/telco-ci.yml` runs model checks on pushes and Pull Requests.
- `.github/workflows/publish-space.yml` publishes `space/` only for tags beginning with `v`, after model tests and the quality gate.
- Example **only after review**:
  ```powershell
  git tag v1.0
  git push origin v1.0
  ```

The tag creates a GitHub Release with the checked model and uploads the Space files. It deploys the files in the selected GitHub commit. It does not retrain the model because raw datasets remain outside GitHub. Never store HF tokens in project files.
