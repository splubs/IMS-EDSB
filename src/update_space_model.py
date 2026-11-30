"""Copy a newly trained CatBoost model into the Gradio Space."""
from pathlib import Path
import hashlib
import json
import shutil

import pandas as pd
from catboost import CatBoostClassifier

ROOT = Path(__file__).resolve().parents[1]
SPACE = ROOT / "space"
SOURCE = ROOT / "models" / "best_model.cbm"

# Only deploy the selected model supported by this Gradio app.
result = pd.read_csv(ROOT / "reports" / "results" / "holdout_selected_model.csv").iloc[0]
if not result["Model"].startswith("CatBoost"):
    raise ValueError("The current Gradio app expects CatBoost; update it for a new winner.")
if not SOURCE.exists():
    raise FileNotFoundError("Run python -m src.train_models first.")

# Verify the model's features before updating the Space copy.
info_path = SPACE / "model_info.json"
info = json.loads(info_path.read_text(encoding="utf-8"))
model = CatBoostClassifier()
model.load_model(str(SOURCE))
if model.feature_names_ != info["features"]:
    raise ValueError("The model inputs changed; review the Space form before deployment.")

# Keep the model, its checksum and its metrics together.
shutil.copy2(SOURCE, SPACE / "best_model.cbm")
# Keep the evidence tables shown in the app in sync with the new model.
for name in ["feature_importance.csv", "validation_models.csv", "holdout_selected_model.csv"]:
    shutil.copy2(ROOT / "reports" / "results" / name, SPACE / name)
info["model"] = result["Model"]
info["sha256"] = hashlib.sha256((SPACE / "best_model.cbm").read_bytes()).hexdigest()
info["metrics"] = {key: (value.item() if hasattr(value, "item") else value)
                   for key, value in result.to_dict().items()}
info_path.write_text(json.dumps(info, indent=2), encoding="utf-8")
print("Space model and metrics updated. Run tests before publishing.")
