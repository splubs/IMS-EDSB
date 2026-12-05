"""Check that the published model matches the evaluated model."""
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
SPACE = ROOT / "space"
info = json.loads((SPACE / "model_info.json").read_text(encoding="utf-8"))
file_hash = hashlib.sha256((SPACE / "best_model.cbm").read_bytes()).hexdigest()

# Minimum bar for publishing a retrained model; agreed by the group, not tuned on the test set.
assert file_hash == info["sha256"], "The model differs from the documented version"
assert info["metrics"]["PR_AUC"] >= 0.60, "PR-AUC below the release threshold"
assert info["metrics"]["Lift_at_10pct"] >= 1.20, "Top-10% lift below the threshold"
print("Quality gate passed: model hash and saved holdout metrics")
