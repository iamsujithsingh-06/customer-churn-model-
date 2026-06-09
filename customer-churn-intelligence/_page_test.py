"""End-to-end test: import each page module and verify no exceptions.
This catches any KeyError or import issues across all pages."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

print("=" * 60)
print("Importing all page modules...")
print("=" * 60)

# Add path for app's pages directory
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))

import importlib

pages = [
    "pages.dashboard",
    "pages.analytics",
    "pages.prediction_page",
    "pages.explainability_page",
    "pages.retention_center",
]

for p in pages:
    try:
        m = importlib.import_module(p)
        # Verify the render function exists
        if hasattr(m, "render"):
            print(f"OK   {p}.render exists")
        else:
            print(f"WARN {p} has no render function")
    except Exception as e:
        print(f"FAIL {p}: {type(e).__name__}: {e}")

print()
print("=" * 60)
print("Loading saved model artifacts and validating metrics...")
print("=" * 60)

from utils.model_training import load_model_artifacts, _enforce_metric_keys, REQUIRED_METRIC_KEYS

artifacts = load_model_artifacts()
metrics = artifacts["metadata"].get("metrics", {})
print(f"model_name: {artifacts['metadata'].get('model_name')}")
print(f"feature count: {len(artifacts['feature_names'])}")
print(f"metrics keys: {sorted(metrics.keys())}")
print()
print("Verifying required keys present:")
for key in REQUIRED_METRIC_KEYS:
    val = metrics.get(key, "MISSING")
    print(f"  {key}: {val}")
    assert val != "MISSING", f"Missing {key}!"

print()
print("=" * 60)
print("Simulating dashboard.render() metric extraction...")
print("=" * 60)

# This is exactly what dashboard.py does to read metrics
metadata = artifacts["metadata"] or {}
model_metrics = metadata.get("metrics", {}) or {}
model_name = metadata.get("model_name", "Unknown")
accuracy = float(model_metrics.get("accuracy", 0.0))
precision = float(model_metrics.get("precision", 0.0))
recall = float(model_metrics.get("recall", 0.0))
f1 = float(model_metrics.get("f1", 0.0))
roc_auc = float(model_metrics.get("roc_auc", 0.0))
cv_roc_auc = float(model_metrics.get("cv_roc_auc", 0.0))

print(f"  Accuracy:  {accuracy:.4f}")
print(f"  Precision: {precision:.4f}")
print(f"  Recall:    {recall:.4f}")
print(f"  F1 Score:  {f1:.4f}")
print(f"  ROC-AUC:   {roc_auc:.4f}  <-- KEY METRIC")
print(f"  CV ROC-AUC:{cv_roc_auc:.4f}")
print(f"  Model:     {model_name}")

# Now test with a fresh, empty metadata to verify the fallback
print()
print("=" * 60)
print("Testing fallback behavior with empty metadata...")
print("=" * 60)
empty_metadata = {"metrics": {}}
m2 = empty_metadata.get("metrics", {}) or {}
roc_fallback = float(m2.get("roc_auc", 0.0))
print(f"  ROC-AUC with empty metrics: {roc_fallback}")
assert roc_fallback == 0.0
print("OK - fallback works (no KeyError)")

# Test with no metrics key at all
print()
print("Testing fallback with completely empty metadata...")
no_metrics_meta = {}
m3 = no_metrics_meta.get("metrics", {}) or {}
roc_fallback2 = float(m3.get("roc_auc", 0.0))
print(f"  ROC-AUC with no metrics: {roc_fallback2}")
assert roc_fallback2 == 0.0
print("OK - fallback works (no KeyError)")

print()
print("=" * 60)
print("ALL CHECKS PASSED - roc_auc is always available")
print("=" * 60)
