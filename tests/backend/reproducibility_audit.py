import sys
import json
import hashlib
import platform
import importlib.metadata
from pathlib import Path
from datetime import datetime, timezone

import pandas as pd

from backend.services.inference import MODEL_NAMES

ROOT = Path.cwd()
OUTPUT = ROOT / "results/backend"
OUTPUT.mkdir(parents=True, exist_ok=True)


def sha256(path):

    digest = hashlib.sha256()

    with open(path, "rb") as f:

        for block in iter(lambda: f.read(1048576), b""):
            digest.update(block)

    return digest.hexdigest()


artifacts = []

for model in MODEL_NAMES:

    folder = (
        "E11F"
        if model.startswith(("G11", "G12"))
        else "E11D"
    )

    path = ROOT / "models" / folder / f"{model}.joblib"

    artifacts.append({
        "model": model,
        "path": str(path.relative_to(ROOT)),
        "exists": path.exists(),
        "size_bytes": path.stat().st_size if path.exists() else None,
        "sha256": sha256(path) if path.exists() else None
    })


packages = {}

for package in [
    "numpy",
    "pandas",
    "scipy",
    "scikit-learn",
    "joblib",
    "torch",
    "sentence-transformers",
    "fastapi",
    "uvicorn",
    "pydantic",
    "pytest",
    "httpx",
    "streamlit"
]:

    try:
        packages[package] = importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        packages[package] = "NOT INSTALLED"


required_files = [
    "backend/main.py",
    "backend/services/inference.py",
    "backend/database/storage.py",
    "knowledge_base/fraud_rules.json",
    "knowledge_base/fraud_rules_v2.json",
    "knowledge_base/rule_provenance.csv",
    "knowledge_base/source_registry.csv",
    "data/processed/grouped/train.csv",
    "data/processed/grouped/validation.csv",
    "data/processed/grouped/test.csv",
    "results/E11D/grouped_model_results.csv",
    "results/E11F/grouped_model_results.csv",
    "results/E12/bootstrap_confidence_intervals.csv",
    "results/E13/error_summary.csv",
    "results/E14/computational_performance.csv",
    "results/E15/external_generalization_results.csv",
    "results/backend/test_report.xml",
    "results/backend/security_load_report.json",
    "results/backend/prediction_parity_summary.json",
    "requirements-lock.txt"
]

files = []

for filename in required_files:

    path = ROOT / filename

    files.append({
        "file": filename,
        "exists": path.exists(),
        "sha256": sha256(path) if path.exists() else None
    })


report = {
    "project": "FraudLensAI",
    "audit_timestamp": datetime.now(timezone.utc).isoformat(),
    "environment": {
        "python": sys.version,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "architecture": platform.machine()
    },
    "dependencies": packages,
    "models_expected": len(MODEL_NAMES),
    "models_available": sum(a["exists"] for a in artifacts),
    "required_files": len(files),
    "available_files": sum(f["exists"] for f in files),
    "missing_files": [
        f["file"] for f in files if not f["exists"]
    ]
}

pd.DataFrame(artifacts).to_csv(
    OUTPUT / "model_artifact_manifest.csv",
    index=False
)

pd.DataFrame(files).to_csv(
    OUTPUT / "reproducibility_file_manifest.csv",
    index=False
)

with open(
    OUTPUT / "reproducibility_audit.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(report, f, indent=2)

print(json.dumps(report, indent=2))

if report["missing_files"] or (
    report["models_available"] != report["models_expected"]
):
    raise SystemExit(1)

print("\nReproducibility artifact audit passed.")
