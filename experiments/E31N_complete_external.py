from pathlib import Path
import numpy as np
import pandas as pd
import sys
import joblib
from scipy.sparse import csr_matrix, hstack
sys.path.insert(0, str(Path.cwd()))
from src.knowledge_engine_v2 import FraudKnowledgeEngineV2

from sklearn.metrics import (
    accuracy_score, precision_score,
    recall_score, f1_score,
    average_precision_score, roc_auc_score,
    confusion_matrix
)

OUT = Path("results/E31N/E31G")
OUT.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 123, 2027, 3407, 5678]

df = pd.read_csv(
    "data/raw/real_world/E31_external_audited.csv"
)

texts = df["text"].fillna("").astype(str).tolist()
y = df["label"].astype(int).to_numpy()

engine = FraudKnowledgeEngineV2()
raw = pd.DataFrame([
    engine.analyze(t)["features"] for t in texts
])
rows = []

for seed in SEEDS:

    print("Evaluating seed:", seed, flush=True)

    bundle = joblib.load(
        f"models/E25/{seed}_A05_Complete.joblib"
    )
    features = {
        "lexical": bundle["vectorizer"].transform(texts)
    }
    for category, cols in bundle["columns"].items():
        features[category] = csr_matrix(
            bundle["scalers"][category].transform(
                raw[cols].to_numpy()
            )
        )
    X = hstack([
        features[p] for p in bundle["components"]
    ]).tocsr()
    model = bundle["classifier"]
    assert X.shape[1] == model.n_features_in_
    threshold = float(bundle["threshold"])
    scores = model.decision_function(X)
    pred = (scores >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y, pred, labels=[0,1]
    ).ravel()

    rows.append({
        "seed": seed,
        "model": "FraudLensAI",
        "records": len(y),
        "threshold": threshold,
        "accuracy": accuracy_score(y,pred),
        "precision": precision_score(y,pred,zero_division=0),
        "recall": recall_score(y,pred,zero_division=0),
        "f1": f1_score(y,pred,zero_division=0),
        "average_precision": average_precision_score(y,scores),
        "roc_auc": roc_auc_score(y,scores),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "FPR": fp/(fp+tn)
    })

    pd.DataFrame({
        "record_id": df["record_id"],
        "actual": y,
        "score": scores,
        "predicted": pred
    }).to_csv(
        OUT / f"{seed}_predictions.csv",
        index=False
    )

    pd.DataFrame(rows).to_csv(
        OUT / "metrics_per_seed.csv",
        index=False
    )

    print("Seed complete:", seed, flush=True)

    del model

results = pd.DataFrame(rows)

summary = results[[
    "accuracy", "precision", "recall", "f1",
    "average_precision", "roc_auc", "FPR"
]].agg(["mean", "std"])

summary.to_csv(OUT / "summary.csv")

print("\nPER-SEED RESULTS")
print(results.round(4).to_string(index=False))

print("\nSUMMARY")
print(summary.round(4).to_string())

print("\nE31G COMPLETE")
