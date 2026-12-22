from pathlib import Path
import sys
import json
import pandas as pd

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1])
)

from src.knowledge_engine import FraudKnowledgeEngine

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    average_precision_score,
    roc_auc_score
)

OUTPUT = Path("results/E04")
OUTPUT.mkdir(parents=True, exist_ok=True)

engine = FraudKnowledgeEngine()

val = pd.read_csv("data/processed/validation.csv")

records = []

for _, row in val.iterrows():

    result = engine.analyze(row["text"])

    records.append({
        "text_hash": row["text_hash"],
        "actual": row["fraudulent"],
        "knowledge_score": result["knowledge_score"],
        "matched_rules": result["matched_rules"],
        "evidence": json.dumps(result["evidence"]),
        **result["features"]
    })

df = pd.DataFrame(records)

df.to_csv(
    OUTPUT / "knowledge_predictions.csv",
    index=False
)

results = []

for threshold in range(1, 23):

    predictions = (
        df["knowledge_score"] >= threshold
    ).astype(int)

    results.append({
        "threshold": threshold,
        "accuracy": accuracy_score(
            df["actual"], predictions
        ),
        "precision": precision_score(
            df["actual"], predictions,
            zero_division=0
        ),
        "recall": recall_score(
            df["actual"], predictions,
            zero_division=0
        ),
        "f1": f1_score(
            df["actual"], predictions,
            zero_division=0
        ),
        "mcc": matthews_corrcoef(
            df["actual"], predictions
        )
    })

results = pd.DataFrame(results)

results = results.sort_values(
    ["f1", "precision", "threshold"],
    ascending=[False, False, True]
)

results.to_csv(
    OUTPUT / "threshold_comparison.csv",
    index=False
)

best = results.iloc[0].to_dict()

best["average_precision"] = average_precision_score(
    df["actual"], df["knowledge_score"]
)

best["roc_auc"] = roc_auc_score(
    df["actual"], df["knowledge_score"]
)

with open(
    OUTPUT / "knowledge_results.json",
    "w"
) as f:
    json.dump(best, f, indent=4)

print("\nKNOWLEDGE ENGINE RESULTS")
print(json.dumps(best, indent=4))

print("\nRULE ACTIVATION COUNTS")

for rule in engine.rules:
    print(
        rule["id"],
        rule["indicator"],
        int(df[rule["id"]].sum())
    )

print("\nE04 completed successfully.")

