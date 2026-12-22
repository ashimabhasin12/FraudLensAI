from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd

from sklearn.metrics import confusion_matrix

sys.path.insert(0, str(Path.cwd()))

from src.knowledge_engine import FraudKnowledgeEngine
from src.knowledge_engine_v2 import FraudKnowledgeEngineV2

OUTPUT = Path("results/E13")
PRIVATE = Path("data/processed/error_review")

OUTPUT.mkdir(parents=True, exist_ok=True)
PRIVATE.mkdir(parents=True, exist_ok=True)

test = pd.read_csv(
    "data/processed/grouped/test.csv"
)

assert test["text_hash"].is_unique

test = test.set_index("text_hash")

engine_v1 = FraudKnowledgeEngine()
engine_v2 = FraudKnowledgeEngineV2()

models = [
    "G01_Linear_SVM",
    "G02_Logistic_Regression",
    "G03_Semantic",
    "G04_Knowledge_V1",
    "G05_Knowledge_V2",
    "G06_Lexical_Semantic",
    "G07_Lexical_Knowledge_V1",
    "G08_Lexical_Knowledge_V2",
    "G09_Hybrid_V1",
    "G10_Hybrid_V2",
    "G11_SVM_Knowledge_V2",
    "G12_SVM_Full_V2"
]

predictions = {}
summary = []
error_records = []

print("Extracting knowledge indicators...", flush=True)

v1 = [
    engine_v1.analyze(text)
    for text in test["text"].fillna("")
]

v2 = [
    engine_v2.analyze(text)
    for text in test["text"].fillna("")
]

actual = test["fraudulent"].to_numpy()

for name in models:

    print("Analyzing:", name, flush=True)

    folder = (
        "E11F"
        if name.startswith(("G11", "G12"))
        else "E11D"
    )

    df = pd.read_csv(
        f"results/{folder}/{name}_test_predictions.csv"
    )

    assert df["text_hash"].is_unique
    assert set(df["text_hash"]) == set(test.index)

    df = df.set_index("text_hash").loc[test.index]

    assert np.array_equal(df["actual"], actual)

    pred = df["predicted"].to_numpy()

    predictions[name] = pred

    tn, fp, fn, tp = confusion_matrix(
        actual, pred, labels=[0, 1]
    ).ravel()

    summary.append({
        "model": name,
        "true_positive": int(tp),
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "total_errors": int(fp + fn),
        "false_positive_rate": fp / max(fp + tn, 1),
        "false_negative_rate": fn / max(fn + tp, 1)
    })

    for i in np.flatnonzero(actual != pred):

        error_records.append({
            "model": name,
            "text_hash": test.index[i],
            "group_id": test.iloc[i]["group_id"],
            "error_type": (
                "False_Negative"
                if actual[i] == 1
                else "False_Positive"
            ),
            "score": float(df.iloc[i]["score"]),
            "word_count": len(
                str(test.iloc[i]["text"]).split()
            ),
            "v1_matched_rules": v1[i]["matched_rules"],
            "v2_matched_rules": v2[i]["matched_rules"],
            "v2_rule_ids": json.dumps([
                item["rule_id"]
                for item in v2[i]["evidence"]
            ])
        })

summary_df = pd.DataFrame(summary)

summary_df.to_csv(
    OUTPUT / "error_summary.csv",
    index=False
)

errors = pd.DataFrame(error_records)

errors.to_csv(
    OUTPUT / "error_records.csv",
    index=False
)

comparisons = [
    ("G02_Logistic_Regression", "G07_Lexical_Knowledge_V1"),
    ("G02_Logistic_Regression", "G08_Lexical_Knowledge_V2"),
    ("G09_Hybrid_V1", "G10_Hybrid_V2"),
    ("G06_Lexical_Semantic", "G10_Hybrid_V2"),
    ("G01_Linear_SVM", "G12_SVM_Full_V2")
]

changes = []

for baseline, candidate in comparisons:

    a = predictions[baseline]
    b = predictions[candidate]

    changes.append({
        "baseline": baseline,
        "candidate": candidate,
        "corrected_false_negatives": int(
            ((actual == 1) & (a == 0) & (b == 1)).sum()
        ),
        "introduced_false_negatives": int(
            ((actual == 1) & (a == 1) & (b == 0)).sum()
        ),
        "corrected_false_positives": int(
            ((actual == 0) & (a == 1) & (b == 0)).sum()
        ),
        "introduced_false_positives": int(
            ((actual == 0) & (a == 0) & (b == 1)).sum()
        ),
        "total_corrected": int(
            ((a != actual) & (b == actual)).sum()
        ),
        "total_introduced": int(
            ((a == actual) & (b != actual)).sum()
        )
    })

changes_df = pd.DataFrame(changes)

changes_df.to_csv(
    OUTPUT / "error_transitions.csv",
    index=False
)

matrix = pd.DataFrame({
    "text_hash": test.index,
    "group_id": test["group_id"].to_numpy(),
    "actual": actual,
    **predictions
})

matrix["models_incorrect"] = sum(
    (pred != actual).astype(int)
    for pred in predictions.values()
)

matrix.to_csv(
    OUTPUT / "prediction_agreement.csv",
    index=False
)

hard = matrix[
    matrix["models_incorrect"] >= 9
].copy()

hard.to_csv(
    OUTPUT / "difficult_records.csv",
    index=False
)

review = errors.merge(
    test[["text"]].reset_index(),
    on="text_hash"
)

review["review_category"] = ""
review["review_notes"] = ""

review.to_csv(
    PRIVATE / "manual_error_review.csv",
    index=False
)

print("\nERROR SUMMARY")
print(summary_df.round(4).to_string(index=False))

print("\nERROR TRANSITIONS")
print(changes_df.to_string(index=False))

print("\nDIFFICULT RECORDS:", len(hard))

print("\nE13 completed successfully.")

