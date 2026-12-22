from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    average_precision_score,
    roc_auc_score,
    precision_recall_curve
)

sys.path.insert(0, str(Path.cwd()))

from src.knowledge_engine import FraudKnowledgeEngine
from src.knowledge_engine_v2 import FraudKnowledgeEngineV2

OUTPUT = Path("results/E11B")
MODELS = Path("models/E11B")

OUTPUT.mkdir(parents=True, exist_ok=True)
MODELS.mkdir(parents=True, exist_ok=True)

train = pd.read_csv("data/processed/train.csv")
val = pd.read_csv("data/processed/validation.csv")

y_train = train["fraudulent"].to_numpy()
y_val = val["fraudulent"].to_numpy()

engines = {
    "Knowledge_V1": FraudKnowledgeEngine(),
    "Knowledge_V2": FraudKnowledgeEngineV2()
}

results = []
coverage = []

for name, engine in engines.items():

    print("\nEvaluating:", name, flush=True)

    def extract(df, split):

        records = [
            engine.analyze(text)
            for text in df["text"].fillna("")
        ]

        features = pd.DataFrame([
            item["features"]
            for item in records
        ])

        matched = np.array([
            item["matched_rules"]
            for item in records
        ])

        actual = df["fraudulent"].to_numpy()

        coverage.append({
            "model": name,
            "split": split,
            "fraud_coverage": float(
                (matched[actual == 1] > 0).mean()
            ),
            "legitimate_coverage": float(
                (matched[actual == 0] > 0).mean()
            )
        })

        features.to_csv(
            OUTPUT / f"{name}_{split}_features.csv",
            index=False
        )

        return features

    X_train = extract(train, "train")
    X_val = extract(val, "validation")

    X_val = X_val.reindex(
        columns=X_train.columns,
        fill_value=0
    )

    model = LogisticRegression(
        max_iter=3000,
        class_weight="balanced",
        random_state=42
    )

    model.fit(X_train, y_train)

    scores = model.predict_proba(X_val)[:, 1]

    p, r, thresholds = precision_recall_curve(
        y_val, scores
    )

    f1_values = (
        2 * p[:-1] * r[:-1] /
        (p[:-1] + r[:-1] + 1e-12)
    )

    threshold = float(
        thresholds[np.argmax(f1_values)]
    )

    predicted = (scores >= threshold).astype(int)

    results.append({
        "model": name,
        "features": X_train.shape[1],
        "accuracy": accuracy_score(y_val, predicted),
        "precision": precision_score(
            y_val, predicted, zero_division=0
        ),
        "recall": recall_score(
            y_val, predicted, zero_division=0
        ),
        "f1": f1_score(
            y_val, predicted, zero_division=0
        ),
        "mcc": matthews_corrcoef(y_val, predicted),
        "average_precision": average_precision_score(
            y_val, scores
        ),
        "roc_auc": roc_auc_score(y_val, scores),
        "threshold": threshold
    })

    pd.DataFrame({
        "feature": X_train.columns,
        "coefficient": model.coef_[0]
    }).sort_values(
        "coefficient",
        ascending=False
    ).to_csv(
        OUTPUT / f"{name}_feature_weights.csv",
        index=False
    )

    pd.DataFrame({
        "text_hash": val["text_hash"],
        "actual": y_val,
        "predicted": predicted,
        "score": scores
    }).to_csv(
        OUTPUT / f"{name}_predictions.csv",
        index=False
    )

    joblib.dump({
        "classifier": model,
        "features": list(X_train.columns),
        "threshold": threshold
    }, MODELS / f"{name}.joblib")

pd.DataFrame(results).to_csv(
    OUTPUT / "knowledge_comparison.csv",
    index=False
)

pd.DataFrame(coverage).to_csv(
    OUTPUT / "coverage_comparison.csv",
    index=False
)

print("\nKNOWLEDGE ENGINE COMPARISON")
print(pd.DataFrame(results).round(4).to_string(index=False))

print("\nCOVERAGE COMPARISON")
print(pd.DataFrame(coverage).round(4).to_string(index=False))

print("\nE11B completed successfully.")

