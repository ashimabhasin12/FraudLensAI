from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import torch

from scipy.sparse import csr_matrix, hstack
from sentence_transformers import SentenceTransformer

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    average_precision_score,
    roc_auc_score,
    confusion_matrix,
    precision_recall_curve
)

import sys
sys.path.insert(0, str(Path.cwd()))

from src.knowledge_engine import FraudKnowledgeEngine

OUTPUT = Path("results/E10")
OUTPUT.mkdir(parents=True, exist_ok=True)

train = pd.read_csv("data/processed/train.csv")
val = pd.read_csv("data/processed/validation.csv")
test = pd.read_csv("data/processed/test.csv")

assert not set(train.text_hash) & set(test.text_hash)
assert not set(val.text_hash) & set(test.text_hash)
assert not set(train.text_hash) & set(val.text_hash)

texts = test["text"].fillna("").tolist()
y = test["fraudulent"].to_numpy()

print("Training records:", len(train))
print("Validation records:", len(val))
print("Test records:", len(test))
print("Fraudulent test records:", int(y.sum()))

results = []

def threshold_from_validation(actual, scores):

    p, r, t = precision_recall_curve(actual, scores)

    f = (
        2 * p[:-1] * r[:-1]
        / (p[:-1] + r[:-1] + 1e-12)
    )

    return float(t[np.argmax(f)])

def get_scores(model, X):

    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]

    return model.decision_function(X)

def evaluate(name, scores, threshold, predictions=None):

    scores = np.asarray(scores)

    if predictions is None:
        predictions = (scores >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y, predictions, labels=[0, 1]
    ).ravel()

    result = {
        "model": name,
        "threshold": threshold,
        "accuracy": accuracy_score(y, predictions),
        "precision": precision_score(
            y, predictions, zero_division=0
        ),
        "recall": recall_score(
            y, predictions, zero_division=0
        ),
        "f1": f1_score(
            y, predictions, zero_division=0
        ),
        "mcc": matthews_corrcoef(y, predictions),
        "average_precision": average_precision_score(
            y, scores
        ),
        "roc_auc": roc_auc_score(y, scores),
        "false_positive_rate": fp / max(fp + tn, 1),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp)
    }

    results.append(result)

    pd.DataFrame({
        "text_hash": test["text_hash"],
        "actual": y,
        "predicted": predictions,
        "score": scores
    }).to_csv(
        OUTPUT / f"{name}_predictions.csv",
        index=False
    )

    pd.DataFrame(results).to_csv(
        OUTPUT / "final_test_results.csv",
        index=False
    )

    print(
        f"{name}: F1={result['f1']:.4f}",
        flush=True
    )

def validation_threshold(folder, name):

    df = pd.read_csv(
        Path("results") / folder /
        f"{name}_predictions.csv"
    )

    return threshold_from_validation(
        df["actual"], df["score"]
    )

print("\nEvaluating classical baselines...")

for path in sorted(Path("models/E03").glob("*.joblib")):

    name = path.stem
    model = joblib.load(path)

    scores = get_scores(model, texts)

    if name == "Dummy":

        evaluate(
            name,
            scores,
            None,
            model.predict(texts)
        )

    else:

        threshold = validation_threshold("E03", name)

        evaluate(name, scores, threshold)

print("\nGenerating semantic embeddings...")

device = "cuda" if torch.cuda.is_available() else "cpu"

encoder = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2",
    device=device
)

X_semantic = encoder.encode(
    texts,
    batch_size=32,
    normalize_embeddings=True,
    convert_to_numpy=True,
    show_progress_bar=True
)

print("\nEvaluating semantic models...")

for path in sorted(Path("models/E05").glob("*.joblib")):

    name = path.stem
    model = joblib.load(path)

    scores = get_scores(model, X_semantic)

    threshold = validation_threshold("E05", name)

    evaluate(name, scores, threshold)

print("\nExtracting knowledge features...")

engine = FraudKnowledgeEngine()

knowledge = [
    engine.analyze(text)
    for text in texts
]

rule_scores = np.array([
    item["knowledge_score"]
    for item in knowledge
])

thresholds = pd.read_csv(
    "results/E04/threshold_comparison.csv"
)

best = thresholds.sort_values(
    ["f1", "precision", "threshold"],
    ascending=[False, False, True]
).iloc[0]

evaluate(
    "Knowledge_Only",
    rule_scores,
    float(best["threshold"])
)

def hybrid_features(bundle, components):

    matrices = []

    if "lexical" in components:

        matrices.append(
            bundle["vectorizer"].transform(texts)
        )

    if "semantic" in components:

        matrices.append(csr_matrix(X_semantic))

    if "knowledge" in components:

        rows = []

        for item in knowledge:

            matched = item["matched_rules"]

            count = (
                len(matched)
                if isinstance(matched, (list, dict))
                else matched
            )

            rows.append(
                [
                    item["features"].get(rule, 0)
                    for rule in bundle["rule_ids"]
                ]
                + [item["knowledge_score"], count]
            )

        X_knowledge = bundle[
            "knowledge_scaler"
        ].transform(np.asarray(rows))

        matrices.append(csr_matrix(X_knowledge))

    return hstack(matrices).tocsr()

print("\nEvaluating FraudLensAI...")

bundle = joblib.load(
    "models/E06/fraudlens_hybrid.joblib"
)

X = hybrid_features(
    bundle,
    ["lexical", "semantic", "knowledge"]
)

evaluate(
    "FraudLensAI_Hybrid",
    get_scores(bundle["classifier"], X),
    bundle["threshold"]
)

print("\nEvaluating ablation models...")

for path in sorted(Path("models/E07").glob("*.joblib")):

    bundle = joblib.load(path)

    X = hybrid_features(
        bundle,
        bundle["components"]
    )

    evaluate(
        path.stem,
        get_scores(bundle["classifier"], X),
        bundle["threshold"]
    )

df = pd.DataFrame(results).sort_values(
    "f1", ascending=False
)

df.to_csv(
    OUTPUT / "final_test_results.csv",
    index=False
)

print("\nFINAL HELD-OUT TEST RESULTS")
print(df.round(4).to_string(index=False))

print("\nE10 completed successfully.")

