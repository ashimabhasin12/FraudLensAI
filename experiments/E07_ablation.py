from pathlib import Path
import sys
import time
import joblib
import json
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    average_precision_score,
    roc_auc_score,
    precision_recall_curve,
    confusion_matrix
)

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1])
)

from src.knowledge_engine import FraudKnowledgeEngine

SEED = 42

OUTPUT = Path("results/E07")
MODELS = Path("models/E07")
FIGURES = Path("figures/E07")
CACHE = Path("data/processed/embeddings")

for folder in [OUTPUT, MODELS, FIGURES]:
    folder.mkdir(parents=True, exist_ok=True)

train = pd.read_csv("data/processed/train.csv")
val = pd.read_csv("data/processed/validation.csv")

y_train = train["fraudulent"]
y_val = val["fraudulent"]

print("Preparing lexical features...", flush=True)

vectorizer = TfidfVectorizer(
    max_features=20000,
    ngram_range=(1, 2),
    min_df=2,
    sublinear_tf=True
)

train_lex = vectorizer.fit_transform(
    train["text"].fillna("")
)

val_lex = vectorizer.transform(
    val["text"].fillna("")
)

print("Loading semantic features...", flush=True)

def load_embeddings(name, df):

    with np.load(CACHE / f"{name}_minilm.npz") as cache:

        hashes = df["text_hash"].astype(str).to_numpy(dtype=str)

        if not np.array_equal(cache["hashes"], hashes):
            raise ValueError(f"Embedding mismatch: {name}")

        return csr_matrix(cache["embeddings"])

train_sem = load_embeddings("train", train)
val_sem = load_embeddings("validation", val)

print("Preparing knowledge features...", flush=True)

engine = FraudKnowledgeEngine()

def knowledge_features(df):

    rows = []

    for text in df["text"].fillna(""):

        result = engine.analyze(text)

        rows.append([
            result["features"][rule["id"]]
            for rule in engine.rules
        ] + [
            result["knowledge_score"],
            result["matched_rules"]
        ])

    return np.array(rows, dtype=float)

scaler = StandardScaler()

train_know = csr_matrix(
    scaler.fit_transform(knowledge_features(train))
)

val_know = csr_matrix(
    scaler.transform(knowledge_features(val))
)

train_features = {
    "lexical": train_lex,
    "semantic": train_sem,
    "knowledge": train_know
}

val_features = {
    "lexical": val_lex,
    "semantic": val_sem,
    "knowledge": val_know
}

configurations = {
    "A01_Lexical": ["lexical"],
    "A02_Semantic": ["semantic"],
    "A03_Knowledge": ["knowledge"],
    "A04_Lexical_Semantic": ["lexical", "semantic"],
    "A05_Lexical_Knowledge": ["lexical", "knowledge"],
    "A06_Semantic_Knowledge": ["semantic", "knowledge"],
    "A07_Full_FraudLensAI": [
        "lexical", "semantic", "knowledge"
    ]
}

results = []

for name, components in configurations.items():

    print("\n" + "=" * 60)
    print("TRAINING:", name, flush=True)

    X_train = hstack([
        train_features[c] for c in components
    ]).tocsr()

    X_val = hstack([
        val_features[c] for c in components
    ]).tocsr()

    model = LogisticRegression(
        max_iter=3000,
        class_weight="balanced",
        random_state=SEED
    )

    start = time.perf_counter()

    model.fit(X_train, y_train)

    training_time = time.perf_counter() - start

    scores = model.predict_proba(X_val)[:, 1]

    p, r, thresholds = precision_recall_curve(
        y_val, scores
    )

    f1_values = (
        2 * p[:-1] * r[:-1]
        / (p[:-1] + r[:-1] + 1e-12)
    )

    threshold = float(
        thresholds[np.argmax(f1_values)]
    )

    predictions = (scores >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_val, predictions, labels=[0, 1]
    ).ravel()

    metrics = {
        "configuration": name,
        "components": "+".join(components),
        "features": X_train.shape[1],
        "threshold": threshold,
        "accuracy": accuracy_score(y_val, predictions),
        "precision": precision_score(
            y_val, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_val, predictions, zero_division=0
        ),
        "f1": f1_score(
            y_val, predictions, zero_division=0
        ),
        "mcc": matthews_corrcoef(y_val, predictions),
        "average_precision": average_precision_score(
            y_val, scores
        ),
        "roc_auc": roc_auc_score(y_val, scores),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "training_seconds": training_time
    }

    results.append(metrics)

    joblib.dump({
        "classifier": model,
        "components": components,
        "threshold": threshold,
        "vectorizer": vectorizer,
        "knowledge_scaler": scaler,
        "rule_ids": [rule["id"] for rule in engine.rules],
        "encoder": "sentence-transformers/all-MiniLM-L6-v2"
    }, MODELS / f"{name}.joblib")

    pd.DataFrame({
        "text_hash": val["text_hash"],
        "actual": y_val,
        "predicted": predictions,
        "score": scores
    }).to_csv(
        OUTPUT / f"{name}_predictions.csv",
        index=False
    )

    print(json.dumps(metrics, indent=2))

    pd.DataFrame(results).to_csv(
        OUTPUT / "ablation_results.csv",
        index=False
    )

results_df = pd.DataFrame(results)

full = results_df[
    results_df["configuration"] == "A07_Full_FraudLensAI"
].iloc[0]

results_df["f1_difference_from_full"] = (
    results_df["f1"] - full["f1"]
)

results_df["ap_difference_from_full"] = (
    results_df["average_precision"]
    - full["average_precision"]
)

results_df.to_csv(
    OUTPUT / "ablation_results.csv",
    index=False
)

results_df.set_index("configuration")[
    ["precision", "recall", "f1", "average_precision"]
].plot(
    kind="bar",
    figsize=(13, 7)
)

plt.title("FraudLensAI: Component Ablation Study")
plt.ylabel("Performance")
plt.xlabel("Configuration")
plt.ylim(0, 1.05)
plt.xticks(rotation=25, ha="right")
plt.tight_layout()

plt.savefig(
    FIGURES / "ablation_comparison.png",
    dpi=300
)

plt.close()

print("\nFINAL ABLATION RESULTS")

print(results_df[
    [
        "configuration",
        "precision",
        "recall",
        "f1",
        "average_precision",
        "f1_difference_from_full"
    ]
].round(4).to_string(index=False))

print("\nE07 completed successfully.")

