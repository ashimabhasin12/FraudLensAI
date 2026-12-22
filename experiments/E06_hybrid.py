from pathlib import Path
import sys
import json
import time
import joblib
import numpy as np
import pandas as pd

from scipy.sparse import hstack, csr_matrix

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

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

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1])
)

from src.knowledge_engine import FraudKnowledgeEngine

SEED = 42

OUTPUT = Path("results/E06")
MODELS = Path("models/E06")
CACHE = Path("data/processed/embeddings")

OUTPUT.mkdir(parents=True, exist_ok=True)
MODELS.mkdir(parents=True, exist_ok=True)

train = pd.read_csv("data/processed/train.csv")
val = pd.read_csv("data/processed/validation.csv")

y_train = train["fraudulent"]
y_val = val["fraudulent"]

print("Building lexical features...", flush=True)

vectorizer = TfidfVectorizer(
    max_features=20000,
    ngram_range=(1, 2),
    min_df=2,
    sublinear_tf=True
)

X_train_text = vectorizer.fit_transform(
    train["text"].fillna("")
)

X_val_text = vectorizer.transform(
    val["text"].fillna("")
)

print("Loading semantic embeddings...", flush=True)

def load_embeddings(name, df):

    path = CACHE / f"{name}_minilm.npz"

    with np.load(path) as cached:

        hashes = df["text_hash"].astype(str).to_numpy(dtype=str)

        if not np.array_equal(cached["hashes"], hashes):
            raise ValueError(
                f"Embedding cache mismatch: {name}"
            )

        return cached["embeddings"]

X_train_sem = load_embeddings("train", train)
X_val_sem = load_embeddings("validation", val)

print("Extracting knowledge features...", flush=True)

engine = FraudKnowledgeEngine()

def knowledge_features(df):

    records = []

    for text in df["text"].fillna(""):

        result = engine.analyze(text)

        records.append([
            result["features"][rule["id"]]
            for rule in engine.rules
        ] + [
            result["knowledge_score"],
            result["matched_rules"]
        ])

    return np.array(records, dtype=float)

X_train_knowledge = knowledge_features(train)
X_val_knowledge = knowledge_features(val)

scaler = StandardScaler()

X_train_knowledge = scaler.fit_transform(
    X_train_knowledge
)

X_val_knowledge = scaler.transform(
    X_val_knowledge
)

print("Combining feature representations...", flush=True)

X_train = hstack([
    X_train_text,
    csr_matrix(X_train_sem),
    csr_matrix(X_train_knowledge)
]).tocsr()

X_val = hstack([
    X_val_text,
    csr_matrix(X_val_sem),
    csr_matrix(X_val_knowledge)
]).tocsr()

print("Training matrix:", X_train.shape)
print("Validation matrix:", X_val.shape)

model = LogisticRegression(
    max_iter=3000,
    class_weight="balanced",
    random_state=SEED
)

print("Training FraudLensAI...", flush=True)

start = time.perf_counter()

model.fit(X_train, y_train)

training_time = time.perf_counter() - start

scores = model.predict_proba(X_val)[:, 1]

precision, recall, thresholds = precision_recall_curve(
    y_val, scores
)

f1_values = (
    2 * precision[:-1] * recall[:-1]
    / (precision[:-1] + recall[:-1] + 1e-12)
)

best_threshold = float(
    thresholds[np.argmax(f1_values)]
)

predictions = (
    scores >= best_threshold
).astype(int)

tn, fp, fn, tp = confusion_matrix(
    y_val, predictions, labels=[0, 1]
).ravel()

metrics = {
    "model": "FraudLensAI_Hybrid",
    "threshold": best_threshold,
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
    "false_positive_rate": fp / (fp + tn),
    "true_negatives": int(tn),
    "false_positives": int(fp),
    "false_negatives": int(fn),
    "true_positives": int(tp),
    "training_seconds": training_time,
    "lexical_features": X_train_text.shape[1],
    "semantic_features": X_train_sem.shape[1],
    "knowledge_features": X_train_knowledge.shape[1],
    "total_features": X_train.shape[1]
}

joblib.dump(
    {
        "classifier": model,
        "vectorizer": vectorizer,
        "knowledge_scaler": scaler,
        "threshold": best_threshold,
        "encoder": "sentence-transformers/all-MiniLM-L6-v2",
        "rule_ids": [rule["id"] for rule in engine.rules]
    },
    MODELS / "fraudlens_hybrid.joblib"
)

pd.DataFrame([metrics]).to_csv(
    OUTPUT / "hybrid_results.csv",
    index=False
)

evidence = [
    json.dumps(engine.analyze(text)["evidence"])
    for text in val["text"].fillna("")
]

pd.DataFrame({
    "text_hash": val["text_hash"],
    "actual": y_val,
    "predicted": predictions,
    "score": scores,
    "rule_evidence": evidence
}).to_csv(
    OUTPUT / "hybrid_predictions.csv",
    index=False
)

with open(
    OUTPUT / "hybrid_results.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(metrics, f, indent=4)

print("\nFRAUDLENSAI HYBRID RESULTS")
print(json.dumps(metrics, indent=4))

print("\nE06 completed successfully.")

