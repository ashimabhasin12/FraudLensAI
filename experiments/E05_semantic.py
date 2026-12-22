from pathlib import Path
import time
import json
import joblib
import numpy as np
import pandas as pd
import torch

from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    average_precision_score,
    roc_auc_score,
    confusion_matrix
)

SEED = 42

np.random.seed(SEED)
torch.manual_seed(SEED)

OUTPUT = Path("results/E05")
MODELS = Path("models/E05")
CACHE = Path("data/processed/embeddings")

for folder in [OUTPUT, MODELS, CACHE]:
    folder.mkdir(parents=True, exist_ok=True)

train = pd.read_csv("data/processed/train.csv")
val = pd.read_csv("data/processed/validation.csv")

device = "cuda" if torch.cuda.is_available() else "cpu"

print("Using device:", device, flush=True)

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

encoder = SentenceTransformer(
    MODEL_NAME,
    device=device
)

def generate_embeddings(df, name):

    cache_file = CACHE / f"{name}_minilm.npz"

    hashes = df["text_hash"].astype(str).to_numpy(dtype=str)

    if cache_file.exists():
        with np.load(cache_file) as cached:
            if np.array_equal(cached["hashes"], hashes):
                print("Loading cached embeddings:", name)
                return cached["embeddings"]

    texts = df["text"].fillna("").tolist()

    print("Generating embeddings:", name, flush=True)

    embeddings = encoder.encode(
        texts,
        batch_size=32,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True
    )

    np.savez_compressed(
        cache_file,
        embeddings=embeddings,
        hashes=hashes
    )

    return embeddings

X_train = generate_embeddings(train, "train")
X_val = generate_embeddings(val, "validation")

y_train = train["fraudulent"]
y_val = val["fraudulent"]

print("Training embeddings:", X_train.shape)
print("Validation embeddings:", X_val.shape)

classifiers = {
    "MiniLM_Logistic_Regression": LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=SEED
    ),

    "MiniLM_Linear_SVM": LinearSVC(
        class_weight="balanced",
        random_state=SEED
    )
}

results = []

for name, model in classifiers.items():

    print("\nTRAINING:", name, flush=True)

    start = time.perf_counter()

    model.fit(X_train, y_train)

    training_time = time.perf_counter() - start

    predictions = model.predict(X_val)

    if hasattr(model, "predict_proba"):
        scores = model.predict_proba(X_val)[:, 1]
    else:
        scores = model.decision_function(X_val)

    tn, fp, fn, tp = confusion_matrix(
        y_val, predictions, labels=[0, 1]
    ).ravel()

    metrics = {
        "model": name,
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
        "training_seconds": training_time
    }

    results.append(metrics)

    joblib.dump(model, MODELS / f"{name}.joblib")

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

results_df = pd.DataFrame(results)

results_df.to_csv(
    OUTPUT / "semantic_results.csv",
    index=False
)

metadata = {
    "encoder": MODEL_NAME,
    "device": device,
    "random_seed": SEED,
    "embedding_dimensions": int(X_train.shape[1]),
    "max_sequence_length": encoder.max_seq_length,
    "training_records": len(train),
    "validation_records": len(val)
}

with open(
    OUTPUT / "experiment_metadata.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(metadata, f, indent=4)

print("\nFINAL SEMANTIC RESULTS")
print(results_df.round(4).to_string(index=False))

print("\nE05 completed successfully.")

