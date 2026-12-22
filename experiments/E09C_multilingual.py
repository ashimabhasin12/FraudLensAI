from pathlib import Path
import re
import json
import time
import joblib
import numpy as np
import pandas as pd
import torch

from sentence_transformers import SentenceTransformer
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

SEED = 42

np.random.seed(SEED)
torch.manual_seed(SEED)

OUTPUT = Path("results/E09C")
MODELS = Path("models/E09C")
CACHE = Path("data/processed/embeddings")

for folder in [OUTPUT, MODELS, CACHE]:
    folder.mkdir(parents=True, exist_ok=True)

train = pd.read_csv("data/processed/train.csv")
val = pd.read_csv("data/processed/validation.csv")

external = pd.read_csv(
    "data/processed/external_screened.csv"
)

external["label"] = (
    external["label"].str.strip().str.lower()
)

external = external[
    external["label"].isin(["scam", "ham"])
].copy()

external["normalized"] = (
    external["message"].astype(str)
    .str.lower()
    .str.replace(r"\s+", " ", regex=True)
    .str.strip()
)

conflicts = external.groupby(
    "normalized"
)["label"].nunique()

external = external[
    ~external["normalized"].isin(
        conflicts[conflicts > 1].index
    )
].drop_duplicates("normalized").reset_index(drop=True)

external["actual"] = external["label"].map({
    "ham": 0,
    "scam": 1
})

external["bengali_script"] = external["message"].apply(
    lambda t: bool(
        re.search(r"[\u0980-\u09FF]", str(t))
    )
)

device = "cuda" if torch.cuda.is_available() else "cpu"

print("Device:", device)
print("External records:", len(external))

encoders = {
    "English_MiniLM":
        "sentence-transformers/all-MiniLM-L6-v2",

    "Multilingual_MiniLM":
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
}

results = []

def embeddings(encoder, df, split, name):

    cache_name = (
        f"{split}_minilm.npz"
        if name == "English_MiniLM"
        else f"{split}_multilingual.npz"
    )

    path = CACHE / cache_name

    hashes = df["text_hash"].astype(str).to_numpy(dtype=str)

    if path.exists():

        with np.load(path) as cache:

            if np.array_equal(cache["hashes"], hashes):

                print("Loading cached embeddings:", path)

                return cache["embeddings"]

    X = encoder.encode(
        df["text"].fillna("").tolist(),
        batch_size=32,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True
    )

    np.savez_compressed(
        path,
        embeddings=X,
        hashes=hashes
    )

    return X

def evaluate(name, group, y, scores, threshold):

    y = np.asarray(y)

    if len(y) == 0:
        return

    predictions = (scores >= threshold).astype(int)

    metrics = {
        "model": name,
        "group": group,
        "records": len(y),
        "positive_records": int(y.sum()),
        "negative_records": int((y == 0).sum()),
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
        "average_precision": (
            average_precision_score(y, scores)
            if len(np.unique(y)) == 2 else None
        ),
        "roc_auc": (
            roc_auc_score(y, scores)
            if len(np.unique(y)) == 2 else None
        )
    }

    results.append(metrics)

    print(json.dumps(metrics, indent=4))

for name, model_name in encoders.items():

    print("\n" + "=" * 60)
    print("ENCODER:", name, flush=True)

    encoder = SentenceTransformer(
        model_name,
        device=device
    )

    X_train = embeddings(
        encoder, train, "train", name
    )

    X_val = embeddings(
        encoder, val, "validation", name
    )

    classifier = LogisticRegression(
        max_iter=3000,
        class_weight="balanced",
        random_state=SEED
    )

    classifier.fit(
        X_train,
        train["fraudulent"]
    )

    val_scores = classifier.predict_proba(
        X_val
    )[:, 1]

    p, r, thresholds = precision_recall_curve(
        val["fraudulent"],
        val_scores
    )

    f1_values = (
        2 * p[:-1] * r[:-1]
        / (p[:-1] + r[:-1] + 1e-12)
    )

    threshold = float(
        thresholds[np.argmax(f1_values)]
    )

    evaluate(
        name,
        "EMSCAD_Validation",
        val["fraudulent"],
        val_scores,
        threshold
    )

    X_external = encoder.encode(
        external["message"].tolist(),
        batch_size=32,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True
    )

    scores = classifier.predict_proba(
        X_external
    )[:, 1]

    evaluate(
        name,
        "External_All",
        external["actual"],
        scores,
        threshold
    )

    bengali = external[
        "bengali_script"
    ].to_numpy()

    evaluate(
        name,
        "Bengali_Script",
        external.loc[bengali, "actual"],
        scores[bengali],
        threshold
    )

    evaluate(
        name,
        "No_Bengali_Script",
        external.loc[~bengali, "actual"],
        scores[~bengali],
        threshold
    )

    joblib.dump({
        "classifier": classifier,
        "encoder": model_name,
        "threshold": threshold
    }, MODELS / f"{name}.joblib")

    pd.DataFrame({
        "actual": external["actual"],
        "bengali_script": bengali,
        "score": scores,
        "predicted": (scores >= threshold).astype(int)
    }).to_csv(
        OUTPUT / f"{name}_predictions.csv",
        index=False
    )

    pd.DataFrame(results).to_csv(
        OUTPUT / "multilingual_results.csv",
        index=False
    )

    del encoder

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

print("\nFINAL MULTILINGUAL RESULTS")

print(pd.DataFrame(results).round(4).to_string(index=False))

print("\nE09C completed successfully.")

