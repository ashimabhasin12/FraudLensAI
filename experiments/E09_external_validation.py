from pathlib import Path
import sys
import re
import json
import joblib
import numpy as np
import pandas as pd

from scipy.sparse import hstack, csr_matrix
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

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1])
)

from src.knowledge_engine import FraudKnowledgeEngine

OUTPUT = Path("results/E09")
OUTPUT.mkdir(parents=True, exist_ok=True)

files = list(
    Path("data/raw/financial_scams").rglob("*.csv")
)

df = pd.read_csv(files[0])

df["label"] = df["label"].str.strip().str.lower()

df = df[df["label"].isin(["scam", "ham"])].copy()

df["text"] = df["message"].astype(str)

df["normalized"] = (
    df["text"].str.lower()
    .str.replace(r"\s+", " ", regex=True)
    .str.strip()
)

conflicts = df.groupby("normalized")["label"].nunique()

df = df[
    ~df["normalized"].isin(
        conflicts[conflicts > 1].index
    )
].drop_duplicates("normalized").copy()

df["actual"] = df["label"].map({
    "ham": 0,
    "scam": 1
})

df["contains_bengali_script"] = df["text"].apply(
    lambda t: bool(re.search(r"[\u0980-\u09FF]", t))
)

df["employment_candidate"] = df["text"].str.contains(
    r"\b(job|hiring|employment|recruitment|vacancy|salary|interview|career)\b",
    case=False,
    regex=True
)

texts = df["text"].tolist()

hybrid = joblib.load(
    "models/E06/fraudlens_hybrid.joblib"
)

baseline = joblib.load(
    "models/E03/Logistic_Regression.joblib"
)

val = pd.read_csv("data/processed/validation.csv")

val_scores = baseline.predict_proba(
    val["text"].fillna("")
)[:, 1]

p, r, thresholds = precision_recall_curve(
    val["fraudulent"], val_scores
)

f1_values = (
    2 * p[:-1] * r[:-1]
    / (p[:-1] + r[:-1] + 1e-12)
)

baseline_threshold = float(
    thresholds[np.argmax(f1_values)]
)

encoder = SentenceTransformer(hybrid["encoder"])

engine = FraudKnowledgeEngine()

lexical = hybrid["vectorizer"].transform(texts)

semantic = encoder.encode(
    texts,
    batch_size=32,
    normalize_embeddings=True,
    show_progress_bar=True,
    convert_to_numpy=True
)

knowledge = []

for text in texts:

    result = engine.analyze(text)

    knowledge.append([
        result["features"][rule_id]
        for rule_id in hybrid["rule_ids"]
    ] + [
        result["knowledge_score"],
        result["matched_rules"]
    ])

knowledge = hybrid["knowledge_scaler"].transform(
    np.array(knowledge)
)

features = hstack([
    lexical,
    csr_matrix(semantic),
    csr_matrix(knowledge)
]).tocsr()

models = {
    "TFIDF_Logistic_Regression": (
        baseline.predict_proba(texts)[:, 1],
        baseline_threshold
    ),
    "FraudLensAI": (
        hybrid["classifier"].predict_proba(features)[:, 1],
        hybrid["threshold"]
    )
}

results = []

for name, (scores, threshold) in models.items():

    df[f"{name}_score"] = scores

    df[f"{name}_prediction"] = (
        scores >= threshold
    ).astype(int)

    groups = {
        "All_Messages": df,
        "Bengali_Script": df[df["contains_bengali_script"]],
        "No_Bengali_Script": df[~df["contains_bengali_script"]],
        "Employment_Candidates": df[df["employment_candidate"]]
    }

    for group, subset in groups.items():

        if subset.empty:
            continue

        y = subset["actual"]

        pred = subset[f"{name}_prediction"]

        score = subset[f"{name}_score"]

        tn, fp, fn, tp = confusion_matrix(
            y, pred, labels=[0, 1]
        ).ravel()

        metrics = {
            "model": name,
            "group": group,
            "records": len(subset),
            "scam_records": int(y.sum()),
            "ham_records": int((y == 0).sum()),
            "threshold": threshold,
            "accuracy": accuracy_score(y, pred),
            "precision": precision_score(
                y, pred, zero_division=0
            ),
            "recall": recall_score(
                y, pred, zero_division=0
            ),
            "f1": f1_score(
                y, pred, zero_division=0
            ),
            "mcc": matthews_corrcoef(y, pred),
            "average_precision": (
                average_precision_score(y, score)
                if y.nunique() == 2 else None
            ),
            "roc_auc": (
                roc_auc_score(y, score)
                if y.nunique() == 2 else None
            ),
            "false_positives": int(fp),
            "false_negatives": int(fn)
        }

        results.append(metrics)

results_df = pd.DataFrame(results)

results_df.to_csv(
    OUTPUT / "external_results.csv",
    index=False
)

# Save predictions without publishing raw messages.
df.drop(
    columns=["message", "text", "normalized"]
).to_csv(
    OUTPUT / "external_predictions.csv",
    index=False
)

print("\nEXTERNAL VALIDATION RESULTS")

print(results_df.round(4).to_string(index=False))

print("\nE09 completed successfully.")

