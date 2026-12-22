from pathlib import Path
import sys
import re
import random
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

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
    precision_recall_curve
)

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1])
)

from src.knowledge_engine import FraudKnowledgeEngine

SEED = 42

OUTPUT = Path("results/E08")
FIGURES = Path("figures/E08")

OUTPUT.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

val = pd.read_csv("data/processed/validation.csv")

texts = val["text"].fillna("").tolist()
labels = val["fraudulent"].to_numpy()

baseline = joblib.load(
    "models/E03/Logistic_Regression.joblib"
)

hybrid = joblib.load(
    "models/E06/fraudlens_hybrid.joblib"
)

encoder = SentenceTransformer(hybrid["encoder"])

engine = FraudKnowledgeEngine()

def uppercase(text):
    return text.upper()

def whitespace(text):
    return re.sub(r"\s+", "   \n  ", text)

def punctuation(text):
    return re.sub(r"[^\w\s]", " ", text)

def typo_noise(text, seed):

    rng = random.Random(seed)

    def modify(match):

        word = match.group()

        if len(word) >= 5 and rng.random() < 0.05:

            pos = rng.randint(1, len(word) - 2)

            return (
                word[:pos]
                + word[pos + 1]
                + word[pos]
                + word[pos + 2:]
            )

        return word

    return re.sub(r"\b[A-Za-z]+\b", modify, text)

def neutral_text(text):

    return (
        text
        + "\nAdditional information is available "
        + "in the complete advertisement."
    )

scenarios = {
    "S00_Original": lambda t, i: t,
    "S01_Uppercase": lambda t, i: uppercase(t),
    "S02_Whitespace": lambda t, i: whitespace(t),
    "S03_Punctuation": lambda t, i: punctuation(t),
    "S04_Typographical_Noise": lambda t, i: typo_noise(t, SEED + i),
    "S05_Neutral_Text": lambda t, i: neutral_text(t)
}

def hybrid_scores(modified_texts):

    lexical = hybrid["vectorizer"].transform(
        modified_texts
    )

    semantic = encoder.encode(
        modified_texts,
        batch_size=32,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True
    )

    knowledge = []

    for text in modified_texts:

        result = engine.analyze(text)

        knowledge.append([
            result["features"][rule_id]
            for rule_id in hybrid["rule_ids"]
        ] + [
            result["knowledge_score"],
            result["matched_rules"]
        ])

    knowledge = hybrid[
        "knowledge_scaler"
    ].transform(np.array(knowledge))

    features = hstack([
        lexical,
        csr_matrix(semantic),
        csr_matrix(knowledge)
    ]).tocsr()

    return hybrid["classifier"].predict_proba(
        features
    )[:, 1]

original_scores = baseline.predict_proba(texts)[:, 1]

p, r, thresholds = precision_recall_curve(
    labels, original_scores
)

f1_values = (
    2 * p[:-1] * r[:-1]
    / (p[:-1] + r[:-1] + 1e-12)
)

baseline_threshold = float(
    thresholds[np.argmax(f1_values)]
)

thresholds_by_model = {
    "TFIDF_Logistic_Regression": baseline_threshold,
    "FraudLensAI": hybrid["threshold"]
}

results = []
original_predictions = {}

for scenario, transform in scenarios.items():

    print("\n" + "=" * 60)
    print("SCENARIO:", scenario, flush=True)

    modified = [
        transform(text, i)
        for i, text in enumerate(texts)
    ]

    changed_fraction = float(np.mean([
        original != altered
        for original, altered in zip(texts, modified)
    ]))

    scores_by_model = {
        "TFIDF_Logistic_Regression":
            baseline.predict_proba(modified)[:, 1],

        "FraudLensAI":
            hybrid_scores(modified)
    }

    for name, scores in scores_by_model.items():

        threshold = thresholds_by_model[name]

        predictions = (
            scores >= threshold
        ).astype(int)

        if scenario == "S00_Original":
            original_predictions[name] = predictions.copy()

        metrics = {
            "scenario": scenario,
            "model": name,
            "threshold": threshold,
            "changed_fraction": changed_fraction,
            "accuracy": accuracy_score(
                labels, predictions
            ),
            "precision": precision_score(
                labels, predictions, zero_division=0
            ),
            "recall": recall_score(
                labels, predictions, zero_division=0
            ),
            "f1": f1_score(
                labels, predictions, zero_division=0
            ),
            "mcc": matthews_corrcoef(
                labels, predictions
            ),
            "average_precision": average_precision_score(
                labels, scores
            ),
            "roc_auc": roc_auc_score(
                labels, scores
            ),
            "prediction_consistency": float(
                np.mean(
                    predictions == original_predictions[name]
                )
            )
        }

        results.append(metrics)

        print(json.dumps(metrics, indent=2))

        pd.DataFrame({
            "text_hash": val["text_hash"],
            "actual": labels,
            "predicted": predictions,
            "score": scores
        }).to_csv(
            OUTPUT / f"{scenario}_{name}.csv",
            index=False
        )

    pd.DataFrame(results).to_csv(
        OUTPUT / "robustness_results.csv",
        index=False
    )

df = pd.DataFrame(results)

reference = df[
    df["scenario"] == "S00_Original"
].set_index("model")["f1"]

df["f1_change"] = (
    df["f1"] - df["model"].map(reference)
)

df.to_csv(
    OUTPUT / "robustness_results.csv",
    index=False
)

comparison = df.pivot(
    index="scenario",
    columns="model",
    values="f1"
)

comparison.plot(
    kind="bar",
    figsize=(12, 6)
)

plt.title("FraudLensAI: Robustness Evaluation")
plt.ylabel("Fraud-class F1 Score")
plt.xlabel("Text Perturbation Scenario")
plt.ylim(0, 1.05)
plt.xticks(rotation=25, ha="right")
plt.tight_layout()

plt.savefig(
    FIGURES / "robustness_comparison.png",
    dpi=300
)

plt.close()

print("\nFINAL ROBUSTNESS RESULTS")

print(df[
    [
        "scenario",
        "model",
        "f1",
        "f1_change",
        "prediction_consistency"
    ]
].round(4).to_string(index=False))

print("\nE08 completed successfully.")

