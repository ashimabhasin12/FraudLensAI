from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd
import torch

from scipy.sparse import csr_matrix, hstack
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, matthews_corrcoef,
    average_precision_score, roc_auc_score,
    precision_recall_curve
)

sys.path.insert(0, str(Path.cwd()))

from src.knowledge_engine import FraudKnowledgeEngine
from src.knowledge_engine_v2 import FraudKnowledgeEngineV2

OUTPUT = Path("results/E11F")
MODELS = Path("models/E11F")

OUTPUT.mkdir(parents=True, exist_ok=True)
MODELS.mkdir(parents=True, exist_ok=True)

train = pd.read_csv("data/processed/grouped/train.csv")
val = pd.read_csv("data/processed/grouped/validation.csv")
test = pd.read_csv("data/processed/grouped/test.csv")

assert not set(train.group_id) & set(val.group_id)
assert not set(train.group_id) & set(test.group_id)
assert not set(val.group_id) & set(test.group_id)

datasets = {
    "train": train,
    "validation": val,
    "test": test
}

y_train = train["fraudulent"].to_numpy()
y_val = val["fraudulent"].to_numpy()

print("Generating lexical features...", flush=True)

vectorizer = TfidfVectorizer(
    max_features=20000,
    ngram_range=(1, 2),
    min_df=2,
    sublinear_tf=True
)

vectorizer.fit(train["text"].fillna(""))

lexical = {
    name: vectorizer.transform(df["text"].fillna(""))
    for name, df in datasets.items()
}

print("Generating semantic features...", flush=True)

device = "cuda" if torch.cuda.is_available() else "cpu"

encoder_name = "sentence-transformers/all-MiniLM-L6-v2"

encoder = SentenceTransformer(
    encoder_name,
    device=device
)

semantic = {}

for name, df in datasets.items():

    semantic[name] = csr_matrix(
        encoder.encode(
            df["text"].fillna("").tolist(),
            batch_size=32,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=True
        )
    )

print("Generating knowledge features...", flush=True)

engines = {
    "knowledge_v1": FraudKnowledgeEngine(),
    "knowledge_v2": FraudKnowledgeEngineV2()
}

knowledge = {}
scalers = {}
feature_names = {}

for name, engine in engines.items():

    extracted = {}

    for split, df in datasets.items():

        extracted[split] = pd.DataFrame([
            engine.analyze(text)["features"]
            for text in df["text"].fillna("")
        ])

    columns = list(extracted["train"].columns)

    scaler = StandardScaler()

    scaler.fit(extracted["train"][columns])

    knowledge[name] = {
        split: csr_matrix(
            scaler.transform(
                frame.reindex(
                    columns=columns,
                    fill_value=0
                )
            )
        )
        for split, frame in extracted.items()
    }

    scalers[name] = scaler
    feature_names[name] = columns

feature_sets = {
    "lexical": lexical,
    "semantic": semantic,
    **knowledge
}

configurations = {
    "G01_Linear_SVM": ["lexical"],
    "G02_Logistic_Regression": ["lexical"],
    "G03_Semantic": ["semantic"],
    "G04_Knowledge_V1": ["knowledge_v1"],
    "G05_Knowledge_V2": ["knowledge_v2"],
    "G06_Lexical_Semantic": ["lexical", "semantic"],
    "G07_Lexical_Knowledge_V1": ["lexical", "knowledge_v1"],
    "G08_Lexical_Knowledge_V2": ["lexical", "knowledge_v2"],
    "G09_Hybrid_V1": [
        "lexical", "semantic", "knowledge_v1"
    ],
    "G10_Hybrid_V2": [
        "lexical", "semantic", "knowledge_v2"
    ],
    "G11_SVM_Knowledge_V2": [
        "lexical", "knowledge_v2"
    ],
    "G12_SVM_Full_V2": [
        "lexical", "semantic", "knowledge_v2"
    ]
}

def matrix(components, split):

    return hstack([
        feature_sets[component][split]
        for component in components
    ]).tocsr()

def scores(model, X):

    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]

    return model.decision_function(X)

configurations = {k: v for k, v in configurations.items() if k in ["G11_SVM_Knowledge_V2", "G12_SVM_Full_V2"]}

results = []

for name, components in configurations.items():

    print("\nTraining:", name, flush=True)

    X_train = matrix(components, "train")
    X_val = matrix(components, "validation")

    if name in [
        "G01_Linear_SVM",
        "G11_SVM_Knowledge_V2",
        "G12_SVM_Full_V2"
    ]:

        model = LinearSVC(
            class_weight="balanced",
            random_state=42,
            dual=False, max_iter=100000
        )

    else:

        model = LogisticRegression(
            max_iter=3000,
            class_weight="balanced",
            random_state=42
        )

    model.fit(X_train, y_train)
    print("Iterations:", model.n_iter_, "/", model.max_iter)
    assert model.n_iter_ < model.max_iter, "Iteration limit reached"

    val_scores = scores(model, X_val)

    p, r, thresholds = precision_recall_curve(
        y_val, val_scores
    )

    f1_values = (
        2 * p[:-1] * r[:-1] /
        (p[:-1] + r[:-1] + 1e-12)
    )

    threshold = float(
        thresholds[np.argmax(f1_values)]
    )

    for split in ["validation", "test"]:

        df = datasets[split]

        actual = df["fraudulent"].to_numpy()

        X = matrix(components, split)

        prediction_scores = scores(model, X)

        predicted = (
            prediction_scores >= threshold
        ).astype(int)

        result = {
            "model": name,
            "split": split,
            "threshold": threshold,
            "accuracy": accuracy_score(actual, predicted),
            "precision": precision_score(
                actual, predicted, zero_division=0
            ),
            "recall": recall_score(
                actual, predicted, zero_division=0
            ),
            "f1": f1_score(
                actual, predicted, zero_division=0
            ),
            "mcc": matthews_corrcoef(actual, predicted),
            "average_precision": average_precision_score(
                actual, prediction_scores
            ),
            "roc_auc": roc_auc_score(
                actual, prediction_scores
            )
        }

        results.append(result)

        pd.DataFrame({
            "text_hash": df["text_hash"],
            "group_id": df["group_id"],
            "actual": actual,
            "predicted": predicted,
            "score": prediction_scores
        }).to_csv(
            OUTPUT / f"{name}_{split}_predictions.csv",
            index=False
        )

        print(
            f"{split}: F1={result['f1']:.4f}",
            flush=True
        )

    joblib.dump({
        "classifier": model,
        "components": components,
        "threshold": threshold,
        "vectorizer": vectorizer,
        "encoder": encoder_name,
        "knowledge_scalers": scalers,
        "knowledge_features": feature_names
    }, MODELS / f"{name}.joblib")

    pd.DataFrame(results).to_csv(
        OUTPUT / "grouped_model_results.csv",
        index=False
    )

df = pd.DataFrame(results)

validation = df[
    df["split"] == "validation"
].sort_values("f1", ascending=False)

testing = df[
    df["split"] == "test"
].sort_values("f1", ascending=False)

print("\nVALIDATION RESULTS")
print(validation.round(4).to_string(index=False))

print("\nGROUPED TEST RESULTS")
print(testing.round(4).to_string(index=False))

print("\nE11F completed successfully.")


