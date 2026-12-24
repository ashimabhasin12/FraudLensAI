from pathlib import Path
import sys
import re
import joblib
import numpy as np
import pandas as pd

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
    confusion_matrix
)

sys.path.insert(0, str(Path.cwd()))

from src.knowledge_engine import FraudKnowledgeEngine
from src.knowledge_engine_v2 import FraudKnowledgeEngineV2

OUTPUT = Path("results/E31N/E31E")
OUTPUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(
    "data/raw/real_world/E31_external_audited.csv"
)

labels = df["label"].astype(str).map({"0":"ham","1":"scam"})

assert set(labels.unique()) == {"scam", "ham"}

actual = labels.map({
    "scam": 1,
    "ham": 0
}).to_numpy()

texts = df["text"].fillna("").astype(str).tolist()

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

bengali = np.array([
    bool(re.search(r"[\u0980-\u09FF]", text))
    for text in texts
])

employment_pattern = re.compile(
    r"\b(job|employment|hiring|recruitment|recruiter|"
    r"vacancy|salary|work from home|part.time|"
    r"full.time|interview|job offer|job opportunity)\b"
    r"|চাকরি|নিয়োগ|বেতন|কর্মসংস্থান",
    re.IGNORECASE
)

employment_candidate = np.array([
    bool(employment_pattern.search(text))
    for text in texts
])

groups = {
    "Employer_Advertisements": actual == 0,
    "Reported_Scam_Messages": actual == 1,
    "All_External": np.ones(len(df), dtype=bool),
    "Bengali_Script": bengali,
    "No_Bengali_Script": ~bengali,
    "Employment_Keyword_Candidates": employment_candidate
}

print("External records:", len(df))
print("Scam records:", int(actual.sum()))

for name, mask in groups.items():
    print(name, ":", int(mask.sum()))

print("\nGenerating semantic embeddings...")

encoder = SentenceTransformer(
    "all-MiniLM-L6-v2",
    device="cpu"
)

semantic = csr_matrix(
    encoder.encode(
        texts,
        batch_size=32,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True
    )
)

print("Generating knowledge features...")

engines = {
    "knowledge_v1": FraudKnowledgeEngine(),
    "knowledge_v2": FraudKnowledgeEngineV2()
}

knowledge = {}

for name, engine in engines.items():

    knowledge[name] = pd.DataFrame([
        engine.analyze(text)["features"]
        for text in texts
    ])

results = []

for name in models:

    print("\nEvaluating:", name, flush=True)

    folder = (
        "E11F"
        if name.startswith(("G11", "G12"))
        else "E11D"
    )

    bundle = joblib.load(
        f"models/{folder}/{name}.joblib"
    )

    matrices = []

    for component in bundle["components"]:

        if component == "lexical":

            X = bundle["vectorizer"].transform(texts)

        elif component == "semantic":

            X = semantic

        else:

            frame = knowledge[component].reindex(
                columns=bundle["knowledge_features"][component],
                fill_value=0
            )

            X = csr_matrix(
                bundle["knowledge_scalers"][
                    component
                ].transform(frame)
            )

        matrices.append(X)

    X = hstack(matrices).tocsr()

    classifier = bundle["classifier"]

    if hasattr(classifier, "predict_proba"):

        scores = classifier.predict_proba(X)[:, 1]

    else:

        scores = classifier.decision_function(X)

    predicted = (
        scores >= bundle["threshold"]
    ).astype(int)

    pd.DataFrame({
        "record_id": np.arange(len(df)),
        "actual": actual,
        "predicted": predicted,
        "score": scores,
        "bengali_script": bengali,
        "employment_candidate": employment_candidate
    }).to_csv(
        OUTPUT / f"{name}_predictions.csv",
        index=False
    )

    for group_name, mask in groups.items():

        if not mask.any():
            continue

        y = actual[mask]
        p = predicted[mask]
        s = scores[mask]

        both_classes = len(np.unique(y)) == 2

        tn, fp, fn, tp = confusion_matrix(
            y, p, labels=[0, 1]
        ).ravel()

        results.append({
            "model": name,
            "group": group_name,
            "records": int(mask.sum()),
            "scam_records": int(y.sum()),
            "threshold": bundle["threshold"],
            "accuracy": accuracy_score(y, p),
            "precision": precision_score(
                y, p, zero_division=0
            ),
            "recall": recall_score(
                y, p, zero_division=0
            ),
            "f1": f1_score(
                y, p, zero_division=0
            ),
            "mcc": matthews_corrcoef(y, p),
            "average_precision":
                average_precision_score(y, s)
                if both_classes else np.nan,
            "roc_auc":
                roc_auc_score(y, s)
                if both_classes else np.nan,
            "tp": int(tp),
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn)
        })

results = pd.DataFrame(results)

results.to_csv(
    OUTPUT / "external_generalization_results.csv",
    index=False
)

print("\nALL EXTERNAL RESULTS")

print(
    results[
        results["group"] == "All_External"
    ].sort_values(
        "f1", ascending=False
    ).round(4).to_string(index=False)
)

print("\nSUBGROUP RESULTS")

print(
    results[
        results["group"] != "All_External"
    ][[
        "model", "group", "records",
        "precision", "recall", "f1"
    ]].round(4).to_string(index=False)
)

print("\nE15 completed successfully.")

