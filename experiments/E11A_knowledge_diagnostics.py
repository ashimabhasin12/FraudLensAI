from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import CountVectorizer

sys.path.insert(0, str(Path.cwd()))

from src.knowledge_engine import FraudKnowledgeEngine

OUTPUT = Path("results/E11A")
OUTPUT.mkdir(parents=True, exist_ok=True)

train = pd.read_csv("data/processed/train.csv")
val = pd.read_csv("data/processed/validation.csv")

engine = FraudKnowledgeEngine()

rule_results = []
coverage_results = []

for split, df in [
    ("train", train),
    ("validation", val)
]:

    print(f"\nAnalyzing {split} dataset...", flush=True)

    records = []

    for _, row in df.iterrows():

        result = engine.analyze(str(row["text"]))

        records.append({
            "text_hash": row["text_hash"],
            "actual": int(row["fraudulent"]),
            "knowledge_score": result["knowledge_score"],
            **result["features"]
        })

    features = pd.DataFrame(records)

    features.to_csv(
        OUTPUT / f"{split}_rule_features.csv",
        index=False
    )

    fraud = features[features["actual"] == 1]
    legit = features[features["actual"] == 0]

    rule_columns = [
        col for col in features.columns
        if col.startswith("R")
    ]

    for rule in rule_columns:

        fraud_matches = int((fraud[rule] > 0).sum())
        legit_matches = int((legit[rule] > 0).sum())

        fraud_rate = fraud_matches / max(len(fraud), 1)
        legit_rate = legit_matches / max(len(legit), 1)

        rule_results.append({
            "split": split,
            "rule": rule,
            "fraud_matches": fraud_matches,
            "legitimate_matches": legit_matches,
            "fraud_coverage": fraud_rate,
            "legitimate_coverage": legit_rate,
            "coverage_difference": fraud_rate - legit_rate,
            "rule_precision": fraud_matches /
                max(fraud_matches + legit_matches, 1)
        })

    uncovered = fraud[
        fraud["knowledge_score"] == 0
    ]

    coverage_results.append({
        "split": split,
        "total_records": len(df),
        "fraudulent_records": len(fraud),
        "fraud_with_indicators": int(
            (fraud["knowledge_score"] > 0).sum()
        ),
        "fraud_without_indicators": len(uncovered),
        "fraud_coverage": float(
            (fraud["knowledge_score"] > 0).mean()
        ),
        "legitimate_with_indicators": int(
            (legit["knowledge_score"] > 0).sum()
        )
    })

    if split == "train":

        missed = df[
            df["text_hash"].isin(uncovered["text_hash"])
        ]

        missed.to_csv(
            "data/processed/uncovered_training_fraud.csv",
            index=False
        )

rules = pd.DataFrame(rule_results)

rules.to_csv(
    OUTPUT / "rule_diagnostics.csv",
    index=False
)

coverage = pd.DataFrame(coverage_results)

coverage.to_csv(
    OUTPUT / "coverage_summary.csv",
    index=False
)

print("\nDiscovering candidate fraud indicators...")

vectorizer = CountVectorizer(
    ngram_range=(1, 3),
    min_df=5,
    max_features=50000,
    stop_words="english",
    binary=True
)

X = vectorizer.fit_transform(
    train["text"].fillna("")
)

y = train["fraudulent"].to_numpy()

fraud_counts = np.asarray(
    X[y == 1].sum(axis=0)
).ravel()

legit_counts = np.asarray(
    X[y == 0].sum(axis=0)
).ravel()

fraud_rate = (
    (fraud_counts + 1) /
    ((y == 1).sum() + 2)
)

legit_rate = (
    (legit_counts + 1) /
    ((y == 0).sum() + 2)
)

candidates = pd.DataFrame({
    "phrase": vectorizer.get_feature_names_out(),
    "fraud_documents": fraud_counts,
    "legitimate_documents": legit_counts,
    "fraud_rate": fraud_rate,
    "legitimate_rate": legit_rate,
    "fraud_lift": fraud_rate / legit_rate,
    "log_lift": np.log(fraud_rate / legit_rate)
})

candidates = candidates[
    candidates["fraud_documents"] >= 10
].sort_values(
    ["fraud_lift", "fraud_documents"],
    ascending=False
)

candidates.to_csv(
    OUTPUT / "candidate_indicators.csv",
    index=False
)

print("\nRULE DIAGNOSTICS")
print(rules.round(4).to_string(index=False))

print("\nCOVERAGE SUMMARY")
print(coverage.round(4).to_string(index=False))

print("\nTOP 30 CANDIDATE INDICATORS")
print(candidates.head(30).round(4).to_string(index=False))

print("\nE11A completed successfully.")

