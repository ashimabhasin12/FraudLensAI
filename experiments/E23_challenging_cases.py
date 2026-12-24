from pathlib import Path
import sys
import re
import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import (
    precision_score, recall_score,
    f1_score, average_precision_score,
    confusion_matrix
)

sys.path.insert(0, str(Path.cwd()))

from src.knowledge_engine_v2 import FraudKnowledgeEngineV2

OUT = Path("results/E23")
OUT.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 123, 2027, 3407, 5678]

df = pd.concat([
    pd.read_csv(f"data/processed/grouped/{s}.csv")
    for s in ["train", "validation", "test"]
], ignore_index=True)

assert df.text_hash.is_unique

df = df.set_index("text_hash")

engine = FraudKnowledgeEngineV2()

print("Extracting rule features...", flush=True)

features = pd.DataFrame([
    engine.analyze(t)["features"]
    for t in df.text.fillna("")
], index=df.index)

rule_ids = [f"K{i:02d}" for i in range(1, 11)]

rule_count = features[rule_ids].sum(axis=1)

keyword_pattern = re.compile(
    r"\b(?:scam|fraud|fraudulent|wire transfer|"
    r"registration fee|processing fee|"
    r"upfront payment|guaranteed income|"
    r"easy money|quick cash|no interview|"
    r"reshipping|money transfer|"
    r"bank password|credit card details)\b",
    re.IGNORECASE
)

obvious_keyword = df.text.fillna("").map(
    lambda t: bool(keyword_pattern.search(t))
)

contextual = features[
    ["K05", "K07", "K09", "K10"]
].sum(axis=1) > 0

strong = features[
    ["K01", "K02", "K03", "K04", "K06", "K08"]
].sum(axis=1) > 0

rows = []
audits = []
case_rows = []

for seed in SEEDS:

    print("\nSEED:", seed, flush=True)

    split = pd.read_csv(
        f"results/E19/split_{seed}.csv"
    )

    assert split.text_hash.is_unique
    assert set(split.text_hash) == set(df.index)

    train_hashes = split.loc[
        split.split == "train", "text_hash"
    ].tolist()

    val_hashes = split.loc[
        split.split == "validation", "text_hash"
    ].tolist()

    test_hashes = split.loc[
        split.split == "test", "text_hash"
    ].tolist()

    train = df.loc[train_hashes]
    val = df.loc[val_hashes]
    test = df.loc[test_hashes]

    assert not set(train.group_id) & set(test.group_id)
    assert not set(val.group_id) & set(test.group_id)
    assert not set(train.group_id) & set(val.group_id)

    y = test.fraudulent.to_numpy()

    assert len(y) == 2505
    assert y.sum() == 122

    print("Calculating legitimate similarity...", flush=True)

    vectorizer = TfidfVectorizer(
        analyzer="char",
        ngram_range=(3, 5),
        max_features=50000,
        min_df=2,
        sublinear_tf=True,
        dtype=np.float32
    )

    vectorizer.fit(train.text.fillna(""))

    legitimate = train[
        train.fraudulent == 0
    ]

    reference = vectorizer.transform(
        legitimate.text.fillna("")
    )

    nn = NearestNeighbors(
        n_neighbors=1,
        metric="cosine",
        algorithm="brute",
        n_jobs=-1
    )

    nn.fit(reference)

    def nearest_similarity(data):

        matrix = vectorizer.transform(
            data.text.fillna("")
        )

        scores = []

        for start in range(0, len(data), 100):

            distance, _ = nn.kneighbors(
                matrix[start:start+100]
            )

            scores.extend(
                1 - distance[:, 0]
            )

        return np.asarray(scores)

    val_similarity = nearest_similarity(val)
    test_similarity = nearest_similarity(test)

    # Threshold selected from validation records only.

    similarity_threshold = float(
        np.quantile(val_similarity, 0.90)
    )

    counts = rule_count.loc[
        test_hashes
    ].to_numpy()

    keywords = obvious_keyword.loc[
        test_hashes
    ].to_numpy()

    subtle = (
        contextual.loc[test_hashes].to_numpy()
        & ~strong.loc[test_hashes].to_numpy()
        & ~keywords
    )

    subsets = {
        "Unseen_Template_Groups":
            np.ones(len(test), dtype=bool),

        "No_Obvious_Keywords":
            ~keywords,

        "High_Legitimate_Similarity":
            test_similarity >= similarity_threshold,

        "Subtle_Contextual_Indicators":
            subtle,

        "Multiple_Fraud_Indicators":
            counts >= 2,

        "No_Explicit_Rule_Matches":
            counts == 0,

        "Any_Explicit_Rule_Match":
            counts >= 1
    }

    for name, mask in subsets.items():

        audits.append({
            "seed": seed,
            "subset": name,
            "records": int(mask.sum()),
            "fraudulent": int(y[mask].sum()),
            "legitimate": int((y[mask] == 0).sum()),
            "groups": test.iloc[
                np.flatnonzero(mask)
            ].group_id.nunique(),
            "similarity_threshold":
                similarity_threshold
        })

    for i, h in enumerate(test_hashes):

        case_rows.append({
            "seed": seed,
            "text_hash": h,
            "group_id": test.iloc[i].group_id,
            "actual": int(y[i]),
            "rule_count": int(counts[i]),
            "obvious_keyword": int(keywords[i]),
            "legitimate_similarity":
                float(test_similarity[i]),
            **{
                name: int(mask[i])
                for name, mask in subsets.items()
            }
        })

    for experiment in ["E19", "E21"]:

        files = sorted(
            Path(f"results/{experiment}").glob(
                f"{seed}_*_test.csv"
            )
        )

        assert len(files) == (
            12 if experiment == "E19" else 5
        )

        for file in files:

            model = file.stem[
                len(str(seed)) + 1:-5
            ]

            pred = pd.read_csv(file)

            assert pred.text_hash.is_unique
            assert set(pred.text_hash) == set(test_hashes)

            pred = pred.set_index(
                "text_hash"
            ).loc[test_hashes]

            assert np.array_equal(
                pred.actual.to_numpy(), y
            )

            assert np.array_equal(
                pred.group_id.to_numpy(),
                test.group_id.to_numpy()
            )

            p = pred.predicted.to_numpy()
            scores = pred.score.to_numpy()

            for name, mask in subsets.items():

                if not mask.any():
                    continue

                actual = y[mask]
                predicted = p[mask]

                tn, fp, fn, tp = confusion_matrix(
                    actual, predicted, labels=[0, 1]
                ).ravel()

                has_positive = actual.sum() > 0

                rows.append({
                    "seed": seed,
                    "experiment": experiment,
                    "model": model,
                    "subset": name,
                    "records": int(mask.sum()),
                    "fraudulent": int(actual.sum()),
                    "precision": precision_score(
                        actual, predicted,
                        zero_division=0
                    ) if tp + fp else np.nan,
                    "recall": recall_score(
                        actual, predicted,
                        zero_division=0
                    ) if has_positive else np.nan,
                    "f1": f1_score(
                        actual, predicted,
                        zero_division=0
                    ) if has_positive else np.nan,
                    "average_precision":
                        average_precision_score(
                            actual, scores[mask]
                        ) if len(set(actual)) == 2
                        else np.nan,
                    "tp": tp,
                    "tn": tn,
                    "fp": fp,
                    "fn": fn
                })

    print("Seed completed:", seed, flush=True)

    pd.DataFrame(rows).to_csv(
        OUT / "challenging_metrics_per_seed.csv",
        index=False
    )

    pd.DataFrame(audits).to_csv(
        OUT / "subset_audit.csv",
        index=False
    )

    pd.DataFrame(case_rows).to_csv(
        OUT / "case_membership.csv",
        index=False
    )

results = pd.DataFrame(rows)

summary = results.groupby(
    ["experiment", "model", "subset"]
).agg(
    evaluated_splits=("seed", "nunique"),
    f1_valid_splits=("f1", "count"),
    mean_f1=("f1", "mean"),
    std_f1=("f1", "std"),
    mean_precision=("precision", "mean"),
    mean_recall=("recall", "mean"),
    mean_ap=("average_precision", "mean"),
    records=("records", "sum"),
    fraudulent=("fraudulent", "sum"),
    tp=("tp", "sum"),
    fp=("fp", "sum"),
    fn=("fn", "sum"),
    tn=("tn", "sum")
).reset_index()

summary["pooled_recall"] = (
    summary.tp /
    (summary.tp + summary.fn).replace(0, np.nan)
)

summary["pooled_precision"] = (
    summary.tp /
    (summary.tp + summary.fp).replace(0, np.nan)
)

summary.to_csv(
    OUT / "challenging_summary.csv",
    index=False
)

audit = pd.DataFrame(audits)

audit_summary = audit.groupby("subset").agg(
    records=("records", "sum"),
    fraudulent=("fraudulent", "sum"),
    legitimate=("legitimate", "sum"),
    minimum_fraud_per_split=("fraudulent", "min"),
    maximum_fraud_per_split=("fraudulent", "max")
).reset_index()

audit_summary.to_csv(
    OUT / "subset_summary.csv",
    index=False
)

print("\nSUBSET SUMMARY")
print(audit_summary.to_string(index=False))

print("\nE21 CHALLENGING CASE RESULTS")

print(summary[
    summary.experiment == "E21"
][[
    "model", "subset", "fraudulent",
    "mean_f1", "mean_recall",
    "mean_precision", "mean_ap"
]].round(4).to_string(index=False))

print("\nE23 COMPLETE", flush=True)
