from pathlib import Path
import sys
import warnings
import numpy as np
import pandas as pd

from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    average_precision_score, precision_recall_curve,
    auc, matthews_corrcoef, roc_auc_score,
    confusion_matrix
)

sys.path.insert(0, str(Path.cwd()))

from src.knowledge_engine_v2 import FraudKnowledgeEngineV2

OUT = Path("results/E21")
OUT.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 123, 2027, 3407, 5678]

CONFIGS = {
    "A01_Lexical": ["lexical"],
    "A02_Lexical_Structural": [
        "lexical", "structural"
    ],
    "A03_Lexical_Knowledge": [
        "lexical", "knowledge"
    ],
    "A04_Lexical_Structural_Knowledge": [
        "lexical", "structural", "knowledge"
    ],
    "A05_Complete": [
        "lexical", "structural",
        "knowledge", "interaction"
    ]
}

df = pd.concat([
    pd.read_csv(f"data/processed/grouped/{s}.csv")
    for s in ["train", "validation", "test"]
], ignore_index=True)

df = df.sort_values("text_hash").reset_index(drop=True)

assert df.text_hash.is_unique
assert df.group_id.notna().all()
assert len(df) == 17535

texts = df.text.fillna("").tolist()
y = df.fraudulent.to_numpy()
groups = df.group_id.to_numpy()

assert set(y) == {0, 1}

print("Records:", len(df), flush=True)
print("Fraudulent:", int(y.sum()), flush=True)

print("Extracting knowledge features...", flush=True)

engine = FraudKnowledgeEngineV2()

raw = pd.DataFrame([
    engine.analyze(t)["features"]
    for t in texts
])

assert not raw.isna().any().any()

columns = {
    "knowledge": [
        c for c in raw.columns if c.startswith("K")
    ],
    "structural": [
        c for c in raw.columns if c.startswith("S")
    ],
    "interaction": [
        c for c in raw.columns if c.startswith("I")
    ]
}

assert len(columns["knowledge"]) == 10
assert len(columns["structural"]) == 6
assert len(columns["interaction"]) == 4
assert sum(map(len, columns.values())) == len(raw.columns)

for name, cols in columns.items():
    print(name, len(cols), cols, flush=True)

pd.DataFrame([
    {"category": category, "feature": feature}
    for category, cols in columns.items()
    for feature in cols
]).to_csv(OUT / "feature_inventory.csv", index=False)

results = []
audits = []

for seed in SEEDS:

    print("\nSEED:", seed, flush=True)

    split = pd.read_csv(
        f"results/E19/split_{seed}.csv"
    )

    assert split.text_hash.is_unique
    assert set(split.text_hash) == set(df.text_hash)

    split = split.set_index("text_hash").loc[
        df.text_hash
    ]

    assert np.array_equal(
        split.fraudulent.to_numpy(), y
    )

    assert np.array_equal(
        split.group_id.to_numpy(), groups
    )

    idx = {
        s: np.flatnonzero(
            split["split"].to_numpy() == s
        )
        for s in ["train", "validation", "test"]
    }

    assert sum(map(len, idx.values())) == len(df)

    group_sets = [
        set(groups[i]) for i in idx.values()
    ]

    assert all(
        not a & b
        for j, a in enumerate(group_sets)
        for b in group_sets[j+1:]
    )

    for s, i in idx.items():

        assert len(set(y[i])) == 2

        audits.append({
            "seed": seed,
            "split": s,
            "records": len(i),
            "fraudulent": int(y[i].sum()),
            "groups": len(set(groups[i])),
            "group_overlap": 0
        })

    vectorizer = TfidfVectorizer(
        max_features=20000,
        ngram_range=(1, 2),
        min_df=2,
        sublinear_tf=True
    )

    vectorizer.fit([
        texts[j] for j in idx["train"]
    ])

    feats = {
        "lexical": {
            s: vectorizer.transform(
                [texts[j] for j in i]
            )
            for s, i in idx.items()
        }
    }

    for category, cols in columns.items():

        a = raw[cols].to_numpy()

        scaler = StandardScaler().fit(
            a[idx["train"]]
        )

        feats[category] = {
            s: csr_matrix(
                scaler.transform(a[i])
            )
            for s, i in idx.items()
        }

    def matrix(parts, s):
        return hstack([
            feats[p][s] for p in parts
        ]).tocsr()

    for name, parts in CONFIGS.items():

        print("Training:", name, flush=True)

        model = LinearSVC(
            class_weight="balanced",
            random_state=42,
            dual=False,
            max_iter=100000
        )

        with warnings.catch_warnings():

            warnings.simplefilter(
                "error", ConvergenceWarning
            )

            model.fit(
                matrix(parts, "train"),
                y[idx["train"]]
            )

        val_scores = model.decision_function(
            matrix(parts, "validation")
        )

        p, r, thresholds = precision_recall_curve(
            y[idx["validation"]],
            val_scores
        )

        threshold = float(
            thresholds[np.argmax(
                2 * p[:-1] * r[:-1] /
                (p[:-1] + r[:-1] + 1e-12)
            )]
        )

        for s in ["validation", "test"]:

            actual = y[idx[s]]

            scores = model.decision_function(
                matrix(parts, s)
            )

            pred = (scores >= threshold).astype(int)

            p, r, _ = precision_recall_curve(
                actual, scores
            )

            tn, fp, fn, tp = confusion_matrix(
                actual, pred, labels=[0, 1]
            ).ravel()

            row = {
                "seed": seed,
                "model": name,
                "split": s,
                "threshold": threshold,
                "precision": precision_score(
                    actual, pred, zero_division=0
                ),
                "recall": recall_score(
                    actual, pred, zero_division=0
                ),
                "f1": f1_score(
                    actual, pred, zero_division=0
                ),
                "average_precision":
                    average_precision_score(actual, scores),
                "pr_auc": auc(r, p),
                "mcc": matthews_corrcoef(actual, pred),
                "roc_auc": roc_auc_score(actual, scores),
                "tp": tp,
                "tn": tn,
                "fp": fp,
                "fn": fn
            }

            results.append(row)

            pd.DataFrame({
                "text_hash":
                    df.iloc[idx[s]].text_hash.to_numpy(),
                "group_id": groups[idx[s]],
                "actual": actual,
                "score": scores,
                "predicted": pred
            }).to_csv(
                OUT / f"{seed}_{name}_{s}.csv",
                index=False
            )

            if s == "test":

                print(
                    name,
                    "F1:", round(row["f1"], 4),
                    "AP:", round(
                        row["average_precision"], 4
                    ),
                    "TP:", tp,
                    "FP:", fp,
                    "FN:", fn,
                    flush=True
                )

    pd.DataFrame(results).to_csv(
        OUT / "all_metrics.csv", index=False
    )

    pd.DataFrame(audits).to_csv(
        OUT / "split_audit.csv", index=False
    )

res = pd.DataFrame(results)
test = res[res.split == "test"]

assert len(test) == 25

metrics = [
    "precision", "recall", "f1",
    "average_precision", "pr_auc",
    "mcc", "roc_auc"
]

summary = test.groupby("model")[metrics].agg(
    ["mean", "std"]
)

summary.columns = [
    "_".join(c) for c in summary.columns
]

summary.to_csv(OUT / "ablation_summary.csv")

wide = test.pivot(
    index="seed", columns="model", values="f1"
)

pairs = [
    ("Structural contribution",
     "A02_Lexical_Structural",
     "A01_Lexical"),

    ("Explicit knowledge contribution",
     "A03_Lexical_Knowledge",
     "A01_Lexical"),

    ("Knowledge beyond structural",
     "A04_Lexical_Structural_Knowledge",
     "A02_Lexical_Structural"),

    ("Structural beyond knowledge",
     "A04_Lexical_Structural_Knowledge",
     "A03_Lexical_Knowledge"),

    ("Interaction contribution",
     "A05_Complete",
     "A04_Lexical_Structural_Knowledge"),

    ("Complete versus baseline",
     "A05_Complete",
     "A01_Lexical")
]

comparisons = []

for label, a, b in pairs:

    diff = (wide[a] - wide[b]) * 100

    comparisons.append({
        "comparison": label,
        "model": a,
        "baseline": b,
        "mean_difference_pp": diff.mean(),
        "std_difference_pp": diff.std(),
        "wins": int((diff > 1e-10).sum()),
        "losses": int((diff < -1e-10).sum()),
        "ties": int((diff.abs() <= 1e-10).sum())
    })

pd.DataFrame(comparisons).to_csv(
    OUT / "feature_contributions.csv",
    index=False
)

# Verify endpoint consistency with E19.

old = pd.read_csv("results/E19/all_metrics.csv")
old = old[old.split == "test"]

checks = []

for new_name, old_name in [
    ("A01_Lexical", "G01_Linear_SVM"),
    ("A05_Complete", "G11_SVM_Knowledge_V2")
]:

    a = test[test.model == new_name]
    b = old[old.model == old_name]

    joined = a.merge(
        b, on="seed", suffixes=("_new", "_old")
    )

    for _, row in joined.iterrows():

        checks.append({
            "seed": row.seed,
            "model": new_name,
            "reference": old_name,
            "f1_new": row.f1_new,
            "f1_old": row.f1_old,
            "absolute_difference": abs(
                row.f1_new - row.f1_old
            )
        })

check = pd.DataFrame(checks)

check.to_csv(
    OUT / "E19_consistency_check.csv",
    index=False
)

print("\nABLATION RESULTS")
print(summary.round(4).to_string())

print("\nFEATURE CONTRIBUTIONS")
print(pd.DataFrame(comparisons).round(4).to_string(
    index=False
))

print("\nE19 CONSISTENCY CHECK")
print(check.round(6).to_string(index=False))

print("\nE21 COMPLETE", flush=True)
