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

OUT = Path("results/E22")
OUT.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 123, 2027, 3407, 5678]


RULES = [f"K{i:02d}" for i in range(1, 11)]

DEPENDENCIES = {
    "I01_remote_low_barrier": {"K09", "K10"},
    "I02_payment_pressure": {"K01", "K05"},
    "I03_unofficial_sensitive": {"K07", "K06"},
    "I04_income_low_barrier": {"K03", "K09"}
}

CONFIGS = {
    f"Drop_{rule}": ["lexical", "structural", rule]
    for rule in RULES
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

        removed = parts[-1]

        keep_k = [
            j for j, col in enumerate(columns["knowledge"])
            if col != removed
        ]

        keep_i = [
            j for j, col in enumerate(columns["interaction"])
            if removed not in DEPENDENCIES[col]
        ]

        return hstack([
            feats["lexical"][s],
            feats["structural"][s],
            feats["knowledge"][s][:, keep_k],
            feats["interaction"][s][:, keep_i]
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
test = res[res.split == "test"].copy()

assert len(test) == 50

baseline = pd.read_csv("results/E21/all_metrics.csv")

baseline = baseline[
    (baseline.split == "test") &
    (baseline.model == "A05_Complete")
]

metrics = [
    "f1", "precision", "recall",
    "average_precision", "mcc"
]

merged = test.merge(
    baseline[["seed"] + metrics],
    on="seed",
    suffixes=("_without", "_full"),
    validate="many_to_one"
)

for metric in metrics:

    merged[metric + "_contribution_pp"] = (
        merged[metric + "_full"] -
        merged[metric + "_without"]
    ) * 100

merged.to_csv(
    OUT / "rule_ablation_per_seed.csv",
    index=False
)

rows = []

for name, part in merged.groupby("model"):

    d = part["f1_contribution_pp"]

    rows.append({
        "rule": name.replace("Drop_", ""),
        "f1_without_rule": part.f1_without.mean(),
        "f1_full": part.f1_full.mean(),
        "f1_contribution_pp": d.mean(),
        "std_contribution_pp": d.std(),
        "recall_contribution_pp":
            part.recall_contribution_pp.mean(),
        "precision_contribution_pp":
            part.precision_contribution_pp.mean(),
        "ap_contribution_pp":
            part.average_precision_contribution_pp.mean(),
        "positive_splits": int((d > 1e-10).sum()),
        "negative_splits": int((d < -1e-10).sum()),
        "ties": int((d.abs() <= 1e-10).sum())
    })

summary = pd.DataFrame(rows).sort_values(
    "f1_contribution_pp", ascending=False
)

summary.to_csv(
    OUT / "rule_effectiveness_summary.csv",
    index=False
)

print("\nRULE EFFECTIVENESS")
print(summary.round(4).to_string(index=False))

print("\nE22A COMPLETE", flush=True)
