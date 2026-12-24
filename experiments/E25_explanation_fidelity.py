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

OUT = Path("results/E25")
OUT.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 123, 2027, 3407, 5678]


CONFIGS = {
    "A05_Complete": [
        "lexical", "structural",
        "knowledge", "interaction"
    ]
}
explanation_rows = []
fidelity_rows = []
case_rows = []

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

                import json
                import joblib

                reference = pd.read_csv(
                    f"results/E21/{seed}_{name}_test.csv"
                ).set_index("text_hash").loc[
                    df.iloc[idx[s]].text_hash
                ]

                assert np.array_equal(
                    reference.actual.to_numpy(), actual
                )

                assert np.array_equal(
                    reference.group_id.to_numpy(),
                    groups[idx[s]]
                )

                assert np.array_equal(
                    reference.predicted.to_numpy(), pred
                ), "Prediction mismatch"

                score_error = float(np.max(np.abs(
                    reference.score.to_numpy() - scores
                )))

                assert score_error < 1e-6, score_error

                X = matrix(parts, s)
                coef = model.coef_.ravel()
                intercept = float(model.intercept_[0])

                contribution = X.multiply(coef).tocsr()

                reconstructed = (
                    np.asarray(
                        contribution.sum(axis=1)
                    ).ravel() + intercept
                )

                errors = np.abs(reconstructed - scores)

                assert errors.max() < 1e-8

                feature_names = list(
                    vectorizer.get_feature_names_out()
                )

                boundaries = {}
                offset = len(feature_names)

                boundaries["lexical"] = (
                    0, offset
                )

                for category in parts[1:]:

                    names = columns[category]

                    boundaries[category] = (
                        offset, offset + len(names)
                    )

                    feature_names.extend(names)
                    offset += len(names)

                assert offset == X.shape[1]

                category_scores = {}
                category_absolute = {}

                for category, (a, b) in boundaries.items():

                    block = contribution[:, a:b]

                    category_scores[category] = np.asarray(
                        block.sum(axis=1)
                    ).ravel()

                    category_absolute[category] = np.asarray(
                        abs(block).sum(axis=1)
                    ).ravel()

                # Set explicit rule features and dependent
                # interactions to their raw absent state.

                modified = X.tolil(copy=True)

                for category in ["knowledge", "interaction"]:

                    a, b = boundaries[category]

                    values = raw[
                        columns[category]
                    ].to_numpy()

                    scaler = StandardScaler().fit(
                        values[idx["train"]]
                    )

                    zero = scaler.transform(
                        np.zeros((1, b-a))
                    )[0]

                    modified[:, a:b] = np.tile(
                        zero, (X.shape[0], 1)
                    )

                counterfactual_scores = model.decision_function(
                    modified.tocsr()
                )

                counterfactual_pred = (
                    counterfactual_scores >= threshold
                ).astype(int)

                fidelity_rows.append({
                    "seed": seed,
                    "records": len(actual),
                    "prediction_agreement": 1.0,
                    "original_score_max_error": score_error,
                    "reconstruction_max_error":
                        float(errors.max()),
                    "counterfactual_prediction_changes":
                        int((pred != counterfactual_pred).sum())
                })

                labels = np.where(
                    actual == 1,
                    np.where(pred == 1, "TP", "FN"),
                    np.where(pred == 1, "FP", "TN")
                )

                for i in range(len(actual)):

                    total_abs = sum(
                        v[i]
                        for v in category_absolute.values()
                    )

                    explanation_rows.append({
                        "seed": seed,
                        "text_hash":
                            df.iloc[idx[s][i]].text_hash,
                        "group_id": groups[idx[s][i]],
                        "case_type": labels[i],
                        "actual": int(actual[i]),
                        "predicted": int(pred[i]),
                        "score": scores[i],
                        "threshold": threshold,
                        "intercept": intercept,
                        "reconstructed_score":
                            reconstructed[i],
                        "reconstruction_error": errors[i],
                        "counterfactual_score":
                            counterfactual_scores[i],
                        "counterfactual_prediction":
                            int(counterfactual_pred[i]),
                        **{
                            f"{k}_contribution": v[i]
                            for k, v in category_scores.items()
                        },
                        **{
                            f"{k}_absolute_share":
                                v[i] / total_abs
                                if total_abs else 0
                            for k, v in category_absolute.items()
                        }
                    })

                # Random, reproducible case selection.
                # Two distinct groups per outcome per seed.

                rng = np.random.default_rng(seed)

                for outcome in ["TP", "TN", "FP", "FN"]:

                    candidates = rng.permutation(
                        np.flatnonzero(labels == outcome)
                    )

                    selected_groups = set()

                    for i in candidates:

                        group = groups[idx[s][i]]

                        if group in selected_groups:
                            continue

                        selected_groups.add(group)

                        vector = contribution.getrow(i)

                        pairs = list(zip(
                            vector.indices,
                            vector.data
                        ))

                        positive = sorted(
                            [(j,v) for j,v in pairs if v > 0],
                            key=lambda t: t[1],
                            reverse=True
                        )[:10]

                        negative = sorted(
                            [(j,v) for j,v in pairs if v < 0],
                            key=lambda t: t[1]
                        )[:10]

                        evidence = engine.analyze(
                            texts[idx[s][i]]
                        )["evidence"]

                        case_rows.append({
                            "seed": seed,
                            "case_type": outcome,
                            "text_hash":
                                df.iloc[idx[s][i]].text_hash,
                            "group_id": group,
                            "text": texts[idx[s][i]],
                            "score": scores[i],
                            "threshold": threshold,
                            "counterfactual_score":
                                counterfactual_scores[i],
                            "counterfactual_prediction":
                                int(counterfactual_pred[i]),
                            "positive_features": json.dumps([
                                [feature_names[j], float(v)]
                                for j,v in positive
                            ]),
                            "negative_features": json.dumps([
                                [feature_names[j], float(v)]
                                for j,v in negative
                            ]),
                            "rule_evidence": json.dumps(
                                evidence, default=str
                            )
                        })

                        if len(selected_groups) == 2:
                            break

                model_dir = Path("models/E25")
                model_dir.mkdir(
                    parents=True, exist_ok=True
                )

                joblib.dump({
                    "classifier": model,
                    "vectorizer": vectorizer,
                    "threshold": threshold,
                    "components": parts,
                    "feature_names": feature_names,
                    "columns": columns,
                    "scalers": {
                        category: StandardScaler().fit(
                            raw[cols].to_numpy()[idx["train"]]
                        )
                        for category, cols in columns.items()
                    }
                }, model_dir / f"{seed}_A05_Complete.joblib")

                print(
                    "Explanation fidelity verified:",
                    seed,
                    flush=True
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


explanations = pd.DataFrame(explanation_rows)
fidelity = pd.DataFrame(fidelity_rows)
cases = pd.DataFrame(case_rows)

assert len(explanations) == 12525

explanations.to_csv(
    OUT / "explanation_contributions.csv",
    index=False
)

fidelity.to_csv(
    OUT / "fidelity_audit.csv",
    index=False
)

cases.to_csv(
    OUT / "representative_cases.csv",
    index=False
)

summary = explanations.groupby("case_type")[[
    "lexical_absolute_share",
    "structural_absolute_share",
    "knowledge_absolute_share",
    "interaction_absolute_share"
]].mean() * 100

summary.to_csv(
    OUT / "contribution_summary.csv"
)

print("\nFIDELITY AUDIT")
print(fidelity.to_string(index=False))

print("\nFEATURE CONTRIBUTION SHARES (%)")
print(summary.round(4).to_string())

print("\nREPRESENTATIVE CASES:", len(cases))

print("\nE25A COMPLETE", flush=True)
