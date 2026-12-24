from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import (
    precision_score, recall_score,
    f1_score, average_precision_score
)

OUT = Path("results/E27D")
OUT.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 123, 2027, 3407, 5678]

MODELS = {
    "A01_Lexical": "E21",
    "A02_Lexical_Structural": "E21",
    "A03_Lexical_Knowledge": "E21",
    "A04_Lexical_Structural_Knowledge": "E21",
    "A05_Complete": "E21",
    "DistilBERT": "E27"
}

SUBSETS = [
    "Unseen_Template_Groups",
    "No_Obvious_Keywords",
    "High_Legitimate_Similarity",
    "Subtle_Contextual_Indicators",
    "Multiple_Fraud_Indicators",
    "No_Explicit_Rule_Matches",
    "Any_Explicit_Rule_Match"
]

membership = pd.read_csv(
    "results/E23/case_membership.csv"
)

assert len(membership) == 12525
assert not membership.duplicated(
    ["seed", "text_hash"]
).any()

rows = []

for seed in SEEDS:

    ref = membership[
        membership.seed == seed
    ].set_index("text_hash").sort_index()

    for model, folder in MODELS.items():

        p = pd.read_csv(
            f"results/{folder}/{seed}_{model}_test.csv"
        ).set_index("text_hash").sort_index()

        assert p.index.is_unique
        assert p.index.equals(ref.index)

        assert np.array_equal(
            p.actual.to_numpy(),
            ref.actual.to_numpy()
        )

        assert np.array_equal(
            p.group_id.to_numpy(),
            ref.group_id.to_numpy()
        )

        for subset in SUBSETS:

            q = p.loc[ref[subset] == 1]

            y = q.actual.to_numpy()
            pred = q.predicted.to_numpy()

            positives = int(y.sum())

            rows.append({
                "seed": seed,
                "model": model,
                "subset": subset,
                "records": len(q),
                "fraudulent": positives,
                "legitimate": len(q)-positives,
                "precision": precision_score(
                    y, pred, zero_division=0
                ) if positives else np.nan,
                "recall": recall_score(
                    y, pred, zero_division=0
                ) if positives else np.nan,
                "f1": f1_score(
                    y, pred, zero_division=0
                ) if positives else np.nan,
                "average_precision":
                    average_precision_score(
                        y, q.score
                    ) if positives else np.nan,
                "tp": int(((y==1)&(pred==1)).sum()),
                "fp": int(((y==0)&(pred==1)).sum()),
                "fn": int(((y==1)&(pred==0)).sum()),
                "tn": int(((y==0)&(pred==0)).sum())
            })

results = pd.DataFrame(rows)

results.to_csv(
    OUT / "challenging_metrics_per_seed.csv",
    index=False
)

summary = results.groupby(
    ["subset", "model"]
).agg(
    records=("records", "sum"),
    fraud_appearances=("fraudulent", "sum"),
    valid_seeds=("f1", "count"),
    mean_f1=("f1", "mean"),
    std_f1=("f1", "std"),
    mean_precision=("precision", "mean"),
    mean_recall=("recall", "mean"),
    mean_ap=("average_precision", "mean"),
    tp=("tp", "sum"),
    fp=("fp", "sum"),
    fn=("fn", "sum"),
    tn=("tn", "sum")
).reset_index()

summary.to_csv(
    OUT / "challenging_summary.csv",
    index=False
)

pivot = summary.pivot(
    index="subset",
    columns="model",
    values="mean_f1"
)

comparisons = pd.DataFrame({
    "fraud_appearances":
        summary.groupby("subset").fraud_appearances.first(),
    "FraudLensAI_vs_DistilBERT_pp":
        100*(pivot.A05_Complete-pivot.DistilBERT),
    "FraudLensAI_vs_Lexical_pp":
        100*(pivot.A05_Complete-pivot.A01_Lexical),
    "FraudLensAI_vs_Structural_pp":
        100*(pivot.A05_Complete-pivot.A02_Lexical_Structural),
    "Knowledge_vs_Lexical_pp":
        100*(pivot.A03_Lexical_Knowledge-pivot.A01_Lexical),
    "Knowledge_beyond_Structural_pp":
        100*(pivot.A04_Lexical_Structural_Knowledge
             -pivot.A02_Lexical_Structural)
})

comparisons["interpretation"] = np.where(
    comparisons.fraud_appearances < 30,
    "Descriptive only - limited support",
    "Exploratory comparison"
)

comparisons.to_csv(
    OUT / "scenario_comparisons.csv"
)

pivot.to_csv(
    OUT / "scenario_f1_matrix.csv"
)

print("\nCHALLENGING CASE F1 (%)")
print((pivot*100).round(2).to_string())

print("\nSCENARIO COMPARISONS (PP)")
print(comparisons.round(2).to_string())

print("\nE27D COMPLETE", flush=True)
