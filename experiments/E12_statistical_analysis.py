from pathlib import Path
import numpy as np
import pandas as pd

OUTPUT = Path("results/E12")
OUTPUT.mkdir(parents=True, exist_ok=True)

N_BOOTSTRAP = 10000
rng = np.random.default_rng(42)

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

reference = pd.read_csv(
    "data/processed/grouped/test.csv"
)

assert reference["text_hash"].is_unique

reference = reference.set_index("text_hash")

actual = reference["fraudulent"].to_numpy()

groups, group_index = np.unique(
    reference["group_id"],
    return_inverse=True
)

n_groups = len(groups)

counts = {}

def calculate_f1(tp, fp, fn):

    denominator = 2 * tp + fp + fn

    return np.divide(
        2 * tp,
        denominator,
        out=np.zeros_like(
            denominator, dtype=float
        ),
        where=denominator != 0
    )

for model in models:

    folder = (
        "E11F"
        if model.startswith(("G11", "G12"))
        else "E11D"
    )

    df = pd.read_csv(
        f"results/{folder}/{model}_test_predictions.csv"
    )

    assert df["text_hash"].is_unique
    assert set(df["text_hash"]) == set(reference.index)

    df = df.set_index("text_hash").loc[
        reference.index
    ]

    assert np.array_equal(df["actual"], actual)
    assert np.array_equal(
        df["group_id"], reference["group_id"]
    )

    pred = df["predicted"].to_numpy()

    tp = np.bincount(
        group_index,
        weights=(actual == 1) & (pred == 1),
        minlength=n_groups
    )

    fp = np.bincount(
        group_index,
        weights=(actual == 0) & (pred == 1),
        minlength=n_groups
    )

    fn = np.bincount(
        group_index,
        weights=(actual == 1) & (pred == 0),
        minlength=n_groups
    )

    counts[model] = (tp, fp, fn)

print("Models loaded:", len(models))
print("Independent template groups:", n_groups)
print("Bootstrap iterations:", N_BOOTSTRAP)

weights = rng.multinomial(
    n_groups,
    np.full(n_groups, 1 / n_groups),
    size=N_BOOTSTRAP
).astype(float)

bootstrap = {}
observed = {}
summary = []

for model, (tp, fp, fn) in counts.items():

    values = calculate_f1(
        weights @ tp,
        weights @ fp,
        weights @ fn
    )

    bootstrap[model] = values

    point = float(calculate_f1(
        tp.sum(), fp.sum(), fn.sum()
    ))

    observed[model] = point

    low, high = np.percentile(
        values, [2.5, 97.5]
    )

    summary.append({
        "model": model,
        "observed_f1": point,
        "bootstrap_mean_f1": values.mean(),
        "ci_lower": low,
        "ci_upper": high,
        "bootstrap_std": values.std(ddof=1)
    })

comparisons = [
    (
        "G07_Lexical_Knowledge_V1",
        "G02_Logistic_Regression"
    ),
    (
        "G08_Lexical_Knowledge_V2",
        "G07_Lexical_Knowledge_V1"
    ),
    (
        "G05_Knowledge_V2",
        "G04_Knowledge_V1"
    ),
    (
        "G10_Hybrid_V2",
        "G09_Hybrid_V1"
    ),
    (
        "G10_Hybrid_V2",
        "G06_Lexical_Semantic"
    ),
    (
        "G12_SVM_Full_V2",
        "G01_Linear_SVM"
    ),
    (
        "G11_SVM_Knowledge_V2",
        "G01_Linear_SVM"
    )
]

comparison_results = []

for a, b in comparisons:

    difference = bootstrap[a] - bootstrap[b]

    low, high = np.percentile(
        difference, [2.5, 97.5]
    )

    comparison_results.append({
        "model_a": a,
        "model_b": b,
        "observed_f1_difference":
            observed[a] - observed[b],
        "ci_lower": low,
        "ci_upper": high,
        "ci_excludes_zero": bool(
            low > 0 or high < 0
        ),
        "bootstrap_win_fraction":
            float((difference > 0).mean())
    })

summary_df = pd.DataFrame(summary).sort_values(
    "observed_f1",
    ascending=False
)

comparison_df = pd.DataFrame(comparison_results)

summary_df.to_csv(
    OUTPUT / "bootstrap_confidence_intervals.csv",
    index=False
)

comparison_df.to_csv(
    OUTPUT / "paired_model_comparisons.csv",
    index=False
)

print("\nBOOTSTRAP CONFIDENCE INTERVALS")
print(summary_df.round(4).to_string(index=False))

print("\nPAIRED MODEL COMPARISONS")
print(comparison_df.round(4).to_string(index=False))

print("\nE12 completed successfully.")
