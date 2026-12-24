from pathlib import Path
import numpy as np
import pandas as pd

OUT = Path("results/E23B")
OUT.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 123, 2027, 3407, 5678]
B = 10000

cases = pd.read_csv(
    "results/E23/case_membership.csv"
)

models = [
    "A01_Lexical",
    "A02_Lexical_Structural",
    "A03_Lexical_Knowledge",
    "A04_Lexical_Structural_Knowledge",
    "A05_Complete"
]

subsets = [
    "Unseen_Template_Groups",
    "No_Obvious_Keywords",
    "High_Legitimate_Similarity",
    "Subtle_Contextual_Indicators",
    "Multiple_Fraud_Indicators",
    "No_Explicit_Rule_Matches",
    "Any_Explicit_Rule_Match"
]

pairs = [
    (4, 0),
    (2, 0),
    (3, 1),
    (4, 1),
    (4, 3)
]

groups = pd.Index(
    cases.group_id.unique()
)

G = len(groups)

counts = np.zeros(
    (len(subsets), len(models), 5, G, 3),
    dtype=np.int32
)

for j, seed in enumerate(SEEDS):

    data = cases[
        cases.seed == seed
    ].copy()

    assert data.text_hash.is_unique

    y = data.actual.to_numpy()
    gi = groups.get_indexer(data.group_id)

    for m, model in enumerate(models):

        p = pd.read_csv(
            f"results/E21/{seed}_{model}_test.csv"
        )

        assert p.text_hash.is_unique
        assert set(p.text_hash) == set(data.text_hash)

        p = p.set_index("text_hash").loc[
            data.text_hash
        ]

        assert np.array_equal(
            p.actual.to_numpy(), y
        )

        assert np.array_equal(
            p.group_id.to_numpy(),
            data.group_id.to_numpy()
        )

        pred = p.predicted.to_numpy()

        for k, subset in enumerate(subsets):

            mask = data[subset].to_numpy().astype(bool)

            for c, flag in enumerate([
                (y == 1) & (pred == 1),
                (y == 0) & (pred == 1),
                (y == 1) & (pred == 0)
            ]):

                np.add.at(
                    counts[k, m, j, :, c],
                    gi[mask & flag],
                    1
                )

def f1_from_counts(c):

    tp, fp, fn = np.moveaxis(c, -1, 0)

    den = 2 * tp + fp + fn

    return np.divide(
        2.0 * tp,
        den,
        out=np.zeros_like(den, dtype=float),
        where=den > 0
    )

rows = []

for k, subset in enumerate(subsets):

    print("Analyzing:", subset, flush=True)

    total = counts[k].sum(axis=2)

    fraud = int(
        (total[0, :, 0] + total[0, :, 2]).sum()
    )

    valid = (
        total[0, :, 0] + total[0, :, 2]
    ) > 0

    if fraud < 30:

        print(
            "Insufficient positive support for planned CI:",
            fraud,
            flush=True
        )

        for a, b in pairs:

            point = (
                f1_from_counts(total[a])[valid].mean()
                - f1_from_counts(total[b])[valid].mean()
            ) * 100

            rows.append({
                "subset": subset,
                "model": models[a],
                "baseline": models[b],
                "fraud_appearances": fraud,
                "mean_difference_pp": point,
                "ci_lower_pp": np.nan,
                "ci_upper_pp": np.nan,
                "status": "Descriptive_only"
            })

        continue

    point = f1_from_counts(total)[:, valid].mean(axis=1)

    flat = counts[k].transpose(
        2, 0, 1, 3
    ).reshape(G, -1).astype(float)

    rng = np.random.default_rng(42)

    boot = []

    for start in range(0, B, 100):

        size = min(100, B - start)

        weights = rng.multinomial(
            G,
            np.full(G, 1 / G),
            size=size
        )

        sampled = (weights @ flat).reshape(
            size, len(models), 5, 3
        )

        positive = (
            sampled[:, 0, :, 0]
            + sampled[:, 0, :, 2]
        )

        keep = (positive[:, valid] > 0).all(axis=1)

        scores = f1_from_counts(
            sampled[keep]
        )[:, :, valid].mean(axis=2)

        boot.append(scores)

    boot = np.concatenate(boot, axis=0)

    assert len(boot) > 0

    for a, b in pairs:

        delta = (boot[:, a] - boot[:, b]) * 100

        lo, hi = np.percentile(
            delta, [2.5, 97.5]
        )

        rows.append({
            "subset": subset,
            "model": models[a],
            "baseline": models[b],
            "fraud_appearances": fraud,
            "mean_difference_pp":
                (point[a] - point[b]) * 100,
            "ci_lower_pp": lo,
            "ci_upper_pp": hi,
            "ci_excludes_zero":
                bool(lo > 0 or hi < 0),
            "valid_bootstrap_repetitions": len(boot),
            "status": "Exploratory_CI"
        })

result = pd.DataFrame(rows)

result.to_csv(
    OUT / "challenging_case_confidence_intervals.csv",
    index=False
)

print(result.round(4).to_string(index=False))

print("\nE23B COMPLETE", flush=True)
