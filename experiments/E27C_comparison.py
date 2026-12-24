from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

OUT = Path("results/E27C")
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

frames = []
audits = []

for seed in SEEDS:

    reference = pd.read_csv(
        f"results/E19/split_{seed}.csv"
    )

    reference = reference[
        reference.split == "test"
    ].set_index("text_hash").sort_index()

    assert len(reference) == 2505
    assert reference.index.is_unique

    for model, folder in MODELS.items():

        p = pd.read_csv(
            f"results/{folder}/{seed}_{model}_test.csv"
        ).set_index("text_hash").sort_index()

        assert p.index.is_unique
        assert p.index.equals(reference.index)

        assert np.array_equal(
            p.actual.to_numpy(),
            reference.fraudulent.to_numpy()
        )

        assert np.array_equal(
            p.group_id.to_numpy(),
            reference.group_id.to_numpy()
        )

        assert p.predicted.isin([0, 1]).all()

        metrics = pd.read_csv(
            f"results/{folder}/all_metrics.csv"
        )

        expected = metrics[
            (metrics.seed == seed) &
            (metrics.model == model) &
            (metrics.split == "test")
        ]

        assert len(expected) == 1

        actual_f1 = f1_score(
            p.actual, p.predicted
        )

        assert abs(
            actual_f1 - expected.f1.iloc[0]
        ) < 1e-8

        audits.append({
            "seed": seed,
            "model": model,
            "f1": actual_f1,
            "records": len(p),
            "verified": True
        })

        p["seed"] = seed
        p["model"] = model
        frames.append(p.reset_index())

df = pd.concat(frames, ignore_index=True)

groups = sorted(df.group_id.unique())
group_index = {g:i for i,g in enumerate(groups)}
names = list(MODELS)

counts = np.zeros(
    (len(groups), len(names), len(SEEDS), 3),
    dtype=np.float64
)

for mi, model in enumerate(names):

    for si, seed in enumerate(SEEDS):

        p = df[
            (df.model == model) &
            (df.seed == seed)
        ]

        g = p.group_id.map(group_index).to_numpy()
        y = p.actual.to_numpy()
        pred = p.predicted.to_numpy()

        np.add.at(
            counts[:,mi,si,0], g,
            (y == 1) & (pred == 1)
        )

        np.add.at(
            counts[:,mi,si,1], g,
            (y == 0) & (pred == 1)
        )

        np.add.at(
            counts[:,mi,si,2], g,
            (y == 1) & (pred == 0)
        )

def calculate_f1(c):

    tp, fp, fn = (
        c[...,0], c[...,1], c[...,2]
    )

    denominator = 2*tp + fp + fn

    return np.divide(
        2*tp, denominator,
        out=np.zeros_like(tp),
        where=denominator > 0
    )

observed = calculate_f1(
    counts.sum(axis=0)
)

rng = np.random.default_rng(42)
flat = counts.reshape(len(groups), -1)

samples = []

print("Verified predictions:", len(audits))
print("Unique test groups:", len(groups))
print("Starting 10000 paired bootstrap repetitions")

for start in range(0, 10000, 100):

    weights = rng.multinomial(
        len(groups),
        np.full(len(groups), 1/len(groups)),
        size=100
    )

    sampled = (weights @ flat).reshape(
        100, len(names), len(SEEDS), 3
    )

    samples.append(
        calculate_f1(sampled).mean(axis=2)
    )

    if (start + 100) % 1000 == 0:
        print(start + 100, "/ 10000", flush=True)

boot = np.concatenate(samples)

rows = []
comparisons = []
sensitivity = []

for i, model in enumerate(names):

    low, high = np.percentile(
        boot[:,i], [2.5, 97.5]
    )

    rows.append({
        "model": model,
        "mean_f1": observed[i].mean(),
        "std_f1": observed[i].std(ddof=1),
        "ci_lower": low,
        "ci_upper": high
    })

    if model == "DistilBERT":
        continue

    delta = 100 * (
        boot[:,i] - boot[:,-1]
    )

    low, high = np.percentile(
        delta, [2.5, 97.5]
    )

    seed_diff = 100 * (
        observed[i] - observed[-1]
    )

    comparisons.append({
        "model": model,
        "baseline": "DistilBERT",
        "mean_difference_pp": seed_diff.mean(),
        "ci_lower_pp": low,
        "ci_upper_pp": high,
        "ci_excludes_zero": low > 0 or high < 0,
        "seed_wins": int((seed_diff > 0).sum()),
        "seed_losses": int((seed_diff < 0).sum())
    })

    for si, seed in enumerate(SEEDS):

        sensitivity.append({
            "model": model,
            "omitted_seed": seed,
            "mean_difference_pp":
                np.delete(seed_diff, si).mean()
        })

pd.DataFrame(audits).to_csv(
    OUT / "prediction_audit.csv", index=False
)

pd.DataFrame(rows).to_csv(
    OUT / "model_confidence_intervals.csv",
    index=False
)

pd.DataFrame(comparisons).to_csv(
    OUT / "paired_comparisons.csv",
    index=False
)

pd.DataFrame(sensitivity).to_csv(
    OUT / "leave_one_seed_out.csv",
    index=False
)

print("\nMODEL CONFIDENCE INTERVALS")
print(pd.DataFrame(rows).round(4).to_string(index=False))

print("\nPAIRED COMPARISONS")
print(pd.DataFrame(comparisons).round(4).to_string(index=False))

print("\nLEAVE-ONE-SEED-OUT SENSITIVITY")
print(pd.DataFrame(sensitivity).round(4).to_string(index=False))

print("\nE27C COMPLETE")
