import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    auc,
    f1_score
)

ROOT = Path("results/E19")
OUT = Path("results/E19B")
OUT.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 123, 2027, 3407, 5678]
B = 10000
rng = np.random.default_rng(42)

metrics = pd.read_csv(ROOT / "all_metrics.csv")
models = sorted(metrics["model"].unique())

pairs = [
    ("G07_Lexical_Knowledge_V1", "G02_Logistic_Regression"),
    ("G08_Lexical_Knowledge_V2", "G02_Logistic_Regression"),
    ("G11_SVM_Knowledge_V2", "G01_Linear_SVM"),
    ("G05_Knowledge_V2", "G04_Knowledge_V1"),
    ("G10_Hybrid_V2", "G09_Hybrid_V1")
]

references = {}
all_groups = set()
audits = []

for seed in SEEDS:
    split = pd.read_csv(ROOT / f"split_{seed}.csv")
    assert split["text_hash"].is_unique

    groups = {
        name: set(split.loc[split["split"] == name, "group_id"])
        for name in ["train", "validation", "test"]
    }

    assert not groups["train"] & groups["validation"]
    assert not groups["train"] & groups["test"]
    assert not groups["validation"] & groups["test"]

    ref = split[split["split"] == "test"].copy()
    ref = ref.set_index("text_hash").sort_index()

    references[seed] = ref
    all_groups.update(ref["group_id"])

group_ids = sorted(all_groups)
group_map = {g: i for i, g in enumerate(group_ids)}
N = len(group_ids)

print("Unique test template groups:", N)

counts = np.zeros((len(models), len(SEEDS), N, 3))
observed = np.zeros((len(models), len(SEEDS)))

for mi, model in enumerate(models):
    for si, seed in enumerate(SEEDS):
        ref = references[seed]

        pred = pd.read_csv(
            ROOT / f"{seed}_{model}_test.csv"
        ).set_index("text_hash")

        assert pred.index.is_unique
        assert set(pred.index) == set(ref.index)

        pred = pred.loc[ref.index]

        assert np.array_equal(
            pred["actual"], ref["fraudulent"]
        )
        assert np.array_equal(
            pred["group_id"], ref["group_id"]
        )

        y = pred["actual"].to_numpy()
        p = pred["predicted"].to_numpy()
        score = pred["score"].to_numpy()

        assert set(np.unique(y)) <= {0, 1}
        assert set(np.unique(p)) <= {0, 1}
        assert np.isfinite(score).all()

        idx = pred["group_id"].map(group_map).to_numpy()

        for ci, mask in enumerate([
            (y == 1) & (p == 1),
            (y == 0) & (p == 1),
            (y == 1) & (p == 0)
        ]):
            counts[mi, si, :, ci] = np.bincount(
                idx, weights=mask, minlength=N
            )

        observed[mi, si] = f1_score(
            y, p, zero_division=0
        )

        precision, recall, _ = precision_recall_curve(
            y, score
        )

        ap = average_precision_score(y, score)
        pr_auc = auc(recall, precision)

        saved = metrics[
            (metrics["seed"] == seed) &
            (metrics["model"] == model) &
            (metrics["split"] == "test")
        ].iloc[0]

        assert np.isclose(ap, saved["average_precision"])
        assert np.isclose(pr_auc, saved["pr_auc"])
        assert np.isclose(observed[mi, si], saved["f1"])

        audits.append({
            "seed": seed,
            "model": model,
            "records": len(y),
            "fraudulent": int(y.sum()),
            "unique_scores": len(np.unique(score)),
            "average_precision": ap,
            "pr_auc": pr_auc,
            "pr_auc_minus_ap": pr_auc - ap,
            "metrics_verified": True
        })

print("All 60 prediction files verified.")

flat = counts.transpose(2, 0, 1, 3).reshape(N, -1)

boot = np.zeros((B, len(models)))

for start in range(0, B, 100):
    size = min(100, B - start)

    weights = rng.multinomial(
        N, np.full(N, 1 / N), size=size
    )

    totals = (weights @ flat).reshape(
        size, len(models), len(SEEDS), 3
    )

    tp = totals[..., 0]
    fp = totals[..., 1]
    fn = totals[..., 2]

    denom = 2 * tp + fp + fn

    f1 = np.divide(
        2 * tp, denom,
        out=np.zeros_like(tp),
        where=denom > 0
    )

    boot[start:start + size] = f1.mean(axis=2)

    if (start + size) % 1000 == 0:
        print("Bootstrap:", start + size, "/", B)

summary = []

for mi, model in enumerate(models):
    lo, hi = np.percentile(boot[:, mi], [2.5, 97.5])

    summary.append({
        "model": model,
        "mean_f1": observed[mi].mean(),
        "ci_lower": lo,
        "ci_upper": hi
    })

comparisons = []

for a, b in pairs:
    ai = models.index(a)
    bi = models.index(b)

    d = boot[:, ai] - boot[:, bi]
    lo, hi = np.percentile(d, [2.5, 97.5])

    comparisons.append({
        "model": a,
        "baseline": b,
        "mean_difference_pp":
            (observed[ai] - observed[bi]).mean() * 100,
        "ci_lower_pp": lo * 100,
        "ci_upper_pp": hi * 100,
        "ci_excludes_zero": bool(lo > 0 or hi < 0),
        "bootstrap_win_fraction": float((d > 0).mean())
    })

pd.DataFrame(summary).to_csv(
    OUT / "model_confidence_intervals.csv", index=False
)

pd.DataFrame(comparisons).to_csv(
    OUT / "paired_confidence_intervals.csv", index=False
)

pd.DataFrame(audits).to_csv(
    OUT / "metric_consistency_audit.csv", index=False
)

print("\nMODEL CONFIDENCE INTERVALS")
print(pd.DataFrame(summary).round(4).to_string(index=False))

print("\nPAIRED CONFIDENCE INTERVALS")
print(pd.DataFrame(comparisons).round(4).to_string(index=False))

print("\nKNOWLEDGE V1 PR-AUC AUDIT")
audit = pd.DataFrame(audits)
print(audit[
    audit["model"] == "G04_Knowledge_V1"
].round(4).to_string(index=False))

print("\nE19B COMPLETE")
