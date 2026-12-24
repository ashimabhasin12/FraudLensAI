import pandas as pd
from pathlib import Path

out = Path("results/E20")

g = pd.read_csv("results/E19/grouped_summary.csv")
r = pd.read_csv("results/E20/random_summary.csv")

metrics = [
    "precision_mean",
    "recall_mean",
    "f1_mean",
    "average_precision_mean",
    "pr_auc_mean",
    "mcc_mean",
    "roc_auc_mean"
]

comparison = r[["model"] + metrics].merge(
    g[["model"] + metrics],
    on="model",
    suffixes=("_random", "_grouped"),
    validate="one_to_one"
)

assert len(comparison) == 12

for metric in metrics:
    comparison[metric + "_difference_pp"] = (
        comparison[metric + "_random"] -
        comparison[metric + "_grouped"]
    ) * 100

comparison.to_csv(
    out / "random_vs_grouped_comparison.csv",
    index=False
)

audit = pd.read_csv(out / "split_audit.csv")
test = audit[audit["split"] == "test"].copy()

test["exposure_percent"] = (
    test["records_exposed_to_train"] /
    test["records"] * 100
)

test.to_csv(out / "template_exposure_summary.csv", index=False)

print("\nRANDOM VS GROUPED")
print(comparison[[
    "model",
    "f1_mean_random",
    "f1_mean_grouped",
    "f1_mean_difference_pp"
]].round(4).to_string(index=False))

print("\nTEMPLATE EXPOSURE")
print(test.round(4).to_string(index=False))

print("\nMean exposure:", test.exposure_percent.mean())
print("\nE20 ANALYSIS COMPLETE")
