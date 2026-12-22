import pandas as pd
import numpy as np
from pathlib import Path

root = Path("results/E19")
df = pd.read_csv(root / "all_metrics.csv")

test = df[df["split"] == "test"]
pivot = test.pivot(index="seed", columns="model", values="f1")

pairs = [
    ("G07_Lexical_Knowledge_V1", "G02_Logistic_Regression"),
    ("G08_Lexical_Knowledge_V2", "G02_Logistic_Regression"),
    ("G11_SVM_Knowledge_V2", "G01_Linear_SVM"),
    ("G05_Knowledge_V2", "G04_Knowledge_V1"),
    ("G10_Hybrid_V2", "G09_Hybrid_V1")
]

rows = []

for a, b in pairs:
    d = pivot[a] - pivot[b]

    rows.append({
        "model": a,
        "baseline": b,
        "mean_difference_pp": d.mean() * 100,
        "std_difference_pp": d.std(ddof=1) * 100,
        "minimum_difference_pp": d.min() * 100,
        "maximum_difference_pp": d.max() * 100,
        "wins": int((d > 1e-10).sum()),
        "losses": int((d < -1e-10).sum()),
        "ties": int((d.abs() <= 1e-10).sum()),
        "splits": len(d)
    })

out = Path("results/E19A")
out.mkdir(parents=True, exist_ok=True)

result = pd.DataFrame(rows)
result.to_csv(out / "paired_comparisons.csv", index=False)

print(result.round(4).to_string(index=False))
print("\nE19A DESCRIPTIVE ANALYSIS COMPLETE")
