from pathlib import Path

source = Path("experiments/E21_feature_ablation.py")
code = source.read_text(encoding="utf-8-sig")

code = code.replace(
    'OUT = Path("results/E21")',
    'OUT = Path("results/E22")'
)

start = code.index("CONFIGS = {")
end = code.index("\ndf = pd.concat", start)

code = code[:start] + '''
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
''' + code[end:]

start = code.index("    def matrix(parts, s):")
end = code.index(
    "    for name, parts in CONFIGS.items():",
    start
)

code = code[:start] + '''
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

''' + code[end:]

start = code.index("res = pd.DataFrame(results)")

code = code[:start] + '''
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

print("\\nRULE EFFECTIVENESS")
print(summary.round(4).to_string(index=False))

print("\\nE22A COMPLETE", flush=True)
'''

target = Path("experiments/E22_rule_ablation.py")

compile(code, str(target), "exec")
target.write_text(code, encoding="utf-8")

print("E22A script created successfully.")
