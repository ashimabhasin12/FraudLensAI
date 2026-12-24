from pathlib import Path
import shutil
import pandas as pd

root = Path("results/E22")

baseline = pd.read_csv("results/E21/all_metrics.csv")

baseline = baseline[
    baseline.model == "A05_Complete"
].copy()

ablation = pd.read_csv(root / "all_metrics.csv")

combined = pd.concat(
    [baseline, ablation],
    ignore_index=True
)

combined.to_csv(
    root / "bootstrap_metrics.csv",
    index=False
)

for seed in [42, 123, 2027, 3407, 5678]:

    name = f"{seed}_A05_Complete_test.csv"

    shutil.copy2(
        Path("results/E21") / name,
        root / name
    )

source = Path("experiments/E21B_bootstrap.py")

code = source.read_text(encoding="utf-8-sig")

code = code.replace(
    'Path("results/E21")',
    'Path("results/E22")'
)

code = code.replace(
    'Path("results/E21B")',
    'Path("results/E22E")'
)

code = code.replace(
    '"all_metrics.csv"',
    '"bootstrap_metrics.csv"'
)

start = code.index("pairs = ")
end = code.index("\n", start)

pairs = [
    ("A05_Complete", f"Drop_K{i:02d}")
    for i in range(1, 11)
]

code = (
    code[:start] +
    "pairs = " + repr(pairs) +
    code[end:]
)

code = code.replace(
    "All 25 prediction files verified.",
    "All 55 prediction files verified."
)

code = code.replace(
    "E21B COMPLETE",
    "E22E COMPLETE"
)

target = Path("experiments/E22E_bootstrap.py")

compile(code, str(target), "exec")

target.write_text(
    code, encoding="utf-8"
)

print("E22E script created successfully.")
