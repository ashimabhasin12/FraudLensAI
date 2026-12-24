from pathlib import Path
import pandas as pd

source = Path("experiments/E19B_bootstrap.py")
code = source.read_text(encoding="utf-8-sig")

code = code.replace(
    'ROOT = Path("results/E19")',
    'ROOT = Path("results/E21")'
)

code = code.replace(
    'OUT = Path("results/E19B")',
    'OUT = Path("results/E21B")'
)

code = code.replace(
    'ROOT / f"split_{seed}.csv"',
    'Path("results/E19") / f"split_{seed}.csv"'
)

comparisons = pd.read_csv(
    "results/E21/feature_contributions.csv"
)

pairs = list(zip(
    comparisons["model"],
    comparisons["baseline"]
))

start = code.index("pairs = [")
end = code.index("\n]", start) + 2

code = (
    code[:start] +
    "pairs = " + repr(pairs) +
    code[end:]
)

code = code.replace(
    "All 60 prediction files verified.",
    "All 25 prediction files verified."
)

start = code.index(
    'print("\\nKNOWLEDGE V1 PR-AUC AUDIT")'
)

code = code[:start] + '''
print("\\nE21B COMPLETE")
'''

target = Path("experiments/E21B_bootstrap.py")

compile(code, str(target), "exec")
target.write_text(code, encoding="utf-8")

print("E21B script created.")
