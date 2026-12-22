from pathlib import Path
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import json

OUTPUT = Path("results/E08B")
FIGURES = Path("figures/E08B")

OUTPUT.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

path = Path("data/raw/cafc/cafc_reports.csv")

df = pd.read_csv(path, low_memory=False)

print("Total records:", len(df))
print("Available columns:", df.columns.tolist())

df.columns = df.columns.str.strip()

profile = pd.DataFrame({
    "column": df.columns,
    "unique_values": df.nunique().values,
    "missing_values": df.isna().sum().values
})

profile.to_csv(
    OUTPUT / "column_profile.csv",
    index=False
)

category_candidates = [
    c for c in df.columns
    if any(k in c.lower() for k in [
        "fraud type", "fraud_type", "category", "categories",
        "scam type", "fraud category"
    ])
]

print("Category candidates:", category_candidates)

matches = {}

for col in category_candidates:

    values = df[col].fillna("").astype(str)

    mask = values.str.contains(
        r"\bemployment\b|\bjob\b|\brecruitment\b",
        case=False,
        regex=True
    )

    if mask.any():
        matches[col] = mask

if not matches:

    print("No employment category automatically identified.")
    print("Inspect column_profile.csv before continuing.")
    raise SystemExit(1)

category = max(
    matches,
    key=lambda c: matches[c].sum()
)

employment = df.loc[matches[category]].copy()

print("\nSelected category column:", category)
print("Employment-related reports:", len(employment))
print(employment[category].value_counts())

summary = {
    "total_records": len(df),
    "employment_related_reports": len(employment),
    "employment_report_percentage": round(
        len(employment) / len(df) * 100, 4
    ),
    "category_column": category,
    "category_counts": {
        str(k): int(v)
        for k, v in employment[category].value_counts().items()
    }
}

employment[category].value_counts().to_csv(
    OUTPUT / "employment_categories.csv"
)

year_candidates = [
    c for c in df.columns
    if "year" in c.lower()
    and "birth" not in c.lower()
]

print("Year candidates:", year_candidates)

if len(year_candidates) == 1:

    year_col = year_candidates[0]

    yearly = employment.groupby(year_col).size()

    yearly.to_csv(
        OUTPUT / "annual_employment_reports.csv"
    )

    yearly.plot(kind="bar", figsize=(10, 6))

    plt.title("Reported Employment Fraud in Canada")
    plt.ylabel("Number of reports")
    plt.xlabel(year_col)
    plt.xticks(rotation=0)
    plt.tight_layout()

    plt.savefig(
        FIGURES / "annual_employment_reports.png",
        dpi=300
    )

    plt.close()

loss_candidates = [
    c for c in df.columns
    if any(k in c.lower() for k in [
        "loss", "lost", "financial"
    ])
]

print("Financial loss candidates:", loss_candidates)

with open(
    OUTPUT / "cafc_summary.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(summary, f, indent=4)

print(json.dumps(summary, indent=4))

print("\nE08B initial analysis completed.")


