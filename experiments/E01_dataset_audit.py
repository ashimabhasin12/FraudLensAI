from pathlib import Path
import pandas as pd
import json

DATA_DIR = Path("data/raw")
OUTPUT_DIR = Path("results/E01")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

files = [
    p for p in DATA_DIR.rglob("*")
    if p.suffix.lower() in [".csv", ".xlsx", ".xls"]
]

if not files:
    raise FileNotFoundError("No datasets found in data/raw")

reports = []

for i, path in enumerate(files, 1):
    print("\n" + "=" * 60)
    print("DATASET:", path)

    try:
        if path.suffix.lower() == ".csv":
            df = pd.read_csv(path)
        else:
            df = pd.read_excel(path)

        report = {
            "dataset": str(path),
            "rows": len(df),
            "columns": len(df.columns),
            "column_names": df.columns.tolist(),
            "duplicate_rows": int(df.duplicated().sum()),
            "missing_values": df.isna().sum().to_dict(),
            "label_distributions": {}
        }

        print("Rows:", len(df))
        print("Columns:", len(df.columns))
        print("Duplicate rows:", df.duplicated().sum())
        print("\nColumn names:")
        print(df.columns.tolist())

        print("\nMissing values:")
        print(df.isna().sum())

        for col in df.columns:
            if df[col].nunique() <= 10:
                counts = df[col].value_counts(dropna=False)
                print(f"\nDistribution: {col}")
                print(counts)

                report["label_distributions"][col] = {
                    str(k): int(v) for k, v in counts.items()
                }

        summary = pd.DataFrame({
            "column": df.columns,
            "dtype": df.dtypes.astype(str).values,
            "missing_count": df.isna().sum().values,
            "missing_percent": (
                df.isna().mean().values * 100
            ).round(2),
            "unique_values": df.nunique().values
        })

        summary.to_csv(
            OUTPUT_DIR / f"dataset_{i}_summary.csv",
            index=False
        )

        reports.append(report)

    except Exception as e:
        print("ERROR:", e)
        reports.append({
            "dataset": str(path),
            "error": str(e)
        })

with open(
    OUTPUT_DIR / "dataset_audit.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(reports, f, indent=4, default=str)

print("\nAudit finished. Check results/E01/")
