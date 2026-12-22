from pathlib import Path
import pandas as pd
import hashlib
import json

path = next(
    Path("data/raw").rglob("fake_job_postings.csv")
)

df = pd.read_csv(path)

summary = {
    "filename": path.name,
    "file_size_bytes": path.stat().st_size,
    "sha256": hashlib.sha256(
        path.read_bytes()
    ).hexdigest(),
    "total_records": len(df),
    "columns": df.columns.tolist(),
    "label_distribution": {
        str(k): int(v)
        for k, v in df["fraudulent"].value_counts().items()
    },
    "missing_labels": int(
        df["fraudulent"].isna().sum()
    ),
    "duplicate_rows": int(df.duplicated().sum()),
    "missing_values": {
        k: int(v)
        for k, v in df.isna().sum().items()
    }
}

output = Path("results/E17")
output.mkdir(parents=True, exist_ok=True)

with open(
    output / "dataset_integrity.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(summary, f, indent=4)

print(json.dumps(summary, indent=4))
print("\nDataset integrity audit completed.")
