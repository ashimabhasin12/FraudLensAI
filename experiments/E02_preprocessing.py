from pathlib import Path
import pandas as pd
import json
import hashlib
from sklearn.model_selection import train_test_split

SEED = 42
OUTPUT = Path("data/processed")
RESULTS = Path("results/E02")

OUTPUT.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)

files = list(Path("data/raw/emscad").rglob("*.csv"))

if not files:
    raise FileNotFoundError("EMSCAD CSV not found")

df = pd.read_csv(files[0])

original_count = len(df)

print("Original dataset:", df.shape)

text_columns = [
    "title",
    "location",
    "department",
    "salary_range",
    "company_profile",
    "description",
    "requirements",
    "benefits",
    "employment_type",
    "required_experience",
    "required_education",
    "industry",
    "function"
]

text_columns = [
    col for col in text_columns if col in df.columns
]

df["fraudulent"] = pd.to_numeric(
    df["fraudulent"], errors="coerce"
)

df = df[df["fraudulent"].isin([0, 1])].copy()
df["fraudulent"] = df["fraudulent"].astype(int)

valid_count = len(df)

df[text_columns] = df[text_columns].fillna("").astype(str)

df["text"] = df[text_columns].apply(
    lambda row: " ".join(
        f"{col}: {row[col]}"
        for col in text_columns
        if row[col].strip()
    ),
    axis=1
)

df = df[df["text"].str.strip().ne("")].copy()

nonempty_count = len(df)

df["normalized_text"] = (
    df["text"]
    .str.lower()
    .str.replace(r"\s+", " ", regex=True)
    .str.strip()
)

df["text_hash"] = df["normalized_text"].apply(
    lambda x: hashlib.sha256(x.encode("utf-8")).hexdigest()
)

conflicts = df.groupby("text_hash")["fraudulent"].nunique()
conflicting_hashes = conflicts[conflicts > 1].index

df = df[~df["text_hash"].isin(conflicting_hashes)].copy()

after_conflicts = len(df)

df = df.drop_duplicates(subset=["text_hash"]).copy()

cleaned_count = len(df)

df = df.drop(columns=["normalized_text"])

train, remaining = train_test_split(
    df,
    test_size=0.30,
    stratify=df["fraudulent"],
    random_state=SEED
)

validation, test = train_test_split(
    remaining,
    test_size=0.50,
    stratify=remaining["fraudulent"],
    random_state=SEED
)

assert not set(train.text_hash) & set(test.text_hash)
assert not set(train.text_hash) & set(validation.text_hash)
assert not set(validation.text_hash) & set(test.text_hash)

datasets = {
    "train": train,
    "validation": validation,
    "test": test
}

summary = {
    "random_seed": SEED,
    "original_records": original_count,
    "invalid_labels_removed": original_count - valid_count,
    "empty_records_removed": valid_count - nonempty_count,
    "conflicting_records_removed": nonempty_count - after_conflicts,
    "duplicate_records_removed": after_conflicts - cleaned_count,
    "cleaned_records": cleaned_count,
    "splits": {}
}

for name, dataset in datasets.items():

    dataset.to_csv(OUTPUT / f"{name}.csv", index=False)

    counts = dataset["fraudulent"].value_counts()

    summary["splits"][name] = {
        "records": len(dataset),
        "legitimate": int(counts.get(0, 0)),
        "fraudulent": int(counts.get(1, 0)),
        "fraud_percentage": round(
            dataset["fraudulent"].mean() * 100, 2
        )
    }

    print(f"\n{name.upper()}")
    print(summary["splits"][name])

with open(
    RESULTS / "preprocessing_summary.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(summary, f, indent=4)

print("\nPreprocessing completed successfully.")
print("No identical normalized text across splits.")

