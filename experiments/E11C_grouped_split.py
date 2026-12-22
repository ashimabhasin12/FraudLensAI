from pathlib import Path
import re
import json
import hashlib
import pandas as pd

from sklearn.model_selection import StratifiedGroupKFold

OUTPUT = Path("results/E11C")
DATA = Path("data/processed/grouped")

OUTPUT.mkdir(parents=True, exist_ok=True)
DATA.mkdir(parents=True, exist_ok=True)

frames = []

for split in ["train", "validation", "test"]:

    df = pd.read_csv(
        f"data/processed/{split}.csv"
    )

    df["original_split"] = split
    frames.append(df)

df = pd.concat(
    frames, ignore_index=True
)

assert df["text_hash"].is_unique

fields = [
    "title", "location", "department",
    "salary_range", "company_profile",
    "description", "requirements",
    "benefits", "employment_type",
    "required_experience",
    "required_education", "industry",
    "function"
]

marker = re.compile(
    r"\b(" + "|".join(fields) + r"):\s*",
    re.IGNORECASE
)

def extract_fields(text):

    text = str(text)
    matches = list(marker.finditer(text))
    result = {}

    for i, match in enumerate(matches):

        end = (
            matches[i + 1].start()
            if i + 1 < len(matches)
            else len(text)
        )

        value = text[match.end():end]

        value = re.sub(
            r"[^\w\s]", " ", value.lower()
        )

        value = " ".join(value.split())

        result[match.group(1).lower()] = value

    return result

parent = list(range(len(df)))

def find(i):

    while parent[i] != i:

        parent[i] = parent[parent[i]]
        i = parent[i]

    return i

def union(a, b):

    a, b = find(a), find(b)

    if a != b:
        parent[b] = a

seen = {}
parsed_records = 0

print("Identifying repeated templates...", flush=True)

for i, text in enumerate(df["text"]):

    values = extract_fields(text)

    if values:
        parsed_records += 1

    for field in ["company_profile", "description"]:

        value = values.get(field, "")

        if len(value.split()) < 15:
            continue

        key = (
            field,
            hashlib.sha256(
                value.encode("utf-8")
            ).hexdigest()
        )

        if key in seen:

            union(i, seen[key])

        else:

            seen[key] = i

if parsed_records == 0:
    raise ValueError("No field markers found. Check preprocessing.")

df["group_id"] = [
    find(i) for i in range(len(df))
]

groups = df.groupby("group_id").agg(
    records=("text_hash", "size"),
    fraudulent=("fraudulent", "sum"),
    original_splits=("original_split", "nunique")
).reset_index()

groups.to_csv(
    OUTPUT / "template_groups.csv",
    index=False
)

cross_split = groups[
    groups["original_splits"] > 1
]

print("Creating group-based splits...", flush=True)

splitter = StratifiedGroupKFold(
    n_splits=7,
    shuffle=True,
    random_state=42
)

folds = list(splitter.split(
    df,
    df["fraudulent"],
    groups=df["group_id"]
))

test_idx = folds[0][1]
val_idx = folds[1][1]

excluded = set(test_idx) | set(val_idx)

train_idx = [
    i for i in range(len(df))
    if i not in excluded
]

new_splits = {
    "train": df.iloc[train_idx],
    "validation": df.iloc[val_idx],
    "test": df.iloc[test_idx]
}

group_sets = {
    name: set(part["group_id"])
    for name, part in new_splits.items()
}

assert not group_sets["train"] & group_sets["test"]
assert not group_sets["train"] & group_sets["validation"]
assert not group_sets["validation"] & group_sets["test"]

split_summary = []

for name, part in new_splits.items():

    assert part["fraudulent"].nunique() == 2

    part.to_csv(
        DATA / f"{name}.csv",
        index=False
    )

    split_summary.append({
        "split": name,
        "records": len(part),
        "fraudulent": int(part["fraudulent"].sum()),
        "legitimate": int(
            (part["fraudulent"] == 0).sum()
        ),
        "groups": part["group_id"].nunique(),
        "fraud_rate": float(
            part["fraudulent"].mean()
        )
    })

summary = {
    "total_records": len(df),
    "parsed_records": parsed_records,
    "total_groups": len(groups),
    "repeated_template_groups": int(
        (groups["records"] > 1).sum()
    ),
    "original_cross_split_groups": len(cross_split),
    "records_in_cross_split_groups": int(
        cross_split["records"].sum()
    ),
    "largest_group": int(groups["records"].max()),
    "new_cross_split_groups": 0
}

with open(
    OUTPUT / "leakage_summary.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(summary, f, indent=4)

pd.DataFrame(split_summary).to_csv(
    OUTPUT / "grouped_split_summary.csv",
    index=False
)

print("\nLEAKAGE AUDIT")
print(json.dumps(summary, indent=4))

print("\nNEW GROUPED SPLITS")
print(pd.DataFrame(split_summary).to_string(index=False))

print("\nE11C completed successfully.")

