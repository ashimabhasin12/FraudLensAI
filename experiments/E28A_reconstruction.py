from pathlib import Path
import hashlib
import re
import pandas as pd

OUT = Path("results/E28")
OUT.mkdir(parents=True, exist_ok=True)

raw = pd.read_csv(
    "data/raw/emscad/fake_job_postings.csv"
)

df = pd.concat([
    pd.read_csv(f"data/processed/grouped/{s}.csv")
    for s in ["train", "validation", "test"]
], ignore_index=True)

FIELDS = [
    "title", "location", "department",
    "salary_range", "company_profile",
    "description", "requirements", "benefits",
    "employment_type", "required_experience",
    "required_education", "industry", "function"
]

assert all(c in raw.columns for c in FIELDS)
assert len(df) == 17535
assert df.text_hash.is_unique

def normalize(text):
    return re.sub(r"\s+", " ", text.lower()).strip()

def build_text(row, removed=()):
    return " ".join(
        f"{field}: {str(row[field]).strip()}"
        for field in FIELDS
        if field not in removed
        and pd.notna(row[field])
        and str(row[field]).strip()
    )

def text_hash(text):
    return hashlib.sha256(
        normalize(text).encode("utf-8")
    ).hexdigest()

raw["reconstructed_text"] = raw.apply(
    build_text, axis=1
)

raw["text_hash"] = raw.reconstructed_text.map(
    text_hash
)

matched = df[
    ["text_hash", "fraudulent", "text"]
].merge(
    raw[["text_hash", "fraudulent",
         "reconstructed_text"] + FIELDS],
    on=["text_hash", "fraudulent"],
    how="left",
    indicator=True
)

print("Raw advertisements:", len(raw))
print("Processed advertisements:", len(df))

coverage = matched.groupby(
    "text_hash"
)["_merge"].apply(
    lambda x: (x == "both").any()
)

print("Matched advertisements:", int(coverage.sum()))
print("Unmatched advertisements:", int((~coverage).sum()))
print("Coverage:", round(100*coverage.mean(), 4), "%")

audit = coverage.rename("matched").reset_index()

audit.to_csv(
    OUT / "reconstruction_audit.csv",
    index=False
)

if not coverage.all():
    print("RECONSTRUCTION MISMATCH")
    print("Original preprocessing must be checked.")
    raise SystemExit(1)

matched = matched.drop_duplicates("text_hash")

exact = (
    matched.text.fillna("") ==
    matched.reconstructed_text.fillna("")
)

print("Exact text agreement:", int(exact.sum()))
print("Exact text agreement (%):",
      round(100*exact.mean(), 4))

matched[
    ["text_hash", "fraudulent"] + FIELDS
].to_csv(
    OUT / "verified_source_fields.csv",
    index=False
)

print("\nFIELD AVAILABILITY")

for field in FIELDS:
    print(
        field,
        "Present:", matched[field].notna().sum(),
        "Missing:", matched[field].isna().sum()
    )

print("\nE28A RECONSTRUCTION AUDIT COMPLETE")
