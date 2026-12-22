from pathlib import Path
import re
import json
import hashlib
import numpy as np
import pandas as pd
import unicodedata

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors

OUTPUT = Path("results/E09A")
OUTPUT.mkdir(parents=True, exist_ok=True)

external_file = next(
    Path("data/raw/financial_scams").rglob("*.csv")
)

emscad_file = next(
    Path("data/raw/emscad").rglob("*.csv")
)

external = pd.read_csv(external_file)
emscad = pd.read_csv(emscad_file)

def normalize(text):

    text = unicodedata.normalize("NFKC", str(text))
    text = text.casefold()
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()

fields = [
    "title",
    "company_profile",
    "description",
    "requirements",
    "benefits"
]

fields = [
    col for col in fields if col in emscad.columns
]

reference = []

for idx, row in emscad.iterrows():

    parts = [
        str(row[col])
        for col in fields
        if pd.notna(row[col])
    ]

    for text in [" ".join(parts)] + parts:

        normalized = normalize(text)

        if normalized:
            reference.append({
                "source_row": idx,
                "text": normalized
            })

reference = pd.DataFrame(reference)

reference = reference.drop_duplicates(
    "text"
).reset_index(drop=True)

external["normalized"] = external["message"].apply(
    normalize
)

external = external[
    external["normalized"].ne("")
].copy()

reference_texts = set(reference["text"])

external["exact_overlap"] = external[
    "normalized"
].isin(reference_texts)

print("EMSCAD records:", len(emscad))
print("Reference text units:", len(reference))
print("External messages:", len(external))
print("Exact overlaps:", external["exact_overlap"].sum())

print("\nBuilding similarity index...", flush=True)

vectorizer = TfidfVectorizer(
    analyzer="char",
    ngram_range=(3, 5),
    min_df=2,
    max_features=100000,
    dtype=np.float32
)

X_reference = vectorizer.fit_transform(
    reference["text"]
)

X_external = vectorizer.transform(
    external["normalized"]
)

neighbors = NearestNeighbors(
    n_neighbors=1,
    metric="cosine",
    algorithm="brute",
    n_jobs=1
)

neighbors.fit(X_reference)

distances = []
indices = []

print("Checking near duplicates...", flush=True)

for start in range(0, len(external), 16):

    end = min(start + 16, len(external))

    d, i = neighbors.kneighbors(
        X_external[start:end]
    )

    distances.extend(d[:, 0])
    indices.extend(i[:, 0])

    print(
        f"Processed {end}/{len(external)}",
        flush=True
    )

external["maximum_similarity"] = np.clip(
    1 - np.array(distances), 0, 1
)

external["nearest_emscad_row"] = reference.iloc[
    indices
]["source_row"].to_numpy()

external["near_duplicate_candidate"] = (
    external["maximum_similarity"] >= 0.85
)

external["review_required"] = (
    external["exact_overlap"]
    | external["near_duplicate_candidate"]
)

external["message_hash"] = external[
    "normalized"
].apply(
    lambda t: hashlib.sha256(
        t.encode("utf-8")
    ).hexdigest()
)

external.drop(
    columns=["message", "normalized"]
).to_csv(
    OUTPUT / "contamination_audit.csv",
    index=False
)

review = external[
    external["review_required"]
].copy()

review.to_csv(
    "data/processed/external_overlap_review.csv",
    index=False
)

clean = external[
    ~external["review_required"]
][["label", "message"]]

clean.to_csv(
    "data/processed/external_screened.csv",
    index=False
)

summary = {
    "original_emscad_records": len(emscad),
    "reference_text_units": len(reference),
    "external_records": len(external),
    "exact_overlaps": int(
        external["exact_overlap"].sum()
    ),
    "near_duplicate_candidates": int(
        external["near_duplicate_candidate"].sum()
    ),
    "records_flagged_for_review": len(review),
    "screened_external_records": len(clean),
    "similarity_threshold": 0.85,
    "maximum_observed_similarity": float(
        external["maximum_similarity"].max()
    )
}

with open(
    OUTPUT / "contamination_summary.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(summary, f, indent=4)

print("\nFINAL CONTAMINATION AUDIT")
print(json.dumps(summary, indent=4))

print("\nE09A completed successfully.")

