from pathlib import Path
import numpy as np
import pandas as pd
import torch

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)
from sklearn.metrics import (
    accuracy_score, precision_score,
    recall_score, f1_score,
    average_precision_score, roc_auc_score,
    confusion_matrix
)

OUT = Path("results/E31N/E31F")
OUT.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 123, 2027, 3407, 5678]

df = pd.read_csv(
    "data/raw/real_world/E31_external_audited.csv"
)

texts = df["text"].fillna("").astype(str).tolist()
y = df["label"].astype(int).to_numpy()

device = torch.device("cpu")
rows = []

for seed in SEEDS:

    print("Evaluating seed:", seed, flush=True)

    checkpoint = Path(f"models/E27/{seed}")

    metrics = pd.read_csv(
        f"results/E27/{seed}_metrics.csv"
    )

    threshold = float(
        metrics.loc[
            metrics["split"] == "validation",
            "threshold"
        ].iloc[0]
    )

    tokenizer = AutoTokenizer.from_pretrained(
        checkpoint, local_files_only=True
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        checkpoint, local_files_only=True
    ).to(device)

    model.eval()
    scores = []

    with torch.inference_mode():

        for start in range(0, len(texts), 8):

            inputs = tokenizer(
                texts[start:start+8],
                truncation=True,
                padding="max_length",
                max_length=256,
                return_tensors="pt"
            )

            logits = model(**inputs).logits

            scores.extend(
                torch.softmax(
                    logits.float(), dim=1
                )[:,1].cpu().numpy()
            )

    scores = np.asarray(scores)
    pred = (scores >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y, pred, labels=[0,1]
    ).ravel()

    rows.append({
        "seed": seed,
        "model": "DistilBERT",
        "records": len(y),
        "threshold": threshold,
        "accuracy": accuracy_score(y,pred),
        "precision": precision_score(y,pred,zero_division=0),
        "recall": recall_score(y,pred,zero_division=0),
        "f1": f1_score(y,pred,zero_division=0),
        "average_precision": average_precision_score(y,scores),
        "roc_auc": roc_auc_score(y,scores),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "FPR": fp/(fp+tn)
    })

    pd.DataFrame({
        "record_id": df["record_id"],
        "actual": y,
        "score": scores,
        "predicted": pred
    }).to_csv(
        OUT / f"{seed}_predictions.csv",
        index=False
    )

    pd.DataFrame(rows).to_csv(
        OUT / "metrics_per_seed.csv",
        index=False
    )

    print("Seed complete:", seed, flush=True)

    del model

results = pd.DataFrame(rows)

summary = results[[
    "accuracy", "precision", "recall", "f1",
    "average_precision", "roc_auc", "FPR"
]].agg(["mean", "std"])

summary.to_csv(OUT / "summary.csv")

print("\nPER-SEED RESULTS")
print(results.round(4).to_string(index=False))

print("\nSUMMARY")
print(summary.round(4).to_string())

print("\nE31F COMPLETE")
