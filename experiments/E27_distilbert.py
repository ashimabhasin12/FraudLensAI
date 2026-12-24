from pathlib import Path
import gc
import json
import time
import random

import numpy as np
import pandas as pd
import torch

from torch.utils.data import DataLoader, TensorDataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup
)
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    average_precision_score, precision_recall_curve,
    auc, matthews_corrcoef, roc_auc_score,
    confusion_matrix
)
from tqdm import tqdm

OUT = Path("results/E27")
OUT.mkdir(parents=True, exist_ok=True)

MODEL_DIR = Path("models/E27")
MODEL_DIR.mkdir(parents=True, exist_ok=True)

NAME = "distilbert-base-uncased"
SEEDS = [42, 123, 2027, 3407, 5678]
EPOCHS = 3
BATCH = 8
ACCUM = 2
MAX_LENGTH = 256
LR = 2e-5

assert torch.cuda.is_available()
device = torch.device("cuda")

df = pd.concat([
    pd.read_csv(f"data/processed/grouped/{s}.csv")
    for s in ["train", "validation", "test"]
], ignore_index=True)

df = df.sort_values("text_hash").reset_index(drop=True)

assert len(df) == 17535
assert df.text_hash.is_unique

y = df.fraudulent.to_numpy()
groups = df.group_id.to_numpy()

tokenizer = AutoTokenizer.from_pretrained(NAME)

print("Tokenizing advertisements...", flush=True)

encoded = tokenizer(
    df.text.fillna("").tolist(),
    truncation=True,
    padding="max_length",
    max_length=MAX_LENGTH,
    return_tensors="pt"
)

dataset = TensorDataset(
    encoded["input_ids"],
    encoded["attention_mask"],
    torch.tensor(y, dtype=torch.long)
)

def loader(indices, shuffle=False, seed=42):
    subset = torch.utils.data.Subset(
        dataset, indices.tolist()
    )
    generator = torch.Generator().manual_seed(seed)

    return DataLoader(
        subset,
        batch_size=BATCH,
        shuffle=shuffle,
        generator=generator,
        num_workers=0,
        pin_memory=True
    )

@torch.no_grad()
def predict(model, indices):
    model.eval()
    scores = []

    for ids, mask, labels in loader(indices):
        ids = ids.to(device)
        mask = mask.to(device)

        with torch.autocast(
            device_type="cuda",
            dtype=torch.float16
        ):
            logits = model(
                input_ids=ids,
                attention_mask=mask
            ).logits

        probabilities = torch.softmax(
            logits.float(), dim=1
        )[:, 1]

        scores.extend(probabilities.cpu().numpy())

    return np.asarray(scores)

def choose_threshold(actual, scores):
    p, r, thresholds = precision_recall_curve(
        actual, scores
    )
    f = 2*p[:-1]*r[:-1] / (
        p[:-1]+r[:-1]+1e-12
    )
    return float(thresholds[np.argmax(f)])

def evaluate(actual, scores, threshold):
    pred = (scores >= threshold).astype(int)
    p, r, _ = precision_recall_curve(actual, scores)

    tn, fp, fn, tp = confusion_matrix(
        actual, pred, labels=[0, 1]
    ).ravel()

    return {
        "precision": precision_score(
            actual, pred, zero_division=0
        ),
        "recall": recall_score(
            actual, pred, zero_division=0
        ),
        "f1": f1_score(
            actual, pred, zero_division=0
        ),
        "average_precision":
            average_precision_score(actual, scores),
        "pr_auc": auc(r, p),
        "mcc": matthews_corrcoef(actual, pred),
        "roc_auc": roc_auc_score(actual, scores),
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn)
    }

for seed in SEEDS:

    done = OUT / f"{seed}_complete.json"

    if done.exists():
        print("Already completed:", seed)
        continue

    start_time = time.time()

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    print("\nSTARTING SEED:", seed, flush=True)

    split = pd.read_csv(
        f"results/E19/split_{seed}.csv"
    )

    assert split.text_hash.is_unique
    assert set(split.text_hash) == set(df.text_hash)

    split = split.set_index("text_hash").loc[
        df.text_hash
    ]

    assert np.array_equal(
        split.fraudulent.to_numpy(), y
    )

    assert np.array_equal(
        split.group_id.to_numpy(), groups
    )

    idx = {
        s: np.flatnonzero(
            split["split"].to_numpy() == s
        )
        for s in ["train", "validation", "test"]
    }

    assert sum(map(len, idx.values())) == len(df)

    sets = [
        set(groups[i]) for i in idx.values()
    ]

    assert all(
        not a & b
        for j, a in enumerate(sets)
        for b in sets[j+1:]
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        NAME, num_labels=2
    ).to(device)

    train_loader = loader(
        idx["train"], shuffle=True, seed=seed
    )

    counts = np.bincount(y[idx["train"]])

    weights = torch.tensor(
        len(idx["train"]) / (2 * counts),
        dtype=torch.float32,
        device=device
    )

    criterion = torch.nn.CrossEntropyLoss(
        weight=weights
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=0.01
    )

    steps = (
        (len(train_loader) + ACCUM - 1)
        // ACCUM
    ) * EPOCHS

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(0.1 * steps),
        num_training_steps=steps
    )

    scaler = torch.amp.GradScaler("cuda")

    best_f1 = -1
    best_epoch = None
    history = []

    checkpoint = MODEL_DIR / str(seed)
    checkpoint.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, EPOCHS + 1):

        model.train()
        optimizer.zero_grad(set_to_none=True)

        losses = []

        progress = tqdm(
            train_loader,
            desc=f"Seed {seed} Epoch {epoch}/{EPOCHS}"
        )

        for step, (ids, mask, labels) in enumerate(
            progress, start=1
        ):

            ids = ids.to(device)
            mask = mask.to(device)
            labels = labels.to(device)

            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16
            ):
                logits = model(
                    input_ids=ids,
                    attention_mask=mask
                ).logits

                loss = criterion(logits, labels)

            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite loss")

            remaining = len(train_loader) % ACCUM

            divisor = (
                remaining
                if remaining and
                step > len(train_loader)-remaining
                else ACCUM
            )

            scaler.scale(loss / divisor).backward()

            if step % ACCUM == 0 or step == len(train_loader):

                scaler.unscale_(optimizer)

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0
                )

                old_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()

                if scaler.get_scale() >= old_scale:
                    scheduler.step()

                optimizer.zero_grad(set_to_none=True)

            losses.append(loss.item())

            progress.set_postfix(
                loss=f"{np.mean(losses[-50:]):.4f}"
            )

        val_scores = predict(
            model, idx["validation"]
        )

        threshold = choose_threshold(
            y[idx["validation"]], val_scores
        )

        metrics = evaluate(
            y[idx["validation"]],
            val_scores,
            threshold
        )

        history.append({
            "seed": seed,
            "epoch": epoch,
            "train_loss": float(np.mean(losses)),
            "threshold": threshold,
            **metrics
        })

        print(
            "Validation F1:",
            round(metrics["f1"], 4),
            flush=True
        )

        if metrics["f1"] > best_f1:

            best_f1 = metrics["f1"]
            best_epoch = epoch

            model.save_pretrained(checkpoint)
            tokenizer.save_pretrained(checkpoint)

        pd.DataFrame(history).to_csv(
            OUT / f"{seed}_training_history.csv",
            index=False
        )

    del model, optimizer, scheduler, scaler
    gc.collect()
    torch.cuda.empty_cache()

    model = AutoModelForSequenceClassification.from_pretrained(
        checkpoint
    ).to(device)

    val_scores = predict(
        model, idx["validation"]
    )

    threshold = choose_threshold(
        y[idx["validation"]], val_scores
    )

    rows = []

    for s in ["validation", "test"]:

        scores = predict(model, idx[s])
        actual = y[idx[s]]
        pred = (scores >= threshold).astype(int)

        metrics = evaluate(
            actual, scores, threshold
        )

        rows.append({
            "seed": seed,
            "model": "DistilBERT",
            "split": s,
            "best_epoch": best_epoch,
            "threshold": threshold,
            **metrics
        })

        pd.DataFrame({
            "text_hash":
                df.iloc[idx[s]].text_hash.to_numpy(),
            "group_id": groups[idx[s]],
            "actual": actual,
            "score": scores,
            "predicted": pred
        }).to_csv(
            OUT / f"{seed}_DistilBERT_{s}.csv",
            index=False
        )

    pd.DataFrame(rows).to_csv(
        OUT / f"{seed}_metrics.csv",
        index=False
    )

    done.write_text(json.dumps({
        "seed": seed,
        "best_epoch": best_epoch,
        "threshold": threshold,
        "elapsed_seconds": time.time()-start_time
    }, indent=2))

    print("SEED COMPLETE:", seed, flush=True)
    print(pd.DataFrame(rows).to_string(index=False))

    del model
    gc.collect()
    torch.cuda.empty_cache()

all_results = pd.concat([
    pd.read_csv(OUT / f"{seed}_metrics.csv")
    for seed in SEEDS
], ignore_index=True)

all_results.to_csv(
    OUT / "all_metrics.csv", index=False
)

test = all_results[all_results.split == "test"]

metrics = [
    "precision", "recall", "f1",
    "average_precision", "pr_auc",
    "mcc", "roc_auc"
]

summary = test[metrics].agg(["mean", "std"])

summary.to_csv(OUT / "summary.csv")

print("\nFINAL DISTILBERT RESULTS")
print(summary.round(4).to_string())
print("\nE27 TRAINING COMPLETE", flush=True)
