"""E28B: paired missing-field robustness on the five frozen E19 splits.

Run from project root. SVMs are reconstructed using the E21 training
configuration; transformer checkpoints are loaded without retraining.
Original test predictions must reproduce before any perturbation results
are accepted. No threshold fitting, test-time training or raw text output.
"""
import argparse
import hashlib
import gc
import re
import sys
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (average_precision_score, f1_score, precision_score,
                             recall_score, matthews_corrcoef, confusion_matrix)
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "results/E28B"
SEEDS = [42, 123, 2027, 3407, 5678]
CONFIG = {
    "A01_Lexical": ["lexical"],
    "A02_Lexical_Structural": ["lexical", "structural"],
    "A03_Lexical_Knowledge": ["lexical", "knowledge"],
    "A04_Lexical_Structural_Knowledge": ["lexical", "structural", "knowledge"],
    "A05_Complete": ["lexical", "structural", "knowledge", "interaction"],
}
SCENARIOS = {
    "R00_Original": (),
    "R01_No_Company_Profile": ("company_profile",),
    "R02_No_Requirements": ("requirements",),
    "R03_No_Salary": ("salary_range",),
    "R04_No_Benefits": ("benefits",),
    "R05_No_Profile_Requirements": ("company_profile", "requirements"),
    "R06_No_All_Four": ("company_profile", "requirements", "salary_range", "benefits"),
}
TARGETS = set(SCENARIOS["R06_No_All_Four"])

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def normalized(text):
    return re.sub(r"\s+", " ", str(text).lower()).strip()

def digest(text):
    return hashlib.sha256(normalized(text).encode("utf-8")).hexdigest()

def tokens(text):
    return [m.group().lower() for m in re.finditer(r"\S+", str(text))]

def field_chunks(text, values):
    """Parse by matching complete verified field values, not marker search.
    Each chunk is a literal slice of the original text, including whitespace.
    Backtrack if a shorter matching value leads to an invalid segmentation.
    """
    matches = list(re.finditer(r"\S+", text))
    words = [m.group().lower() for m in matches]
    options = {}
    for name, vals in values.items():
        marker = name.lower() + ":"
        options[marker] = sorted(
            {tuple(tokens(v)) for v in vals if str(v).strip()},
            key=len, reverse=True
        )
    def walk(i, seen):
        if i == len(words):
            return []
        marker = words[i]
        if marker not in options or marker in seen:
            return None
        for value in options[marker]:
            j = i + 1 + len(value)
            if words[i+1:j] == list(value):
                rest = walk(j, seen | {marker})
                if rest is not None:
                    return [(marker[:-1], i, j)] + rest
        return None
    parts = walk(0, set())
    if parts is None:
        return None
    chunks = []
    for name, i, j in parts:
        start = 0 if i == 0 else matches[i].start()
        end = len(text) if j == len(words) else matches[j].start()
        chunks.append((name, text[start:end]))
    require("".join(s for _, s in chunks) == text, "Field reconstruction mismatch")
    return chunks

def perturb(chunks, remove):
    present = {name for name, _ in chunks}
    return "".join(s for name, s in chunks if name not in remove), bool(present.intersection(remove))

def read_csv(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")

def load_data():
    directory = ROOT / "data/processed/grouped"
    paths = [directory / (name + ".csv") for name in ["train", "validation", "test"]]
    require(all(p.exists() for p in paths), "Expected data/processed/grouped/{train,validation,test}.csv")
    df = pd.concat([read_csv(p) for p in paths], ignore_index=True)
    df = df.sort_values("text_hash").reset_index(drop=True)
    require(df.text_hash.is_unique and len(df) == 17535, "Unexpected E19 corpus")
    require(int(df.fraudulent.astype(int).sum()) == 855, "Unexpected label count")
    require(df.group_id.nunique() == 4685, "Unexpected template group count")
    source = ROOT / "results/E28/verified_source_fields.csv"
    require(source.exists(), "E28A verified source fields file missing: " + str(source))
    src = read_csv(source)
    require(src.text_hash.is_unique and set(src.text_hash) == set(df.text_hash),
            "E28A source hashes do not match E19")
    src = src.set_index("text_hash").loc[df.text_hash].reset_index()
    for field in TARGETS:
        require(field in src.columns or field in df.columns, "Missing verified field: " + field)
    all_fields = set(df.columns) | set(src.columns)
    exclude = {"text", "text_hash", "group_id", "fraudulent", "split", "job_id",
               "normalized", "normalized_text", "label"}
    all_fields = sorted(all_fields - exclude)
    scenarios = {name: [] for name in SCENARIOS}
    changed = {name: [] for name in SCENARIOS}
    for i, (d, s) in enumerate(zip(df.to_dict("records"), src.to_dict("records"))):
        t = d["text"]
        require(digest(t) == d["text_hash"], "Original hash mismatch: " + d["text_hash"])
        vals = {f: [d.get(f, ""), s.get(f, "")] for f in all_fields}
        chunks = field_chunks(t, vals)
        require(chunks is not None, "Could not reconstruct verified field spans: " + d["text_hash"])
        # Verify target metadata agrees with each field's actual text, when present.
        for field, content in chunks:
            if field in TARGETS and field in s:
                require(normalized(content).startswith(field + ":"),
                        "Malformed field: " + d["text_hash"])
                value = normalized(content)[len(field)+1:].strip()
                require(value == normalized(s[field]),
                        "E28A target field value mismatch: " + d["text_hash"] + " / " + field)
        for name, remove in SCENARIOS.items():
            new, affected = perturb(chunks, remove)
            if not affected:
                require(new == t, "An unaffected advertisement changed")
            scenarios[name].append(new)
            changed[name].append(affected)
        if (i + 1) % 5000 == 0:
            print("Verified source spans:", i + 1, flush=True)
    audit = pd.DataFrame({"text_hash": df.text_hash, "group_id": df.group_id,
                          "actual": df.fraudulent.astype(int)})
    for name in SCENARIOS:
        audit[name] = changed[name]
    audit.to_csv(OUT / "field_removal_audit.csv", index=False)
    print("All original texts reconstructed exactly:", len(df), flush=True)
    print(audit[list(SCENARIOS)].sum().to_string(), flush=True)
    return df, scenarios, {k: np.asarray(v, dtype=bool) for k, v in changed.items()}

def get_split(df, seed):
    split = read_csv(ROOT / f"results/E19/split_{seed}.csv").set_index("text_hash")
    require(split.index.is_unique and set(split.index) == set(df.text_hash), "Split corpus differs")
    split = split.loc[df.text_hash]
    require(np.array_equal(split.fraudulent.astype(int), df.fraudulent.astype(int)), "Split labels differ")
    require(np.array_equal(split.group_id, df.group_id), "Split group IDs differ")
    idx = {s: np.flatnonzero(split.split.to_numpy() == s) for s in ("train", "validation", "test")}
    require([len(idx[s]) for s in idx] == [12525, 2505, 2505], "Unexpected split size")
    groups = {s: set(df.group_id.iloc[v]) for s, v in idx.items()}
    require(not (groups["train"] & groups["test"] or groups["train"] & groups["validation"]
                 or groups["validation"] & groups["test"]), "Template group overlap")
    return idx

def saved_metrics(folder, model, seed):
    path = ROOT / f"results/{folder}/all_metrics.csv"
    if not path.exists():
        # E27 outputs may use a different metrics filename; discover the unique
        # table that has the required seed, split, and threshold columns.
        candidates = []
        for p in sorted(path.parent.glob("*.csv")):
            cols = set(pd.read_csv(p, nrows=0).columns)
            if {"seed", "split", "threshold"}.issubset(cols):
                candidates.append(p)
        require(len(candidates) == 1, "Cannot uniquely locate metrics file in " + str(path.parent))
        path = candidates[0]
    m = pd.read_csv(path)
    if "model" in m.columns:
        m = m[m.model == model]
    m = m[(m.seed == seed) & (m.split == "test")]
    require(len(m) == 1, "Expected exactly one saved test threshold: " + str(path))
    return float(m.threshold.iloc[0])

def check_parity(folder, model, seed, frame, scores, threshold):
    path = ROOT / f"results/{folder}/{seed}_{model}_test.csv"
    if not path.exists() and folder == "E27":
        candidates = sorted(path.parent.glob(f"{seed}*test*.csv"))
        require(len(candidates) == 1, "Cannot uniquely locate DistilBERT test predictions")
        path = candidates[0]
    prior = pd.read_csv(path, dtype={"text_hash": str, "group_id": str}).set_index("text_hash")
    require(prior.index.is_unique and set(prior.index) == set(frame.text_hash), "Prediction corpus mismatch")
    prior = prior.loc[frame.text_hash]
    y = frame.fraudulent.astype(int).to_numpy()
    require(np.array_equal(prior.actual, y), "Prediction labels differ")
    require(np.array_equal(prior.group_id, frame.group_id), "Prediction groups differ")
    pred = (scores >= threshold).astype(int)
    require(np.isfinite(scores).all(), "Nonfinite model scores")
    mismatches = int((pred != prior.predicted.to_numpy()).sum())
    maxdiff = float(np.max(np.abs(scores - prior.score.to_numpy())))
    tolerance = 1e-4 if folder == "E27" else 1e-6
    print(f"Parity {seed} {model}: mismatches={mismatches}, max score difference={maxdiff:.3g}", flush=True)
    require(mismatches == 0 and maxdiff <= tolerance,
            f"Original parity failed for {model} seed {seed}. "
            "Use original environment/checkpoint; do not accept robustness results.")
    return {"seed": seed, "model": model, "records": len(y),
            "prediction_mismatches": mismatches, "max_score_difference": maxdiff,
            "score_tolerance": tolerance, "threshold": threshold}

def report(seed, model, frame, scores_by_scenario, threshold, changes):
    y = frame.fraudulent.astype(int).to_numpy()
    rows = []
    predictions = []
    def metrics(y, scores):
        pred = (scores >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0,1]).ravel()
        has_pos = bool(y.sum())
        return dict(records=len(y), fraudulent=int(y.sum()),
                    precision=precision_score(y, pred, zero_division=0) if len(y) else np.nan,
                    recall=recall_score(y, pred, zero_division=0) if has_pos else np.nan,
                    f1=f1_score(y, pred, zero_division=0) if has_pos else np.nan,
                    average_precision=average_precision_score(y, scores) if has_pos else np.nan,
                    mcc=matthews_corrcoef(y, pred) if len(np.unique(y)) == 2 else np.nan,
                    tp=tp, tn=tn, fp=fp, fn=fn)
    original = scores_by_scenario["R00_Original"]
    for name, scores in scores_by_scenario.items():
        affected = changes[name]
        require(np.isfinite(scores).all(), "Nonfinite scores in " + name)
        require(np.allclose(scores[~affected], original[~affected], atol=1e-4, rtol=0),
                "Unmodified advertisement scores changed in " + name)
        for subset, mask in [("all", np.ones(len(y), dtype=bool)), ("affected_only", affected)]:
            if name == "R00_Original" and subset == "affected_only":
                continue
            m = metrics(y[mask], scores[mask])
            base = metrics(y[mask], original[mask])
            rows.append({"seed": seed, "model": model, "scenario": name, "subset": subset,
                         "threshold": threshold, "affected": int(affected.sum()), **m,
                         "baseline_f1": base["f1"], "baseline_ap": base["average_precision"],
                         "f1_delta_pp": 100*(m["f1"]-base["f1"]),
                         "ap_delta_pp": 100*(m["average_precision"]-base["average_precision"])})
        predictions.append(pd.DataFrame({"seed": seed, "model": model, "scenario": name,
                                         "text_hash": frame.text_hash.to_numpy(), "group_id": frame.group_id.to_numpy(),
                                         "actual": y, "affected": affected, "score": scores,
                                         "predicted": (scores >= threshold).astype(int)}))
    pd.concat(predictions, ignore_index=True).to_csv(OUT / f"{seed}_{model}_predictions.csv", index=False)
    pd.DataFrame(rows).to_csv(OUT / f"{seed}_{model}_metrics.csv", index=False)
    print(pd.DataFrame(rows).query("subset == 'all'")[["scenario", "f1", "f1_delta_pp"]].round(4).to_string(index=False), flush=True)

def run_svm(df, texts, changed):
    from src.knowledge_engine_v2 import FraudKnowledgeEngineV2
    engine = FraudKnowledgeEngineV2()
    # Cache rule/structural features for each deterministic text variant.
    features = {}
    for scenario, tt in texts.items():
        print("Knowledge features:", scenario, flush=True)
        if scenario == "R00_Original":
            features[scenario] = pd.DataFrame([engine.analyze(t)["features"] for t in tt])
        else:
            a = features["R00_Original"].copy()
            indices = np.flatnonzero(changed[scenario])
            if len(indices):
                new = pd.DataFrame([engine.analyze(tt[i])["features"] for i in indices], index=indices)
                a.loc[indices, new.columns] = new
            features[scenario] = a
    cols = {part: [c for c in features["R00_Original"].columns if c.startswith(prefix)]
            for part, prefix in [("structural","S"), ("knowledge","K"), ("interaction","I")]}
    require([len(cols[p]) for p in ("structural","knowledge","interaction")] == [6,10,4],
            "Knowledge feature schema differs from E21")
    for seed in SEEDS:
        idx = get_split(df, seed)
        tr, te = idx["train"], idx["test"]
        frame = df.iloc[te]
        print("SVM seed:", seed, flush=True)
        vect = TfidfVectorizer(max_features=20000, ngram_range=(1,2), min_df=2, sublinear_tf=True)
        train_texts = [texts["R00_Original"][i] for i in tr]
        vect.fit(train_texts)
        Xtrain = {"lexical": vect.transform(train_texts)}
        scalers = {}
        for part, cc in cols.items():
            a = features["R00_Original"][cc].to_numpy()
            scalers[part] = StandardScaler().fit(a[tr])
            Xtrain[part] = csr_matrix(scalers[part].transform(a[tr]))
        Xtest = {}
        for scenario in SCENARIOS:
            Xtest[scenario] = {"lexical": vect.transform([texts[scenario][i] for i in te])}
            for part, cc in cols.items():
                a = features[scenario][cc].to_numpy()
                Xtest[scenario][part] = csr_matrix(scalers[part].transform(a[te]))
        for model, parts in CONFIG.items():
            print("Training original SVM:", model, flush=True)
            clf = LinearSVC(class_weight="balanced", random_state=42, dual=False, max_iter=100000)
            with warnings.catch_warnings():
                warnings.simplefilter("error", ConvergenceWarning)
                clf.fit(hstack([Xtrain[p] for p in parts]).tocsr(), df.fraudulent.iloc[tr].astype(int))
            threshold = saved_metrics("E21", model, seed)
            scores = {sc: clf.decision_function(hstack([Xtest[sc][p] for p in parts]).tocsr())
                      for sc in SCENARIOS}
            parity = check_parity("E21", model, seed, frame, scores["R00_Original"], threshold)
            report(seed, model, frame, scores, threshold, {k:v[te] for k,v in changed.items()})
            pd.DataFrame([parity]).to_csv(OUT / f"{seed}_{model}_parity.csv", index=False)

def checkpoint_for(seed):
    base = ROOT / "models/E27"
    possibilities = [base / str(seed), base / f"seed_{seed}", base / f"DistilBERT_{seed}"]
    valid = [p for p in possibilities if (p / "config.json").exists()]
    if not valid:
        valid = [p.parent for p in base.rglob("config.json") if str(seed) in str(p.parent.relative_to(base))]
    require(len(valid) == 1, f"Cannot uniquely identify E27 checkpoint for seed {seed}")
    return valid[0]

def run_bert(df, texts, changed):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    require(torch.cuda.is_available(), "Run DistilBERT with .venv-gpu")
    model_name = "DistilBERT"
    for seed in SEEDS:
        idx = get_split(df, seed)
        te = idx["test"]
        frame = df.iloc[te]
        checkpoint = checkpoint_for(seed)
        print("DistilBERT seed:", seed, checkpoint, flush=True)
        tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
        model = AutoModelForSequenceClassification.from_pretrained(checkpoint, local_files_only=True).to("cuda")
        model.eval()
        scores = {}
        threshold = saved_metrics("E27", model_name, seed)
        for scenario in SCENARIOS:
            print("Predicting:", scenario, flush=True)
            encoded = tokenizer([texts[scenario][i] for i in te], truncation=True,
                                padding="max_length", max_length=256, return_tensors="pt")
            ss = []
            with torch.no_grad():
                for start in range(0, len(te), 8):
                    ids = encoded["input_ids"][start:start+8].to("cuda")
                    mask = encoded["attention_mask"][start:start+8].to("cuda")
                    with torch.autocast(device_type="cuda", dtype=torch.float16):
                        logits = model(input_ids=ids, attention_mask=mask).logits
                    ss.append(torch.softmax(logits.float(), dim=1)[:,1].cpu().numpy())
            scores[scenario] = np.concatenate(ss)
            if scenario == "R00_Original":
                parity = check_parity("E27", model_name, seed, frame, scores[scenario], threshold)
        report(seed, model_name, frame, scores, threshold, {k:v[te] for k,v in changed.items()})
        pd.DataFrame([parity]).to_csv(OUT / f"{seed}_{model_name}_parity.csv", index=False)
        del model
        gc.collect()
        torch.cuda.empty_cache()

def summarize():
    models = list(CONFIG) + ["DistilBERT"]
    rows, parity = [], []
    for seed in SEEDS:
        for model in models:
            p = OUT / f"{seed}_{model}_metrics.csv"
            q = OUT / f"{seed}_{model}_parity.csv"
            require(p.exists() and q.exists(), f"Missing completed experiment: {seed} {model}")
            rows.append(pd.read_csv(p))
            parity.append(pd.read_csv(q))
    df = pd.concat(rows, ignore_index=True)
    pa = pd.concat(parity, ignore_index=True)
    require(len(pa) == 30 and (pa.prediction_mismatches == 0).all()
            and (pa.max_score_difference <= pa.score_tolerance).all(), "Parity incomplete or invalid")
    require(len(df) == 30 * 13 and not df.duplicated(["seed","model","scenario","subset"]).any(), "Incomplete metrics")
    df.to_csv(OUT / "all_metrics.csv", index=False)
    pa.to_csv(OUT / "original_prediction_parity.csv", index=False)
    summary = df.groupby(["scenario","subset","model"], sort=False).agg(
        splits=("seed","nunique"), valid_f1_splits=("f1","count"),
        records=("records","sum"), fraudulent_appearances=("fraudulent","sum"),
        affected_appearances=("affected","sum"), f1_mean=("f1","mean"),
        f1_std=("f1","std"), precision_mean=("precision","mean"), recall_mean=("recall","mean"),
        ap_mean=("average_precision","mean"), mcc_mean=("mcc","mean"),
        baseline_f1_mean=("baseline_f1","mean"), f1_delta_pp_mean=("f1_delta_pp","mean"),
        ap_delta_pp_mean=("ap_delta_pp","mean")).reset_index()
    summary.to_csv(OUT / "robustness_summary.csv", index=False)
    # Positive benefit means the candidate retained more of its own F1
    # than the comparator on the same perturbed advertisements.
    pairs = [("A03_Lexical_Knowledge","A01_Lexical"),
             ("A04_Lexical_Structural_Knowledge","A02_Lexical_Structural"),
             ("A05_Complete","A02_Lexical_Structural"),
             ("A05_Complete","A01_Lexical"),
             ("A05_Complete","DistilBERT")]
    paired = []
    for candidate, baseline in pairs:
        a = df[df.model == candidate].set_index(["seed","scenario","subset"])
        b = df[df.model == baseline].set_index(["seed","scenario","subset"])
        require(a.index.equals(b.index), "Paired model index mismatch")
        c = pd.DataFrame({"retention_advantage_pp": a.f1_delta_pp-b.f1_delta_pp,
                          "perturbed_f1_advantage_pp": 100*(a.f1-b.f1),
                          "ap_retention_advantage_pp": a.ap_delta_pp-b.ap_delta_pp}).reset_index()
        c["model"], c["baseline"] = candidate, baseline
        paired.append(c)
    pd.concat(paired, ignore_index=True).to_csv(OUT / "paired_robustness_comparisons.csv", index=False)
    print(summary.query("subset == 'all'")[["scenario","model","f1_mean","f1_delta_pp_mean","ap_mean"]].round(4).to_string(index=False))
    print("E28B COMPLETE — all 30 original model/seed combinations verified.", flush=True)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--family", choices=["all","svm","bert","summary"], default="all")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.family == "summary":
        summarize()
        return
    df, texts, changed = load_data()
    if args.family in ("all","svm"):
        run_svm(df, texts, changed)
    if args.family in ("all","bert"):
        run_bert(df, texts, changed)
    if args.family == "all":
        summarize()
    else:
        print("E28B", args.family, "COMPLETE. Run --family summary after both families.", flush=True)

if __name__ == "__main__":
    main()
