from pathlib import Path
import sys
import re
import unicodedata
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path.cwd()))

from src.knowledge_engine_v2 import FraudKnowledgeEngineV2

OUT = Path("results/E22")
OUT.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 123, 2027, 3407, 5678]

df = pd.concat([
    pd.read_csv(f"data/processed/grouped/{s}.csv")
    for s in ["train", "validation", "test"]
], ignore_index=True)

df = df.sort_values("text_hash").reset_index(drop=True)

assert df.text_hash.is_unique

engine = FraudKnowledgeEngineV2()

rules = {
    r["id"]: r["category"]
    for r in engine.rules
}

print("Extracting rule evidence...", flush=True)

features = pd.DataFrame([
    engine.analyze(t)["features"]
    for t in df.text.fillna("")
])

rule_ids = list(rules)

base = pd.concat([
    df[["text_hash", "group_id", "fraudulent"]],
    features
], axis=1)

base = base.set_index("text_hash")

pattern_features = {}

print("Evaluating individual patterns...", flush=True)

texts = [
    re.sub(
        r"\s+", " ",
        unicodedata.normalize("NFKC", str(t)).lower()
    ).strip()
    for t in df.text.fillna("")
]

for rule in engine.rules:

    rid = rule["id"]

    for j, pattern in enumerate(rule["patterns"], 1):

        pid = f"{rid}_P{j:02d}"
        compiled = re.compile(pattern, re.IGNORECASE)

        flags = []

        for text in texts:

            matched = False

            for m in compiled.finditer(text):

                prefix = text[
                    max(0, m.start() - 45):m.start()
                ]

                negated = bool(re.search(
                    r"\b(?:never|do not|don't|not required|no need to)\b[^.!?]{0,30}$",
                    prefix
                ))

                if not negated:
                    matched = True
                    break

            flags.append(int(matched))

        pattern_features[pid] = {
            "rule": rid,
            "pattern": pattern,
            "flags": np.array(flags)
        }

    print("Patterns completed:", rid, flush=True)

assert len(pattern_features) == 28

patterns = pd.DataFrame({
    pid: info["flags"]
    for pid, info in pattern_features.items()
}, index=df.text_hash)

# Verify pattern matching reproduces engine rules.

for rid in rule_ids:

    cols = [
        c for c in patterns.columns
        if c.startswith(rid + "_")
    ]

    assert np.array_equal(
        patterns[cols].max(axis=1).to_numpy(),
        base[rid].to_numpy()
    ), rid

def detection_stats(y, flags):

    y = np.asarray(y)
    flags = np.asarray(flags).astype(bool)

    tp = int(((y == 1) & flags).sum())
    fp = int(((y == 0) & flags).sum())
    fn = int(((y == 1) & ~flags).sum())
    tn = int(((y == 0) & ~flags).sum())

    return {
        "records": len(y),
        "fraudulent": tp + fn,
        "matched": tp + fp,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "coverage": (tp + fp) / len(y),
        "precision": tp / (tp + fp) if tp + fp else np.nan,
        "recall": tp / (tp + fn) if tp + fn else np.nan,
        "false_positive_rate":
            fp / (fp + tn) if fp + tn else np.nan
    }

rule_rows = []
pattern_rows = []
recovery_rows = []
case_rows = []
recovery_rule_rows = []

comparisons = [
    ("Knowledge_vs_Lexical",
     "A03_Lexical_Knowledge",
     "A01_Lexical"),

    ("Knowledge_beyond_Structural",
     "A04_Lexical_Structural_Knowledge",
     "A02_Lexical_Structural"),

    ("Complete_vs_Lexical",
     "A05_Complete",
     "A01_Lexical"),

    ("Complete_vs_Structural",
     "A05_Complete",
     "A02_Lexical_Structural")
]

for seed in SEEDS:

    print("Analyzing seed:", seed, flush=True)

    split = pd.read_csv(
        f"results/E19/split_{seed}.csv"
    )

    hashes = split.loc[
        split.split == "test", "text_hash"
    ].tolist()

    data = base.loc[hashes]
    pat = patterns.loc[hashes]

    y = data.fraudulent.to_numpy()

    assert len(y) == 2505
    assert y.sum() == 122

    for rid in rule_ids:

        rule_rows.append({
            "seed": seed,
            "rule": rid,
            "category": rules[rid],
            **detection_stats(y, data[rid])
        })

    for pid, info in pattern_features.items():

        pattern_rows.append({
            "seed": seed,
            "pattern_id": pid,
            "rule": info["rule"],
            "pattern": info["pattern"],
            **detection_stats(y, pat[pid])
        })

    def load_predictions(name):

        p = pd.read_csv(
            f"results/E21/{seed}_{name}_test.csv"
        )

        assert p.text_hash.is_unique
        assert set(p.text_hash) == set(hashes)

        p = p.set_index("text_hash").loc[hashes]

        assert np.array_equal(
            p.actual.to_numpy(), y
        )

        assert np.array_equal(
            p.group_id.to_numpy(),
            data.group_id.to_numpy()
        )

        return p.predicted.to_numpy()

    for label, new, old in comparisons:

        a = load_predictions(new)
        b = load_predictions(old)

        recovered = (y == 1) & (b == 0) & (a == 1)

        newly_missed = (y == 1) & (b == 1) & (a == 0)

        corrected_fp = (y == 0) & (b == 1) & (a == 0)

        introduced_fp = (y == 0) & (b == 0) & (a == 1)

        has_rule = data[rule_ids].sum(axis=1).to_numpy() > 0

        recovery_rows.append({
            "seed": seed,
            "comparison": label,
            "recovered_fraud": int(recovered.sum()),
            "newly_missed_fraud": int(newly_missed.sum()),
            "net_fraud_gain": int(
                recovered.sum() - newly_missed.sum()
            ),
            "corrected_false_positives": int(corrected_fp.sum()),
            "introduced_false_positives": int(introduced_fp.sum()),
            "recovered_with_rule": int(
                (recovered & has_rule).sum()
            ),
            "recovered_without_rule": int(
                (recovered & ~has_rule).sum()
            )
        })

        for rid in rule_ids:

            flag = data[rid].to_numpy().astype(bool)

            recovery_rule_rows.append({
                "seed": seed,
                "comparison": label,
                "rule": rid,
                "recovered_fraud_with_rule":
                    int((recovered & flag).sum()),
                "newly_missed_fraud_with_rule":
                    int((newly_missed & flag).sum()),
                "introduced_fp_with_rule":
                    int((introduced_fp & flag).sum())
            })

        for status, mask in [
            ("recovered_fraud", recovered),
            ("newly_missed_fraud", newly_missed),
            ("corrected_fp", corrected_fp),
            ("introduced_fp", introduced_fp)
        ]:

            for i in np.flatnonzero(mask):

                record = data.iloc[i]

                case_rows.append({
                    "seed": seed,
                    "comparison": label,
                    "text_hash": hashes[i],
                    "group_id": record.group_id,
                    "status": status,
                    "actual": int(y[i]),
                    "baseline_prediction": int(b[i]),
                    "new_prediction": int(a[i]),
                    "matched_rules": "|".join([
                        rid for rid in rule_ids
                        if record[rid] == 1
                    ])
                })

rule_df = pd.DataFrame(rule_rows)
pattern_df = pd.DataFrame(pattern_rows)
recovery_df = pd.DataFrame(recovery_rows)

rule_df.to_csv(
    OUT / "rule_detection_per_seed.csv", index=False
)

pattern_df.to_csv(
    OUT / "pattern_detection_per_seed.csv", index=False
)

recovery_df.to_csv(
    OUT / "recovery_per_seed.csv", index=False
)

pd.DataFrame(case_rows).to_csv(
    OUT / "prediction_change_cases.csv", index=False
)

pd.DataFrame(recovery_rule_rows).to_csv(
    OUT / "recovery_by_rule.csv", index=False
)

def summarize(data, keys):

    summary = data.groupby(keys).agg(
        matched=("matched", "sum"),
        tp=("tp", "sum"),
        fp=("fp", "sum"),
        fn=("fn", "sum"),
        tn=("tn", "sum"),
        records=("records", "sum"),
        mean_precision=("precision", "mean"),
        mean_recall=("recall", "mean"),
        mean_coverage=("coverage", "mean")
    ).reset_index()

    summary["pooled_precision"] = (
        summary.tp /
        (summary.tp + summary.fp).replace(0, np.nan)
    )

    summary["pooled_recall"] = (
        summary.tp /
        (summary.tp + summary.fn)
    )

    summary["pooled_fpr"] = (
        summary.fp /
        (summary.fp + summary.tn)
    )

    return summary.sort_values(
        ["pooled_precision", "tp"],
        ascending=False
    )

rs = summarize(rule_df, ["rule", "category"])

ps = summarize(
    pattern_df, ["pattern_id", "rule", "pattern"]
)

rec = recovery_df.groupby("comparison").sum(
    numeric_only=True
).drop(columns="seed").reset_index()

rs.to_csv(
    OUT / "rule_detection_summary.csv", index=False
)

ps.to_csv(
    OUT / "pattern_detection_summary.csv", index=False
)

rec.to_csv(
    OUT / "recovery_summary.csv", index=False
)

print("\nRULE DETECTION SUMMARY")
print(rs.round(4).to_string(index=False))

print("\nPATTERN DETECTION SUMMARY")
print(ps.drop(columns="pattern").round(4).to_string(
    index=False
))

print("\nFRAUD RECOVERY SUMMARY")
print(rec.to_string(index=False))

print("\nE22B C D COMPLETE", flush=True)
