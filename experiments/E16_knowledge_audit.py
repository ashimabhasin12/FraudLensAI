from pathlib import Path
import json
import pandas as pd

OUTPUT = Path("results/E16")
OUTPUT.mkdir(parents=True, exist_ok=True)

provenance = pd.read_csv(
    "knowledge_base/rule_provenance.csv"
)

sources = pd.read_csv(
    "knowledge_base/source_registry.csv"
)

assert sources["source_id"].is_unique

valid_sources = set(sources["source_id"])

rules = []

for version, filename in [
    ("V1", "fraud_rules.json"),
    ("V2", "fraud_rules_v2.json")
]:

    with open(
        Path("knowledge_base") / filename,
        encoding="utf-8-sig"
    ) as f:
        data = json.load(f)

    for rule in data:

        rules.append({
            "version": version,
            "rule_id": rule["id"],
            "patterns": len(rule["patterns"])
        })

rules = pd.DataFrame(rules)

mapping = []

for _, row in provenance.iterrows():

    source_ids = row["source_ids"].split(";")

    assert set(source_ids).issubset(valid_sources)

    for rule_id in row["rule_ids"].split(";"):

        mapping.append({
            "rule_id": rule_id,
            "indicator": row["indicator"],
            "source_ids": row["source_ids"],
            "source_count": len(source_ids),
            "evidence_status": row["evidence_status"],
            "interpretation": row["interpretation"],
            "false_positive_conditions":
                row["false_positive_conditions"]
        })

mapping = pd.DataFrame(mapping)

assert mapping["rule_id"].is_unique
assert rules["rule_id"].is_unique

assert set(rules["rule_id"]) == set(
    mapping["rule_id"]
)

audit = rules.merge(
    mapping,
    on="rule_id",
    validate="one_to_one"
)

audit.to_csv(
    OUTPUT / "knowledge_provenance_audit.csv",
    index=False
)

summary = {
    "total_rules": len(audit),
    "total_patterns": int(audit["patterns"].sum()),
    "authoritative_sources": len(sources),
    "rules_with_source_mapping": len(audit),
    "source_mapping_coverage": 1.0,
    "evidence_status_counts":
        audit["evidence_status"].value_counts().to_dict(),
    "pattern_level_validation_completed": False,
    "independent_expert_validation_completed": False,
    "original_rules_modified": False
}

with open(
    OUTPUT / "knowledge_audit_summary.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(summary, f, indent=4)

print("\nKNOWLEDGE PROVENANCE AUDIT")

print(audit[[
    "version",
    "rule_id",
    "patterns",
    "source_count",
    "evidence_status"
]].to_string(index=False))

print("\nSUMMARY")
print(json.dumps(summary, indent=4))

print("\nE16 completed successfully.")

