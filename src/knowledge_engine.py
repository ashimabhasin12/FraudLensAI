import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

class FraudKnowledgeEngine:

    def __init__(self):
        path = ROOT / "knowledge_base/fraud_rules.json"

        with open(path, encoding="utf-8-sig") as f:
            self.rules = json.load(f)

    def analyze(self, text):

        text = str(text).lower()
        text = re.sub(r"\s+", " ", text)

        score = 0
        evidence = []
        features = {}

        for rule in self.rules:

            matches = [
                pattern
                for pattern in rule["patterns"]
                if re.search(
                    r"\b" + re.escape(pattern) + r"\b",
                    text
                )
            ]

            features[rule["id"]] = int(bool(matches))

            if matches:
                score += rule["weight"]

                evidence.append({
                    "rule_id": rule["id"],
                    "category": rule["category"],
                    "indicator": rule["indicator"],
                    "matched_phrases": matches,
                    "weight": rule["weight"]
                })

        return {
            "knowledge_score": score,
            "matched_rules": len(evidence),
            "evidence": evidence,
            "features": features
        }

if __name__ == "__main__":

    engine = FraudKnowledgeEngine()

    example = (
        "Guaranteed income. No interview required. "
        "Pay a registration fee and send money."
    )

    print(json.dumps(
        engine.analyze(example),
        indent=2
    ))

