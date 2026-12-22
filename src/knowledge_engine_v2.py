import json
import re
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

class FraudKnowledgeEngineV2:

    def __init__(self):

        with open(
            ROOT / "knowledge_base/fraud_rules_v2.json",
            encoding="utf-8-sig"
        ) as f:

            self.rules = json.load(f)

        self.compiled = {
            rule["id"]: [
                re.compile(pattern, re.IGNORECASE)
                for pattern in rule["patterns"]
            ]
            for rule in self.rules
        }

    def analyze(self, text):

        text = unicodedata.normalize(
            "NFKC", str(text)
        ).lower()

        text = re.sub(r"\s+", " ", text).strip()

        features = {}
        evidence = []

        for rule in self.rules:

            matches = []

            for pattern in self.compiled[rule["id"]]:

                for match in pattern.finditer(text):

                    prefix = text[
                        max(0, match.start() - 45):
                        match.start()
                    ]

                    negated = bool(re.search(
                        r"\b(?:never|do not|don't|not required|no need to)\b[^.!?]{0,30}$",
                        prefix
                    ))

                    if not negated:

                        matches.append(match.group())

            matches = list(dict.fromkeys(matches))

            features[rule["id"]] = int(bool(matches))

            if matches:

                evidence.append({
                    "rule_id": rule["id"],
                    "category": rule["category"],
                    "matched_phrases": matches
                })

        features["S01_short_text"] = int(
            len(text.split()) < 80
        )

        features["S02_email_present"] = int(
            bool(re.search(
                r"[\w.+-]+@[\w.-]+\.[a-z]{2,}",
                text
            ))
        )

        features["S03_free_email"] = int(
            bool(re.search(
                r"[\w.+-]+@(?:gmail|yahoo|hotmail|outlook)\.[a-z.]+",
                text
            ))
        )

        features["S04_compensation_present"] = int(
            bool(re.search(
                r"[$£€]\s*\d|\b\d+\s*(?:usd|cad|dollars)\b",
                text
            ))
        )

        features["S05_no_requirements_marker"] = int(
            "requirements:" not in text
        )

        features["S06_no_company_profile_marker"] = int(
            "company_profile:" not in text
        )

        features["I01_remote_low_barrier"] = (
            features["K09"] * features["K10"]
        )

        features["I02_payment_pressure"] = (
            features["K01"] * features["K05"]
        )

        features["I03_unofficial_sensitive"] = (
            features["K07"] * features["K06"]
        )

        features["I04_income_low_barrier"] = (
            features["K03"] * features["K09"]
        )

        return {
            "knowledge_score": len(evidence),
            "matched_rules": len(evidence),
            "evidence": evidence,
            "features": features
        }

