# FraudLensAI source-provenance audit

Audit date: 23 December 2026.

## Findings

- Source registry: 8/8 registered URLs retrieved and their contents inspected (two Canadian Anti-Fraud Centre resources and six Federal Trade Commission resources).
- Source-linked categories: 10/10; 18/18 rule identifiers covered (8 V1 and 10 V2); no missing registry references.
- Exact implemented pattern inventory: V1 40 literal phrases, V2 28 regular expressions. All 68 passed a constructed positive implementation probe (not a real-world benchmark).
- Current V2 engine returns 20 features: the order and feature names exactly match E25's archived inventory. The four interaction probes and 12 edge behavior probes passed; some intentionally demonstrate broad cue activation and incomplete negation.
- The original category labels are retained: 4 Supported, 4 Contextual, 2 Indirect. All ten categories have a corroborated conceptual relationship to the listed sources. This does not mean every source covers every literal term or that the terms themselves are definitive fraud evidence.
- The source registry's titles are author-created short labels; source_check.csv gives the observed titles. Original access dates are supplied metadata, not reconstructed historical access logs.
- Existing patterns, weights, thresholds and models were not changed. Source date and authoring/experiment chronology have not been independently established. Independent expert review of pattern validity remains open.
- The rule engine uses a 45-character look-back and a limited preceding-negation expression; a refusal or legitimate context may still trigger a cue (e.g. “No registration fee is required”). Remote work, entry-level eligibility, urgency, messaging apps and lawful logistics can be legitimate. Classifier features are signals, not a verdict.

## Files

- source_check.csv — official source accessibility and paraphrased evidence.
- category_provenance_audit.csv — category-level review and applicability limits.
- pattern_provenance_audit.csv — all 68 exact patterns, inherited source mapping and caveats.
- pattern_implementation_checks.csv and edge_case_checks.csv — deterministic synthetic probes; these are not accuracy estimates.
- feature_names.csv — current engine's 20-feature inventory, matched against E25.
- audit_provenance.py — repeatable standard-library tests, with source files preserved as supplied. Run `python tests/provenance/audit_provenance.py` from the repository root. Generated checks are saved under `results/provenance_generated/`. Online source-content checks are documented separately rather than claimed to be performed by this offline script.

The external employment benchmark still requires independent label verification. This audit does not complete that work.
