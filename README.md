# FraudLensAI

Leakage-aware, knowledge-grounded employment-fraud detection. Research prototype — not a definitive fraud verification service.

## Research question

To what extent do explicit, source-documented fraud indicators contribute to detection and robustness when lexical, structural and interaction features are separated and recurring templates are kept out of the training/test overlap?

## Dataset and evaluation

- Original EMSCAD: 17,880 advertisements; after preprocessing: 17,535, including 855 fraud-labelled advertisements, in 4,685 template groups.
- Five repeated random and template-grouped splits (seeds 42, 123, 2027, 3407, 5678); model selection and thresholds use validation data.
- Five feature ablations, a fine-tuned DistilBERT comparator, ten individual V2 rule ablations, challenging-case subsets, and missing-field perturbations.
- Paired template-group bootstrap intervals (10,000 repetitions; conditional on fitted models).
- Explicit indicator provenance: eight public consumer-protection sources; V1 has eight rules/40 phrases, V2 ten rules/28 regex patterns. The 68 constructed positive probes and 16 edge-behavior checks demonstrate implementation behavior, not predictive validity.

## Selected grouped-test results

Fraud-class F1, mean across five repetitions.

| Configuration | Mean F1 |
|---|---:|
| Linear SVM (lexical only, A01) | 54.07% |
| Lexical + structural (A02) | 64.54% |
| Lexical + explicit knowledge (A03) | 55.17% |
| Lexical + structural + knowledge (A04) | 64.03% |
| Complete framework (A05) | 63.40% |
| DistilBERT | 54.17% |

Lexical SVM F1 was 87.01% under random splitting, versus 54.07% under grouped splitting. The complete framework's observed difference from DistilBERT is +9.23 percentage points (conditional paired 95% interval −5.70 to +15.03 pp); this does not establish superiority. Structural features are the strongest clean-data addition in this ablation. Under severe field removal, feature robustness depends on the scenario. Rule-level effects are mixed.

## Exploratory external evaluation

207 candidates: 195 employer postings and 12 consumer-reported suspected scams, comprising 110 template groups (8 scam groups). Automated source audit: 199 reachable pages, 18 exact matches, eight inaccessible pages. All candidates remain pending independent label/text review. Source types are confounded with labels, so this pilot must not be presented as an independently validated or representative employment-fraud benchmark.

## Repository guide

- `experiments/`: research evaluation, model training, ablation and post-training analysis scripts.
- `knowledge_base/`, `src/`: rule definitions, provenance mapping and feature engines.
- `results/`: selected aggregate results (no individual prediction or advertisement records).
- `docs/provenance/`: source and pattern audit; `tests/provenance/`: deterministic implementation probes.
- `backend/`, `app/`, `tests/backend/`: existing research prototype and tests.

See [reproducibility](REPRODUCIBILITY.md), [literature and novelty](docs/NOVELTY_ASSESSMENT.md), [dataset card](DATASET_CARD.md), and [provenance audit](docs/provenance/README.md).

## Research status

Internal experiments, archived statistical analyses and source-provenance audit are available. The current release includes selected aggregate tables and scripts, not a fully executable data/model archive. Full reproduction requires authorized source data and regenerated intermediate artifacts. The exact EMSCAD release must be checked for known label-version issues. External candidate verification, final novelty positioning and publication review remain open.

## Author

Ashima Bhasin — Department of Computing Science, Thompson Rivers University, Canada.
