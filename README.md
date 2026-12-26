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

## Repository guide

- `experiments/`: research evaluation, model training, ablation and post-training analysis scripts.
- `knowledge_base/`, `src/`: rule definitions, provenance mapping and feature engines.
- `results/`: selected aggregate results (no individual prediction or advertisement records).
- `docs/provenance/`: source and pattern audit; `tests/provenance/`: deterministic implementation probes.
- `backend/`, `app/`, `tests/backend/`: existing research prototype and tests.

See [reproducibility](docs/REPRODUCIBILITY.md), [literature and novelty](docs/NOVELTY_ASSESSMENT.md), [dataset card](docs/DATASET_CARD.md), and [provenance audit](docs/provenance/README.md).

## Release evidence

The manuscript-aligned evidence is indexed in [`results/RELEASE_EVIDENCE_INDEX.csv`](results/RELEASE_EVIDENCE_INDEX.csv). It links aggregate results, the grouped split and leakage audits, feature-ablation intervals, company-profile coefficient diagnostics, the seed-2027 DistilBERT training history, and missing-field perturbation audits. Files are linked to the checked supplement by relative path and Git blob SHA. No individual advertisement, prediction or model-weight files are included in this evidence index.

## Research evidence and reproducibility

The release provides experiment scripts, selected aggregate metrics, data provenance and source-linked indicator definitions. A separate refit of the five feature configurations across five original seeds preserved their mean F1 ordering (maximum absolute mean difference 0.73 percentage points); exact score parity was not achieved. See the reproducibility documentation for artifact availability, archived predictions, conditional intervals and reproduction diagnostics. Independent external validation remains future work. See [the feature-ablation reproduction comparison](docs/reproduction/REPRODUCTION_COMPARISON.md).

## Authors

Ashima Bhasin (first author) and Sukhchandan (co-author), Department of Computing Science, Thompson Rivers University, Kamloops, British Columbia, Canada.
