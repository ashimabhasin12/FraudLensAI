# Model card

FraudLensAI is a research framework for screening employment advertisements, combining lexical, structural, explicit knowledge and interaction features. The evaluation additionally compares semantic embeddings, simpler classifiers and fine-tuned DistilBERT.

## Evaluated configurations

Twelve initial configurations across five grouped repetitions, followed by five controlled feature ablations, a transformer comparator, individual rule removal, incomplete-field scenarios and post-training explanation fidelity. Group-held-out evaluations use validation-selected thresholds.

## Selected results (fraud-class F1, five-repetition mean)

| Configuration | Mean F1 |
|---|---:|
| A01: lexical SVM | 54.07% |
| A02: lexical + structural | 64.54% |
| A03: lexical + knowledge | 55.17% |
| A04: lexical + structural + knowledge | 64.03% |
| A05: full | 63.40% |
| DistilBERT | 54.17% |

A05's observed +9.23 percentage point contrast against DistilBERT has a conditional paired 95% interval of −5.70 to +15.03 points. Performance varies by split, scenario and threshold. No general superiority is established.

## Intended use and limitations

Research and experimental risk screening only. Scores are not necessarily probabilities, and legitimate postings can be flagged or scams missed. Explicit patterns can activate for benign contextual cues, and the negation heuristic is limited. A prediction should prompt verification, not a definitive accusation. Exact additive score reconstruction does not establish explanation usefulness to human users.

Independent external validation remains future work. The original EMSCAD file matches Kaggle Version 1; 5,255 matched descriptions agree with the corrected DIFrauD labels (unmatched labels not checked). No deployment accuracy, safety or independent prospective-validation claim is made. Trained model weights are not part of the public release.

## Artifact inventory and refit

Original A01–A04 fitted models (20 seed-specific fits) were not retained. The separate refit preserved mean F1 ordering across the five ablations but did not achieve exact prediction-score parity. See [reproducibility documentation](REPRODUCIBILITY.md) and the [comparison](reproduction/REPRODUCTION_COMPARISON.md); original paired intervals apply only to the archived predictions.
