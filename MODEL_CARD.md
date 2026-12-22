# Model Card

## FraudLensAI

Research framework for detecting fraudulent employment
advertisements using lexical, semantic and knowledge features.

## Evaluated Models

- Linear SVM
- Logistic regression
- Semantic embeddings
- Knowledge V1 and V2
- Lexical-knowledge combinations
- Lexical-semantic combinations
- Full hybrid models

Twelve configurations were evaluated across five grouped
repetitions, resulting in 60 model training runs.

## Preliminary Performance

Highest retrospectively observed mean test F1:
SVM + Knowledge V2, 63.40%.

Corresponding Linear SVM baseline: 54.07%.

Mean improvement: 9.33 percentage points.
95% confidence interval: -3.26 to +18.90 percentage points.

The improvement is statistically inconclusive.

## Intended Use

Research and experimental fraud-risk screening.

## Restrictions

Predictions are not definitive fraud determinations.
Scores are not necessarily calibrated probabilities.
Legitimate advertisements may be incorrectly flagged.

Independent recent-data validation, transformer comparison,
rule-level ablation and missing-field analysis remain pending.
