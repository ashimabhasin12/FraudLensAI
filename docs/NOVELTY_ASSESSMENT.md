# FraudLensAI - Preliminary Novelty Assessment

## Research Question

To what extent does integrating explicit fraud knowledge
with machine learning improve the detection of fraudulent
job advertisements under leakage-controlled evaluation?

## Existing Research

1. Vidros et al. (2017)
https://www.mdpi.com/1999-5903/9/1/6

Established the EMSCAD benchmark and investigated
handcrafted fraud-detection features.

2. Naude et al.
https://doi.org/10.1007/s00146-022-01469-0

Investigated handcrafted rules, lexical and semantic
representations, transformers and fraud-type classification.

3. Veridyx (2026)
https://github.com/yugvyas/veridyx

Implements near-duplicate grouping, random versus grouped
evaluation, portable features, fraud phrase counts,
DistilBERT and contemporary unlabelled feed evaluation.

4. George Mason University study
https://mars.gmu.edu/handle/1920/13230

Source currently unavailable. Assessment pending.

## Proposed Research Gap

The independent predictive contribution of source-documented
explicit fraud rules, separated from lexical, structural
and interaction features under repeated grouped evaluation,
requires further investigation.

## Proposed Contributions

- Source-documented and interpretable fraud knowledge.
- Controlled isolation of explicit knowledge features.
- Individual rule-level ablation.
- False-positive analysis by fraud indicator.
- Repeated grouped evaluation with paired confidence intervals.
- Sensitivity analysis under alternative grouping methods.
- Analysis of missing-field and benchmark-specific shortcuts.

## Current Evidence

SVM with Knowledge V2 achieved mean F1 of 63.40%,
compared with 54.07% for Linear SVM.

Mean improvement: 9.33 percentage points.
95% confidence interval: -3.26 to +18.90.

The improvement is statistically inconclusive.

Knowledge V2 improved knowledge-only mean F1 by
18.29 percentage points over Knowledge V1.
95% confidence interval: +9.00 to +25.51.

This comparison does not yet isolate explicit rules
from structural and interaction features.

## Limitations

Novelty remains provisional.
Veridyx results have not been independently reproduced.
The GMU study remains unavailable.
Recent data collection requires supervisor approval.
