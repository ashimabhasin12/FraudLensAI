# Separate refit and score-parity assessment
24 December 2026. Based on audit logs from the original research environment, archived scripts and dated research records; original machine files were not independently inspected.

## Confirmed original evidence
The raw EMSCAD file matches Kaggle Version 1 exactly. The corrected DIFrauD subset check agrees on 5,255 normalized-description matches (202 fraud, 5,053 legitimate); unmatched labels remain unchecked. Thirty saved threshold checks and 39 integrity checks passed. Original acquisition date remains unknown.

Five A05 complete-model bundles and five DistilBERT checkpoint folders were found. The original E21 script saves predictions/metrics but does not serialize A01–A04 fitted models. No original bundles for those four variants (20 seed-specific fits) were identified.

## Reproduction diagnostics
- Fresh unchanged-script reproduction yielded 25 separately fitted bundles. All 50 validation/test prediction-file checks failed the specified 1e-6 maximum score parity criterion. This does not invalidate the archived results, but it prevents certification of these new fits as original artifacts.
- Reproduced versus original stored TF-IDF vocabulary symmetric differences by seed (42, 123, 2027, 3407, 5678): 172, 154, 14, 106, 132. Scaler means matched; thresholds differed. This is evidence of preprocessing/fit differences, not a demonstrated single root cause.
- Using stored A05 transforms for diagnostic recovery of A01–A04, all 40 candidate validation/test parity checks failed. The first A01 validation difference fell from 0.067522 to 0.0000402 in the earlier archived-transform attempt, still above tolerance. No recovered bundles were accepted or published.
- The archived seed-42 A05 test score difference was 8.88e-16 with zero prediction mismatches; validation had a boundary discrepancy at the same numerical precision. The later complete diagnostic progressed through all five source A05 score gates, which allow boundary-rounding discrepancies on validation. This is not strict all-predictions parity.
- Keep the original results, newly fitted files and failed-reproduction reports separate. No holdout-based threshold adjustment or new external evaluation. No additional internal model-development experiment is proposed.

## Rule-version chronology
Retrieved prior conversation summaries date the authored V2 definition to Dec 22 00:02:50 UTC, E11D grouped output to Dec 22 00:17:16 UTC and E21 authored code to Dec 22 18:11:41 UTC (2026). This supports ordering of these specific events. Local source/output modification dates are supplementary, not proof of rule freeze. Exact source version continuity and absence of earlier test-informed rule edits cannot be independently established. Retain this limitation; preserve dated source/history if available.

## Disposition
Document these outcomes in the private review and approved reproducibility notes. The reproduction memo was reported in the local research branch as commit c3c97ff. The full exact metric export and 25-row comparison are documented in REPRODUCTION_COMPARISON.md. The reported public baseline was 1ba2e2ecbf71875a891f9c5d707635b1cca00c34. These historical identifiers do not establish a final public release.
