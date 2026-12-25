# Original versus separate refit: feature-ablation results
25 December 2026

The original metric rows are from archived E21 all_metrics.csv. The reproduced metric rows were exported from the completed run at results/E21_reproduction/20261224_140051/all_metrics.csv. All 25 unique model–seed combinations were matched; the repeated 15-row export agrees exactly with the first export. Reproduced precision, recall and F1 agree with the recorded TP/FP/FN counts and average precision with the rounded training log. No models were fitted or modified for this analysis. Both versions use the five original seeds, with 122 positives in each reproduced test set. The prior prediction audit failed exact score parity. The exact exported metrics, original metrics, count cross-check and comparison outputs accompany this supplement.

## Five-seed comparison (percent; difference in percentage points)

|Model|Precision original → reproduced|Recall original → reproduced|F1 original → reproduced|AP original → reproduced|F1 Δ pp|
|---|---:|---:|---:|---:|---:|
|A01|57.32 → 58.87|56.07 → 55.25|54.07 → 54.80|61.37 → 61.32|+0.73|
|A02|74.91 → 76.54|58.69 → 58.52|64.54 → 64.81|67.81 → 67.80|+0.27|
|A03|61.42 → 60.38|53.44 → 53.77|55.17 → 54.91|61.19 → 61.20|-0.25|
|A04|70.53 → 70.38|60.82 → 60.33|64.03 → 63.59|67.42 → 67.42|-0.44|
|A05|69.74 → 69.80|60.66 → 59.84|63.40 → 62.90|67.15 → 67.15|-0.50|

## Per-seed assessment

See REPRODUCTION_PER_SEED.csv for all 25 paired rows and four metric differences. Original and reproduced metric fractions are in [0,1]; delta columns are percentage points. Maximum absolute per-seed differences: precision 8.67 pp, recall 3.28 pp, F1 4.62 pp and AP 0.23 pp. The largest F1 change is A01 seed 42 (+4.62 pp). Mean F1 changes range from −0.50 pp (A05) to +0.73 pp (A01).

|F1 contrast|Original mean pp (wins/losses/ties)|Reproduced mean pp (wins/losses/ties)|
|---|---:|---:|
|Structural|+10.47 (5/0/0)|+10.01 (4/1/0)|
|Knowledge|+1.10 (3/2/0)|+0.11 (3/2/0)|
|Knowledge beyond structural|-0.51 (3/2/0)|-1.22 (2/3/0)|
|Structural beyond knowledge|+8.87 (4/1/0)|+8.68 (4/1/0)|
|Interactions|-0.63 (0/5/0)|-0.69 (0/4/1)|
|Complete vs lexical|+9.33 (4/1/0)|+8.10 (4/1/0)|
|Complete vs archived DistilBERT|+9.23 (3/2/0)|+8.73 (3/2/0)|

## Interpretation

A02 retains highest mean F1; the ordering A02 > A04 > A05 > A03 > A01 is preserved, although A03 and A01 are nearly tied in reproduction. Structural improvements remain positive on average and in four of five seeds rather than five. Knowledge alone contributes only +0.11 pp (original +1.10); beyond structural features it reduces mean F1 by 1.22 pp (original −0.51). Interactions remain non-beneficial on average. A05 retains an observed +8.73 pp advantage versus the archived (not freshly reproduced) DistilBERT comparator, winning three seeds, with no new paired inference. Original paired intervals must not be attributed to the reproduced fits. The principal intact-input ablation conclusions are descriptively consistent; the discrepancies are not negligible at every seed and exact score parity remains failed. Other analyses (random/grouped leakage, perturbation, rule ablation, explanation fidelity) retain their original archived evidence and were not rerun, so this comparison does not independently reproduce them.

## Metric consistency and score parity

The full precision export confirms all 25 comparisons; the descriptive conclusions are unchanged. The seed-level standard deviations and paired metric differences are supplied as CSVs. No new confidence intervals are claimed. Exact prediction parity was not achieved: 50/50 validation/test score-parity checks failed at the specified tolerance, and 40/40 archived-transform candidate checks failed. The refitted variants are separate fits, not replacements for the original models. See REPRODUCTION_AND_CHRONOLOGY_OUTCOME.md.
