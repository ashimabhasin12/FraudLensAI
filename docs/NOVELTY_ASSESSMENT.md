# FraudLensAI — focused literature positioning

This is a targeted comparison of directly relevant work, not a systematic review or an exhaustive priority claim. The objective is to isolate the marginal contribution and brittleness of source-linked indicators under repeated template-held-out evaluation. Knowledge grounding, hybrid classification and explainability themselves are not novel claims.

| Prior work | What it establishes | Distinction / implication for FraudLensAI |
|---|---|---|
| Vidros et al. (2017), *Future Internet*, 9(1), 6. [DOI](https://doi.org/10.3390/fi9010006) | Original EMSCAD corpus, duplicate and missing-field issues, handcrafted indicators and text classifiers. | Use the natural class distribution and compare repeated record-random against template-grouped splits; do not claim discovery of duplicates or handcrafted rules. |
| Naudé, Adebayo & Nanda (2023), *AI & Society*, 38, 1013–1024. [DOI](https://doi.org/10.1007/s00146-022-01469-0) | Examines empirical rules, lexical features, embeddings and transformers for fraud-type classification, including an HR expert-informed labeling protocol. | Binary fraud detection with controlled lexical/structural/knowledge/interaction blocks and per-rule removal tests addresses a different question. Prior results are not directly comparable. |
| Boumber, Qachfar & Verma (2024), LREC-COLING. [ACL Anthology](https://aclanthology.org/2024.lrec-main.468/) | Cross-domain deception corpus and adapter benchmark; reports correcting flipped job-scam labels and cleaning EMSCAD into a derived subset. | Confirm exact EMSCAD label semantics and release. The derived job-scam subset cannot be treated as an independent new-employment dataset. |
| Wang, Xu, Siau & Zhang (2026), *Production and Operations Management*. [DOI](https://doi.org/10.1177/10591478261457242) | Combines interpersonal deception theory, prompted text mining and supervised learning; evaluates contextual explanations and user responses. | Source-mapped deterministic patterns, separated feature families and exact linear-score reconstruction are narrower methodological contributions; no human-utility superiority claim. |
| Jobu, Baral, Rahman & Probor (2026), *Array*, 31, 101191. [DOI](https://doi.org/10.1016/j.array.2026.101191) | Two-stage hybrid SVM/DistilBERT system with structured metadata, ablation, deployment cost and explanation analysis; describes deduplication and external evaluation caveats. | No novelty claim for hybrid SVM, transformer comparisons, explanation or deduplication alone. Focus on explicit source-linked indicators and repeated group-held-out comparisons with conditional paired uncertainty. |
| B. K. Raghav et al. (2026), ICSFT. [DOI](https://doi.org/10.1109/ICSFT66733.2026.11507788) | BiLSTM job-fraud detection, LIME explanations and rule-based job-type categorization. | Separate fraud-indicator groups and direct additive linear contributions; do not claim explainability itself is new. |

The original project bibliography also listed the Veridyx repository (https://github.com/yugvyas/veridyx) and a George Mason University study (https://mars.gmu.edu/handle/1920/13230). Their contents were not accessible in this review; do not assert unverified differences or a priority claim about them.

## Evidence-supported positioning

- A reproducible audit trail linking 18 rule IDs and 68 researcher-defined patterns to eight official guidance sources, with synthetic behavior checks and explicit scope limitations.
- Quantifying the change in fraud-class performance when recurring templates are separated, over five repeated evaluations. Random splitting may overstate performance for this corpus and feature design.
- Isolating lexical, structural, knowledge and interaction features, and measuring individual rule contributions and conditional paired intervals.
- Examining missing-field robustness, challenging subsets and additive score reconstruction, including negative and inconclusive findings.

A05 has 63.40% grouped F1; A02 (64.54%) is slightly stronger on clean data. A05's +9.23 pp mean difference versus DistilBERT is not statistically conclusive (conditional interval −5.70 to +15.03 pp). The external 207-record pilot is source-confounded and not independently verified. These limitations belong in the manuscript and should not be hidden.

## Source scope

Reviewed original EMSCAD and Naudé article pages, the DIFrauD paper, publisher/institutional abstracts for 2026 related work, and available metadata on 23 December 2026. Full-paper methodology/priority claims for inaccessible sources remain open. This comparison should be expanded with venue-specific literature before submission.
