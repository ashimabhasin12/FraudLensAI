# Dataset card

## Primary corpus: EMSCAD

Dataset publication: Vidros et al. (2017), https://doi.org/10.3390/fi9010006. The exact research file matches Kaggle-hosted Version 1 byte for byte: https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction.

| Stage | Records | Fraud-labelled |
|---|---:|---:|
| Original | 17,880 | 866 |
| Preprocessed | 17,535 | 855 |

The preprocessed corpus has 4,685 template groups. Five group-disjoint test partitions each contain 2,505 advertisements including 122 fraud-labelled records. The same corpus is reused across repetitions, so test appearances are not independent unique samples.

Historical labels are inherited from the original source; no independent reannotation is claimed. The positive minority count agrees with the original publication. The research file matched a fresh Version 1 download by SHA-256, and 5,255 unambiguous normalized-description matches had concordant labels against corrected DIFrauD (5,053 legitimate; 202 fraudulent). Unmatched record labels are not verified. Boumber et al. (2024), https://aclanthology.org/2024.lrec-main.468/, report correcting flipped job-scam labels in an EMSCAD-derived corpus. The SHA-256 is 59253295129d8b6a27607f9904f7d4ddf4dbb0ee35e079c7eb51b58b5e62bf60 and is recorded in the supplemental data provenance audit; original acquisition date is unknown. Their derived Job Scams subset is not independent from EMSCAD. Grouping using repeated profile and description fields may miss paraphrased templates.

## Scope

Independent external validation remains future work.

## Availability

Raw and processed datasets, individual predictions, complaint texts, personal identifiers and review files are excluded from the public repository. Users must obtain authorized datasets and review applicable usage terms. Do not publish external source records without appropriate permissions.

See [reproducibility documentation](REPRODUCIBILITY.md) for the separate model refit and artifact inventory.
