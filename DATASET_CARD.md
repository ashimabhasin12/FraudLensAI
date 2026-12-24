# Dataset card

## Primary corpus: EMSCAD

Dataset publication: Vidros et al. (2017), https://doi.org/10.3390/fi9010006. The project used the Kaggle-hosted fake job postings release: https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction.

| Stage | Records | Fraud-labelled |
|---|---:|---:|
| Original | 17,880 | 866 |
| Preprocessed | 17,535 | 855 |

The preprocessed corpus has 4,685 template groups. Five group-disjoint test partitions each contain 2,505 advertisements including 122 fraud-labelled records. The same corpus is reused across repetitions, so test appearances are not independent unique samples.

Historical labels are inherited from the original source; no independent reannotation is claimed. The positive minority count agrees with the original publication, but row-level release/label integrity has not been independently confirmed. Boumber et al. (2024), https://aclanthology.org/2024.lrec-main.468/, report correcting flipped job-scam labels in an EMSCAD-derived corpus. Before new experiments, record the original file hash and verify label semantics and version. Their derived Job Scams subset is not independent from EMSCAD. Grouping using repeated profile and description fields may miss paraphrased templates.

## Exploratory recent external candidates

207 candidates: 195 employer career-portal postings, 12 consumer-reported suspected scam communications. There are 110 template groups; eight are suspected-scam groups. Automated retrieval found 199 accessible pages but only 18 exact input-text matches. Eight employer sources were inaccessible. All 207 decisions remain pending independent review; positive labels are allegations and the negative class originates from different sources. Do not treat this set as a validated benchmark.

## Availability

Raw and processed datasets, individual predictions, complaint texts, personal identifiers and review files are excluded from the public repository. Users must obtain authorized datasets and review applicable usage terms. Do not publish external source records without appropriate permissions.
