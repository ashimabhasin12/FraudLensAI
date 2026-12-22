# Dataset Card

## Primary Dataset: EMSCAD

Source:
https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction

Original records: 17,880
Legitimate records: 17,014
Fraudulent records: 866

## Preprocessed Dataset

Cleaned records: 17,535
Legitimate records: 16,680
Fraudulent records: 855
Template groups: 4,685

## Leakage-Controlled Evaluation

Five grouped repetitions using seeds:
42, 123, 2027, 3407, 5678.

Each test partition contains 2,505 advertisements,
including 122 fraudulent advertisements.

All five repetitions have zero template-group overlap
between training, validation and test partitions.

## Limitations

- Historical employment advertisements.
- Substantial class imbalance.
- Original labels are not independently revalidated.
- Grouping may not capture every near-duplicate template.
- Repeated partitions reuse the same underlying dataset.
- Recent independent validation remains pending.

Raw and processed datasets are excluded from this repository.
Users must obtain the data under applicable usage terms.
