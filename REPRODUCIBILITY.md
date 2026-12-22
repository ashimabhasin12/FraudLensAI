# Reproducibility

## Environment

Python virtual environment with dependencies listed in
requirements.txt and requirements-lock.txt.

The dependency lock reflects the development environment
and may require adjustments on other platforms.

## Main Experimental Pipeline

1. E01_dataset_audit.py
2. E02_preprocessing.py
3. E11C_grouped_split.py
4. E19_repeated_grouped.py
5. E19A_statistical_analysis.py
6. E19B_bootstrap.py

Obtain the original EMSCAD dataset separately and place it
in the expected data/raw/emscad directory.

Run experiments from the repository root.

## Evaluation Configuration

Grouped split seeds: 42, 123, 2027, 3407, 5678.
Bootstrap seed: 42.
Bootstrap repetitions: 10,000.

Model and threshold selection use validation data.
Test-set rankings are reported as exploratory observations.

## Statistical Interpretation

Bootstrap intervals are conditional on fitted models.
Shared template-group weights account for repeated test
group appearances across partitions.

Intervals are exploratory and unadjusted for multiple
comparisons.

## Availability

Source code, rule definitions and selected aggregate
experimental results are included.

Datasets, trained model artifacts, individual prediction
records and virtual environments are excluded.

Full reproduction requires obtaining the datasets and
regenerating the required intermediate artifacts.
