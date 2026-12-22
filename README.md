# FraudLensAI

## Research Question

To what extent does integrating explicit fraud knowledge
with machine learning improve the detection of fraudulent
job advertisements under leakage-controlled evaluation?

## Dataset

- Original EMSCAD advertisements: 17,880
- Cleaned advertisements: 17,535
- Fraudulent advertisements: 855
- Template groups: 4,685

## Experimental Evaluation

- 12 model configurations
- Five grouped train-validation-test repetitions
- 60 model training runs
- Zero template-group overlap within each repetition
- Validation-based model and threshold selection
- 10,000 paired template-group bootstrap repetitions

## Preliminary Results

| Model | Mean F1 |
|---|---:|
| Linear SVM | 54.07% |
| Logistic Regression | 57.90% |
| Lexical + Knowledge V2 | 61.23% |
| SVM + Knowledge V2 | 63.40% |

The SVM with Knowledge V2 achieved an observed mean
F1 improvement of 9.33 percentage points over Linear SVM.
The 95% confidence interval was -3.26 to +18.90 percentage
points, making this improvement statistically inconclusive.

## Knowledge Representation

- Knowledge V1: 8 rules and 40 phrase patterns
- Knowledge V2: 10 rules and 28 regex patterns
- 10 distinct fraud-indicator categories

## Repository Structure

- experiments/: Research experiments
- knowledge_base/: Fraud rules and provenance
- src/: Knowledge engines
- results/: Selected aggregate experimental results
- backend/: FastAPI research prototype
- app/: Streamlit interface
- tests/: Automated system tests

## Research Status

Research in progress. Novelty assessment, transformer
comparison, rule-level ablation, missing-field analysis
and independent recent-data validation remain pending.

The application is a research prototype and should not
be treated as a definitive fraud verification service.

## Author

Ashima Bhasin
Department of Computing Science
Thompson Rivers University, Canada
