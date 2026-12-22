# FraudLensAI Backend

## Overview

FraudLensAI is a knowledge-grounded, explainable AI
framework for screening potentially fraudulent employment
advertisements.

## Technology Stack

- Python
- FastAPI
- Uvicorn
- SQLite
- Scikit-learn
- Sentence Transformers
- PyTorch
- Pydantic
- Pytest

## Architecture

Client
  -> REST API
  -> Input Validation
  -> Model Registry
  -> Feature Extraction
  -> Classification
  -> Explainability Engine
  -> SQLite Audit Logging
  -> JSON Response

## Model Components

- TF-IDF lexical features
- MiniLM semantic embeddings
- Knowledge Engine V1
- Knowledge Engine V2
- Logistic Regression
- Linear Support Vector Machines

The backend supports 12 trained model configurations.

## Installation

Create and activate a compatible Python virtual environment.

Install dependencies using:

    python -m pip install -r requirements-lock.txt

The dependency lock was generated on Windows.

Training datasets and model artifacts must be obtained
or reproduced separately.

## Start Backend

    .\start_backend.ps1

API documentation:

    http://127.0.0.1:8000/docs

## API Endpoints

GET /                  Service information
GET /health            Model artifact availability
GET /models            Model registry
POST /predict          Individual advertisement screening
POST /predict/batch    Batch screening
GET /statistics        Analysis statistics
GET /statistics/models Model-level statistics

## Example Request

POST /predict

{
    "advertisement": {
        "title": "Remote Payment Assistant",
        "description": "Pay a registration fee before joining."
    },
    "model": "G07_Lexical_Knowledge_V1"
}

## Explainability

The backend provides:

- Model classification
- Classification score and threshold
- Knowledge-based warning indicators
- Positive and negative feature contributions
- Decision margin
- Mathematical reconstruction error

Knowledge indicators are separate from model-specific
feature contributions.

## Verified Operational Evaluation

- Integration tests: 31/31 passed
- Backend code coverage: 93%
- Security input checks: 8/8 passed
- Load test requests: 860/860 successful
- Maximum tested concurrency: 25 workers
- SQLite integrity check: passed
- Research prediction comparisons: 30,060
- Classification agreement: 100%
- Classification mismatches: 0

These results describe the tested backend version.

## Privacy

The audit database stores prediction metadata rather
than raw advertisement text.

## Limitations

Prediction agreement measures implementation consistency,
not fraud detection accuracy.

Classification scores are not necessarily calibrated
probabilities.

The API is configured for local research use and does
not currently implement authentication or rate limiting.

Independent real-world employment fraud validation
remains necessary.

## Testing

    python -m pytest tests/backend/test_api.py -v

## Intended Use

Research and employment advertisement risk screening.

The system must not be treated as definitive proof
that an advertisement is fraudulent or legitimate.
