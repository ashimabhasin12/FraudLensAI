from pathlib import Path
from functools import lru_cache
import sys

import joblib
import numpy as np
import pandas as pd

from scipy.sparse import csr_matrix, hstack

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.knowledge_engine import FraudKnowledgeEngine
from src.knowledge_engine_v2 import FraudKnowledgeEngineV2

MODEL_NAMES = [
    "G01_Linear_SVM",
    "G02_Logistic_Regression",
    "G03_Semantic",
    "G04_Knowledge_V1",
    "G05_Knowledge_V2",
    "G06_Lexical_Semantic",
    "G07_Lexical_Knowledge_V1",
    "G08_Lexical_Knowledge_V2",
    "G09_Hybrid_V1",
    "G10_Hybrid_V2",
    "G11_SVM_Knowledge_V2",
    "G12_SVM_Full_V2"
]

DEFAULT_MODEL = "G07_Lexical_Knowledge_V1"

FIELDS = [
    "title", "location", "department",
    "salary_range", "company_profile",
    "description", "requirements", "benefits",
    "employment_type", "required_experience",
    "required_education", "industry", "function"
]

@lru_cache(maxsize=12)
def load_model(model_name):

    if model_name not in MODEL_NAMES:
        raise ValueError("Unsupported model")

    folder = (
        "E11F"
        if model_name.startswith(("G11", "G12"))
        else "E11D"
    )

    path = ROOT / "models" / folder / (
        model_name + ".joblib"
    )

    if not path.exists():
        raise FileNotFoundError(str(path))

    return joblib.load(path)


@lru_cache(maxsize=2)
def load_encoder(name):

    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(
        name,
        device="cpu"
    )


@lru_cache(maxsize=1)
def load_engines():

    return {
        "knowledge_v1": FraudKnowledgeEngine(),
        "knowledge_v2": FraudKnowledgeEngineV2()
    }


def serialize_record(record):

    if not isinstance(record, dict):
        raise ValueError("Expected a dictionary")

    parts = []

    for field in FIELDS:

        value = record.get(field)

        if value is None or pd.isna(value):
            continue

        value = str(value).strip()

        if value:
            parts.append(f"{field}: {value}")

    text = " ".join(parts)

    if not text:
        raise ValueError("Advertisement is empty")

    if len(text) > 100000:
        raise ValueError("Advertisement exceeds length limit")

    return text


@lru_cache(maxsize=12)
def cached_lexical_names(vectorizer):
    return tuple(
        f"lexical:{name}"
        for name in vectorizer.get_feature_names_out()
    )


def build_features(text, bundle):

    matrices = []
    names = []

    engines = load_engines()

    for component in bundle["components"]:

        if component == "lexical":

            vectorizer = bundle["vectorizer"]

            matrix = vectorizer.transform([text])

            feature_names = cached_lexical_names(vectorizer)

        elif component == "semantic":

            encoder = load_encoder(bundle["encoder"])

            matrix = csr_matrix(
                encoder.encode(
                    [text],
                    normalize_embeddings=True,
                    convert_to_numpy=True,
                    show_progress_bar=False
                )
            )

            feature_names = [
                f"semantic:{i}"
                for i in range(matrix.shape[1])
            ]

        elif component in engines:

            result = engines[component].analyze(text)

            frame = pd.DataFrame(
                [result["features"]]
            ).reindex(
                columns=bundle["knowledge_features"][component],
                fill_value=0
            )

            matrix = csr_matrix(
                bundle["knowledge_scalers"][component]
                .transform(frame)
            )

            feature_names = [
                f"{component}:{name}"
                for name in frame.columns
            ]

        else:

            raise ValueError(
                f"Unknown component: {component}"
            )

        matrices.append(matrix)
        names.extend(feature_names)

    X = hstack(matrices).tocsr().astype(np.float64)

    return X, names


def explain_prediction(X, names, classifier, top_k=10):

    coefficients = classifier.coef_.ravel().astype(np.float64)

    if X.shape[1] != len(coefficients):
        raise RuntimeError("Feature dimension mismatch")

    contributions = (
        X.toarray().ravel() * coefficients
    )

    intercept = float(classifier.intercept_[0])

    reconstructed = float(
        contributions.sum() + intercept
    )

    actual_margin = float(
        classifier.decision_function(X)[0]
    )

    error = abs(reconstructed - actual_margin)

    if not np.isclose(
        reconstructed,
        actual_margin,
        rtol=1e-8,
        atol=1e-8
    ):
        raise RuntimeError(
            f"Explanation reconstruction failed: reconstructed={reconstructed}, actual={actual_margin}, error={error}"
        )

    positive = np.argsort(contributions)[::-1]
    negative = np.argsort(contributions)

    def select(indices, sign):

        selected = []

        for i in indices:

            value = float(contributions[i])

            if value * sign <= 0:
                continue

            selected.append({
                "feature": names[i],
                "contribution": value
            })

            if len(selected) >= top_k:
                break

        return selected

    return {
        "decision_margin": actual_margin,
        "intercept": intercept,
        "reconstruction_error": error,
        "positive_contributions": select(positive, 1),
        "negative_contributions": select(negative, -1)
    }


def predict(record, model_name=DEFAULT_MODEL):

    text = serialize_record(record)

    bundle = load_model(model_name)

    X, names = build_features(text, bundle)

    classifier = bundle["classifier"]

    if hasattr(classifier, "predict_proba"):

        score = float(
            classifier.predict_proba(X)[0, 1]
        )

        score_type = "uncalibrated_probability"

    else:

        score = float(
            classifier.decision_function(X)[0]
        )

        score_type = "decision_margin"

    threshold = float(bundle["threshold"])

    prediction = int(score >= threshold)

    explanation = explain_prediction(
        X, names, classifier
    )

    knowledge = load_engines()[
        "knowledge_v2"
    ].analyze(text)

    return {
        "model": model_name,
        "prediction": prediction,
        "classification": (
            "elevated_concern"
            if prediction
            else "below_threshold"
        ),
        "score": score,
        "score_type": score_type,
        "threshold": threshold,
        "knowledge_indicators": knowledge["evidence"],
        "matched_rules": knowledge["matched_rules"],
        "explanation": explanation,
        "disclaimer": (
            "Research screening result, not proof "
            "of fraud or legitimacy."
        )
    }



