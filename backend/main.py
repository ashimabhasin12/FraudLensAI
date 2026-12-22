from backend.database.storage import (
    initialize_database,
    save_analysis,
    get_statistics,
    get_model_statistics
)

initialize_database()

from typing import Literal
from uuid import uuid4
from time import perf_counter
import logging

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, ConfigDict

from backend.services.inference import (
    predict,
    MODEL_NAMES,
    DEFAULT_MODEL,
    ROOT
)

logger = logging.getLogger(__name__)

app = FastAPI(
    title="FraudLensAI API",
    description="Knowledge-grounded employment fraud screening",
    version="1.0.0"
)

class Advertisement(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True
    )

    title: str = Field(default="", max_length=500)
    location: str = Field(default="", max_length=500)
    department: str = Field(default="", max_length=500)
    salary_range: str = Field(default="", max_length=500)
    company_profile: str = Field(default="", max_length=15000)
    description: str = Field(min_length=1, max_length=30000)
    requirements: str = Field(default="", max_length=15000)
    benefits: str = Field(default="", max_length=10000)
    employment_type: str = Field(default="", max_length=500)
    required_experience: str = Field(default="", max_length=500)
    required_education: str = Field(default="", max_length=500)
    industry: str = Field(default="", max_length=500)
    function: str = Field(default="", max_length=500)


class PredictionRequest(BaseModel):

    model_config = ConfigDict(extra="forbid")

    advertisement: Advertisement
    model: str = DEFAULT_MODEL


class BatchRequest(BaseModel):

    model_config = ConfigDict(extra="forbid")

    advertisements: list[Advertisement] = Field(
        min_length=1,
        max_length=100
    )

    model: str = DEFAULT_MODEL


def validate_model(model):

    if model not in MODEL_NAMES:

        raise HTTPException(
            status_code=400,
            detail="Unsupported classification model"
        )


def run_prediction(advertisement, model):

    request_id = str(uuid4())
    start = perf_counter()

    try:

        result = predict(
            advertisement.model_dump(),
            model
        )

    except Exception as error:

        logger.error(
            "Inference failed: request=%s model=%s type=%s",
            request_id,
            model,
            type(error).__name__
        )

        raise HTTPException(
            status_code=500,
            detail={
                "message": "Inference failed",
                "request_id": request_id
            }
        ) from error

    result["request_id"] = request_id

    result["processing_time_ms"] = round(
        (perf_counter() - start) * 1000,
        3
    )

    save_analysis(result)
    return result


@app.get("/")
def root():

    return {
        "service": "FraudLensAI",
        "version": "1.0.0",
        "documentation": "/docs",
        "status": "running"
    }


@app.get("/health")
def health():

    missing = []

    for model in MODEL_NAMES:

        folder = (
            "E11F"
            if model.startswith(("G11", "G12"))
            else "E11D"
        )

        path = (
            ROOT / "models" / folder /
            f"{model}.joblib"
        )

        if not path.exists():
            missing.append(model)

    if missing:

        raise HTTPException(
            status_code=503,
            detail={
                "status": "degraded",
                "missing_models": missing
            }
        )

    return {
        "status": "running",
        "model_files_available": len(MODEL_NAMES),
        "model_files_missing": 0
    }


@app.get("/models")
def models():

    return {
        "default_model": DEFAULT_MODEL,
        "total_models": len(MODEL_NAMES),
        "available_models": MODEL_NAMES
    }


@app.post("/predict")
def predict_advertisement(request: PredictionRequest):

    validate_model(request.model)

    return run_prediction(
        request.advertisement,
        request.model
    )


@app.post("/predict/batch")
def predict_batch(request: BatchRequest):

    validate_model(request.model)

    results = []

    for index, advertisement in enumerate(
        request.advertisements
    ):

        try:

            result = run_prediction(
                advertisement,
                request.model
            )

            result["record_id"] = index + 1
            result["status"] = "success"

        except HTTPException as error:

            result = {
                "record_id": index + 1,
                "status": "failed",
                "error": error.detail
            }

        results.append(result)

    successful = sum(
        r["status"] == "success"
        for r in results
    )

    return {
        "model": request.model,
        "total_records": len(results),
        "successful": successful,
        "failed": len(results) - successful,
        "results": results
    }


@app.get("/statistics")
def statistics():
    return get_statistics()


@app.get("/statistics/models")
def model_statistics():
    return get_model_statistics()
