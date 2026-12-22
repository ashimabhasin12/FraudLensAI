import math
import pytest
import sqlite3

from fastapi.testclient import TestClient

from backend.database import storage

# Use an isolated test database.
@pytest.fixture(scope="module")
def client(tmp_path_factory):

    original_path = storage.DB_PATH

    storage.DB_PATH = (
        tmp_path_factory.mktemp("fraudlens") / "test.db"
    )

    try:
        from backend.main import app

        storage.initialize_database()

        with TestClient(app) as test_client:
            yield test_client

    finally:
        storage.DB_PATH = original_path


from backend.services.inference import MODEL_NAMES


SUSPICIOUS = {
    "title": "Remote Payment Assistant",
    "location": "Canada",
    "salary_range": "$5000 per week",
    "description": (
        "Pay a registration fee before joining. "
        "Receive payments through your personal bank account. "
        "Contact via Telegram."
    ),
    "requirements": "No experience required."
}

LEGITIMATE = {
    "title": "Software Developer",
    "location": "British Columbia",
    "description": (
        "Develop and maintain software applications. "
        "Participate in technical interviews and code reviews."
    ),
    "requirements": (
        "Bachelor's degree in computing science "
        "or equivalent professional experience."
    ),
    "employment_type": "Full-time"
}


def test_root(client):

    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["service"] == "FraudLensAI"


def test_health(client):

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["model_files_available"] == 12


def test_model_registry(client):

    response = client.get("/models")

    assert response.status_code == 200
    assert response.json()["total_models"] == 12
    assert set(response.json()["available_models"]) == set(MODEL_NAMES)


@pytest.mark.parametrize("model", MODEL_NAMES)
def test_all_models(client, model):

    response = client.post(
        "/predict",
        json={
            "advertisement": SUSPICIOUS,
            "model": model
        }
    )

    assert response.status_code == 200, response.text

    result = response.json()

    assert result["model"] == model
    assert result["prediction"] in [0, 1]
    assert math.isfinite(result["score"])
    assert math.isfinite(result["threshold"])

    assert result["prediction"] == int(
        result["score"] >= result["threshold"]
    )

    assert result["explanation"]["reconstruction_error"] < 1e-6

    assert result["request_id"]
    assert result["processing_time_ms"] >= 0
    assert isinstance(result["knowledge_indicators"], list)


def test_legitimate_input(client):

    response = client.post(
        "/predict",
        json={"advertisement": LEGITIMATE}
    )

    assert response.status_code == 200
    assert response.json()["prediction"] in [0, 1]


def test_knowledge_detection(client):

    response = client.post(
        "/predict",
        json={"advertisement": SUSPICIOUS}
    )

    assert response.status_code == 200
    assert response.json()["matched_rules"] > 0


def test_empty_description(client):

    response = client.post(
        "/predict",
        json={"advertisement": {"description": ""}}
    )

    assert response.status_code == 422


def test_whitespace_description(client):

    response = client.post(
        "/predict",
        json={"advertisement": {"description": "   "}}
    )

    assert response.status_code == 422


def test_missing_description(client):

    response = client.post(
        "/predict",
        json={"advertisement": {"title": "Developer"}}
    )

    assert response.status_code == 422


def test_invalid_model(client):

    response = client.post(
        "/predict",
        json={
            "advertisement": SUSPICIOUS,
            "model": "invalid_model"
        }
    )

    assert response.status_code == 400


def test_unknown_input_field(client):

    response = client.post(
        "/predict",
        json={
            "advertisement": {
                "description": "Software developer",
                "unexpected_field": "test"
            }
        }
    )

    assert response.status_code == 422


def test_oversized_description(client):

    response = client.post(
        "/predict",
        json={
            "advertisement": {
                "description": "A" * 30001
            }
        }
    )

    assert response.status_code == 422


def test_batch_prediction(client):

    response = client.post(
        "/predict/batch",
        json={
            "advertisements": [
                SUSPICIOUS,
                LEGITIMATE
            ]
        }
    )

    assert response.status_code == 200

    result = response.json()

    assert result["total_records"] == 2
    assert result["successful"] == 2
    assert result["failed"] == 0


def test_empty_batch(client):

    response = client.post(
        "/predict/batch",
        json={"advertisements": []}
    )

    assert response.status_code == 422


def test_oversized_batch(client):

    response = client.post(
        "/predict/batch",
        json={"advertisements": [LEGITIMATE] * 101}
    )

    assert response.status_code == 422


def test_database_persistence(client):

    response = client.post(
        "/predict",
        json={"advertisement": SUSPICIOUS}
    )

    assert response.status_code == 200

    request_id = response.json()["request_id"]

    with sqlite3.connect(storage.DB_PATH) as conn:

        row = conn.execute(
            "SELECT request_id FROM analysis_logs "
            "WHERE request_id = ?",
            (request_id,)
        ).fetchone()

    assert row is not None
    assert row[0] == request_id


def test_statistics(client):

    response = client.get("/statistics")

    assert response.status_code == 200

    result = response.json()

    assert result["total_analyses"] > 0

    assert result["total_analyses"] == (
        result["elevated_concern"] +
        result["below_threshold"]
    )


def test_model_statistics(client):

    response = client.get("/statistics/models")

    assert response.status_code == 200
    assert isinstance(response.json(), list)
    assert len(response.json()) > 0


def test_database_privacy(client):

    with sqlite3.connect(storage.DB_PATH) as conn:

        columns = {
            row[1]
            for row in conn.execute(
                "PRAGMA table_info(analysis_logs)"
            )
        }

    prohibited = {
        "description",
        "advertisement",
        "raw_text",
        "email",
        "phone",
        "company_profile"
    }

    assert columns.isdisjoint(prohibited)


def test_repeatability(client):

    payload = {"advertisement": SUSPICIOUS}

    first = client.post("/predict", json=payload)
    second = client.post("/predict", json=payload)

    assert first.status_code == 200
    assert second.status_code == 200

    a = first.json()
    b = second.json()

    assert a["prediction"] == b["prediction"]

    assert math.isclose(
        a["score"],
        b["score"],
        rel_tol=1e-8,
        abs_tol=1e-8
    )

    assert a["request_id"] != b["request_id"]
