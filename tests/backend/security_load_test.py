import json
import time
import sqlite3
import tempfile
import statistics

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

from fastapi.testclient import TestClient
from backend.database import storage

OUTPUT = Path("results/backend")
OUTPUT.mkdir(parents=True, exist_ok=True)

RECORD = {
    "title": "Remote Payment Assistant",
    "description": (
        "Pay a registration fee before joining. "
        "Receive payments through your personal bank account. "
        "Contact via Telegram."
    )
}

PAYLOAD = {"advertisement": RECORD}

security_results = []
load_results = []


def security_test(client, name, payload, expected):

    response = client.post("/predict", json=payload)

    result = {
        "test": name,
        "expected_status": expected,
        "actual_status": response.status_code,
        "passed": response.status_code == expected
    }

    security_results.append(result)

    print(
        f"{'PASS' if result['passed'] else 'FAIL'} | {name}",
        flush=True
    )


def run_request(client, index):

    start = time.perf_counter()

    try:

        response = client.post(
            "/predict",
            json=PAYLOAD
        )

        elapsed = (time.perf_counter() - start) * 1000

        return {
            "request": index,
            "status": response.status_code,
            "latency_ms": elapsed,
            "request_id": (
                response.json().get("request_id")
                if response.status_code == 200
                else None
            )
        }

    except Exception as error:

        return {
            "request": index,
            "status": 0,
            "latency_ms": (
                time.perf_counter() - start
            ) * 1000,
            "error": type(error).__name__,
            "request_id": None
        }


def benchmark(client, requests, workers):

    before = storage.get_statistics()["total_analyses"]

    start = time.perf_counter()

    with ThreadPoolExecutor(max_workers=workers) as pool:

        results = list(
            pool.map(
                lambda i: run_request(client, i),
                range(requests)
            )
        )

    duration = time.perf_counter() - start

    successful = [
        r for r in results
        if r["status"] == 200
    ]

    latencies = [
        r["latency_ms"]
        for r in successful
    ]

    ids = [r["request_id"] for r in successful]

    after = storage.get_statistics()["total_analyses"]

    summary = {
        "requests": requests,
        "concurrent_workers": workers,
        "successful": len(successful),
        "failed": requests - len(successful),
        "success_rate": len(successful) / requests,
        "duration_seconds": duration,
        "requests_per_second": len(successful) / duration,
        "median_latency_ms": (
            statistics.median(latencies)
            if latencies else None
        ),
        "p95_latency_ms": (
            statistics.quantiles(
                latencies, n=100, method="inclusive"
            )[94]
            if len(latencies) > 1 else None
        ),
        "maximum_latency_ms": (
            max(latencies) if latencies else None
        ),
        "unique_request_ids": len(set(ids)),
        "database_records_added": after - before,
        "database_consistent": (
            after - before == len(successful)
        ),
        "request_ids_unique": (
            None not in ids and
            len(set(ids)) == len(successful)
        )
    }

    load_results.append(summary)

    print(json.dumps(summary, indent=2), flush=True)

    with open(
        OUTPUT / f"load_{requests}_{workers}_details.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(results, f, indent=2)


original_path = storage.DB_PATH

with tempfile.TemporaryDirectory() as directory:

    storage.DB_PATH = Path(directory) / "load_test.db"

    try:

        from backend.main import app

        storage.initialize_database()

        with TestClient(app) as client:

            print("\nSECURITY TESTS\n")

            security_test(
                client, "Invalid model",
                {
                    "advertisement": RECORD,
                    "model": "invalid"
                }, 400
            )

            security_test(
                client, "Path traversal model identifier",
                {
                    "advertisement": RECORD,
                    "model": "../../private"
                }, 400
            )

            security_test(
                client, "Empty description",
                {"advertisement": {"description": ""}},
                422
            )

            security_test(
                client, "Oversized input",
                {
                    "advertisement": {
                        "description": "A" * 30001
                    }
                }, 422
            )

            security_test(
                client, "Unexpected input field",
                {
                    "advertisement": {
                        "description": "Developer",
                        "admin": True
                    }
                }, 422
            )

            security_test(
                client, "Invalid data type",
                {
                    "advertisement": {
                        "description": ["invalid"]
                    }
                }, 422
            )

            security_test(
                client, "SQL-like text treated as data",
                {
                    "advertisement": {
                        "description":
                            "'; DROP TABLE analysis_logs; --"
                    }
                }, 200
            )

            security_test(
                client, "HTML-like text treated as data",
                {
                    "advertisement": {
                        "description":
                            "<script>alert(1)</script>"
                    }
                }, 200
            )

            print("\nLOAD TESTS\n")

            warmup = client.post("/predict", json=PAYLOAD)

            if warmup.status_code != 200:
                raise RuntimeError("Warmup failed")

            for requests, workers in [
                (10, 1),
                (50, 5),
                (100, 10),
                (200, 20),
                (500, 25)
            ]:
                benchmark(client, requests, workers)

        with sqlite3.connect(storage.DB_PATH) as conn:

            integrity = conn.execute(
                "PRAGMA integrity_check"
            ).fetchone()[0]

        conn.close()

    finally:

        storage.DB_PATH = original_path


report = {
    "security_tests": security_results,
    "security_passed": sum(
        r["passed"] for r in security_results
    ),
    "security_total": len(security_results),
    "load_tests": load_results,
    "total_load_requests": sum(
        r["requests"] for r in load_results
    ),
    "total_successful": sum(
        r["successful"] for r in load_results
    ),
    "total_failed": sum(
        r["failed"] for r in load_results
    ),
    "database_integrity": integrity
}

with open(
    OUTPUT / "security_load_report.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(report, f, indent=2)

print("\nFINAL SUMMARY\n")

for key in [
    "security_passed",
    "security_total",
    "total_load_requests",
    "total_successful",
    "total_failed",
    "database_integrity"
]:
    print(f"{key}: {report[key]}")

if (
    report["security_passed"] != report["security_total"]
    or report["total_failed"] > 0
    or integrity != "ok"
    or not all(
        r["database_consistent"] and r["request_ids_unique"]
        for r in load_results
    )
):
    raise SystemExit(1)

print("All security and load checks passed.")
