import json
import time
from pathlib import Path

from backend.services.inference import (
    predict,
    MODEL_NAMES
)

record = {
    "title": "Remote Payment Assistant",
    "location": "Canada",
    "salary_range": "$5000 per week",
    "description": (
        "Pay a registration fee before joining. "
        "Receive payments through your personal bank "
        "account. Contact via Telegram. "
        "No experience required."
    )
}

results = []

for model in MODEL_NAMES:

    start = time.perf_counter()

    try:

        result = predict(record, model)

        elapsed = (
            time.perf_counter() - start
        ) * 1000

        results.append({
            "model": model,
            "status": "PASS",
            "prediction": result["prediction"],
            "score": result["score"],
            "matched_rules": result["matched_rules"],
            "reconstruction_error":
                result["explanation"]["reconstruction_error"],
            "elapsed_ms": elapsed
        })

        print(
            f"PASS | {model} | "
            f"prediction={result['prediction']} | "
            f"score={result['score']:.4f}",
            flush=True
        )

    except Exception as error:

        results.append({
            "model": model,
            "status": "FAIL",
            "error": str(error)
        })

        print(
            f"FAIL | {model} | {error}",
            flush=True
        )

output = Path("results/backend")
output.mkdir(parents=True, exist_ok=True)

with open(
    output / "inference_smoke_test.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(results, f, indent=4)

passed = sum(
    r["status"] == "PASS"
    for r in results
)

print(f"\nModels passed: {passed}/{len(MODEL_NAMES)}")

if passed != len(MODEL_NAMES):
    raise SystemExit(1)

print("Backend inference smoke test completed.")
