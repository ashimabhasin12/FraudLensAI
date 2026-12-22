import json
import time
import numpy as np
import pandas as pd

from pathlib import Path

from backend.services.inference import (
    MODEL_NAMES,
    load_model,
    build_features
)

OUTPUT = Path("results/backend")
OUTPUT.mkdir(parents=True, exist_ok=True)

test = pd.read_csv(
    "data/processed/grouped/test.csv"
)

assert test["text_hash"].is_unique

test = test.set_index("text_hash")

results = []

for model in MODEL_NAMES:

    print(f"\nEvaluating {model}", flush=True)

    start = time.perf_counter()

    folder = (
        "E11F"
        if model.startswith(("G11", "G12"))
        else "E11D"
    )

    reference = pd.read_csv(
        f"results/{folder}/{model}_test_predictions.csv"
    )

    assert reference["text_hash"].is_unique
    assert set(reference["text_hash"]) == set(test.index)

    reference = reference.set_index("text_hash")
    reference = reference.loc[test.index]

    assert np.array_equal(
        reference["actual"].to_numpy(),
        test["fraudulent"].to_numpy()
    )

    bundle = load_model(model)
    classifier = bundle["classifier"]
    threshold = float(bundle["threshold"])

    scores = []
    predictions = []

    for index, text in enumerate(test["text"], start=1):

        X, names = build_features(text, bundle)

        if hasattr(classifier, "predict_proba"):
            score = float(
                classifier.predict_proba(X)[0, 1]
            )
        else:
            score = float(
                classifier.decision_function(X)[0]
            )

        scores.append(score)
        predictions.append(int(score >= threshold))

        if index % 500 == 0:
            print(
                f"{index}/{len(test)} completed",
                flush=True
            )

    scores = np.asarray(scores)
    predictions = np.asarray(predictions)

    expected_predictions = reference[
        "predicted"
    ].to_numpy()

    expected_scores = reference[
        "score"
    ].to_numpy()

    differences = np.abs(
        scores - expected_scores
    )

    matches = predictions == expected_predictions

    result = {
        "model": model,
        "records": len(test),
        "matching_predictions": int(matches.sum()),
        "prediction_mismatches": int((~matches).sum()),
        "prediction_agreement": float(matches.mean()),
        "mean_score_difference": float(differences.mean()),
        "maximum_score_difference": float(differences.max()),
        "scores_within_tolerance": int(
            np.isclose(
                scores,
                expected_scores,
                rtol=1e-5,
                atol=1e-5
            ).sum()
        ),
        "duration_seconds": time.perf_counter() - start
    }

    results.append(result)

    pd.DataFrame({
        "text_hash": test.index,
        "reference_prediction": expected_predictions,
        "backend_prediction": predictions,
        "reference_score": expected_scores,
        "backend_score": scores,
        "absolute_score_difference": differences,
        "prediction_match": matches
    }).to_csv(
        OUTPUT / f"{model}_parity.csv",
        index=False
    )

    pd.DataFrame(results).to_csv(
        OUTPUT / "prediction_parity_results.csv",
        index=False
    )

    print(json.dumps(result, indent=2), flush=True)


summary = {
    "models_evaluated": len(results),
    "total_comparisons": sum(
        r["records"] for r in results
    ),
    "matching_predictions": sum(
        r["matching_predictions"] for r in results
    ),
    "prediction_mismatches": sum(
        r["prediction_mismatches"] for r in results
    )
}

summary["overall_agreement"] = (
    summary["matching_predictions"] /
    summary["total_comparisons"]
)

with open(
    OUTPUT / "prediction_parity_summary.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(summary, f, indent=2)

print("\nFINAL PARITY SUMMARY")
print(json.dumps(summary, indent=2))
