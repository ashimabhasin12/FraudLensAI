from pathlib import Path
import sys
import json
import joblib
import numpy as np
import pandas as pd

from scipy.sparse import csr_matrix, hstack
from sentence_transformers import SentenceTransformer

sys.path.insert(0, str(Path.cwd()))

from src.knowledge_engine import FraudKnowledgeEngine
from src.knowledge_engine_v2 import FraudKnowledgeEngineV2

OUTPUT = Path("results/E11E")
OUTPUT.mkdir(parents=True, exist_ok=True)

val = pd.read_csv(
    "data/processed/grouped/validation.csv"
)

texts = val["text"].fillna("").tolist()

engines = {
    "knowledge_v1": FraudKnowledgeEngine(),
    "knowledge_v2": FraudKnowledgeEngineV2()
}

selected_models = [
    "G01_Linear_SVM",
    "G02_Logistic_Regression",
    "G07_Lexical_Knowledge_V1",
    "G08_Lexical_Knowledge_V2",
    "G10_Hybrid_V2",
    "G11_SVM_Knowledge_V2",
    "G12_SVM_Full_V2"
]

encoder = None
semantic = None

summaries = []
convergence = []

for name in selected_models:

    print("\nExplaining:", name, flush=True)

    bundle = joblib.load(
        Path("models/E11D") / f"{name}.joblib"
    )

    model = bundle["classifier"]

    matrices = []
    feature_names = []
    feature_groups = []

    for component in bundle["components"]:

        if component == "lexical":

            vectorizer = bundle["vectorizer"]

            X = vectorizer.transform(texts)

            names = vectorizer.get_feature_names_out().tolist()

        elif component == "semantic":

            if semantic is None:

                encoder = SentenceTransformer(
                    bundle["encoder"]
                )

                semantic = csr_matrix(
                    encoder.encode(
                        texts,
                        batch_size=32,
                        normalize_embeddings=True,
                        convert_to_numpy=True,
                        show_progress_bar=True
                    )
                )

            X = semantic

            names = [
                f"semantic_dimension_{i}"
                for i in range(X.shape[1])
            ]

        else:

            engine = engines[component]

            names = bundle[
                "knowledge_features"
            ][component]

            frame = pd.DataFrame([
                engine.analyze(text)["features"]
                for text in texts
            ]).reindex(
                columns=names,
                fill_value=0
            )

            X = csr_matrix(
                bundle["knowledge_scalers"][
                    component
                ].transform(frame)
            )

        matrices.append(X)

        feature_names.extend(names)

        feature_groups.extend(
            [component] * len(names)
        )

    X = hstack(matrices).tocsr()

    weights = model.coef_.ravel()

    assert X.shape[1] == len(weights)
    assert len(weights) == len(feature_names)

    intercept = float(model.intercept_[0])

    contributions = X.multiply(weights).tocsr()

    reconstructed = (
        np.asarray(
            contributions.sum(axis=1)
        ).ravel() + intercept
    )

    original = model.decision_function(X)

    reconstruction_error = float(
        np.max(np.abs(
            original - reconstructed
        ))
    )

    assert np.allclose(
        original,
        reconstructed,
        atol=1e-6
    )

    importance = pd.DataFrame({
        "feature": feature_names,
        "component": feature_groups,
        "coefficient": weights,
        "absolute_coefficient": np.abs(weights),
        "mean_absolute_contribution": np.asarray(
            abs(contributions).mean(axis=0)
        ).ravel()
    })

    importance.sort_values(
        "mean_absolute_contribution",
        ascending=False
    ).to_csv(
        OUTPUT / f"{name}_feature_importance.csv",
        index=False
    )

    grouped = importance.groupby(
        "component"
    )["mean_absolute_contribution"].sum()

    total = grouped.sum()

    for component, value in grouped.items():

        summaries.append({
            "model": name,
            "component": component,
            "mean_absolute_contribution": value,
            "contribution_share": value / max(total, 1e-12),
            "reconstruction_error": reconstruction_error
        })

    iterations = int(
        np.max(
            np.asarray(
                getattr(model, "n_iter_", 0)
            )
        )
    )

    maximum = getattr(model, "max_iter", None)

    convergence.append({
        "model": name,
        "iterations": iterations,
        "max_iter": maximum,
        "iteration_limit_reached": (
            iterations >= maximum
            if maximum is not None else None
        )
    })

    if hasattr(model, "predict_proba"):

        scores = model.predict_proba(X)[:, 1]

    else:

        scores = original

    predicted = (
        scores >= bundle["threshold"]
    ).astype(int)

    explanations = []

    for i in range(len(val)):

        row = contributions.getrow(i)

        values = [
            (int(idx), float(value))
            for idx, value in zip(
                row.indices, row.data
            )
        ]

        positive = sorted(
            [v for v in values if v[1] > 0],
            key=lambda v: v[1],
            reverse=True
        )[:5]

        negative = sorted(
            [v for v in values if v[1] < 0],
            key=lambda v: v[1]
        )[:5]

        def describe(items):

            return [
                {
                    "feature": feature_names[idx],
                    "component": feature_groups[idx],
                    "contribution": value
                }
                for idx, value in items
            ]

        explanations.append({
            "text_hash": val.iloc[i]["text_hash"],
            "actual": int(val.iloc[i]["fraudulent"]),
            "predicted": int(predicted[i]),
            "score": float(scores[i]),
            "decision_margin": float(original[i]),
            "intercept": intercept,
            "positive_contributions": json.dumps(
                describe(positive)
            ),
            "negative_contributions": json.dumps(
                describe(negative)
            )
        })

    pd.DataFrame(explanations).to_csv(
        OUTPUT / f"{name}_explanations.csv",
        index=False
    )

    print(
        "Reconstruction error:",
        reconstruction_error
    )

    print("Iterations:", iterations, "/", maximum)

pd.DataFrame(summaries).to_csv(
    OUTPUT / "component_contributions.csv",
    index=False
)

pd.DataFrame(convergence).to_csv(
    OUTPUT / "convergence_audit.csv",
    index=False
)

print("\nCOMPONENT CONTRIBUTIONS")
print(pd.DataFrame(summaries).round(6).to_string(index=False))

print("\nCONVERGENCE AUDIT")
print(pd.DataFrame(convergence).to_string(index=False))

print("\nE11E completed successfully.")

