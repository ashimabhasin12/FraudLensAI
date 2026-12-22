from pathlib import Path
import sys
import time
import platform
import joblib
import numpy as np
import pandas as pd
import torch

from scipy.sparse import csr_matrix, hstack
from sentence_transformers import SentenceTransformer

sys.path.insert(0, str(Path.cwd()))

from src.knowledge_engine import FraudKnowledgeEngine
from src.knowledge_engine_v2 import FraudKnowledgeEngineV2

OUTPUT = Path("results/E14")
OUTPUT.mkdir(parents=True, exist_ok=True)

val = pd.read_csv(
    "data/processed/grouped/validation.csv"
)

texts = val.sample(
    n=min(100, len(val)),
    random_state=42
)["text"].fillna("").tolist()

models = [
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

engines = {
    "knowledge_v1": FraudKnowledgeEngine(),
    "knowledge_v2": FraudKnowledgeEngineV2()
}

print("Loading semantic encoder...", flush=True)

start = time.perf_counter()

encoder = SentenceTransformer(
    "all-MiniLM-L6-v2",
    device="cpu"
)

encoder_load_seconds = time.perf_counter() - start

def predict(bundle, documents):

    matrices = []

    for component in bundle["components"]:

        if component == "lexical":

            X = bundle["vectorizer"].transform(
                documents
            )

        elif component == "semantic":

            X = csr_matrix(
                encoder.encode(
                    documents,
                    batch_size=32,
                    normalize_embeddings=True,
                    convert_to_numpy=True,
                    show_progress_bar=False
                )
            )

        else:

            names = bundle[
                "knowledge_features"
            ][component]

            frame = pd.DataFrame([
                engines[component].analyze(text)["features"]
                for text in documents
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

    X = hstack(matrices).tocsr()

    model = bundle["classifier"]

    if hasattr(model, "predict_proba"):

        scores = model.predict_proba(X)[:, 1]

    else:

        scores = model.decision_function(X)

    return (
        scores >= bundle["threshold"]
    ).astype(int)

results = []

for name in models:

    print("\nBenchmarking:", name, flush=True)

    folder = (
        "E11F"
        if name.startswith(("G11", "G12"))
        else "E11D"
    )

    path = Path(
        f"models/{folder}/{name}.joblib"
    )

    start = time.perf_counter()

    bundle = joblib.load(path)

    load_seconds = time.perf_counter() - start

    # Warm-up
    for _ in range(3):
        predict(bundle, [texts[0]])

    latencies = []

    for text in texts:

        start = time.perf_counter()

        predict(bundle, [text])

        latencies.append(
            (time.perf_counter() - start) * 1000
        )

    batch_times = []

    for _ in range(3):

        start = time.perf_counter()

        predict(bundle, texts)

        batch_times.append(
            time.perf_counter() - start
        )

    batch_seconds = float(
        np.median(batch_times)
    )

    row = {
        "model": name,
        "device": "CPU",
        "sample_size": len(texts),
        "model_size_mb":
            path.stat().st_size / (1024 ** 2),
        "model_load_seconds": load_seconds,
        "uses_semantic_encoder":
            "semantic" in bundle["components"],
        "mean_latency_ms":
            np.mean(latencies),
        "median_latency_ms":
            np.median(latencies),
        "p95_latency_ms":
            np.percentile(latencies, 95),
        "batch_seconds": batch_seconds,
        "documents_per_second":
            len(texts) / batch_seconds
    }

    results.append(row)

    print(
        "Median latency:",
        round(row["median_latency_ms"], 3),
        "ms"
    )

    print(
        "Throughput:",
        round(row["documents_per_second"], 2),
        "documents/sec"
    )

df = pd.DataFrame(results)

df.to_csv(
    OUTPUT / "computational_performance.csv",
    index=False
)

environment = pd.DataFrame([{
    "platform": platform.platform(),
    "processor": platform.processor(),
    "python_version": platform.python_version(),
    "torch_version": torch.__version__,
    "torch_threads": torch.get_num_threads(),
    "device": "CPU",
    "semantic_encoder": "all-MiniLM-L6-v2",
    "encoder_load_seconds": encoder_load_seconds
}])

environment.to_csv(
    OUTPUT / "benchmark_environment.csv",
    index=False
)

print("\nCOMPUTATIONAL PERFORMANCE")

print(
    df.round(4).to_string(index=False)
)

print("\nBENCHMARK ENVIRONMENT")

print(environment.to_string(index=False))

print("\nE14 completed successfully.")

