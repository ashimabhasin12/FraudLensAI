from pathlib import Path
import time
import json
import joblib
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    average_precision_score,
    roc_auc_score,
    confusion_matrix
)

SEED = 42

OUTPUT = Path("results/E03")
MODELS = Path("models/E03")
FIGURES = Path("figures/E03")

for folder in [OUTPUT, MODELS, FIGURES]:
    folder.mkdir(parents=True, exist_ok=True)

train = pd.read_csv("data/processed/train.csv")
val = pd.read_csv("data/processed/validation.csv")

X_train = train["text"].fillna("")
y_train = train["fraudulent"]

X_val = val["text"].fillna("")
y_val = val["fraudulent"]

classifiers = {
    "Dummy": DummyClassifier(
        strategy="most_frequent"
    ),

    "Logistic_Regression": LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=SEED
    ),

    "Linear_SVM": LinearSVC(
        class_weight="balanced",
        random_state=SEED
    ),

    "Naive_Bayes": MultinomialNB(),

    "Random_Forest": RandomForestClassifier(
        n_estimators=100,
        class_weight="balanced",
        random_state=SEED,
        n_jobs=-1
    )
}

results = []

for name, classifier in classifiers.items():

    print("\n" + "=" * 60)
    print("TRAINING:", name, flush=True)

    model = Pipeline([
        ("tfidf", TfidfVectorizer(
            max_features=20000,
            ngram_range=(1, 2),
            min_df=2,
            sublinear_tf=True
        )),
        ("classifier", classifier)
    ])

    start = time.perf_counter()

    model.fit(X_train, y_train)

    training_time = time.perf_counter() - start

    start = time.perf_counter()

    predictions = model.predict(X_val)

    if hasattr(model, "predict_proba"):
        scores = model.predict_proba(X_val)[:, 1]
    else:
        scores = model.decision_function(X_val)

    inference_time = time.perf_counter() - start

    tn, fp, fn, tp = confusion_matrix(
        y_val, predictions, labels=[0, 1]
    ).ravel()

    metrics = {
        "model": name,
        "accuracy": accuracy_score(y_val, predictions),
        "precision": precision_score(
            y_val, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_val, predictions, zero_division=0
        ),
        "f1": f1_score(
            y_val, predictions, zero_division=0
        ),
        "mcc": matthews_corrcoef(y_val, predictions),
        "average_precision": average_precision_score(
            y_val, scores
        ),
        "roc_auc": roc_auc_score(y_val, scores),
        "false_positive_rate": fp / (fp + tn),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
        "training_seconds": training_time,
        "inference_seconds": inference_time
    }

    results.append(metrics)

    joblib.dump(model, MODELS / f"{name}.joblib")

    prediction_df = pd.DataFrame({
        "text_hash": val["text_hash"],
        "actual": y_val,
        "predicted": predictions,
        "score": scores
    })

    prediction_df.to_csv(
        OUTPUT / f"{name}_predictions.csv",
        index=False
    )

    plt.figure(figsize=(6, 5))

    sns.heatmap(
        [[tn, fp], [fn, tp]],
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Legitimate", "Fraudulent"],
        yticklabels=["Legitimate", "Fraudulent"]
    )

    plt.xlabel("Predicted label")
    plt.ylabel("Actual label")
    plt.title(name.replace("_", " "))
    plt.tight_layout()

    plt.savefig(
        FIGURES / f"{name}_confusion_matrix.png",
        dpi=300
    )

    plt.close()

    print(json.dumps(metrics, indent=2))

    pd.DataFrame(results).to_csv(
        OUTPUT / "baseline_results.csv",
        index=False
    )

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    "f1", ascending=False
)

results_df.to_csv(
    OUTPUT / "baseline_results.csv",
    index=False
)

plot_df = results_df.set_index("model")[
    ["precision", "recall", "f1", "average_precision"]
]

plot_df.plot(
    kind="bar",
    figsize=(12, 6)
)

plt.ylabel("Score")
plt.xlabel("Classification model")
plt.title("FraudLensAI: Baseline Model Comparison")
plt.ylim(0, 1.05)
plt.xticks(rotation=20)
plt.legend(loc="best")
plt.tight_layout()

plt.savefig(
    FIGURES / "baseline_comparison.png",
    dpi=300
)

plt.close()

print("\nFINAL BASELINE RESULTS")
print(results_df.round(4).to_string(index=False))

print("\nE03 completed successfully.")

