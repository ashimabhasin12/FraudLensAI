from pathlib import Path

source = Path("experiments/E21_feature_ablation.py")
code = source.read_text(encoding="utf-8-sig")

code = code.replace(
    'OUT = Path("results/E21")',
    'OUT = Path("results/E25")'
)

start = code.index("CONFIGS = {")
end = code.index("\ndf = ", start)

code = code[:start] + '''
CONFIGS = {
    "A05_Complete": [
        "lexical", "structural",
        "knowledge", "interaction"
    ]
}
explanation_rows = []
fidelity_rows = []
case_rows = []
''' + code[end:]

code = code[:code.index("res = pd.DataFrame(results)")]

marker = '            if s == "test":'

addition = '''
            if s == "test":

                import json
                import joblib

                reference = pd.read_csv(
                    f"results/E21/{seed}_{name}_test.csv"
                ).set_index("text_hash").loc[
                    df.iloc[idx[s]].text_hash
                ]

                assert np.array_equal(
                    reference.actual.to_numpy(), actual
                )

                assert np.array_equal(
                    reference.group_id.to_numpy(),
                    groups[idx[s]]
                )

                assert np.array_equal(
                    reference.predicted.to_numpy(), pred
                ), "Prediction mismatch"

                score_error = float(np.max(np.abs(
                    reference.score.to_numpy() - scores
                )))

                assert score_error < 1e-6, score_error

                X = matrix(parts, s)
                coef = model.coef_.ravel()
                intercept = float(model.intercept_[0])

                contribution = X.multiply(coef).tocsr()

                reconstructed = (
                    np.asarray(
                        contribution.sum(axis=1)
                    ).ravel() + intercept
                )

                errors = np.abs(reconstructed - scores)

                assert errors.max() < 1e-8

                feature_names = list(
                    vectorizer.get_feature_names_out()
                )

                boundaries = {}
                offset = len(feature_names)

                boundaries["lexical"] = (
                    0, offset
                )

                for category in parts[1:]:

                    names = columns[category]

                    boundaries[category] = (
                        offset, offset + len(names)
                    )

                    feature_names.extend(names)
                    offset += len(names)

                assert offset == X.shape[1]

                category_scores = {}
                category_absolute = {}

                for category, (a, b) in boundaries.items():

                    block = contribution[:, a:b]

                    category_scores[category] = np.asarray(
                        block.sum(axis=1)
                    ).ravel()

                    category_absolute[category] = np.asarray(
                        abs(block).sum(axis=1)
                    ).ravel()

                # Set explicit rule features and dependent
                # interactions to their raw absent state.

                modified = X.tolil(copy=True)

                for category in ["knowledge", "interaction"]:

                    a, b = boundaries[category]

                    values = raw[
                        columns[category]
                    ].to_numpy()

                    scaler = StandardScaler().fit(
                        values[idx["train"]]
                    )

                    zero = scaler.transform(
                        np.zeros((1, b-a))
                    )[0]

                    modified[:, a:b] = np.tile(
                        zero, (X.shape[0], 1)
                    )

                counterfactual_scores = model.decision_function(
                    modified.tocsr()
                )

                counterfactual_pred = (
                    counterfactual_scores >= threshold
                ).astype(int)

                fidelity_rows.append({
                    "seed": seed,
                    "records": len(actual),
                    "prediction_agreement": 1.0,
                    "original_score_max_error": score_error,
                    "reconstruction_max_error":
                        float(errors.max()),
                    "counterfactual_prediction_changes":
                        int((pred != counterfactual_pred).sum())
                })

                labels = np.where(
                    actual == 1,
                    np.where(pred == 1, "TP", "FN"),
                    np.where(pred == 1, "FP", "TN")
                )

                for i in range(len(actual)):

                    total_abs = sum(
                        v[i]
                        for v in category_absolute.values()
                    )

                    explanation_rows.append({
                        "seed": seed,
                        "text_hash":
                            df.iloc[idx[s][i]].text_hash,
                        "group_id": groups[idx[s][i]],
                        "case_type": labels[i],
                        "actual": int(actual[i]),
                        "predicted": int(pred[i]),
                        "score": scores[i],
                        "threshold": threshold,
                        "intercept": intercept,
                        "reconstructed_score":
                            reconstructed[i],
                        "reconstruction_error": errors[i],
                        "counterfactual_score":
                            counterfactual_scores[i],
                        "counterfactual_prediction":
                            int(counterfactual_pred[i]),
                        **{
                            f"{k}_contribution": v[i]
                            for k, v in category_scores.items()
                        },
                        **{
                            f"{k}_absolute_share":
                                v[i] / total_abs
                                if total_abs else 0
                            for k, v in category_absolute.items()
                        }
                    })

                # Random, reproducible case selection.
                # Two distinct groups per outcome per seed.

                rng = np.random.default_rng(seed)

                for outcome in ["TP", "TN", "FP", "FN"]:

                    candidates = rng.permutation(
                        np.flatnonzero(labels == outcome)
                    )

                    selected_groups = set()

                    for i in candidates:

                        group = groups[idx[s][i]]

                        if group in selected_groups:
                            continue

                        selected_groups.add(group)

                        vector = contribution.getrow(i)

                        pairs = list(zip(
                            vector.indices,
                            vector.data
                        ))

                        positive = sorted(
                            [(j,v) for j,v in pairs if v > 0],
                            key=lambda t: t[1],
                            reverse=True
                        )[:10]

                        negative = sorted(
                            [(j,v) for j,v in pairs if v < 0],
                            key=lambda t: t[1]
                        )[:10]

                        evidence = engine.analyze(
                            texts[idx[s][i]]
                        )["evidence"]

                        case_rows.append({
                            "seed": seed,
                            "case_type": outcome,
                            "text_hash":
                                df.iloc[idx[s][i]].text_hash,
                            "group_id": group,
                            "text": texts[idx[s][i]],
                            "score": scores[i],
                            "threshold": threshold,
                            "counterfactual_score":
                                counterfactual_scores[i],
                            "counterfactual_prediction":
                                int(counterfactual_pred[i]),
                            "positive_features": json.dumps([
                                [feature_names[j], float(v)]
                                for j,v in positive
                            ]),
                            "negative_features": json.dumps([
                                [feature_names[j], float(v)]
                                for j,v in negative
                            ]),
                            "rule_evidence": json.dumps(
                                evidence, default=str
                            )
                        })

                        if len(selected_groups) == 2:
                            break

                model_dir = Path("models/E25")
                model_dir.mkdir(
                    parents=True, exist_ok=True
                )

                joblib.dump({
                    "classifier": model,
                    "vectorizer": vectorizer,
                    "threshold": threshold,
                    "components": parts,
                    "feature_names": feature_names,
                    "columns": columns,
                    "scalers": {
                        category: StandardScaler().fit(
                            raw[cols].to_numpy()[idx["train"]]
                        )
                        for category, cols in columns.items()
                    }
                }, model_dir / f"{seed}_A05_Complete.joblib")

                print(
                    "Explanation fidelity verified:",
                    seed,
                    flush=True
                )

'''

assert marker in code

code = code.replace(
    marker,
    addition + "\n" + marker,
    1
)

code += '''
explanations = pd.DataFrame(explanation_rows)
fidelity = pd.DataFrame(fidelity_rows)
cases = pd.DataFrame(case_rows)

assert len(explanations) == 12525

explanations.to_csv(
    OUT / "explanation_contributions.csv",
    index=False
)

fidelity.to_csv(
    OUT / "fidelity_audit.csv",
    index=False
)

cases.to_csv(
    OUT / "representative_cases.csv",
    index=False
)

summary = explanations.groupby("case_type")[[
    "lexical_absolute_share",
    "structural_absolute_share",
    "knowledge_absolute_share",
    "interaction_absolute_share"
]].mean() * 100

summary.to_csv(
    OUT / "contribution_summary.csv"
)

print("\\nFIDELITY AUDIT")
print(fidelity.to_string(index=False))

print("\\nFEATURE CONTRIBUTION SHARES (%)")
print(summary.round(4).to_string())

print("\\nREPRESENTATIVE CASES:", len(cases))

print("\\nE25A COMPLETE", flush=True)
'''

target = Path("experiments/E25_explanation_fidelity.py")

compile(code, str(target), "exec")

target.write_text(
    code, encoding="utf-8"
)

print("E25 script created successfully.")
