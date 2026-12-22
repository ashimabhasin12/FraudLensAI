from pathlib import Path
import sys
import json

import joblib
import pandas as pd
import streamlit as st
from scipy.sparse import csr_matrix, hstack

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.knowledge_engine import FraudKnowledgeEngine
from src.knowledge_engine_v2 import FraudKnowledgeEngineV2

st.set_page_config(
    page_title="FraudLensAI",
    page_icon="🛡️",
    layout="wide"
)

MODELS = {
    "Lexical + Knowledge V1": (
        "E11D", "G07_Lexical_Knowledge_V1"
    ),
    "SVM + Knowledge V2": (
        "E11F", "G11_SVM_Knowledge_V2"
    ),
    "Full Hybrid V2": (
        "E11D", "G10_Hybrid_V2"
    )
}

FIELDS = [
    "title", "location", "department",
    "salary_range", "company_profile",
    "description", "requirements", "benefits",
    "employment_type", "required_experience",
    "required_education", "industry", "function"
]

@st.cache_resource
def load_model(name):
    folder, filename = MODELS[name]
    return joblib.load(
        ROOT / "models" / folder / f"{filename}.joblib"
    )

@st.cache_resource
def load_encoder(name):
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(name, device="cpu")

@st.cache_resource
def load_engines():
    return {
        "knowledge_v1": FraudKnowledgeEngine(),
        "knowledge_v2": FraudKnowledgeEngineV2()
    }

@st.cache_data
def load_sources():
    return pd.read_csv(
        ROOT / "knowledge_base" / "source_registry.csv"
    )

@st.cache_data
def load_provenance():
    return pd.read_csv(
        ROOT / "knowledge_base" / "rule_provenance.csv"
    )

def serialize_record(record):
    parts = []

    for field in FIELDS:
        value = record.get(field, "")

        if pd.notna(value) and str(value).strip():
            parts.append(
                f"{field}: {str(value).strip()}"
            )

    return " ".join(parts)

def analyze(text, model_name):

    bundle = load_model(model_name)
    engines = load_engines()

    matrices = []
    feature_names = []

    for component in bundle["components"]:

        if component == "lexical":

            matrix = bundle["vectorizer"].transform([text])

            names = [
                f"Lexical: {x}"
                for x in bundle["vectorizer"]
                .get_feature_names_out()
            ]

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

            names = [
                f"Semantic dimension {i}"
                for i in range(matrix.shape[1])
            ]

        else:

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

            names = [
                f"{component}: {x}"
                for x in frame.columns
            ]

        matrices.append(matrix)
        feature_names.extend(names)

    X = hstack(matrices).tocsr()

    classifier = bundle["classifier"]

    if hasattr(classifier, "predict_proba"):
        score = float(
            classifier.predict_proba(X)[0, 1]
        )
        score_type = "Uncalibrated model probability"
    else:
        score = float(
            classifier.decision_function(X)[0]
        )
        score_type = "SVM decision score"

    threshold = float(bundle["threshold"])
    prediction = int(score >= threshold)

    coefficients = classifier.coef_.ravel()

    contributions = (
        X.toarray().ravel() * coefficients
    )

    explanation = pd.DataFrame({
        "feature": feature_names,
        "contribution": contributions
    })

    positive = explanation[
        explanation["contribution"] > 0
    ].nlargest(10, "contribution")

    negative = explanation[
        explanation["contribution"] < 0
    ].nsmallest(10, "contribution")

    evidence = engines["knowledge_v2"].analyze(text)

    return {
        "prediction": prediction,
        "score": score,
        "score_type": score_type,
        "threshold": threshold,
        "evidence": evidence["evidence"],
        "matched_rules": evidence["matched_rules"],
        "positive": positive,
        "negative": negative
    }

st.title("🛡️ FraudLensAI")

st.caption(
    "Knowledge-grounded explainable employment fraud detection"
)

st.warning(
    "Research prototype. Predictions are screening signals, "
    "not proof that an employer or advertisement is fraudulent "
    "or legitimate. Independent deployment validation is pending."
)

with st.sidebar:

    st.header("Analysis settings")

    model_name = st.selectbox(
        "Classification model",
        list(MODELS)
    )

    st.divider()

    st.subheader("Research overview")

    st.metric("Original dataset", "17,880")
    st.metric("Knowledge rules", "18")
    st.metric("Detection patterns", "68")

    st.caption(
        "Models use fixed experimental thresholds."
    )

single, batch, research = st.tabs([
    "Advertisement analysis",
    "Batch analysis",
    "Research and methodology"
])

with single:

    st.subheader("Analyze an employment advertisement")

    with st.form("advertisement_form"):

        left, right = st.columns(2)

        with left:

            title = st.text_input("Job title")
            location = st.text_input("Location")
            salary = st.text_input("Salary range")

        with right:

            employment = st.text_input("Employment type")
            industry = st.text_input("Industry")
            company = st.text_area("Company profile")

        description = st.text_area(
            "Job description",
            height=200
        )

        requirements = st.text_area(
            "Job requirements",
            height=100
        )

        benefits = st.text_area(
            "Benefits",
            height=80
        )

        submitted = st.form_submit_button(
            "Analyze advertisement",
            type="primary",
            use_container_width=True
        )

    if submitted:

        if not description.strip():

            st.error("Please enter a job description.")

        else:

            record = {
                "title": title,
                "location": location,
                "salary_range": salary,
                "employment_type": employment,
                "industry": industry,
                "company_profile": company,
                "description": description,
                "requirements": requirements,
                "benefits": benefits
            }

            text = serialize_record(record)

            with st.spinner("Analyzing advertisement..."):
                result = analyze(text, model_name)

            st.session_state["analysis"] = {
                "model": model_name,
                "result": result
            }

    if "analysis" in st.session_state:

        saved = st.session_state["analysis"]
        result = saved["result"]

        st.divider()
        st.header("Analysis results")
        st.caption(f"Model used: {saved['model']}")

        if result["prediction"]:

            st.error(
                "Elevated fraud concern: further verification recommended."
            )

        else:

            st.info(
                "Below model alert threshold. "
                "This does not establish legitimacy."
            )

        a, b, c = st.columns(3)

        a.metric(
            result["score_type"],
            f"{result['score']:.4f}"
        )

        b.metric(
            "Classification threshold",
            f"{result['threshold']:.4f}"
        )

        c.metric(
            "Knowledge indicators",
            result["matched_rules"]
        )

        st.subheader("Knowledge-based warning indicators")

        provenance = load_provenance()
        sources = load_sources()

        if not result["evidence"]:

            st.info(
                "No configured warning patterns were matched. "
                "Fraud may still be present."
            )

        for evidence in result["evidence"]:

            rule_id = evidence["rule_id"]

            with st.expander(
                f"{rule_id} - {evidence['category']}",
                expanded=True
            ):

                st.write(
                    "Matched phrases:",
                    ", ".join(evidence["matched_phrases"])
                )

                matches = provenance[
                    provenance["rule_ids"].apply(
                        lambda x: rule_id in x.split(";")
                    )
                ]

                for _, row in matches.iterrows():

                    st.write(
                        "Evidence classification:",
                        row["evidence_status"]
                    )

                    st.write(
                        "Interpretation:",
                        row["interpretation"]
                    )

                    st.write(
                        "Possible legitimate explanation:",
                        row["false_positive_conditions"]
                    )

                    for source_id in row["source_ids"].split(";"):

                        source = sources[
                            sources["source_id"] == source_id
                        ].iloc[0]

                        st.markdown(
                            f"[{source['organization']} - "
                            f"{source['title']}]({source['url']})"
                        )

        st.subheader("Model explanation")

        st.caption(
            "Signed feature contributions to the model decision. "
            "Positive contributions increase the decision margin; "
            "negative contributions decrease it. "
            "These are not causal explanations."
        )

        left, right = st.columns(2)

        with left:

            st.markdown("**Fraud-supporting features**")

            st.dataframe(
                result["positive"],
                hide_index=True,
                use_container_width=True
            )

        with right:

            st.markdown("**Legitimacy-supporting features**")

            st.dataframe(
                result["negative"],
                hide_index=True,
                use_container_width=True
            )

        st.subheader("Recommended verification steps")

        st.markdown("""
- Verify the employer through its official website.
- Confirm the vacancy through an official recruitment channel.
- Avoid sending money to obtain employment.
- Do not share banking credentials or passwords.
- Independently verify unusual payment or reshipping requests.
- Report suspected fraud to the relevant authorities.
""")

        report = {
            "model": saved["model"],
            "prediction": result["prediction"],
            "score": result["score"],
            "score_type": result["score_type"],
            "threshold": result["threshold"],
            "knowledge_indicators": result["evidence"],
            "positive_contributions":
                result["positive"].to_dict("records"),
            "negative_contributions":
                result["negative"].to_dict("records"),
            "disclaimer":
                "Research screening result; not proof of fraud."
        }

        st.download_button(
            "Download analysis report",
            json.dumps(report, indent=4),
            file_name="fraudlens_report.json",
            mime="application/json"
        )

with batch:

    st.subheader("Batch advertisement screening")

    st.write(
        "Upload a CSV containing a description column. "
        "Other supported employment fields are optional."
    )

    template = pd.DataFrame(columns=FIELDS)

    st.download_button(
        "Download CSV template",
        template.to_csv(index=False),
        file_name="fraudlens_template.csv",
        mime="text/csv"
    )

    uploaded = st.file_uploader(
        "Upload advertisements",
        type=["csv"]
    )

    if uploaded:

        data = pd.read_csv(uploaded)

        if "description" not in data.columns:

            st.error("A description column is required.")

        else:

            st.dataframe(data.head(10))

            st.write("Total advertisements:", len(data))

            if st.button("Run batch analysis"):

                records = []
                progress = st.progress(0)

                for i, (_, row) in enumerate(data.iterrows()):

                    text = serialize_record(row.to_dict())

                    if not text.strip():

                        records.append({
                            "record_id": i + 1,
                            "prediction": "Not evaluated"
                        })

                    else:

                        result = analyze(text, model_name)

                        records.append({
                            "record_id": i + 1,
                            "title": row.get("title", ""),
                            "model": model_name,
                            "prediction":
                                "Elevated concern"
                                if result["prediction"]
                                else "Below threshold",
                            "score": result["score"],
                            "threshold": result["threshold"],
                            "knowledge_indicators":
                                result["matched_rules"]
                        })

                    progress.progress(
                        (i + 1) / len(data)
                    )

                output = pd.DataFrame(records)

                st.session_state["batch_output"] = output

    if "batch_output" in st.session_state:

        output = st.session_state["batch_output"]

        st.dataframe(output)

        st.download_button(
            "Download batch results",
            output.to_csv(index=False),
            file_name="fraudlens_batch_results.csv",
            mime="text/csv"
        )

with research:

    st.subheader("Research framework")

    st.markdown("""
FraudLensAI combines lexical machine learning,
semantic embeddings and explicit fraud-related knowledge.

The experimental framework includes:

- Classical machine learning baselines
- Knowledge-based classification
- Semantic representation learning
- Hybrid architectures and ablation studies
- Grouped dataset splitting
- Group-aware statistical analysis
- Feature-level explainability
- External cross-domain evaluation
- Computational performance benchmarking
- Knowledge provenance documentation
""")

    path = ROOT / "results/E11D/grouped_model_results.csv"

    if path.exists():

        results = pd.read_csv(path)

        results = results[
            results["split"] == "test"
        ].copy()

        corrected_path = (
            ROOT / "results/E11F/grouped_model_results.csv"
        )

        if corrected_path.exists():

            corrected = pd.read_csv(corrected_path)

            corrected = corrected[
                corrected["split"] == "test"
            ]

            results = results[
                ~results["model"].isin(corrected["model"])
            ]

            results = pd.concat(
                [results, corrected],
                ignore_index=True
            )

        st.subheader("Grouped test performance")

        st.dataframe(
            results[[
                "model", "precision", "recall",
                "f1", "mcc"
            ]].sort_values("f1", ascending=False),
            hide_index=True,
            use_container_width=True
        )

    st.subheader("Knowledge source registry")

    st.dataframe(
        load_sources(),
        hide_index=True,
        use_container_width=True
    )

    st.warning(
        "Independent employment benchmark collection, "
        "expert rule validation and deployment validation "
        "remain pending."
    )
