from pathlib import Path
from datetime import date
import hashlib
import pandas as pd
import streamlit as st

PATH = Path("data/raw/real_world/benchmark.csv")

st.set_page_config(
    page_title="FraudLens-Real",
    layout="wide"
)

st.title("FraudLens-Real")
st.subheader("Real-world benchmark collection")

df = pd.read_csv(PATH)

a, b, c = st.columns(3)

a.metric("Total records", len(df))
b.metric("Fraudulent", int((df["label"] == 1).sum()))
c.metric("Legitimate", int((df["label"] == 0).sum()))

with st.form("benchmark_form", clear_on_submit=True):

    text = st.text_area(
        "Original advertisement or recruitment message",
        height=200
    )

    source = st.selectbox(
        "Source",
        [
            "BBB Scam Tracker",
            "Canadian Anti-Fraud Centre",
            "FTC",
            "Canada Job Bank",
            "USAJobs",
            "Official employer website",
            "Other"
        ]
    )

    url = st.text_input("Original source URL")

    published = st.text_input(
        "Publication date (YYYY-MM-DD, if known)"
    )

    label = st.radio(
        "Classification",
        ["Fraudulent", "Legitimate", "Uncertain"],
        index=None
    )

    evidence = st.text_area(
        "Evidence supporting the classification"
    )

    status = st.selectbox(
        "Verification status",
        [
            "Unverified",
            "Source-reported",
            "Independently verified"
        ]
    )

    message_type = st.selectbox(
        "Message type",
        [
            "Job advertisement",
            "Recruitment message",
            "Scam incident narrative"
        ]
    )

    language = st.selectbox(
        "Language",
        ["English", "Bengali", "Mixed", "Other"]
    )

    reviewer = st.text_input("Reviewer")

    submitted = st.form_submit_button(
        "Save record",
        type="primary"
    )

if submitted:

    if not all([
        text.strip(),
        url.strip(),
        evidence.strip(),
        reviewer.strip(),
        label
    ]):

        st.error("Complete all required fields.")

    elif not url.startswith(("https://", "http://")):

        st.error("Enter a valid source URL.")

    else:

        record_id = hashlib.sha256(
            " ".join(text.lower().split()).encode("utf-8")
        ).hexdigest()

        if record_id in set(df["record_id"]):

            st.warning("Duplicate record detected.")

        else:

            record = {
                "record_id": record_id,
                "text": text,
                "label": {
                    "Fraudulent": 1,
                    "Legitimate": 0,
                    "Uncertain": -1
                }[label],
                "source_name": source,
                "source_url": url,
                "collection_date": str(date.today()),
                "publication_date": published,
                "verification_evidence": evidence,
                "verification_status": status,
                "message_type": message_type,
                "language": language,
                "reviewer": reviewer
            }

            df = pd.concat(
                [df, pd.DataFrame([record])],
                ignore_index=True
            )

            df.to_csv(PATH, index=False)

            st.success("Record saved.")
            st.rerun()

st.subheader("Collection summary")

if not df.empty:

    st.dataframe(
        df.drop(columns=["text"]),
        use_container_width=True
    )

