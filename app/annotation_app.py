from pathlib import Path
import hashlib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="FraudLensAI Annotation",
    layout="wide"
)

SOURCE = Path("data/processed/external_screened.csv")
OUTPUT = Path("data/processed/employment_annotations.csv")

df = pd.read_csv(SOURCE)

df["message_id"] = df["message"].astype(str).apply(
    lambda text: hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()
)

df = df.drop_duplicates("message_id").reset_index(drop=True)

if OUTPUT.exists():

    annotations = pd.read_csv(OUTPUT).fillna("")

else:

    annotations = pd.DataFrame(columns=[
        "message_id",
        "employment_relevance",
        "language",
        "message_type",
        "annotation_notes"
    ])

st.title("FraudLensAI")
st.subheader("Employment Message Annotation")

reviewed = set(annotations["message_id"])

remaining = df[
    ~df["message_id"].isin(reviewed)
]

completed = int(df["message_id"].isin(reviewed).sum())

st.metric(
    "Reviewed messages",
    f"{completed}/{len(df)}"
)

st.progress(completed / max(len(df), 1))

if remaining.empty:

    st.success("All messages have been reviewed.")

    st.stop()

row = remaining.iloc[0]

st.markdown("### Message")

st.text_area(
    "Original message",
    value=str(row["message"]),
    height=200,
    disabled=True
)

relevance = st.radio(
    "Is this message related to employment?",
    [
        "Employment-related",
        "Not employment-related",
        "Uncertain"
    ],
    index=None
)

language = st.radio(
    "Language",
    [
        "English",
        "Bengali",
        "Mixed",
        "Other",
        "Uncertain"
    ],
    index=None
)

message_type = st.selectbox(
    "Message type",
    [
        "Job advertisement",
        "Recruitment communication",
        "Employment-related conversation",
        "Financial communication",
        "Other",
        "Uncertain"
    ],
    index=None
)

notes = st.text_area(
    "Annotation notes (optional)"
)

if st.button(
    "Save and continue",
    type="primary",
    disabled=(
        relevance is None
        or language is None
        or message_type is None
    )
):

    record = pd.DataFrame([{
        "message_id": row["message_id"],
        "employment_relevance": relevance,
        "language": language,
        "message_type": message_type,
        "annotation_notes": notes
    }])

    annotations = pd.concat(
        [annotations, record],
        ignore_index=True
    )

    annotations.to_csv(
        OUTPUT,
        index=False
    )

    st.rerun()

