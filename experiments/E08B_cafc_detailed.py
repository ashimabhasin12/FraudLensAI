from pathlib import Path
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import json

OUTPUT = Path("results/E08B")
FIGURES = Path("figures/E08B")

OUTPUT.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(
    "data/raw/cafc/cafc_reports.csv",
    low_memory=False
)

df.columns = df.columns.str.strip()

category = "Fraud and Cybercrime Thematic Categories"

jobs = df[
    df[category].astype(str).str.strip().eq("Job")
].copy()

print("Job fraud records:", len(jobs))

date_col = "Date Received / Date reçue"

jobs["parsed_date"] = pd.to_datetime(
    jobs[date_col],
    format="mixed",
    errors="coerce"
)

jobs["year"] = jobs["parsed_date"].dt.year

loss_col = "Dollar Loss /pertes financières"

jobs["loss_numeric"] = pd.to_numeric(
    jobs[loss_col].astype(str)
    .str.replace(r"[$,]", "", regex=True)
    .str.strip(),
    errors="coerce"
)

summary = {
    "total_dataset_records": len(df),
    "job_fraud_records": len(jobs),
    "job_fraud_percentage": round(
        len(jobs) / len(df) * 100, 4
    ),
    "unparsed_dates": int(
        jobs["parsed_date"].isna().sum()
    ),
    "missing_or_unparsed_losses": int(
        jobs["loss_numeric"].isna().sum()
    ),
    "total_reported_loss": float(
        jobs["loss_numeric"].sum()
    ),
    "records_with_positive_loss": int(
        (jobs["loss_numeric"] > 0).sum()
    ),
    "earliest_parsed_date": str(
        jobs["parsed_date"].min()
    ),
    "latest_parsed_date": str(
        jobs["parsed_date"].max()
    )
}

annual = jobs.groupby("year").agg(
    records=("year", "size"),
    reported_loss=("loss_numeric", "sum")
)

annual.to_csv(
    OUTPUT / "annual_job_fraud.csv"
)

print("\nANNUAL STATISTICS")
print(annual)

def save_chart(series, title, filename, ylabel):

    if series.empty:
        return

    series.plot(
        kind="bar",
        figsize=(12, 6)
    )

    plt.title(title)
    plt.ylabel(ylabel)
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()

    plt.savefig(
        FIGURES / filename,
        dpi=300
    )

    plt.close()

save_chart(
    annual["records"],
    "Annual Job Fraud Reports",
    "annual_job_fraud.png",
    "Number of records"
)

save_chart(
    annual["reported_loss"],
    "Annual Reported Job Fraud Losses",
    "annual_financial_losses.png",
    "Reported dollar loss"
)

dimensions = {
    "Solicitation Method": "solicitation_methods",
    "Country": "countries",
    "Province/State": "provinces_states",
    "Complaint Type": "complaint_types",
    "Victim Age Range / Tranche d'âge des victimes":
        "victim_age_ranges"
}

for col, filename in dimensions.items():

    if col not in jobs.columns:
        print("Missing column:", col)
        continue

    counts = jobs[col].fillna("Unknown").value_counts()

    counts.to_csv(
        OUTPUT / f"{filename}.csv"
    )

    print("\n", col)
    print(counts.head(15))

    save_chart(
        counts.head(15),
        f"Job Fraud: {col}",
        f"{filename}.png",
        "Number of records"
    )

with open(
    OUTPUT / "detailed_cafc_summary.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(summary, f, indent=4)

print("\nFINAL CAFC STATISTICS")
print(json.dumps(summary, indent=4))

print("\nDetailed E08B analysis completed.")

