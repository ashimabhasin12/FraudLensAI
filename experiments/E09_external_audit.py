from pathlib import Path
import pandas as pd

files = list(
    Path("data/raw/financial_scams").rglob("*.csv")
)

if not files:
    raise FileNotFoundError("Financial scams CSV not found")

for path in files:

    df = pd.read_csv(path)

    print("\nFILE:", path)
    print("SHAPE:", df.shape)
    print("COLUMNS:", df.columns.tolist())

    print("\nCOLUMN DISTRIBUTIONS")

    for col in df.columns:

        if df[col].nunique() <= 30:

            print("\nCOLUMN:", col)
            print(df[col].value_counts(dropna=False))

    print("\nMISSING VALUES")
    print(df.isna().sum())

