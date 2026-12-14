import pandas as pd
from pathlib import Path

# Locate SalesCast_AI/data/raw automatically
DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "raw"

FILES = [
    "train.csv",
    "test.csv",
    "stores.csv",
    "oil.csv",
    "holidays_events.csv",
    "transactions.csv",
]


def inspect_file(filename: str) -> pd.DataFrame:
    """Load a full CSV and print its shape, types, missing values, duplicates, and date range."""
    file_path = DATA_PATH / filename
    df = pd.read_csv(file_path)

    print("=" * 65)
    print(f"FILE: {filename}")
    print(f"SHAPE: {df.shape[0]:,} rows x {df.shape[1]} columns")
    print(f"DUPLICATE ROWS: {df.duplicated().sum():,}")

    # Show date range if the file has a 'date' column
    if "date" in df.columns:
        dates = pd.to_datetime(df["date"])
        print(f"DATE RANGE: {dates.min().date()} to {dates.max().date()} ({dates.nunique():,} unique dates)")

    # Build a clean column summary table (data type + missing count + missing %)
    summary = pd.DataFrame({
        "dtype": df.dtypes,
        "missing_count": df.isnull().sum(),
        "missing_pct": (df.isnull().mean() * 100).round(2),
        "unique_values": df.nunique(),
    })
    print("\nCOLUMN SUMMARY:")
    print(summary)

    return df


def inspect_target_details(train_df: pd.DataFrame) -> None:
    """Inspect our target variable ('sales') and key retail dimensions in train.csv."""
    print("\n" + "=" * 65)
    print("DEEP DIVE: train.csv (TARGET & RETAIL DIMENSIONS)")
    print("=" * 65)

    print(f"Total unique stores: {train_df['store_nbr'].nunique()}")
    print(f"Total unique product families: {train_df['family'].nunique()}")
    print("\nSample product families (first 10):")
    print(sorted(train_df["family"].unique())[:10])

    sales = train_df["sales"]
    zero_sales_pct = (sales == 0).mean() * 100
    negative_sales_count = (sales < 0).sum()

    print("\nSALES TARGET SUMMARY:")
    print(f"  Min sales:       {sales.min():,.2f}")
    print(f"  Median sales:    {sales.median():,.2f}")
    print(f"  Mean sales:      {sales.mean():,.2f}")
    print(f"  Max sales:       {sales.max():,.2f}")
    print(f"  Zero-sales rows: {(sales == 0).sum():,} ({zero_sales_pct:.2f}% of all rows)")
    print(f"  Negative rows:   {negative_sales_count:,}")


def main() -> None:
    print("Starting full dataset exploration (train.csv is large, this may take 5-10 seconds)...\n")
    datasets = {}

    for filename in FILES:
        datasets[filename] = inspect_file(filename)

    inspect_target_details(datasets["train.csv"])
    print("\nExploration complete!")


if __name__ == "__main__":
    main()