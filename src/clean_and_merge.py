import pandas as pd
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
RAW_PATH = BASE_DIR / "data" / "raw"
PROCESSED_PATH = BASE_DIR / "data" / "processed"


def clean_oil_data(oil_df: pd.DataFrame) -> pd.DataFrame:
    """
    Create a continuous daily calendar for oil prices and fill missing values
    WITHOUT leaking future prices into the past.
    """
    oil = oil_df.copy()
    oil["date"] = pd.to_datetime(oil["date"])
    oil = oil.rename(columns={"dcoilwtico": "oil_price"})

    # Build a complete calendar covering every single day (including weekends)
    full_dates = pd.date_range(start="2013-01-01", end="2017-08-31", freq="D")

    # Reindex adds missing weekend dates as NaN rows
    oil = (
        oil.set_index("date")
        .reindex(full_dates)
        .rename_axis("date")
        .reset_index()
    )

    # Forward-fill carries Friday's known price into Saturday & Sunday (no future leakage).
    # Backward-fill is used ONLY as a fallback for the very first row (2013-01-01).
    oil["oil_price"] = oil["oil_price"].ffill().bfill()

    return oil


def prepare_holiday_tables(holidays_df: pd.DataFrame):
    """
    Filter for actual active holidays/events and split by scope
    (National, Regional, Local) with deduplicated keys so merges never duplicate sales rows.
    """
    holidays = holidays_df.copy()
    holidays["date"] = pd.to_datetime(holidays["date"])

    # Ignore holidays that were transferred to another date, and ignore make-up Work Days
    active = holidays[(~holidays["transferred"]) & (holidays["type"] != "Work Day")]

    national = (
        active[active["locale"] == "National"][["date"]]
        .drop_duplicates()
        .assign(is_national_holiday=1)
    )

    regional = (
        active[active["locale"] == "Regional"][["date", "locale_name"]]
        .drop_duplicates()
        .rename(columns={"locale_name": "state"})
        .assign(is_regional_holiday=1)
    )

    local = (
        active[active["locale"] == "Local"][["date", "locale_name"]]
        .drop_duplicates()
        .rename(columns={"locale_name": "city"})
        .assign(is_local_holiday=1)
    )

    return national, regional, local


def main() -> None:
    PROCESSED_PATH.mkdir(parents=True, exist_ok=True)

    print("1. Loading raw datasets...")
    train = pd.read_csv(RAW_PATH / "train.csv")
    stores = pd.read_csv(RAW_PATH / "stores.csv")
    oil_raw = pd.read_csv(RAW_PATH / "oil.csv")
    holidays_raw = pd.read_csv(RAW_PATH / "holidays_events.csv")

    original_row_count = len(train)
    print(f"   Loaded train.csv: {original_row_count:,} rows")

    print("2. Converting dates and cleaning helper tables...")
    train["date"] = pd.to_datetime(train["date"])
    stores = stores.rename(columns={"type": "store_type"})
    oil_clean = clean_oil_data(oil_raw)
    national_hol, regional_hol, local_hol = prepare_holiday_tables(holidays_raw)

    print("3. Merging stores, oil prices, and holidays into sales data...")
    # validate="m:1" guarantees a strict many-to-one merge (catches accidental duplicates!)
    df = train.merge(stores, on="store_nbr", how="left", validate="m:1")
    df = df.merge(oil_clean, on="date", how="left", validate="m:1")
    df = df.merge(national_hol, on="date", how="left", validate="m:1")
    df = df.merge(regional_hol, on=["date", "state"], how="left", validate="m:1")
    df = df.merge(local_hol, on=["date", "city"], how="left", validate="m:1")

    # Replace NaN holiday flags (non-holidays) with 0
    for col in ["is_national_holiday", "is_regional_holiday", "is_local_holiday"]:
        df[col] = df[col].fillna(0).astype("int8")

    # Combine all three scopes into one master holiday indicator for that store & date
    df["is_holiday"] = (
        (df["is_national_holiday"] == 1)
        | (df["is_regional_holiday"] == 1)
        | (df["is_local_holiday"] == 1)
    ).astype("int8")

    # Drop the regional/local helper columns to keep the dataset tidy
    df = df.drop(columns=["is_regional_holiday", "is_local_holiday"])

    # Sort chronologically within each store and product family
    df = df.sort_values(by=["store_nbr", "family", "date"]).reset_index(drop=True)

    print("4. Running data integrity checks...")
    assert len(df) == original_row_count, (
        f"Row count mismatch! Expected {original_row_count:,}, got {len(df):,}"
    )
    total_missing = int(df.isnull().sum().sum())
    assert total_missing == 0, f"Found {total_missing:,} unexpected missing values!"

    print(f"   PASS: Row count preserved ({len(df):,} rows)")
    print(f"   PASS: Missing values across all columns = {total_missing}")

    output_file = PROCESSED_PATH / "cleaned_sales_data.csv"
    print(f"5. Saving cleaned dataset to {output_file} (3M rows — takes ~15-30 seconds)...")
    df.to_csv(output_file, index=False)

    print("\nCLEANED DATASET SUMMARY:")
    print(f"  Shape:      {df.shape[0]:,} rows x {df.shape[1]} columns")
    print(f"  Columns:    {list(df.columns)}")
    print(f"  Date range: {df['date'].min().date()} to {df['date'].max().date()}")
    print(f"  Holiday rows flagged: {df['is_holiday'].sum():,} ({df['is_holiday'].mean() * 100:.2f}%)")
    print("\nSample rows:")
    print(df.head(5))
    print("\nPhase 3 Step 1 complete!")


if __name__ == "__main__":
    main()