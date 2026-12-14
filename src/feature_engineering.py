import pandas as pd
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_PATH = BASE_DIR / "data" / "processed"

# Modeling window & chronological validation cutoff
MODEL_START_DATE = "2016-01-01"
VAL_START_DATE = "2017-07-16"  # Final 31 days (2017-07-16 to 2017-08-15)


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """Extract numeric calendar and payday signals from the date column."""
    df = df.copy()
    dt = df["date"].dt

    df["year"] = dt.year.astype("int16")
    df["month"] = dt.month.astype("int8")
    df["day"] = dt.day.astype("int8")
    df["day_of_week"] = dt.dayofweek.astype("int8")  # 0 = Monday, 6 = Sunday
    df["week_of_year"] = dt.isocalendar().week.astype("int8")
    df["is_weekend"] = (df["day_of_week"] >= 5).astype("int8")
    df["is_month_start"] = dt.is_month_start.astype("int8")
    df["is_month_end"] = dt.is_month_end.astype("int8")

    # Ecuador public-sector paydays: 15th and last day of each month
    df["is_payday"] = ((df["day"] == 15) | (df["is_month_end"] == 1)).astype("int8")

    return df


def add_lag_and_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create strictly past-looking lag and rolling sales features per (store, family).
    Uses sales_lag_1 for rolling calculations to guarantee ZERO data leakage.
    """
    df = df.sort_values(by=["store_nbr", "family", "date"]).reset_index(drop=True)
    grouped = df.groupby(["store_nbr", "family"], sort=False)

    # Past sales from 1, 7, 14, and 28 recorded days ago
    df["sales_lag_1"] = grouped["sales"].shift(1)
    df["sales_lag_7"] = grouped["sales"].shift(7)
    df["sales_lag_14"] = grouped["sales"].shift(14)
    df["sales_lag_28"] = grouped["sales"].shift(28)

    # Rolling statistics computed ONLY on sales_lag_1 (yesterday and earlier)
    lag1_grouped = df.groupby(["store_nbr", "family"], sort=False)["sales_lag_1"]

    df["rolling_mean_7"] = (
        lag1_grouped.rolling(window=7, min_periods=7).mean().droplevel([0, 1])
    )
    df["rolling_std_7"] = (
        lag1_grouped.rolling(window=7, min_periods=7).std().droplevel([0, 1])
    )
    df["rolling_mean_28"] = (
        lag1_grouped.rolling(window=28, min_periods=28).mean().droplevel([0, 1])
    )

    return df


def main() -> None:
    input_file = PROCESSED_PATH / "cleaned_sales_data.csv"

    print("1. Loading cleaned dataset (takes ~5-10 seconds)...")
    df = pd.read_csv(input_file, parse_dates=["date"])
    print(f"   Full cleaned rows: {len(df):,}")

    print(f"2. Filtering to modeling window (>= {MODEL_START_DATE})...")
    df = df[df["date"] >= MODEL_START_DATE].copy()
    print(f"   Modeling window rows: {len(df):,}")

    print("3. Creating calendar and payday features...")
    df = add_calendar_features(df)

    print("4. Creating leak-free lag and rolling features...")
    df = add_lag_and_rolling_features(df)

    # Drop the first 28 warm-up days per store-family where lag_28 / rolling_28 are NaN
    before_drop = len(df)
    df = df.dropna().reset_index(drop=True)
    dropped = before_drop - len(df)
    print(f"   Dropped {dropped:,} warm-up rows (first 28 days needed to compute lags)")

    print(f"5. Splitting chronologically at {VAL_START_DATE}...")
    train_df = df[df["date"] < VAL_START_DATE].copy()
    val_df = df[df["date"] >= VAL_START_DATE].copy()

    # Safety assertions: ZERO leakage & ZERO missing values
    assert train_df["date"].max() < val_df["date"].min(), "Data leakage! Dates overlap!"
    assert int(train_df.isnull().sum().sum()) == 0, "Missing values found in train_df!"
    assert int(val_df.isnull().sum().sum()) == 0, "Missing values found in val_df!"

    print("   PASS: Strict chronological split verified (zero date overlap)")
    print("   PASS: Zero missing values in both training and validation sets")

    train_out = PROCESSED_PATH / "train_features.csv"
    val_out = PROCESSED_PATH / "val_features.csv"

    print("6. Saving train_features.csv and val_features.csv (~10-20 seconds)...")
    train_df.to_csv(train_out, index=False)
    val_df.to_csv(val_out, index=False)

    print("\nFEATURE ENGINEERING SUMMARY:")
    print(f"  Total columns:  {df.shape[1]}")
    print(f"  Train set:      {len(train_df):,} rows ({train_df['date'].min().date()} to {train_df['date'].max().date()})")
    print(f"  Validation set: {len(val_df):,} rows ({val_df['date'].min().date()} to {val_df['date'].max().date()})")
    print(f"  Feature list:   {list(df.columns)}")
    print("\nSample validation rows (key features):")
    preview_cols = [
        "date", "store_nbr", "family", "sales",
        "sales_lag_1", "sales_lag_7", "rolling_mean_7", "is_weekend", "is_payday"
    ]
    print(val_df[preview_cols].head(5))
    print("\nPhase 3 complete!")


if __name__ == "__main__":
    main()