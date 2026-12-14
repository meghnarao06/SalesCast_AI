import matplotlib
# Use non-interactive backend so charts save directly to PNG without popping up 6 windows
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
import seaborn as sns
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = BASE_DIR / "data" / "processed" / "cleaned_sales_data.csv"
CHART_DIR = BASE_DIR / "reports" / "eda_charts"

# Ocean Breeze Colour Palette (consistent with SalesCast AI UI)
OCEAN_PRIMARY = "#0B3D91"     # Rich royal/navy blue
OCEAN_SECONDARY = "#3BA7F2"   # Bright sky blue
OCEAN_TERTIARY = "#7FE7D6"    # Soft seafoam/aqua
OCEAN_BG = "#E8F6FF"          # Pale icy blue
OCEAN_CARD = "#FFFFFF"        # Clean white chart area
OCEAN_TEXT = "#1E293B"        # Dark slate for readable labels

# Apply clean global visual style
sns.set_style("whitegrid")
plt.rcParams.update({
    "figure.facecolor": OCEAN_BG,
    "axes.facecolor": OCEAN_CARD,
    "axes.edgecolor": "#CBD5E1",
    "axes.labelcolor": OCEAN_TEXT,
    "axes.titlecolor": OCEAN_PRIMARY,
    "xtick.color": OCEAN_TEXT,
    "ytick.color": OCEAN_TEXT,
    "font.size": 10,
})


def millions_formatter(x, _pos):
    """Format large axis numbers cleanly (e.g., 25,000,000 -> 25M)."""
    if x >= 1_000_000:
        return f"{x / 1_000_000:.1f}M"
    if x >= 1_000:
        return f"{x / 1_000:.0f}K"
    return f"{x:.0f}"


def plot_monthly_sales(df: pd.DataFrame) -> pd.Series:
    """Chart 1: Monthly total sales trend & seasonality (excluding partial Aug 2017)."""
    # Exclude Aug 2017 (only 15 days) so the chart doesn't show an artificial end-of-line drop
    full_months = df[df["date"] < "2017-08-01"]
    monthly = full_months.groupby(full_months["date"].dt.to_period("M"))["sales"].sum()
    monthly_dates = monthly.index.to_timestamp()

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(monthly_dates, monthly.values, color=OCEAN_PRIMARY, linewidth=2.5, marker="o", markersize=4)
    ax.fill_between(monthly_dates, monthly.values, color=OCEAN_TERTIARY, alpha=0.30)

    ax.set_title("Monthly Total Sales Trend (Jan 2013 – Jul 2017)", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Month")
    ax.set_ylabel("Total Sales (Units / Revenue Proxy)")
    ax.yaxis.set_major_formatter(mtick.FuncFormatter(millions_formatter))

    fig.tight_layout()
    fig.savefig(CHART_DIR / "01_monthly_sales_trend.png", dpi=150)
    plt.close(fig)
    return monthly


def plot_weekly_pattern(df: pd.DataFrame) -> pd.Series:
    """Chart 2: Average total company daily sales by day of week."""
    daily_totals = df.groupby("date", as_index=False)["sales"].sum()
    daily_totals["day_name"] = daily_totals["date"].dt.day_name()

    day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    weekday_avg = daily_totals.groupby("day_name")["sales"].mean().reindex(day_order)

    # Highlight weekends in primary navy, weekdays in bright sky blue
    colors = [OCEAN_PRIMARY if d in ("Saturday", "Sunday") else OCEAN_SECONDARY for d in day_order]

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(weekday_avg.index, weekday_avg.values, color=colors, edgecolor="none", width=0.6)

    for bar in bars:
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height,
            f"{height / 1_000:.0f}K",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
            color=OCEAN_TEXT,
        )

    ax.set_title("Average Daily Sales by Day of Week (Weekends Highlighted)", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Day of Week")
    ax.set_ylabel("Average Total Daily Sales")
    ax.yaxis.set_major_formatter(mtick.FuncFormatter(millions_formatter))

    fig.tight_layout()
    fig.savefig(CHART_DIR / "02_day_of_week_sales.png", dpi=150)
    plt.close(fig)
    return weekday_avg


def plot_category_performance(df: pd.DataFrame) -> pd.Series:
    """Chart 3: Top 10 and Bottom 10 product categories by total sales."""
    cat_sales = df.groupby("family")["sales"].sum().sort_values(ascending=False)
    top10 = cat_sales.head(10)[::-1]       # Reverse so highest sits on top of horizontal bar chart
    bottom10 = cat_sales.tail(10)[::-1]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

    ax1.barh(top10.index, top10.values, color=OCEAN_PRIMARY)
    ax1.set_title("Top 10 Product Categories", fontsize=13, fontweight="bold")
    ax1.set_xlabel("Total Sales")
    ax1.xaxis.set_major_formatter(mtick.FuncFormatter(millions_formatter))

    ax2.barh(bottom10.index, bottom10.values, color=OCEAN_SECONDARY)
    ax2.set_title("Bottom 10 Product Categories", fontsize=13, fontweight="bold")
    ax2.set_xlabel("Total Sales")
    ax2.xaxis.set_major_formatter(mtick.FuncFormatter(millions_formatter))

    fig.suptitle("Product Category Sales Performance (All Time)", fontsize=15, fontweight="bold", color=OCEAN_PRIMARY, y=1.02)
    fig.tight_layout()
    fig.savefig(CHART_DIR / "03_top_bottom_categories.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    return cat_sales


def plot_store_performance(df: pd.DataFrame):
    """Chart 4: Top 10 stores and average daily sales by Store Type (A–E)."""
    store_sales = df.groupby("store_nbr")["sales"].sum().sort_values(ascending=False)
    top10_stores = store_sales.head(10)[::-1]

    # Average daily total sales per store grouped by store_type
    store_daily = df.groupby(["store_type", "store_nbr", "date"], as_index=False)["sales"].sum()
    type_avg = store_daily.groupby("store_type")["sales"].mean().sort_values(ascending=False)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.barh([f"Store {s}" for s in top10_stores.index], top10_stores.values, color=OCEAN_PRIMARY)
    ax1.set_title("Top 10 Highest-Selling Stores", fontsize=13, fontweight="bold")
    ax1.set_xlabel("Total Historical Sales")
    ax1.xaxis.set_major_formatter(mtick.FuncFormatter(millions_formatter))

    bars = ax2.bar(type_avg.index, type_avg.values, color=OCEAN_SECONDARY, width=0.55)
    for bar in bars:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h, f"{h / 1_000:.1f}K", ha="center", va="bottom", fontweight="bold")
    ax2.set_title("Average Daily Sales per Store by Store Type", fontsize=13, fontweight="bold")
    ax2.set_xlabel("Store Type (A–E)")
    ax2.set_ylabel("Avg Daily Sales per Store")
    ax2.yaxis.set_major_formatter(mtick.FuncFormatter(millions_formatter))

    fig.tight_layout()
    fig.savefig(CHART_DIR / "04_store_performance.png", dpi=150)
    plt.close(fig)
    return store_sales, type_avg


def plot_promotion_impact(df: pd.DataFrame):
    """Chart 5: Compare average sales on promoted vs non-promoted product rows."""
    has_promo = df["onpromotion"] > 0
    promo_stats = df.groupby(has_promo)["sales"].mean()
    labels = ["No Promotion", "On Promotion"]
    values = [promo_stats[False], promo_stats[True]]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(labels, values, color=[OCEAN_SECONDARY, OCEAN_PRIMARY], width=0.45)

    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h, f"{h:,.1f}", ha="center", va="bottom", fontsize=11, fontweight="bold")

    ax.set_title("Impact of Promotions on Average Category Sales", fontsize=14, fontweight="bold", pad=12)
    ax.set_ylabel("Average Sales per Store-Category-Day")

    fig.tight_layout()
    fig.savefig(CHART_DIR / "05_promotion_impact.png", dpi=150)
    plt.close(fig)
    return promo_stats[False], promo_stats[True]


def plot_distribution_and_holidays(df: pd.DataFrame):
    """Chart 6: Log-scaled non-zero sales distribution + National Holiday vs Normal Day sales."""
    non_zero_sales = df.loc[df["sales"] > 0, "sales"]
    log_sales = np.log10(non_zero_sales)

    daily = df.groupby(["date", "is_national_holiday"], as_index=False)["sales"].sum()
    holiday_avg = daily.groupby("is_national_holiday")["sales"].mean()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Left panel: Sales distribution (log10 scale)
    ax1.hist(log_sales, bins=40, color=OCEAN_SECONDARY, edgecolor=OCEAN_PRIMARY, alpha=0.85)
    ax1.set_title("Distribution of Non-Zero Sales (Log10 Scale)", fontsize=13, fontweight="bold")
    ax1.set_xlabel("log10(Sales)  [e.g., 1 = 10, 2 = 100, 3 = 1,000]")
    ax1.set_ylabel("Frequency (Number of Records)")

    # Right panel: National Holidays vs Normal Days
    hol_labels = ["Normal Day", "National Holiday"]
    hol_vals = [holiday_avg[0], holiday_avg[1]]
    bars = ax2.bar(hol_labels, hol_vals, color=[OCEAN_SECONDARY, OCEAN_TERTIARY], edgecolor=OCEAN_PRIMARY, width=0.45)
    for bar in bars:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h, f"{h / 1_000:.0f}K", ha="center", va="bottom", fontweight="bold")
    ax2.set_title("Average Daily Company Sales: Normal vs National Holiday", fontsize=13, fontweight="bold")
    ax2.set_ylabel("Average Total Daily Sales")
    ax2.yaxis.set_major_formatter(mtick.FuncFormatter(millions_formatter))

    fig.tight_layout()
    fig.savefig(CHART_DIR / "06_sales_distribution_and_holidays.png", dpi=150)
    plt.close(fig)
    return holiday_avg[0], holiday_avg[1]


def main() -> None:
    CHART_DIR.mkdir(parents=True, exist_ok=True)

    print("1. Loading cleaned dataset for EDA (takes ~5-10 seconds)...")
    df = pd.read_csv(DATA_FILE, parse_dates=["date"])
    print(f"   Loaded {len(df):,} rows ({df['date'].min().date()} to {df['date'].max().date()})")

    print("2. Generating Ocean Breeze EDA charts...")
    monthly = plot_monthly_sales(df)
    weekday_avg = plot_weekly_pattern(df)
    cat_sales = plot_category_performance(df)
    store_sales, type_avg = plot_store_performance(df)
    no_promo_avg, promo_avg = plot_promotion_impact(df)
    normal_day_avg, nat_hol_avg = plot_distribution_and_holidays(df)

    # Print key numerical business findings
    total_sales = df["sales"].sum()
    promo_lift_pct = ((promo_avg - no_promo_avg) / no_promo_avg) * 100
    holiday_diff_pct = ((nat_hol_avg - normal_day_avg) / normal_day_avg) * 100

    print("\n" + "=" * 65)
    print("PHASE 4 — KEY BUSINESS INSIGHTS SUMMARY")
    print("=" * 65)
    print(f"Total Historical Sales:       {total_sales:,.2f}")
    print(f"Peak Month (Full Months):     {monthly.idxmax()} ({monthly.max():,.0f})")
    print(f"Lowest Month (Full Months):   {monthly.idxmin()} ({monthly.min():,.0f})")
    print(f"Busiest Day of Week:          {weekday_avg.idxmax()} (Avg: {weekday_avg.max():,.0f}/day)")
    print(f"Quietest Day of Week:         {weekday_avg.idxmin()} (Avg: {weekday_avg.min():,.0f}/day)")
    print(f"Top 3 Product Categories:     {list(cat_sales.head(3).index)}")
    print(f"Bottom 3 Product Categories:  {list(cat_sales.tail(3).index)}")
    print(f"Top 3 Stores:                 {[f'Store {s}' for s in store_sales.head(3).index]}")
    print(f"Store Type Ranking (Avg/Day): { {k: round(v, 0) for k, v in type_avg.items()} }")
    print(f"Promotion Impact:             No Promo = {no_promo_avg:,.2f} | Promo = {promo_avg:,.2f} (+{promo_lift_pct:,.1f}%)")
    print(f"National Holiday Impact:      Normal = {normal_day_avg:,.0f}/day | Holiday = {nat_hol_avg:,.0f}/day ({holiday_diff_pct:+.1f}%)")
    print("=" * 65)

    saved_files = sorted(CHART_DIR.glob("*.png"))
    print(f"\nSaved {len(saved_files)} charts to: {CHART_DIR}")
    for f in saved_files:
        print(f"  - {f.name}")
    print("\nPhase 4 script complete!")


if __name__ == "__main__":
    main()