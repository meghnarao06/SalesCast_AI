import json
from pathlib import Path
from typing import Any, Dict

import pandas as pd
import plotly.graph_objects as go

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_PATH = BASE_DIR / "data" / "processed"
MODELS_PATH = BASE_DIR / "models"

CLEANED_DATA_FILE = PROCESSED_PATH / "cleaned_sales_data.csv"
MODEL_COMPARISON_FILE = MODELS_PATH / "model_comparison.json"
CACHE_FILE = PROCESSED_PATH / "dashboard_cache.json"

# Central Currency Configuration (Indian Rupee - INR)
CURRENCY_SYMBOL = "₹"

# Ocean Breeze Colour Palette
OCEAN_PRIMARY = "#0B3D91"
OCEAN_SECONDARY = "#3BA7F2"
OCEAN_TERTIARY = "#7FE7D6"
OCEAN_TEXT = "#1E293B"
OCEAN_GRID = "#E2EEF8"


def format_indian_currency(value: float, include_symbol: bool = True) -> str:
    """
    Format numbers using the Indian Numbering System (Crores, Lakhs, Thousands).
    Examples:
        1,073,644,952 -> ₹107.36 Cr
          637,556.38  -> ₹6.38 L
           23,294.00  -> ₹23.3K
    """
    prefix = CURRENCY_SYMBOL if include_symbol else ""
    sign = "-" if value < 0 else ""
    abs_val = abs(value)

    if abs_val >= 10_000_000:       # 1 Crore = 1,00,00,000
        return f"{sign}{prefix}{abs_val / 10_000_000:.2f} Cr"
    if abs_val >= 100_000:          # 1 Lakh = 1,00,000
        return f"{sign}{prefix}{abs_val / 100_000:.2f} L"
    if abs_val >= 1_000:
        return f"{sign}{prefix}{abs_val / 1_000:.1f}K"
    return f"{sign}{prefix}{abs_val:,.0f}"


def build_dashboard_cache() -> Dict[str, Any]:
    """
    Aggregate the full 3M-row cleaned dataset and model metrics once,
    then save a lightweight JSON summary formatted in INR (Crores/Lakhs).
    """
    print("Rebuilding dashboard analytics cache in INR (₹) format (~5-10 seconds)...")
    df = pd.read_csv(CLEANED_DATA_FILE, parse_dates=["date"])

    total_sales = float(df["sales"].sum())
    total_records = int(len(df))
    unique_dates = int(df["date"].nunique())
    avg_daily_sales = total_sales / unique_dates
    num_stores = int(df["store_nbr"].nunique())
    num_cities = int(df["city"].nunique())
    num_states = int(df["state"].nunique())
    num_families = int(df["family"].nunique())

    # Product category totals
    cat_totals = df.groupby("family")["sales"].sum().sort_values(ascending=False)
    best_category = str(cat_totals.index[0])
    best_category_sales = float(cat_totals.iloc[0])
    best_category_share = round((best_category_sales / total_sales) * 100, 1)

    # Fair Year-over-Year growth: Jan 1 – Aug 15, 2017 vs Jan 1 – Aug 15, 2016
    sales_2017_ytd = float(
        df[(df["date"] >= "2017-01-01") & (df["date"] <= "2017-08-15")]["sales"].sum()
    )
    sales_2016_ytd = float(
        df[(df["date"] >= "2016-01-01") & (df["date"] <= "2016-08-15")]["sales"].sum()
    )
    yoy_growth_pct = round(((sales_2017_ytd - sales_2016_ytd) / sales_2016_ytd) * 100, 1)

    # Monthly trend (exclude partial Aug 2017 so the trend line stays honest)
    full_months = df[df["date"] < "2017-08-01"]
    monthly = full_months.groupby(full_months["date"].dt.to_period("M"))["sales"].sum()
    monthly_labels = [str(p) for p in monthly.index]
    monthly_values = [round(float(v), 2) for v in monthly.values]

    # Top 8 product categories
    top8_cats = cat_totals.head(8)

    # Average total daily company sales by day of week
    daily_totals = df.groupby("date", as_index=False)["sales"].sum()
    daily_totals["day_name"] = daily_totals["date"].dt.day_name()
    day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    weekday_avg = daily_totals.groupby("day_name")["sales"].mean().reindex(day_order)

    # Top 5 stores table
    store_summary = (
        df.groupby(["store_nbr", "city", "store_type"], as_index=False)["sales"]
        .sum()
        .sort_values(by="sales", ascending=False)
        .head(5)
    )
    top_stores = [
        {
            "store_nbr": int(row["store_nbr"]),
            "city": str(row["city"]),
            "store_type": str(row["store_type"]),
            "total_sales": round(float(row["sales"]), 2),
            "total_sales_fmt": format_indian_currency(float(row["sales"])),
            "share_pct": round((float(row["sales"]) / total_sales) * 100, 1),
        }
        for _, row in store_summary.iterrows()
    ]

    # Promotion & holiday business insights
    promo_means = df.groupby(df["onpromotion"] > 0)["sales"].mean()
    promo_lift_pct = round(((promo_means[True] - promo_means[False]) / promo_means[False]) * 100, 1)

    daily_hol = df.groupby(["date", "is_national_holiday"], as_index=False)["sales"].sum()
    hol_means = daily_hol.groupby("is_national_holiday")["sales"].mean()
    holiday_lift_pct = round(((hol_means[1] - hol_means[0]) / hol_means[0]) * 100, 1)

    # Read real winning model metrics from Phase 5
    best_model_name = "Not Trained Yet"
    best_model_wape = None
    best_model_mae = None
    if MODEL_COMPARISON_FILE.exists():
        with open(MODEL_COMPARISON_FILE, "r", encoding="utf-8") as f:
            comparisons = json.load(f)
        if comparisons:
            best = min(comparisons, key=lambda item: item["WAPE_pct"])
            best_model_name = best["model"]
            best_model_wape = best["WAPE_pct"]
            best_model_mae = best["MAE"]

    summary = {
        "currency": "INR",
        "currency_symbol": CURRENCY_SYMBOL,
        "kpis": {
            "total_sales_fmt": format_indian_currency(total_sales),
            "total_sales_exact": f"{CURRENCY_SYMBOL}{total_sales:,.0f}",
            "total_records_fmt": f"{total_records:,}",
            "avg_daily_sales_fmt": format_indian_currency(avg_daily_sales),
            "unique_dates": unique_dates,
            "num_stores": num_stores,
            "num_cities": num_cities,
            "num_states": num_states,
            "num_families": num_families,
            "best_category": best_category,
            "best_category_share": best_category_share,
            "yoy_growth_pct": yoy_growth_pct,
            "best_model_name": best_model_name,
            "best_model_wape": best_model_wape,
            "best_model_mae": best_model_mae,
            "date_min": str(df["date"].min().date()),
            "date_max": str(df["date"].max().date()),
        },
        "charts": {
            "monthly_labels": monthly_labels,
            "monthly_values": monthly_values,
            "top_cat_labels": list(top8_cats.index),
            "top_cat_values": [round(float(v), 2) for v in top8_cats.values],
            "weekday_labels": list(weekday_avg.index),
            "weekday_values": [round(float(v), 2) for v in weekday_avg.values],
        },
        "top_stores": top_stores,
        "insights": {
            "peak_month": str(monthly.idxmax()),
            "peak_month_fmt": format_indian_currency(float(monthly.max())),
            "busiest_day": str(weekday_avg.idxmax()),
            "busiest_day_fmt": format_indian_currency(float(weekday_avg.max())),
            "quietest_day": str(weekday_avg.idxmin()),
            "promo_lift_pct": promo_lift_pct,
            "holiday_lift_pct": holiday_lift_pct,
        },
    }

    PROCESSED_PATH.mkdir(parents=True, exist_ok=True)
    with open(CACHE_FILE, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"INR cache saved successfully to: {CACHE_FILE}")
    return summary


def _base_plotly_layout(height: int = 330, **extra) -> Dict[str, Any]:
    """Shared Ocean Breeze layout settings for all Plotly charts."""
    layout = {
        "height": height,
        "margin": dict(l=55, r=20, t=15, b=40),
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "#FFFFFF",
        "font": dict(family="Inter, Segoe UI, sans-serif", size=12, color=OCEAN_TEXT),
        "xaxis": dict(showgrid=False, linecolor="#CBD5E1"),
        "yaxis": dict(gridcolor=OCEAN_GRID, zerolinecolor="#CBD5E1"),
        "hoverlabel": dict(bgcolor=OCEAN_PRIMARY, font_color="#FFFFFF"),
    }
    layout.update(extra)
    return layout


def build_monthly_trend_chart(labels, values) -> str:
    """Interactive Plotly area-line chart for monthly retail sales in INR (Crores)."""
    values_in_crores = [round(v / 10_000_000, 2) for v in values]
    formatted_hover = [format_indian_currency(v) for v in values]

    fig = go.Figure(
        data=[
            go.Scatter(
                x=labels,
                y=values_in_crores,
                customdata=formatted_hover,
                mode="lines+markers",
                name="Monthly Sales",
                line=dict(color=OCEAN_PRIMARY, width=2.5),
                marker=dict(color=OCEAN_SECONDARY, size=5),
                fill="tozeroy",
                fillcolor="rgba(127, 231, 214, 0.30)",
                hovertemplate="<b>%{x}</b><br>Total Sales: %{customdata}<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        **_base_plotly_layout(
            height=340,
            yaxis=dict(
                gridcolor=OCEAN_GRID,
                zerolinecolor="#CBD5E1",
                tickprefix=CURRENCY_SYMBOL,
                ticksuffix=" Cr",
            ),
        )
    )
    return fig.to_html(
        full_html=False,
        include_plotlyjs=False,
        config={"responsive": True, "displaylogo": False},
    )


def build_top_categories_chart(labels, values) -> str:
    """Interactive Plotly horizontal bar chart for top 8 product families in INR (Crores)."""
    rev_labels = labels[::-1]
    rev_values = values[::-1]
    rev_crores = [round(v / 10_000_000, 2) for v in rev_values]
    formatted_hover = [format_indian_currency(v) for v in rev_values]

    fig = go.Figure(
        data=[
            go.Bar(
                x=rev_crores,
                y=rev_labels,
                customdata=formatted_hover,
                orientation="h",
                marker=dict(color=OCEAN_SECONDARY, line=dict(color=OCEAN_PRIMARY, width=0.5)),
                hovertemplate="<b>%{y}</b><br>Total Sales: %{customdata}<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        **_base_plotly_layout(
            height=340,
            margin=dict(l=125, r=20, t=15, b=35),
            xaxis=dict(
                gridcolor=OCEAN_GRID,
                showgrid=True,
                tickprefix=CURRENCY_SYMBOL,
                ticksuffix=" Cr",
            ),
            yaxis=dict(showgrid=False),
        )
    )
    return fig.to_html(
        full_html=False,
        include_plotlyjs=False,
        config={"responsive": True, "displaylogo": False},
    )


def build_weekday_chart(labels, values) -> str:
    """Interactive Plotly bar chart highlighting weekend demand surges in INR (Lakhs)."""
    values_in_lakhs = [round(v / 100_000, 2) for v in values]
    custom_info = [[day, format_indian_currency(v)] for day, v in zip(labels, values)]
    bar_colors = [
        OCEAN_PRIMARY if day in ("Saturday", "Sunday") else OCEAN_SECONDARY
        for day in labels
    ]

    fig = go.Figure(
        data=[
            go.Bar(
                x=[day[:3] for day in labels],
                y=values_in_lakhs,
                customdata=custom_info,
                marker=dict(color=bar_colors),
                hovertemplate="<b>%{customdata[0]}</b><br>Avg Daily Sales: %{customdata[1]}<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        **_base_plotly_layout(
            height=280,
            yaxis=dict(
                gridcolor=OCEAN_GRID,
                zerolinecolor="#CBD5E1",
                tickprefix=CURRENCY_SYMBOL,
                ticksuffix=" L",
            ),
        )
    )
    return fig.to_html(
        full_html=False,
        include_plotlyjs=False,
        config={"responsive": True, "displaylogo": False},
    )


def get_dashboard_data(force_refresh: bool = False) -> Dict[str, Any]:
    """Load cached dashboard stats and render interactive Plotly chart HTML snippets."""
    if force_refresh or not CACHE_FILE.exists():
        summary = build_dashboard_cache()
    else:
        with open(CACHE_FILE, "r", encoding="utf-8") as f:
            summary = json.load(f)

    charts = summary["charts"]
    return {
        "kpis": summary["kpis"],
        "top_stores": summary["top_stores"],
        "insights": summary["insights"],
        "monthly_chart": build_monthly_trend_chart(
            charts["monthly_labels"], charts["monthly_values"]
        ),
        "category_chart": build_top_categories_chart(
            charts["top_cat_labels"], charts["top_cat_values"]
        ),
        "weekday_chart": build_weekday_chart(
            charts["weekday_labels"], charts["weekday_values"]
        ),
    }


if __name__ == "__main__":
    data = build_dashboard_cache()
    print("\nINR DASHBOARD KPI VERIFICATION:")
    for key, val in data["kpis"].items():
        print(f"  {key}: {val}")