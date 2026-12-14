import json
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import plotly.graph_objects as go

from src.analytics_service import (
    CURRENCY_SYMBOL,
    OCEAN_GRID,
    OCEAN_PRIMARY,
    OCEAN_SECONDARY,
    OCEAN_TERTIARY,
    OCEAN_TEXT,
    format_indian_currency,
)

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_PATH = BASE_DIR / "data" / "processed"
CLEANED_DATA_FILE = PROCESSED_PATH / "cleaned_sales_data.csv"
ANALYTICS_CACHE_FILE = PROCESSED_PATH / "sales_analytics_cache.json"

MONTH_NAMES = [
    "Jan", "Feb", "Mar", "Apr", "May", "Jun",
    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
]

# In-memory cache of the lightweight pre-aggregated tables
_ANALYTICS_FRAMES: Dict[str, Any] = {}


def build_sales_analytics_cache() -> Dict[str, Any]:
    """
    Pre-aggregate the 3M-row cleaned dataset into compact tables so Page 4
    filters (Year, Store Type, Granularity) run in milliseconds with exact numbers.
    """
    print("Building Sales Analytics cache from cleaned_sales_data.csv (~5-10 seconds)...")
    df = pd.read_csv(CLEANED_DATA_FILE, parse_dates=["date"])
    df["year"] = df["date"].dt.year.astype("int16")
    df["month"] = df["date"].dt.month.astype("int8")
    df["has_promo"] = (df["onpromotion"] > 0).astype("int8")

    # 1. Daily totals per store_type (~8.4K rows)
    daily_type = (
        df.groupby(["date", "year", "month", "store_type"], as_index=False)["sales"]
        .sum()
    )
    daily_type["date"] = daily_type["date"].dt.strftime("%Y-%m-%d")
    daily_type["sales"] = daily_type["sales"].round(2)

    # 2. Store totals per year (270 rows)
    store_year = (
        df.groupby(["year", "store_nbr", "city", "state", "store_type"], as_index=False)["sales"]
        .sum()
    )
    store_year["sales"] = store_year["sales"].round(2)

    # 3. Category & promotion stats per year and store_type (~1.6K rows)
    cat_promo = (
        df.groupby(["year", "store_type", "family", "has_promo"], as_index=False)
        .agg(total_sales=("sales", "sum"), row_count=("sales", "size"))
    )
    cat_promo["total_sales"] = cat_promo["total_sales"].round(2)

    payload = {
        "years": sorted(int(y) for y in df["year"].unique()),
        "store_types": sorted(str(t) for t in df["store_type"].unique()),
        "daily_type": daily_type.to_dict(orient="records"),
        "store_year": store_year.to_dict(orient="records"),
        "cat_promo": cat_promo.to_dict(orient="records"),
    }

    PROCESSED_PATH.mkdir(parents=True, exist_ok=True)
    with open(ANALYTICS_CACHE_FILE, "w", encoding="utf-8") as f:
        json.dump(payload, f)

    print(f"Sales Analytics cache saved to: {ANALYTICS_CACHE_FILE}")
    return payload


def _load_analytics_frames(force_refresh: bool = False) -> Dict[str, Any]:
    """Load pre-aggregated analytics tables into memory as Pandas DataFrames."""
    if _ANALYTICS_FRAMES and not force_refresh:
        return _ANALYTICS_FRAMES

    if force_refresh or not ANALYTICS_CACHE_FILE.exists():
        payload = build_sales_analytics_cache()
    else:
        with open(ANALYTICS_CACHE_FILE, "r", encoding="utf-8") as f:
            payload = json.load(f)

    daily_df = pd.DataFrame(payload["daily_type"])
    daily_df["date"] = pd.to_datetime(daily_df["date"])

    store_df = pd.DataFrame(payload["store_year"])
    cat_promo_df = pd.DataFrame(payload["cat_promo"])

    _ANALYTICS_FRAMES.clear()
    _ANALYTICS_FRAMES.update(
        {
            "years": payload["years"],
            "store_types": payload["store_types"],
            "daily_df": daily_df,
            "store_df": store_df,
            "cat_promo_df": cat_promo_df,
        }
    )
    return _ANALYTICS_FRAMES


def _base_layout(height: int = 330, **extra) -> Dict[str, Any]:
    """Shared Ocean Breeze Plotly chart styling."""
    layout = {
        "height": height,
        "margin": dict(l=55, r=20, t=20, b=45),
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "#FFFFFF",
        "font": dict(family="Inter, Segoe UI, sans-serif", size=12, color=OCEAN_TEXT),
        "xaxis": dict(showgrid=False, linecolor="#CBD5E1"),
        "yaxis": dict(gridcolor=OCEAN_GRID, zerolinecolor="#CBD5E1"),
        "hoverlabel": dict(bgcolor=OCEAN_PRIMARY, font_color="#FFFFFF"),
    }
    layout.update(extra)
    return layout


def _build_trend_chart(daily_totals: pd.DataFrame, granularity: str) -> str:
    """Interactive Daily, Weekly, or Monthly trend chart in INR (Lakhs or Crores)."""
    series_df = daily_totals.set_index("date")["sales"]

    if granularity == "daily":
        agg = series_df
        x_labels = agg.index.strftime("%Y-%m-%d").tolist()
        divisor, suffix, y_title = 100_000, " L", f"Daily Sales ({CURRENCY_SYMBOL} Lakhs)"
        mode = "lines"
    elif granularity == "weekly":
        agg = series_df.resample("W").sum()
        x_labels = agg.index.strftime("%Y-%m-%d").tolist()
        divisor, suffix, y_title = 100_000, " L", f"Weekly Sales ({CURRENCY_SYMBOL} Lakhs)"
        mode = "lines+markers"
    else:
        agg = series_df.resample("ME").sum()
        x_labels = agg.index.strftime("%Y-%m").tolist()
        divisor, suffix, y_title = 10_000_000, " Cr", f"Monthly Sales ({CURRENCY_SYMBOL} Crores)"
        mode = "lines+markers"

    y_scaled = [round(float(v) / divisor, 2) for v in agg.values]
    hover_fmt = [format_indian_currency(float(v)) for v in agg.values]

    fig = go.Figure(
        data=[
            go.Scatter(
                x=x_labels,
                y=y_scaled,
                customdata=hover_fmt,
                mode=mode,
                name="Sales Trend",
                line=dict(color=OCEAN_PRIMARY, width=2.2),
                marker=dict(color=OCEAN_SECONDARY, size=5),
                fill="tozeroy",
                fillcolor="rgba(127, 231, 214, 0.28)",
                hovertemplate="<b>%{x}</b><br>Total Sales: %{customdata}<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        **_base_layout(
            height=350,
            yaxis=dict(
                gridcolor=OCEAN_GRID,
                zerolinecolor="#CBD5E1",
                tickprefix=CURRENCY_SYMBOL,
                ticksuffix=suffix,
                title=y_title,
            ),
        )
    )
    return fig.to_html(
        full_html=False,
        include_plotlyjs=False,
        config={"responsive": True, "displaylogo": False},
    )


def _build_seasonal_chart(daily_totals: pd.DataFrame) -> str:
    """
    Seasonal pattern across Jan–Dec using AVERAGE DAILY sales per month.
    Using daily average avoids bias from shorter months (Feb) or partial Aug 2017.
    """
    monthly_daily_avg = (
        daily_totals.groupby("month")["sales"].mean().reindex(range(1, 13))
    )
    available = monthly_daily_avg.dropna()

    labels = [MONTH_NAMES[m - 1] for m in available.index]
    values_lakhs = [round(float(v) / 100_000, 2) for v in available.values]
    hover_fmt = [format_indian_currency(float(v)) for v in available.values]

    max_val = float(available.max()) if not available.empty else 0.0
    colors = [
        OCEAN_PRIMARY if float(v) == max_val else OCEAN_SECONDARY
        for v in available.values
    ]

    fig = go.Figure(
        data=[
            go.Bar(
                x=labels,
                y=values_lakhs,
                customdata=hover_fmt,
                marker=dict(color=colors),
                hovertemplate="<b>%{x}</b><br>Avg Daily Sales: %{customdata}<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        **_base_layout(
            height=320,
            yaxis=dict(
                gridcolor=OCEAN_GRID,
                zerolinecolor="#CBD5E1",
                tickprefix=CURRENCY_SYMBOL,
                ticksuffix=" L",
                title=f"Avg Daily Sales ({CURRENCY_SYMBOL} Lakhs)",
            ),
        )
    )
    return fig.to_html(
        full_html=False,
        include_plotlyjs=False,
        config={"responsive": True, "displaylogo": False},
    )


def _build_promo_chart(no_promo_avg: float, promo_avg: float) -> str:
    """Compare average sales per store-category-day with vs. without promotions."""
    labels = ["No Promotion", "On Promotion"]
    values = [round(no_promo_avg, 2), round(promo_avg, 2)]
    colors = [OCEAN_SECONDARY, OCEAN_PRIMARY]

    fig = go.Figure(
        data=[
            go.Bar(
                x=labels,
                y=values,
                text=[f"{CURRENCY_SYMBOL}{v:,.1f}" for v in values],
                textposition="outside",
                width=0.45,
                marker=dict(color=colors),
                hovertemplate=f"<b>%{{x}}</b><br>Avg Sales / Record: {CURRENCY_SYMBOL}%{{y:,.2f}}<extra></extra>",
            )
        ]
    )

    max_y = max(values) if max(values) > 0 else 100
    fig.update_layout(
        **_base_layout(
            height=320,
            yaxis=dict(
                gridcolor=OCEAN_GRID,
                zerolinecolor="#CBD5E1",
                tickprefix=CURRENCY_SYMBOL,
                title=f"Avg Sales per Record ({CURRENCY_SYMBOL})",
                range=[0, max_y * 1.22],
            ),
        )
    )
    return fig.to_html(
        full_html=False,
        include_plotlyjs=False,
        config={"responsive": True, "displaylogo": False},
    )


def _build_store_chart(store_agg: pd.DataFrame) -> str:
    """Horizontal bar chart of top 12 stores in the selected filter."""
    top12 = store_agg.head(12).iloc[::-1]
    labels = [f"Store {int(r['store_nbr'])} ({r['city']})" for _, r in top12.iterrows()]
    values_cr = [round(float(v) / 10_000_000, 2) for v in top12["sales"]]
    hover_fmt = [format_indian_currency(float(v)) for v in top12["sales"]]

    fig = go.Figure(
        data=[
            go.Bar(
                x=values_cr,
                y=labels,
                customdata=hover_fmt,
                orientation="h",
                marker=dict(color=OCEAN_PRIMARY),
                hovertemplate="<b>%{y}</b><br>Total Sales: %{customdata}<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        **_base_layout(
            height=360,
            margin=dict(l=155, r=20, t=15, b=40),
            xaxis=dict(
                gridcolor=OCEAN_GRID,
                showgrid=True,
                tickprefix=CURRENCY_SYMBOL,
                ticksuffix=" Cr",
                title=f"Total Sales ({CURRENCY_SYMBOL} Crores)",
            ),
            yaxis=dict(showgrid=False),
        )
    )
    return fig.to_html(
        full_html=False,
        include_plotlyjs=False,
        config={"responsive": True, "displaylogo": False},
    )


def _build_category_chart(cat_agg: pd.DataFrame) -> str:
    """Horizontal bar chart of top 10 product families in the selected filter."""
    top10 = cat_agg.head(10).iloc[::-1]
    labels = top10["family"].tolist()
    values_cr = [round(float(v) / 10_000_000, 2) for v in top10["total_sales"]]
    hover_fmt = [format_indian_currency(float(v)) for v in top10["total_sales"]]

    fig = go.Figure(
        data=[
            go.Bar(
                x=values_cr,
                y=labels,
                customdata=hover_fmt,
                orientation="h",
                marker=dict(color=OCEAN_SECONDARY, line=dict(color=OCEAN_PRIMARY, width=0.5)),
                hovertemplate="<b>%{y}</b><br>Total Sales: %{customdata}<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        **_base_layout(
            height=360,
            margin=dict(l=135, r=20, t=15, b=40),
            xaxis=dict(
                gridcolor=OCEAN_GRID,
                showgrid=True,
                tickprefix=CURRENCY_SYMBOL,
                ticksuffix=" Cr",
                title=f"Total Sales ({CURRENCY_SYMBOL} Crores)",
            ),
            yaxis=dict(showgrid=False),
        )
    )
    return fig.to_html(
        full_html=False,
        include_plotlyjs=False,
        config={"responsive": True, "displaylogo": False},
    )


def get_sales_analytics_data(
    year_filter: str = "all",
    store_type_filter: str = "all",
    granularity: str = "monthly",
) -> Dict[str, Any]:
    """Compute filtered KPIs and interactive charts for Page 4: Sales Analytics."""
    frames = _load_analytics_frames()
    daily_df = frames["daily_df"]
    store_df = frames["store_df"]
    cat_promo_df = frames["cat_promo_df"]

    # Validate inputs cleanly
    valid_years = [str(y) for y in frames["years"]]
    if year_filter not in valid_years:
        year_filter = "all"
    if store_type_filter not in frames["store_types"]:
        store_type_filter = "all"
    if granularity not in {"daily", "weekly", "monthly"}:
        granularity = "monthly"

    # Apply filters across all three compact tables
    d_filt = daily_df.copy()
    s_filt = store_df.copy()
    c_filt = cat_promo_df.copy()

    if year_filter != "all":
        yr_int = int(year_filter)
        d_filt = d_filt[d_filt["year"] == yr_int]
        s_filt = s_filt[s_filt["year"] == yr_int]
        c_filt = c_filt[c_filt["year"] == yr_int]

    if store_type_filter != "all":
        d_filt = d_filt[d_filt["store_type"] == store_type_filter]
        s_filt = s_filt[s_filt["store_type"] == store_type_filter]
        c_filt = c_filt[c_filt["store_type"] == store_type_filter]

    # Daily totals across selected store types
    daily_totals = (
        d_filt.groupby(["date", "month"], as_index=False)["sales"]
        .sum()
        .sort_values("date")
    )

    total_sales = float(daily_totals["sales"].sum())
    num_days = int(daily_totals["date"].nunique())
    avg_daily = total_sales / num_days if num_days > 0 else 0.0

    # Store leaderboard
    store_agg = (
        s_filt.groupby(["store_nbr", "city", "state", "store_type"], as_index=False)["sales"]
        .sum()
        .sort_values("sales", ascending=False)
    )
    top_store_row = store_agg.iloc[0] if not store_agg.empty else None

    # Category leaderboard
    cat_agg = (
        c_filt.groupby("family", as_index=False)["total_sales"]
        .sum()
        .sort_values("total_sales", ascending=False)
    )

    # Promotion vs. No Promotion stats (handles 2013 where promo_rows == 0 safely)
    promo_agg = c_filt.groupby("has_promo")[["total_sales", "row_count"]].sum()

    no_promo_rows = int(promo_agg.loc[0, "row_count"]) if 0 in promo_agg.index else 0
    no_promo_sales = float(promo_agg.loc[0, "total_sales"]) if 0 in promo_agg.index else 0.0
    no_promo_avg = no_promo_sales / no_promo_rows if no_promo_rows > 0 else 0.0

    promo_rows = int(promo_agg.loc[1, "row_count"]) if 1 in promo_agg.index else 0
    promo_sales = float(promo_agg.loc[1, "total_sales"]) if 1 in promo_agg.index else 0.0
    promo_avg = promo_sales / promo_rows if promo_rows > 0 else 0.0

    total_rows = no_promo_rows + promo_rows
    promo_share_pct = round((promo_rows / total_rows) * 100, 1) if total_rows > 0 else 0.0
    if promo_rows > 0 and no_promo_avg > 0:
        promo_lift_text = f"+{((promo_avg - no_promo_avg) / no_promo_avg) * 100:,.1f}%"
    else:
        promo_lift_text = "N/A (No promos in 2013)"

    # Store breakdown table (top 10 stores in current slice)
    store_table: List[Dict[str, Any]] = []
    for rank, (_, r) in enumerate(store_agg.head(10).iterrows(), start=1):
        val = float(r["sales"])
        store_table.append(
            {
                "rank": rank,
                "store_nbr": int(r["store_nbr"]),
                "city": str(r["city"]),
                "state": str(r["state"]),
                "store_type": str(r["store_type"]),
                "sales_fmt": format_indian_currency(val),
                "share_pct": round((val / total_sales) * 100, 1) if total_sales > 0 else 0.0,
            }
        )

    return {
        "options": {
            "years": valid_years,
            "store_types": frames["store_types"],
        },
        "filters": {
            "year": year_filter,
            "store_type": store_type_filter,
            "granularity": granularity,
        },
        "kpis": {
            "total_sales_fmt": format_indian_currency(total_sales),
            "avg_daily_fmt": format_indian_currency(avg_daily),
            "num_days": num_days,
            "num_stores": int(store_agg["store_nbr"].nunique()),
            "top_store_label": (
                f"Store {int(top_store_row['store_nbr'])} ({top_store_row['city']})"
                if top_store_row is not None
                else "N/A"
            ),
            "top_store_sales_fmt": (
                format_indian_currency(float(top_store_row["sales"]))
                if top_store_row is not None
                else "₹0"
            ),
            "promo_lift_text": promo_lift_text,
            "promo_share_pct": promo_share_pct,
        },
        "trend_chart": _build_trend_chart(daily_totals, granularity),
        "seasonal_chart": _build_seasonal_chart(daily_totals),
        "promo_chart": _build_promo_chart(no_promo_avg, promo_avg),
        "store_chart": _build_store_chart(store_agg),
        "category_chart": _build_category_chart(cat_agg),
        "store_table": store_table,
    }


if __name__ == "__main__":
    build_sales_analytics_cache()
    test = get_sales_analytics_data(year_filter="2016", store_type_filter="A", granularity="monthly")
    print("\nSALES ANALYTICS VERIFICATION (Year=2016, Store Type=A):")
    for k, v in test["kpis"].items():
        print(f"  {k}: {v}")