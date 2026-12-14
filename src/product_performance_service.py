import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pandas as pd
import plotly.graph_objects as go

from src.analytics_service import (
    CURRENCY_SYMBOL,
    OCEAN_GRID,
    OCEAN_PRIMARY,
    OCEAN_SECONDARY,
    OCEAN_TEXT,
    format_indian_currency,
)

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_PATH = BASE_DIR / "data" / "processed"
CLEANED_DATA_FILE = PROCESSED_PATH / "cleaned_sales_data.csv"
PRODUCT_CACHE_FILE = PROCESSED_PATH / "product_performance_cache.json"

DAY_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

# In-memory cache for instant page loads
_PRODUCT_CACHE: Dict[str, Any] = {}


def _choose_indian_scale(max_val: float) -> Tuple[float, str]:
    """Pick the cleanest Indian Rupee axis scale (Cr, L, K, or raw ₹) for any category."""
    if max_val >= 10_000_000:
        return 10_000_000.0, " Cr"
    if max_val >= 100_000:
        return 100_000.0, " L"
    if max_val >= 1_000:
        return 1_000.0, "K"
    return 1.0, ""


def build_product_performance_cache() -> Dict[str, Any]:
    """
    Aggregate all 33 product families from the 3M-row cleaned dataset once
    and save a lightweight JSON summary for instant Page 6 rendering.
    """
    print("Building Product Performance cache from cleaned_sales_data.csv (~5-10 seconds)...")
    df = pd.read_csv(CLEANED_DATA_FILE, parse_dates=["date"])

    total_company_sales = float(df["sales"].sum())
    unique_dates = int(df["date"].nunique())

    # 1. Core metrics per product family across all records
    fam_base = (
        df.assign(
            has_sale=(df["sales"] > 0).astype("int8"),
            has_promo=(df["onpromotion"] > 0).astype("int8"),
        )
        .groupby("family", as_index=False)
        .agg(
            total_sales=("sales", "sum"),
            active_rate=("has_sale", "mean"),
            promo_rate=("has_promo", "mean"),
        )
        .sort_values("total_sales", ascending=False)
        .reset_index(drop=True)
    )

    # 2. Daily network totals per family (summed across all 54 stores per day)
    fam_daily = df.groupby(["family", "date"], as_index=False)["sales"].sum()
    fam_daily["day_name"] = fam_daily["date"].dt.day_name()
    fam_daily["is_weekend"] = fam_daily["date"].dt.dayofweek >= 5

    # Day-of-week average daily network sales per family
    dow_pivot = (
        fam_daily.groupby(["family", "day_name"])["sales"]
        .mean()
        .unstack()
        .reindex(columns=DAY_ORDER)
        .fillna(0.0)
    )

    # Weekend vs. Weekday lift per family
    wknd_pivot = fam_daily.groupby(["family", "is_weekend"])["sales"].mean().unstack().fillna(0.0)

    # 3. Monthly network totals per family (exclude partial Aug 2017 for honest trend lines)
    full_months = fam_daily[fam_daily["date"] < "2017-08-01"].copy()
    full_months["ym"] = full_months["date"].dt.to_period("M").astype(str)
    monthly_pivot = (
        full_months.groupby(["family", "ym"])["sales"]
        .sum()
        .unstack(fill_value=0.0)
    )
    monthly_labels = sorted(monthly_pivot.columns.tolist())
    monthly_pivot = monthly_pivot[monthly_labels]

    # 4. Build ranked category summary + ABC Classification (80% / 15% / 5%)
    categories: List[Dict[str, Any]] = []
    family_trends: Dict[str, List[float]] = {}
    family_weekdays: Dict[str, List[float]] = {}

    cumulative_share = 0.0
    for rank, (_, row) in enumerate(fam_base.iterrows(), start=1):
        fam = str(row["family"])
        tot = float(row["total_sales"])
        share_pct = (tot / total_company_sales) * 100 if total_company_sales > 0 else 0.0

        # Assign ABC tier based on cumulative share BEFORE adding this item
        if rank == 1 or cumulative_share < 80.0:
            abc_tier = "Tier A"
        elif cumulative_share < 95.0:
            abc_tier = "Tier B"
        else:
            abc_tier = "Tier C"
        cumulative_share += share_pct

        avg_daily = tot / unique_dates if unique_dates > 0 else 0.0
        weekday_avg = float(wknd_pivot.loc[fam, False]) if fam in wknd_pivot.index else 0.0
        weekend_avg = float(wknd_pivot.loc[fam, True]) if fam in wknd_pivot.index else 0.0
        weekend_lift_pct = (
            round(((weekend_avg - weekday_avg) / weekday_avg) * 100, 1)
            if weekday_avg > 0
            else 0.0
        )

        # Peak day of week for this specific category
        dow_vals = [round(float(v), 2) for v in dow_pivot.loc[fam].tolist()]
        peak_day = DAY_ORDER[int(pd.Series(dow_vals).idxmax())]

        categories.append(
            {
                "rank": rank,
                "family": fam,
                "abc_tier": abc_tier,
                "total_sales": round(tot, 2),
                "total_sales_fmt": format_indian_currency(tot),
                "share_pct": round(share_pct, 2),
                "cumulative_share_pct": round(min(cumulative_share, 100.0), 1),
                "avg_daily": round(avg_daily, 2),
                "avg_daily_fmt": format_indian_currency(avg_daily),
                "active_rate_pct": round(float(row["active_rate"]) * 100, 1),
                "promo_rate_pct": round(float(row["promo_rate"]) * 100, 1),
                "weekend_lift_pct": weekend_lift_pct,
                "peak_day": peak_day,
            }
        )

        family_trends[fam] = [round(float(v), 2) for v in monthly_pivot.loc[fam].tolist()]
        family_weekdays[fam] = dow_vals

    top5_share = round(sum(c["share_pct"] for c in categories[:5]), 1)
    tier_counts = {
        "Tier A": sum(1 for c in categories if c["abc_tier"] == "Tier A"),
        "Tier B": sum(1 for c in categories if c["abc_tier"] == "Tier B"),
        "Tier C": sum(1 for c in categories if c["abc_tier"] == "Tier C"),
    }

    payload = {
        "kpis": {
            "total_families": len(categories),
            "top_family": categories[0]["family"],
            "top_family_sales_fmt": categories[0]["total_sales_fmt"],
            "top_family_share": categories[0]["share_pct"],
            "bottom_family": categories[-1]["family"],
            "bottom_family_sales_fmt": categories[-1]["total_sales_fmt"],
            "top5_share_pct": top5_share,
            "tier_a_count": tier_counts["Tier A"],
            "tier_b_count": tier_counts["Tier B"],
            "tier_c_count": tier_counts["Tier C"],
        },
        "monthly_labels": monthly_labels,
        "categories": categories,
        "family_trends": family_trends,
        "family_weekdays": family_weekdays,
    }

    PROCESSED_PATH.mkdir(parents=True, exist_ok=True)
    with open(PRODUCT_CACHE_FILE, "w", encoding="utf-8") as f:
        json.dump(payload, f)

    print(f"Product Performance cache saved to: {PRODUCT_CACHE_FILE}")
    return payload


def _load_product_cache(force_refresh: bool = False) -> Dict[str, Any]:
    """Load cached product performance data into memory."""
    if _PRODUCT_CACHE and not force_refresh:
        return _PRODUCT_CACHE

    if force_refresh or not PRODUCT_CACHE_FILE.exists():
        payload = build_product_performance_cache()
    else:
        with open(PRODUCT_CACHE_FILE, "r", encoding="utf-8") as f:
            payload = json.load(f)

    _PRODUCT_CACHE.clear()
    _PRODUCT_CACHE.update(payload)
    return _PRODUCT_CACHE


def _base_layout(height: int = 340, **extra) -> Dict[str, Any]:
    """Shared Ocean Breeze Plotly styling."""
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


def _build_ranked_bar_chart(items: List[Dict[str, Any]], bar_color: str) -> str:
    """Horizontal bar chart for either Top 10 or Bottom 10 product families."""
    rev_items = list(reversed(items))
    labels = [c["family"] for c in rev_items]
    raw_vals = [c["total_sales"] for c in rev_items]
    hover_fmt = [c["total_sales_fmt"] for c in rev_items]

    divisor, suffix = _choose_indian_scale(max(raw_vals) if raw_vals else 0.0)
    scaled_vals = [round(v / divisor, 2) for v in raw_vals]

    fig = go.Figure(
        data=[
            go.Bar(
                x=scaled_vals,
                y=labels,
                customdata=hover_fmt,
                orientation="h",
                marker=dict(color=bar_color, line=dict(color=OCEAN_PRIMARY, width=0.4)),
                hovertemplate="<b>%{y}</b><br>Total Sales: %{customdata}<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        **_base_layout(
            height=350,
            margin=dict(l=160, r=20, t=15, b=40),
            xaxis=dict(
                gridcolor=OCEAN_GRID,
                showgrid=True,
                tickprefix=CURRENCY_SYMBOL,
                ticksuffix=suffix,
                title=f"Cumulative Sales ({CURRENCY_SYMBOL}{suffix.strip() or 'INR'})",
            ),
            yaxis=dict(showgrid=False),
        )
    )
    return fig.to_html(
        full_html=False,
        include_plotlyjs=False,
        config={"responsive": True, "displaylogo": False},
    )


def _build_category_trend_chart(labels: List[str], values: List[float]) -> str:
    """Monthly demand trajectory for a single selected product category."""
    divisor, suffix = _choose_indian_scale(max(values) if values else 0.0)
    scaled = [round(v / divisor, 2) for v in values]
    hover_fmt = [format_indian_currency(v) for v in values]

    fig = go.Figure(
        data=[
            go.Scatter(
                x=labels,
                y=scaled,
                customdata=hover_fmt,
                mode="lines+markers",
                line=dict(color=OCEAN_PRIMARY, width=2.4),
                marker=dict(color=OCEAN_SECONDARY, size=5),
                fill="tozeroy",
                fillcolor="rgba(127, 231, 214, 0.28)",
                hovertemplate="<b>%{x}</b><br>Monthly Sales: %{customdata}<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        **_base_layout(
            height=300,
            yaxis=dict(
                gridcolor=OCEAN_GRID,
                zerolinecolor="#CBD5E1",
                tickprefix=CURRENCY_SYMBOL,
                ticksuffix=suffix,
                title=f"Monthly Sales ({CURRENCY_SYMBOL}{suffix.strip() or 'INR'})",
            ),
        )
    )
    return fig.to_html(
        full_html=False,
        include_plotlyjs=False,
        config={"responsive": True, "displaylogo": False},
    )


def _build_category_weekday_chart(values: List[float]) -> str:
    """Day-of-week demand pattern for a single selected product category."""
    divisor, suffix = _choose_indian_scale(max(values) if values else 0.0)
    scaled = [round(v / divisor, 2) for v in values]
    custom_info = [[day, format_indian_currency(v)] for day, v in zip(DAY_ORDER, values)]
    colors = [
        OCEAN_PRIMARY if day in ("Saturday", "Sunday") else OCEAN_SECONDARY
        for day in DAY_ORDER
    ]

    fig = go.Figure(
        data=[
            go.Bar(
                x=[d[:3] for d in DAY_ORDER],
                y=scaled,
                customdata=custom_info,
                marker=dict(color=colors),
                hovertemplate="<b>%{customdata[0]}</b><br>Avg Daily Sales: %{customdata[1]}<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        **_base_layout(
            height=300,
            yaxis=dict(
                gridcolor=OCEAN_GRID,
                zerolinecolor="#CBD5E1",
                tickprefix=CURRENCY_SYMBOL,
                ticksuffix=suffix,
                title=f"Avg Daily ({CURRENCY_SYMBOL}{suffix.strip() or 'INR'})",
            ),
        )
    )
    return fig.to_html(
        full_html=False,
        include_plotlyjs=False,
        config={"responsive": True, "displaylogo": False},
    )


def get_product_performance_data(selected_family: str = "GROCERY I") -> Dict[str, Any]:
    """Assemble KPIs, charts, deep-dive inspector, and ABC table for Page 6."""
    cache = _load_product_cache()
    categories = cache["categories"]
    family_names = [c["family"] for c in categories]

    if selected_family not in family_names:
        selected_family = categories[0]["family"]

    selected_info = next(c for c in categories if c["family"] == selected_family)

    top10 = categories[:10]
    bottom10 = categories[-10:]

    return {
        "kpis": cache["kpis"],
        "family_options": sorted(family_names),
        "selected": selected_info,
        "top10_chart": _build_ranked_bar_chart(top10, OCEAN_PRIMARY),
        "bottom10_chart": _build_ranked_bar_chart(bottom10, OCEAN_SECONDARY),
        "selected_trend_chart": _build_category_trend_chart(
            cache["monthly_labels"], cache["family_trends"][selected_family]
        ),
        "selected_weekday_chart": _build_category_weekday_chart(
            cache["family_weekdays"][selected_family]
        ),
        "categories_table": categories,
    }


if __name__ == "__main__":
    build_product_performance_cache()
    res = get_product_performance_data("BEVERAGES")
    print("\nPRODUCT PERFORMANCE VERIFICATION:")
    for k, v in res["kpis"].items():
        print(f"  {k}: {v}")
    print("  Inspected Category:", res["selected"]["family"], "->", res["selected"]["abc_tier"], "| Weekend Lift:", f"{res['selected']['weekend_lift_pct']}%")