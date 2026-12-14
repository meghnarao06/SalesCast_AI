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
MODELS_PATH = BASE_DIR / "models"

MODEL_COMPARISON_FILE = MODELS_PATH / "model_comparison.json"
FEATURE_IMPORTANCE_FILE = MODELS_PATH / "feature_importance.json"
VAL_PREDICTIONS_FILE = PROCESSED_PATH / "val_predictions.csv"

# In-memory cache so Flask doesn't re-aggregate 55K validation rows on every click
_PERF_CACHE: Dict[str, Any] = {}


def _base_layout(height: int = 330, **extra) -> Dict[str, Any]:
    """Shared Ocean Breeze Plotly layout."""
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


def _build_wape_comparison_chart(models: List[Dict[str, Any]]) -> str:
    """Interactive bar chart comparing Validation WAPE (%) across all 4 models."""
    names = [m["model"] for m in models]
    wapes = [m["WAPE_pct"] for m in models]
    maes = [m["MAE"] for m in models]

    # Highlight the #1 winning model in Royal Navy, others in Sky Blue
    colors = [OCEAN_PRIMARY if idx == 0 else OCEAN_SECONDARY for idx in range(len(names))]
    custom_info = [[f"{w:.2f}%", f"{CURRENCY_SYMBOL}{mae:,.2f}"] for w, mae in zip(wapes, maes)]

    fig = go.Figure(
        data=[
            go.Bar(
                x=names,
                y=wapes,
                customdata=custom_info,
                text=[f"{w:.2f}%" for w in wapes],
                textposition="outside",
                marker=dict(color=colors, line=dict(color=OCEAN_PRIMARY, width=0.5)),
                hovertemplate=(
                    "<b>%{x}</b><br>"
                    "Validation WAPE: %{customdata[0]}<br>"
                    "MAE: %{customdata[1]}<extra></extra>"
                ),
            )
        ]
    )

    max_wape = max(wapes) if wapes else 20
    fig.update_layout(
        **_base_layout(
            height=330,
            yaxis=dict(
                gridcolor=OCEAN_GRID,
                zerolinecolor="#CBD5E1",
                ticksuffix="%",
                title="WAPE % (Lower is Better)",
                range=[0, max_wape * 1.22],
            ),
        )
    )
    return fig.to_html(
        full_html=False,
        include_plotlyjs=False,
        config={"responsive": True, "displaylogo": False},
    )


def _build_feature_importance_chart(features: List[Dict[str, Any]]) -> str:
    """Interactive horizontal bar chart of Top 12 features driving the winning XGBoost model."""
    top_feats = features[:12][::-1]  # Reverse so #1 sits at the top
    labels = [f["feature"] for f in top_feats]
    values = [f["importance_pct"] for f in top_feats]

    fig = go.Figure(
        data=[
            go.Bar(
                x=values,
                y=labels,
                orientation="h",
                text=[f"{v:.2f}%" for v in values],
                textposition="outside",
                marker=dict(color=OCEAN_SECONDARY, line=dict(color=OCEAN_PRIMARY, width=0.5)),
                hovertemplate="<b>%{y}</b><br>Importance Share: %{x:.2f}%<extra></extra>",
            )
        ]
    )

    max_imp = max(values) if values else 40
    fig.update_layout(
        **_base_layout(
            height=330,
            margin=dict(l=135, r=40, t=15, b=35),
            xaxis=dict(
                gridcolor=OCEAN_GRID,
                showgrid=True,
                ticksuffix="%",
                range=[0, max_imp * 1.22],
                title="Feature Importance (%)",
            ),
            yaxis=dict(showgrid=False),
        )
    )
    return fig.to_html(
        full_html=False,
        include_plotlyjs=False,
        config={"responsive": True, "displaylogo": False},
    )


def _build_daily_validation_chart(daily_df: pd.DataFrame) -> str:
    """Interactive line chart comparing company-wide Actual vs. Predicted sales across the 31 unseen days."""
    dates = daily_df["date"].dt.strftime("%Y-%m-%d").tolist()
    actual_lakhs = (daily_df["actual_sales"] / 100_000).round(2).tolist()
    pred_lakhs = (daily_df["predicted_sales"] / 100_000).round(2).tolist()

    actual_hover = [format_indian_currency(v) for v in daily_df["actual_sales"]]
    pred_hover = [format_indian_currency(v) for v in daily_df["predicted_sales"]]

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=dates,
            y=actual_lakhs,
            customdata=actual_hover,
            mode="lines+markers",
            name="Actual Total Daily Sales",
            line=dict(color=OCEAN_PRIMARY, width=2.5),
            marker=dict(size=5, color=OCEAN_PRIMARY),
            hovertemplate="<b>%{x}</b><br>Actual: %{customdata}<extra></extra>",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=dates,
            y=pred_lakhs,
            customdata=pred_hover,
            mode="lines+markers",
            name="Predicted Total Daily Sales (XGBoost)",
            line=dict(color=OCEAN_SECONDARY, width=2.5, dash="dash"),
            marker=dict(size=5, color=OCEAN_SECONDARY),
            fill="tonexty",
            fillcolor="rgba(127, 231, 214, 0.22)",
            hovertemplate="<b>%{x}</b><br>Predicted: %{customdata}<extra></extra>",
        )
    )

    fig.update_layout(
        **_base_layout(
            height=360,
            legend=dict(orientation="h", yanchor="bottom", y=-0.22, xanchor="center", x=0.5),
            xaxis=dict(showgrid=False, linecolor="#CBD5E1", title="Unseen Validation Date"),
            yaxis=dict(
                gridcolor=OCEAN_GRID,
                zerolinecolor="#CBD5E1",
                tickprefix=CURRENCY_SYMBOL,
                ticksuffix=" L",
                title=f"Daily Network Sales ({CURRENCY_SYMBOL} Lakhs)",
            ),
        )
    )
    return fig.to_html(
        full_html=False,
        include_plotlyjs=False,
        config={"responsive": True, "displaylogo": False},
    )


def get_model_performance_data(force_refresh: bool = False) -> Dict[str, Any]:
    """Load real Phase 5 validation metrics, feature importances, and actual-vs-predicted curves."""
    if _PERF_CACHE and not force_refresh:
        return _PERF_CACHE

    with open(MODEL_COMPARISON_FILE, "r", encoding="utf-8") as f:
        models = json.load(f)
    models = sorted(models, key=lambda item: item["WAPE_pct"])

    with open(FEATURE_IMPORTANCE_FILE, "r", encoding="utf-8") as f:
        features = json.load(f)

    val_df = pd.read_csv(VAL_PREDICTIONS_FILE, parse_dates=["date"])

    # Aggregate daily company-wide totals across all 54 stores x 33 families
    daily_df = (
        val_df.groupby("date", as_index=False)[["actual_sales", "predicted_sales"]]
        .sum()
        .sort_values("date")
    )

    # Compute top 8 categories by volume along with each category's individual validation WAPE
    cat_agg = (
        val_df.assign(abs_err=(val_df["actual_sales"] - val_df["predicted_sales"]).abs())
        .groupby("family", as_index=False)
        .agg(
            actual_total=("actual_sales", "sum"),
            predicted_total=("predicted_sales", "sum"),
            total_abs_err=("abs_err", "sum"),
        )
        .sort_values("actual_total", ascending=False)
        .head(8)
    )
    category_accuracy = [
        {
            "family": str(r["family"]),
            "actual_fmt": format_indian_currency(float(r["actual_total"])),
            "predicted_fmt": format_indian_currency(float(r["predicted_total"])),
            "wape_pct": round((float(r["total_abs_err"]) / float(r["actual_total"])) * 100, 2)
            if float(r["actual_total"]) > 0
            else 0.0,
        }
        for _, r in cat_agg.iterrows()
    ]

    best_model = models[0]
    naive_model = next((m for m in models if "Naive" in m["model"]), models[-1])
    wape_reduction_pct = round(
        ((naive_model["WAPE_pct"] - best_model["WAPE_pct"]) / naive_model["WAPE_pct"]) * 100,
        1,
    )
    volume_accuracy_pct = round(100.0 - best_model["WAPE_pct"], 2)

    # Enrich model rows with formatted currency & winner flag for the HTML table
    table_rows = []
    for rank, m in enumerate(models, start=1):
        table_rows.append(
            {
                "rank": rank,
                "model": m["model"],
                "is_best": rank == 1,
                "mae_fmt": f"{CURRENCY_SYMBOL}{m['MAE']:,.2f}",
                "rmse_fmt": f"{CURRENCY_SYMBOL}{m['RMSE']:,.2f}",
                "wape_pct": m["WAPE_pct"],
                "accuracy_pct": round(100.0 - m["WAPE_pct"], 2),
                "mape_ge1_pct": m["MAPE_ge1_pct"],
                "train_seconds": m["train_seconds"],
            }
        )

    data = {
        "kpis": {
            "best_model": best_model["model"],
            "best_wape": best_model["WAPE_pct"],
            "volume_accuracy_pct": volume_accuracy_pct,
            "best_mae_fmt": f"{CURRENCY_SYMBOL}{best_model['MAE']:,.2f}",
            "best_rmse_fmt": f"{CURRENCY_SYMBOL}{best_model['RMSE']:,.2f}",
            "wape_reduction_pct": wape_reduction_pct,
            "val_rows_fmt": f"{len(val_df):,}",
            "val_days": int(daily_df["date"].nunique()),
            "val_start": str(daily_df["date"].min().date()),
            "val_end": str(daily_df["date"].max().date()),
        },
        "models_table": table_rows,
        "category_accuracy": category_accuracy,
        "wape_chart": _build_wape_comparison_chart(models),
        "feature_chart": _build_feature_importance_chart(features),
        "daily_val_chart": _build_daily_validation_chart(daily_df),
    }

    _PERF_CACHE.update(data)
    return data


if __name__ == "__main__":
    summary = get_model_performance_data()
    print("MODEL PERFORMANCE PAGE DATA VERIFIED:")
    for k, v in summary["kpis"].items():
        print(f"  {k}: {v}")