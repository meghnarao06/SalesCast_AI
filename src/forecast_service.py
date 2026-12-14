from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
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
RAW_PATH = BASE_DIR / "data" / "raw"
PROCESSED_PATH = BASE_DIR / "data" / "processed"
MODELS_PATH = BASE_DIR / "models"

MODEL_FILE = MODELS_PATH / "best_sales_model.joblib"
VAL_FEATURES_FILE = PROCESSED_PATH / "val_features.csv"
VAL_PREDICTIONS_FILE = PROCESSED_PATH / "val_predictions.csv"
HOLIDAYS_FILE = RAW_PATH / "holidays_events.csv"

# Exact feature list and order expected by best_sales_model.joblib
NUMERIC_FEATURES = [
    "store_nbr",
    "cluster",
    "onpromotion",
    "oil_price",
    "is_national_holiday",
    "is_holiday",
    "year",
    "month",
    "day",
    "day_of_week",
    "week_of_year",
    "is_weekend",
    "is_month_start",
    "is_month_end",
    "is_payday",
    "sales_lag_1",
    "sales_lag_7",
    "sales_lag_14",
    "sales_lag_28",
    "rolling_mean_7",
    "rolling_std_7",
    "rolling_mean_28",
]
CATEGORICAL_FEATURES = ["family", "store_type"]
ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# In-memory cache so Flask loads the model and data ONCE for instant forecasts
_RESOURCES: Dict[str, Any] = {}


def _load_resources() -> Dict[str, Any]:
    """Lazy-load trained XGBoost pipeline, recent history, validation fits, and holiday lookup sets."""
    if _RESOURCES:
        return _RESOURCES

    model = joblib.load(MODEL_FILE)
    val_features = pd.read_csv(VAL_FEATURES_FILE, parse_dates=["date"])
    val_preds = pd.read_csv(VAL_PREDICTIONS_FILE, parse_dates=["date"])

    # Prepare clean holiday lookup sets (National, Regional by state, Local by city)
    holidays = pd.read_csv(HOLIDAYS_FILE, parse_dates=["date"])
    active = holidays[(~holidays["transferred"]) & (holidays["type"] != "Work Day")]

    nat_dates = set(active.loc[active["locale"] == "National", "date"].dt.normalize())
    reg_pairs = set(
        zip(
            active.loc[active["locale"] == "Regional", "date"].dt.normalize(),
            active.loc[active["locale"] == "Regional", "locale_name"],
        )
    )
    loc_pairs = set(
        zip(
            active.loc[active["locale"] == "Local", "date"].dt.normalize(),
            active.loc[active["locale"] == "Local", "locale_name"],
        )
    )

    # Store dropdown options sorted by store_nbr
    stores_df = (
        val_features[["store_nbr", "city", "state", "store_type", "cluster"]]
        .drop_duplicates(subset=["store_nbr"])
        .sort_values("store_nbr")
    )
    store_options = [
        {
            "store_nbr": int(r["store_nbr"]),
            "city": str(r["city"]),
            "state": str(r["state"]),
            "store_type": str(r["store_type"]),
            "cluster": int(r["cluster"]),
            "label": f"Store {int(r['store_nbr'])} — {r['city']} (Type {r['store_type']})",
        }
        for _, r in stores_df.iterrows()
    ]
    family_options = sorted(val_features["family"].unique().tolist())

    _RESOURCES.update(
        {
            "model": model,
            "val_features": val_features,
            "val_preds": val_preds,
            "nat_dates": nat_dates,
            "reg_pairs": reg_pairs,
            "loc_pairs": loc_pairs,
            "store_options": store_options,
            "family_options": family_options,
        }
    )
    return _RESOURCES


def get_forecast_options() -> Tuple[List[Dict[str, Any]], List[str]]:
    """Return available stores and product categories for dropdown controls."""
    res = _load_resources()
    return res["store_options"], res["family_options"]


def _build_forecast_chart(
    hist_df: pd.DataFrame,
    val_fit_df: pd.DataFrame,
    forecast_df: pd.DataFrame,
    store_nbr: int,
    family: str,
) -> str:
    """Interactive Plotly chart comparing Historical Actuals, Model Fit, and Future AI Forecast."""
    hist_dates = hist_df["date"].dt.strftime("%Y-%m-%d").tolist()
    hist_sales = hist_df["sales"].round(2).tolist()

    fit_dates = val_fit_df["date"].dt.strftime("%Y-%m-%d").tolist()
    fit_sales = val_fit_df["predicted_sales"].round(2).tolist()

    # Connect forecast line seamlessly from the final historical date
    fc_dates = forecast_df["date"].dt.strftime("%Y-%m-%d").tolist()
    fc_sales = forecast_df["predicted_sales"].round(2).tolist()
    last_hist_date = hist_dates[-1]
    last_hist_val = hist_sales[-1]

    fig = go.Figure()

    # 1. Historical Actual Sales (Royal Navy)
    fig.add_trace(
        go.Scatter(
            x=hist_dates,
            y=hist_sales,
            mode="lines+markers",
            name="Historical Actual Sales",
            line=dict(color=OCEAN_PRIMARY, width=2.5),
            marker=dict(size=5, color=OCEAN_PRIMARY),
            hovertemplate=f"<b>%{{x}}</b><br>Actual: {CURRENCY_SYMBOL}%{{y:,.2f}}<extra></extra>",
        )
    )

    # 2. Validation Model Fit (Soft Seafoam/Teal dotted line for accuracy check)
    fig.add_trace(
        go.Scatter(
            x=fit_dates,
            y=fit_sales,
            mode="lines",
            name="Historical AI Fit (Validation)",
            line=dict(color="#14B8A6", width=2, dash="dot"),
            hovertemplate=f"<b>%{{x}}</b><br>Validation Fit: {CURRENCY_SYMBOL}%{{y:,.2f}}<extra></extra>",
        )
    )

    # 3. Future AI Forecast (Bright Sky Blue dashed + Aqua shaded region)
    fig.add_trace(
        go.Scatter(
            x=[last_hist_date] + fc_dates,
            y=[last_hist_val] + fc_sales,
            mode="lines+markers",
            name="Future AI Forecast (XGBoost)",
            line=dict(color=OCEAN_SECONDARY, width=3, dash="dash"),
            marker=dict(size=6, color=OCEAN_SECONDARY),
            fill="tozeroy",
            fillcolor="rgba(127, 231, 214, 0.25)",
            hovertemplate=f"<b>%{{x}}</b><br>Forecast: {CURRENCY_SYMBOL}%{{y:,.2f}}<extra></extra>",
        )
    )

    # Clean vertical divider marking where history ends and forecast begins
    fig.add_shape(
        type="line",
        x0=last_hist_date,
        x1=last_hist_date,
        y0=0,
        y1=1,
        yref="paper",
        line=dict(color="#64748B", width=1.5, dash="dashdot"),
    )
    fig.add_annotation(
        x=last_hist_date,
        y=1.03,
        yref="paper",
        text="Forecast Start",
        showarrow=False,
        font=dict(size=11, color=OCEAN_PRIMARY, family="Inter, sans-serif"),
    )

    fig.update_layout(
        height=390,
        margin=dict(l=55, r=20, t=35, b=45),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
        font=dict(family="Inter, Segoe UI, sans-serif", size=12, color=OCEAN_TEXT),
        legend=dict(orientation="h", yanchor="bottom", y=-0.24, xanchor="center", x=0.5),
        xaxis=dict(showgrid=False, linecolor="#CBD5E1", title="Date"),
        yaxis=dict(
            gridcolor=OCEAN_GRID,
            zerolinecolor="#CBD5E1",
            tickprefix=CURRENCY_SYMBOL,
            title=f"Daily Sales ({CURRENCY_SYMBOL})",
        ),
        hoverlabel=dict(bgcolor=OCEAN_PRIMARY, font_color="#FFFFFF"),
    )

    return fig.to_html(
        full_html=False,
        include_plotlyjs=False,
        config={"responsive": True, "displaylogo": False},
    )


def generate_sales_forecast(
    store_nbr: int,
    family: str,
    horizon_days: int = 14,
    promo_mode: str = "normal",
) -> Dict[str, Any]:
    """
    Generate recursive future sales predictions for a specific store & product category
    using the trained XGBoost pipeline, plus historical validation accuracy & business advice.
    """
    res = _load_resources()
    model = res["model"]
    val_features = res["val_features"]
    val_preds = res["val_preds"]

    # Clamp horizon to safe bounds
    horizon_days = max(7, min(int(horizon_days), 60))

    hist_df = (
        val_features[
            (val_features["store_nbr"] == store_nbr)
            & (val_features["family"] == family)
        ]
        .sort_values("date")
        .reset_index(drop=True)
    )

    if hist_df.empty:
        raise ValueError(f"No historical records found for Store {store_nbr} — {family}.")

    val_fit_df = (
        val_preds[
            (val_preds["store_nbr"] == store_nbr)
            & (val_preds["family"] == family)
        ]
        .sort_values("date")
        .reset_index(drop=True)
    )

    # Extract static store attributes and last known oil price
    last_row = hist_df.iloc[-1]
    city = str(last_row["city"])
    state = str(last_row["state"])
    store_type = str(last_row["store_type"])
    cluster = int(last_row["cluster"])
    last_oil_price = float(last_row["oil_price"])
    last_date = pd.Timestamp(last_row["date"])

    # Determine expected daily promotional count based on chosen scenario
    recent_promo_avg = float(hist_df["onpromotion"].tail(28).mean())
    if promo_mode == "none":
        expected_promo = 0.0
        promo_label = "No Promotions (0 items)"
    elif promo_mode == "boosted":
        expected_promo = round(max(recent_promo_avg * 1.5, 5.0), 1)
        promo_label = f"Boosted Promotions (~{expected_promo:.0f} items/day)"
    else:
        expected_promo = round(recent_promo_avg, 1)
        promo_label = f"Normal Recent Avg (~{expected_promo:.1f} items/day)"

    # Seed rolling sales history with real past sales (31 days)
    sales_history: List[float] = hist_df["sales"].astype(float).tolist()
    recent_28_avg = float(np.mean(sales_history[-28:]))

    forecast_rows = []
    for step in range(1, horizon_days + 1):
        future_date = last_date + pd.Timedelta(days=step)
        norm_date = future_date.normalize()

        is_nat_hol = int(norm_date in res["nat_dates"])
        is_reg_hol = int((norm_date, state) in res["reg_pairs"])
        is_loc_hol = int((norm_date, city) in res["loc_pairs"])
        is_hol = int(is_nat_hol or is_reg_hol or is_loc_hol)

        # Build strictly past-looking lag & rolling features from sales_history
        lag_1 = sales_history[-1]
        lag_7 = sales_history[-7] if len(sales_history) >= 7 else lag_1
        lag_14 = sales_history[-14] if len(sales_history) >= 14 else lag_7
        lag_28 = sales_history[-28] if len(sales_history) >= 28 else lag_14

        window_7 = sales_history[-7:]
        window_28 = sales_history[-28:]
        roll_mean_7 = float(np.mean(window_7))
        roll_std_7 = float(np.std(window_7, ddof=1)) if len(window_7) > 1 else 0.0
        roll_mean_28 = float(np.mean(window_28))

        feature_row = {
            "store_nbr": float(store_nbr),
            "cluster": float(cluster),
            "onpromotion": float(expected_promo),
            "oil_price": float(last_oil_price),
            "is_national_holiday": float(is_nat_hol),
            "is_holiday": float(is_hol),
            "year": float(future_date.year),
            "month": float(future_date.month),
            "day": float(future_date.day),
            "day_of_week": float(future_date.dayofweek),
            "week_of_year": float(future_date.isocalendar().week),
            "is_weekend": float(int(future_date.dayofweek >= 5)),
            "is_month_start": float(int(future_date.is_month_start)),
            "is_month_end": float(int(future_date.is_month_end)),
            "is_payday": float(int(future_date.day == 15 or future_date.is_month_end)),
            "sales_lag_1": float(lag_1),
            "sales_lag_7": float(lag_7),
            "sales_lag_14": float(lag_14),
            "sales_lag_28": float(lag_28),
            "rolling_mean_7": roll_mean_7,
            "rolling_std_7": roll_std_7,
            "rolling_mean_28": roll_mean_28,
            "family": family,
            "store_type": store_type,
        }

        X_step = pd.DataFrame([feature_row], columns=ALL_FEATURES)
        pred_val = float(np.clip(model.predict(X_step)[0], 0.0, None))

        # Feed prediction back into history for the next day's lag features
        sales_history.append(pred_val)

        # Compare predicted day vs. recent 28-day daily average
        if recent_28_avg > 0:
            vs_avg_pct = round(((pred_val - recent_28_avg) / recent_28_avg) * 100, 1)
        else:
            vs_avg_pct = 0.0

        tags = []
        if future_date.dayofweek >= 5:
            tags.append("Weekend")
        if is_hol:
            tags.append("Holiday")
        if future_date.day == 15 or future_date.is_month_end:
            tags.append("Payday")

        forecast_rows.append(
            {
                "date": future_date,
                "date_str": future_date.strftime("%Y-%m-%d"),
                "day_name": future_date.strftime("%A"),
                "predicted_sales": round(pred_val, 2),
                "predicted_fmt": f"{CURRENCY_SYMBOL}{pred_val:,.2f}",
                "vs_avg_pct": vs_avg_pct,
                "tags": tags,
            }
        )

    forecast_df = pd.DataFrame(forecast_rows)

    # Aggregate KPIs for this forecast run
    total_forecast = float(forecast_df["predicted_sales"].sum())
    avg_daily_forecast = float(forecast_df["predicted_sales"].mean())
    peak_idx = int(forecast_df["predicted_sales"].idxmax())
    peak_row = forecast_df.iloc[peak_idx]
    low_idx = int(forecast_df["predicted_sales"].idxmin())
    low_row = forecast_df.iloc[low_idx]

    # Compute local validation WAPE for this exact store + family over the last 31 days
    actual_sum = float(val_fit_df["actual_sales"].sum())
    if actual_sum > 0:
        local_wape = round(
            float((val_fit_df["actual_sales"] - val_fit_df["predicted_sales"]).abs().sum() / actual_sum) * 100,
            2,
        )
        local_accuracy_text = f"{local_wape}% WAPE"
    else:
        local_wape = None
        local_accuracy_text = "Zero recent sales"

    # Weekly rollup summary (Week 1, Week 2, ...)
    weekly_summary = []
    for week_num in range(0, horizon_days, 7):
        chunk = forecast_df.iloc[week_num : week_num + 7]
        week_total = float(chunk["predicted_sales"].sum())
        weekly_summary.append(
            {
                "week_label": f"Week {(week_num // 7) + 1}",
                "date_range": f"{chunk.iloc[0]['date_str']} to {chunk.iloc[-1]['date_str']}",
                "days": len(chunk),
                "total_fmt": format_indian_currency(week_total),
                "exact_fmt": f"{CURRENCY_SYMBOL}{week_total:,.2f}",
                "daily_avg_fmt": f"{CURRENCY_SYMBOL}{chunk['predicted_sales'].mean():,.2f}",
            }
        )

    # Plain-English business inventory takeaway
    if recent_28_avg > 0:
        demand_change_pct = round(((avg_daily_forecast - recent_28_avg) / recent_28_avg) * 100, 1)
    else:
        demand_change_pct = 0.0

    if demand_change_pct >= 5:
        demand_direction = f"expected to rise by +{demand_change_pct}% compared to the recent 28-day average"
        stock_action = "Consider increasing replenishment buffer ahead of peak days to avoid stockouts."
    elif demand_change_pct <= -5:
        demand_direction = f"expected to soften by {demand_change_pct}% compared to the recent 28-day average"
        stock_action = "Keep replenishment lean to reduce holding costs and perishable waste."
    else:
        demand_direction = f"tracking steady ({demand_change_pct:+.1f}%) relative to the recent 28-day average"
        stock_action = "Maintain standard weekly replenishment schedules, with extra stock before weekend peaks."

    business_summary = (
        f"For Store {store_nbr} ({city}) — {family}, daily demand over the next {horizon_days} days is "
        f"{demand_direction}. Highest demand is projected on {peak_row['day_name']} ({peak_row['date_str']}) "
        f"at {peak_row['predicted_fmt']}, while the quietest day is {low_row['day_name']} ({low_row['date_str']}). "
        f"{stock_action}"
    )

    chart_html = _build_forecast_chart(hist_df, val_fit_df, forecast_df, store_nbr, family)

    return {
        "selection": {
            "store_nbr": store_nbr,
            "city": city,
            "state": state,
            "store_type": store_type,
            "family": family,
            "horizon_days": horizon_days,
            "promo_mode": promo_mode,
            "promo_label": promo_label,
        },
        "kpis": {
            "total_forecast_fmt": format_indian_currency(total_forecast),
            "total_forecast_exact": f"{CURRENCY_SYMBOL}{total_forecast:,.2f}",
            "avg_daily_fmt": f"{CURRENCY_SYMBOL}{avg_daily_forecast:,.2f}",
            "recent_28_avg_fmt": f"{CURRENCY_SYMBOL}{recent_28_avg:,.2f}",
            "demand_change_pct": demand_change_pct,
            "peak_date": peak_row["date_str"],
            "peak_day": peak_row["day_name"],
            "peak_value_fmt": peak_row["predicted_fmt"],
            "local_accuracy_text": local_accuracy_text,
        },
        "chart_html": chart_html,
        "weekly_summary": weekly_summary,
        "daily_rows": forecast_rows,
        "business_summary": business_summary,
    }


if __name__ == "__main__":
    print("Testing recursive XGBoost forecast engine (Store 44 — GROCERY I, 14 days)...")
    result = generate_sales_forecast(store_nbr=44, family="GROCERY I", horizon_days=14)
    print("Total 14-day Forecast:", result["kpis"]["total_forecast_fmt"], f"({result['kpis']['total_forecast_exact']})")
    print("Average Daily Forecast:", result["kpis"]["avg_daily_fmt"])
    print("Peak Day:", result["kpis"]["peak_day"], result["kpis"]["peak_date"], "->", result["kpis"]["peak_value_fmt"])
    print("Local 31-day Validation Accuracy:", result["kpis"]["local_accuracy_text"])
    print("Business Insight:", result["business_summary"])