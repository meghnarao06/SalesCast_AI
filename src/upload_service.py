from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import plotly.graph_objects as go
from werkzeug.utils import secure_filename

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
UPLOADS_DIR = BASE_DIR / "data" / "uploads"

ALLOWED_EXTENSIONS = {".csv", ".xlsx"}
REQUIRED_COLUMNS = {"date", "sales"}


def _read_tabular_file(file_path: Path) -> Tuple[Optional[pd.DataFrame], Optional[str]]:
    """Read a .csv or .xlsx file safely and return (DataFrame, error_message)."""
    ext = file_path.suffix.lower()

    if ext == ".xls":
        return None, (
            "Legacy '.xls' files are not supported. Please re-save your spreadsheet as "
            "'.xlsx' (Excel Workbook) or '.csv' and upload again."
        )
    if ext not in ALLOWED_EXTENSIONS:
        return None, (
            f"Unsupported file type '{ext}'. Please upload a '.csv' or '.xlsx' retail sales file."
        )

    try:
        if ext == ".csv":
            df = pd.read_csv(file_path)
        else:
            df = pd.read_excel(file_path, engine="openpyxl")
    except Exception as exc:
        return None, f"Could not read the uploaded file. Check that it is not corrupted or password-protected ({exc})."

    if df.empty or len(df.columns) == 0:
        return None, "The uploaded file contains 0 rows of data. Please upload a populated retail dataset."

    return df, None


def _build_uploaded_trend_chart(daily_df: pd.DataFrame) -> str:
    """Build an Ocean Breeze Plotly sales trend chart for the uploaded dataset."""
    dates = daily_df["date"].dt.strftime("%Y-%m-%d").tolist()
    values = daily_df["sales"].round(2).tolist()
    hover_fmt = [format_indian_currency(v) for v in values]

    fig = go.Figure(
        data=[
            go.Scatter(
                x=dates,
                y=values,
                customdata=hover_fmt,
                mode="lines+markers" if len(dates) <= 90 else "lines",
                name="Uploaded Daily Sales",
                line=dict(color=OCEAN_PRIMARY, width=2.4),
                marker=dict(color=OCEAN_SECONDARY, size=5),
                fill="tozeroy",
                fillcolor="rgba(127, 231, 214, 0.28)",
                hovertemplate="<b>%{x}</b><br>Total Sales: %{customdata}<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        height=310,
        margin=dict(l=55, r=20, t=15, b=40),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
        font=dict(family="Inter, Segoe UI, sans-serif", size=12, color=OCEAN_TEXT),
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


def analyze_uploaded_file(
    file_path: Path,
    original_filename: str,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """
    Validate a retail sales CSV/Excel file and return a complete inspection report:
    KPIs, data quality checks, column schema, 15-row preview, and Plotly trend chart.
    """
    df, read_err = _read_tabular_file(file_path)
    if read_err or df is None:
        return None, read_err

    # Map lowercased stripped column names -> original column names for flexible matching
    col_map = {str(col).strip().lower(): col for col in df.columns}
    missing_req = REQUIRED_COLUMNS - set(col_map.keys())
    if missing_req:
        found_list = ", ".join(str(c) for c in df.columns[:10])
        return None, (
            f"Missing required column(s): {', '.join(sorted(missing_req))}. "
            f"Your file must contain at least 'date' and 'sales' columns. "
            f"Columns found: [{found_list}]."
        )

    date_col = col_map["date"]
    sales_col = col_map["sales"]

    parsed_dates = pd.to_datetime(df[date_col], errors="coerce")
    invalid_date_count = int(parsed_dates.isna().sum())
    if invalid_date_count == len(df):
        return None, (
            f"Column '{date_col}' could not be parsed as valid dates. "
            "Use a standard date format such as YYYY-MM-DD (e.g., 2026-01-15)."
        )

    parsed_sales = pd.to_numeric(df[sales_col], errors="coerce")
    invalid_sales_count = int(parsed_sales.isna().sum())
    if invalid_sales_count == len(df):
        return None, (
            f"Column '{sales_col}' contains no valid numeric values. "
            "Remove currency symbols or text so 'sales' contains pure numbers."
        )

    # Core statistics
    file_size_kb = file_path.stat().st_size / 1024.0
    row_count = int(len(df))
    col_count = int(len(df.columns))
    duplicate_rows = int(df.duplicated().sum())
    total_missing_cells = int(df.isna().sum().sum())
    negative_sales_count = int((parsed_sales < 0).sum())
    zero_sales_count = int((parsed_sales == 0).sum())

    total_sales = float(parsed_sales.fillna(0).sum())
    min_date = parsed_dates.min().date()
    max_date = parsed_dates.max().date()
    unique_dates = int(parsed_dates.nunique())
    avg_daily_sales = total_sales / unique_dates if unique_dates > 0 else 0.0
    date_range_str = f"{min_date} to {max_date}"

    # Optional retail dimensions (store & product category)
    store_col = next((col_map[k] for k in ("store_nbr", "store", "store_id") if k in col_map), None)
    family_col = next((col_map[k] for k in ("family", "category", "product_category", "product") if k in col_map), None)
    num_stores = int(df[store_col].nunique()) if store_col else None
    num_families = int(df[family_col].nunique()) if family_col else None

    # Data quality checklist
    checks: List[Dict[str, str]] = [
        {
            "label": "Required Columns ('date' & 'sales')",
            "status": "pass",
            "detail": f"Detected '{date_col}' and '{sales_col}' cleanly.",
        },
        {
            "label": "Date Format Integrity",
            "status": "pass" if invalid_date_count == 0 else "warn",
            "detail": (
                f"All {row_count:,} dates parsed cleanly ({unique_dates:,} unique days)."
                if invalid_date_count == 0
                else f"{invalid_date_count:,} rows had unparseable or blank dates."
            ),
        },
        {
            "label": "Numeric Sales Validation",
            "status": "pass" if invalid_sales_count == 0 and negative_sales_count == 0 else "warn",
            "detail": (
                f"All sales values are valid and non-negative ({zero_sales_count:,} zero-sales rows)."
                if invalid_sales_count == 0 and negative_sales_count == 0
                else f"Found {invalid_sales_count:,} non-numeric and {negative_sales_count:,} negative sales values."
            ),
        },
        {
            "label": "Missing Values Check",
            "status": "pass" if total_missing_cells == 0 else "warn",
            "detail": (
                "Zero missing cells across all columns."
                if total_missing_cells == 0
                else f"Detected {total_missing_cells:,} blank/NaN cells across the dataset."
            ),
        },
        {
            "label": "Duplicate Rows Check",
            "status": "pass" if duplicate_rows == 0 else "warn",
            "detail": (
                "No duplicate rows detected."
                if duplicate_rows == 0
                else f"Detected {duplicate_rows:,} exact duplicate rows."
            ),
        },
    ]

    warning_count = sum(1 for c in checks if c["status"] == "warn")
    quality_status = "Clean" if warning_count == 0 else f"{warning_count} Warning(s)"

    # Column schema summary
    schema_rows = [
        {
            "column": str(col),
            "dtype": str(df[col].dtype),
            "missing_count": int(df[col].isna().sum()),
            "missing_pct": round(float(df[col].isna().mean() * 100), 2),
            "unique_values": int(df[col].nunique()),
        }
        for col in df.columns
    ]

    # Clean preview of first 15 rows (replace NaN with '—' for neat HTML rendering)
    preview_df = df.head(15).copy()
    preview_columns = [str(c) for c in preview_df.columns]
    preview_rows = [
        ["—" if pd.isna(val) else str(val) for val in row]
        for row in preview_df.itertuples(index=False, name=None)
    ]

    # Build instant daily trend chart from valid date+sales rows
    valid_series = pd.DataFrame({"date": parsed_dates, "sales": parsed_sales}).dropna()
    daily_agg = valid_series.groupby("date", as_index=False)["sales"].sum().sort_values("date")
    trend_chart_html = _build_uploaded_trend_chart(daily_agg) if not daily_agg.empty else ""

    report = {
        "file_info": {
            "original_filename": original_filename,
            "file_size_kb": round(file_size_kb, 1),
            "row_count": row_count,
            "row_count_fmt": f"{row_count:,}",
            "col_count": col_count,
            "date_range": date_range_str,
            "unique_dates": unique_dates,
            "total_sales": round(total_sales, 2),
            "total_sales_fmt": format_indian_currency(total_sales),
            "avg_daily_fmt": format_indian_currency(avg_daily_sales),
            "num_stores": num_stores,
            "num_families": num_families,
            "quality_status": quality_status,
            "warning_count": warning_count,
        },
        "checks": checks,
        "schema_rows": schema_rows,
        "preview_columns": preview_columns,
        "preview_rows": preview_rows,
        "trend_chart_html": trend_chart_html,
    }
    return report, None


def save_and_validate_upload(file_storage) -> Tuple[Optional[Dict[str, Any]], Optional[str], Optional[str]]:
    """
    Save an uploaded Flask FileStorage object to data/uploads/, validate it,
    and delete it automatically if validation fails so junk files never pile up.
    Returns (report_dict, stored_filename, error_message).
    """
    if file_storage is None or not file_storage.filename:
        return None, None, "No file selected. Please choose a '.csv' or '.xlsx' file to upload."

    original_name = file_storage.filename
    safe_name = secure_filename(original_name)
    if not safe_name:
        return None, None, "Invalid filename. Please rename your file using standard letters and numbers."

    ext = Path(safe_name).suffix.lower()
    if ext == ".xls":
        return None, None, (
            "Legacy '.xls' files are not supported. Please save your Excel file as '.xlsx' or '.csv'."
        )
    if ext not in ALLOWED_EXTENSIONS:
        return None, None, (
            f"Unsupported file format '{ext}'. Only '.csv' and '.xlsx' files are accepted."
        )

    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    stored_filename = f"{timestamp}_{safe_name}"
    saved_path = UPLOADS_DIR / stored_filename
    file_storage.save(saved_path)

    report, error_msg = analyze_uploaded_file(saved_path, original_name)
    if error_msg:
        # Remove invalid file from disk immediately
        saved_path.unlink(missing_ok=True)
        return None, None, error_msg

    return report, stored_filename, None


def generate_sample_template_csv() -> str:
    """
    Generate a small, clearly labeled sample retail CSV template (30 days x 2 categories)
    so users can verify the exact upload schema and test Page 3 immediately.
    """
    dates = pd.date_range(start="2026-01-01", periods=30, freq="D")
    rows = []
    for idx, dt in enumerate(dates):
        is_weekend = dt.dayofweek >= 5
        boost = 1.35 if is_weekend else 1.0
        rows.append(
            {
                "date": dt.strftime("%Y-%m-%d"),
                "store_nbr": 1,
                "family": "GROCERY I",
                "sales": round((8200 + (idx % 5) * 350) * boost, 2),
                "onpromotion": 12 if is_weekend else 5,
            }
        )
        rows.append(
            {
                "date": dt.strftime("%Y-%m-%d"),
                "store_nbr": 1,
                "family": "BEVERAGES",
                "sales": round((5100 + (idx % 4) * 280) * boost, 2),
                "onpromotion": 8 if is_weekend else 3,
            }
        )
    return pd.DataFrame(rows).to_csv(index=False)