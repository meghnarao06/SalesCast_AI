import matplotlib
matplotlib.use("Agg")

from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from openpyxl import Workbook
from openpyxl.chart import LineChart, Reference
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

from src.analytics_service import (
    OCEAN_PRIMARY,
    OCEAN_SECONDARY,
    OCEAN_TERTIARY,
    OCEAN_TEXT,
    get_dashboard_data,
)
from src.forecast_service import generate_sales_forecast
from src.model_performance_service import get_model_performance_data
from src.product_performance_service import get_product_performance_data
from src.sales_analytics_service import get_sales_analytics_data

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
REPORTS_DIR = BASE_DIR / "reports"
EXPORTS_DIR = REPORTS_DIR / "exports"
EDA_CHARTS_DIR = REPORTS_DIR / "eda_charts"

# Ocean Breeze styles for OpenPyXL (hex codes without '#')
FILL_NAVY = PatternFill(start_color="0B3D91", end_color="0B3D91", fill_type="solid")
FILL_SKY = PatternFill(start_color="3BA7F2", end_color="3BA7F2", fill_type="solid")
FILL_ICE = PatternFill(start_color="E8F6FF", end_color="E8F6FF", fill_type="solid")
FILL_WHITE = PatternFill(start_color="FFFFFF", end_color="FFFFFF", fill_type="solid")

FONT_TITLE = Font(name="Calibri", size=14, bold=True, color="FFFFFF")
FONT_SUBTITLE = Font(name="Calibri", size=10, italic=True, color="0B3D91")
FONT_HEADER = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
FONT_BODY = Font(name="Calibri", size=10, color="1E293B")
FONT_BOLD = Font(name="Calibri", size=10, bold=True, color="0B3D91")

THIN_BORDER = Border(
    left=Side(style="thin", color="D4E8F7"),
    right=Side(style="thin", color="D4E8F7"),
    top=Side(style="thin", color="D4E8F7"),
    bottom=Side(style="thin", color="D4E8F7"),
)


def _pdf_safe(text: Any) -> str:
    """Replace '₹' with 'INR ' inside Matplotlib PDFs to avoid missing-glyph boxes."""
    return str(text).replace("₹", "INR ")


def _style_sheet_banner(ws, title: str, subtitle: str, num_cols: int) -> None:
    """Create a branded Ocean Breeze banner across rows 1-2 of an Excel sheet."""
    last_col = get_column_letter(max(num_cols, 2))
    ws.merge_cells(f"A1:{last_col}1")
    ws["A1"] = title
    ws["A1"].font = FONT_TITLE
    ws["A1"].fill = FILL_NAVY
    ws["A1"].alignment = Alignment(horizontal="left", vertical="center", indent=1)
    ws.row_dimensions[1].height = 28

    ws.merge_cells(f"A2:{last_col}2")
    ws["A2"] = subtitle
    ws["A2"].font = FONT_SUBTITLE
    ws["A2"].fill = FILL_ICE
    ws["A2"].alignment = Alignment(horizontal="left", vertical="center", indent=1)
    ws.row_dimensions[2].height = 20


def _write_styled_table(ws, start_row: int, headers: List[str], rows: List[List[Any]]) -> int:
    """Write a formatted Ocean Breeze table and return the last written row number."""
    for col_idx, header in enumerate(headers, start=1):
        cell = ws.cell(row=start_row, column=col_idx, value=header)
        cell.font = FONT_HEADER
        cell.fill = FILL_NAVY
        cell.alignment = Alignment(horizontal="center", vertical="center")
        cell.border = THIN_BORDER
    ws.row_dimensions[start_row].height = 22

    for r_offset, row_values in enumerate(rows, start=1):
        row_num = start_row + r_offset
        row_fill = FILL_ICE if r_offset % 2 == 0 else FILL_WHITE
        for col_idx, val in enumerate(row_values, start=1):
            cell = ws.cell(row=row_num, column=col_idx, value=val)
            cell.font = FONT_BODY
            cell.fill = row_fill
            cell.border = THIN_BORDER
            if isinstance(val, (int, float)):
                cell.alignment = Alignment(horizontal="right", vertical="center")
            else:
                cell.alignment = Alignment(horizontal="left", vertical="center")

    return start_row + len(rows)


def _auto_fit_columns(ws, min_width: int = 12, max_width: int = 42) -> None:
    """Resize every column cleanly to fit its longest text."""
    for col in ws.columns:
        col_letter = get_column_letter(col[0].column)
        longest = 0
        for cell in col:
            # Skip merged banner rows (rows 1-2) when sizing individual columns
            if cell.row <= 2:
                continue
            val = "" if cell.value is None else str(cell.value)
            longest = max(longest, len(val))
        ws.column_dimensions[col_letter].width = max(min_width, min(longest + 4, max_width))


def generate_analytics_excel_report() -> Path:
    """
    Create a 4-sheet formatted Excel workbook:
      1. Executive Summary
      2. Model Benchmarks
      3. Product ABC Matrix
      4. Top 10 Stores
    """
    EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
    dash = get_dashboard_data()
    perf = get_model_performance_data()
    prod = get_product_performance_data()
    analytics = get_sales_analytics_data()

    wb = Workbook()
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M")

    # ---- Sheet 1: Executive Summary ----
    ws1 = wb.active
    ws1.title = "Executive Summary"
    _style_sheet_banner(
        ws1,
        "SalesCast AI — Executive Retail Analytics Report",
        f"Generated: {generated_at} | Dataset: {dash['kpis']['date_min']} to {dash['kpis']['date_max']} | INR (₹)",
        num_cols=3,
    )
    kpi_rows = [
        ["Total Historical Sales", dash["kpis"]["total_sales_fmt"], f"Exact: {dash['kpis']['total_sales_exact']}"],
        ["Average Daily Sales", dash["kpis"]["avg_daily_sales_fmt"], f"Across {dash['kpis']['unique_dates']} trading days"],
        ["Retail Store Network", f"{dash['kpis']['num_stores']} Stores", f"{dash['kpis']['num_cities']} cities, {dash['kpis']['num_families']} product families"],
        ["Best Product Category", dash["kpis"]["best_category"], f"{dash['kpis']['best_category_share']}% of total sales"],
        ["YoY Sales Growth (YTD)", f"+{dash['kpis']['yoy_growth_pct']}%", "Jan 1 – Aug 15 (2017 vs. 2016)"],
        ["Winning AI Model", dash["kpis"]["best_model_name"], f"Validation WAPE: {dash['kpis']['best_model_wape']}%"],
        ["Peak Sales Month", dash["insights"]["peak_month"], dash["insights"]["peak_month_fmt"]],
        ["Busiest Day of Week", dash["insights"]["busiest_day"], f"Avg {dash['insights']['busiest_day_fmt']}/day vs. quietest {dash['insights']['quietest_day']}"],
        ["National Holiday Lift", f"+{dash['insights']['holiday_lift_pct']}%", "Average daily network boost on national holidays"],
        ["Promotion Signal", f"+{dash['insights']['promo_lift_pct']}%", "Average volume difference on promoted category records"],
    ]
    _write_styled_table(ws1, 4, ["Metric / Business Insight", "Value", "Context"], kpi_rows)
    _auto_fit_columns(ws1)

    # ---- Sheet 2: Model Benchmarks ----
    ws2 = wb.create_sheet("Model Benchmarks")
    _style_sheet_banner(
        ws2,
        "SalesCast AI — Chronological Validation Model Comparison",
        f"Unseen validation window: {perf['kpis']['val_start']} to {perf['kpis']['val_end']} ({perf['kpis']['val_rows_fmt']} rows)",
        num_cols=7,
    )
    model_rows = [
        [
            m["rank"],
            m["model"],
            m["mae_fmt"],
            m["rmse_fmt"],
            f"{m['wape_pct']}%",
            f"{m['accuracy_pct']}%",
            f"{m['train_seconds']}s",
        ]
        for m in perf["models_table"]
    ]
    _write_styled_table(
        ws2,
        4,
        ["Rank", "Model", "MAE (₹)", "RMSE (₹)", "WAPE (%)", "Volume Accuracy", "Train Time"],
        model_rows,
    )
    _auto_fit_columns(ws2)

    # ---- Sheet 3: Product ABC Matrix ----
    ws3 = wb.create_sheet("Product ABC Matrix")
    _style_sheet_banner(
        ws3,
        "SalesCast AI — All 33 Product Categories (ABC Inventory Tiers)",
        "Tier A = Top 80% cumulative sales | Tier B = Next 15% | Tier C = Bottom 5%",
        num_cols=8,
    )
    prod_rows = [
        [
            c["rank"],
            c["family"],
            c["abc_tier"],
            c["total_sales_fmt"],
            f"{c['share_pct']}%",
            c["avg_daily_fmt"],
            f"{c['active_rate_pct']}%",
            f"{c['weekend_lift_pct']:+.1f}%",
        ]
        for c in prod["categories_table"]
    ]
    _write_styled_table(
        ws3,
        4,
        ["Rank", "Product Family", "ABC Tier", "Total Sales (₹)", "Share %", "Avg Daily (₹)", "Active Days %", "Weekend Lift"],
        prod_rows,
    )
    _auto_fit_columns(ws3)

    # ---- Sheet 4: Top 10 Stores ----
    ws4 = wb.create_sheet("Top Stores")
    _style_sheet_banner(
        ws4,
        "SalesCast AI — Top 10 Performing Stores",
        "Cumulative historical sales across the Corporación Favorita retail network",
        num_cols=6,
    )
    store_rows = [
        [
            s["rank"],
            f"Store {s['store_nbr']}",
            s["city"],
            s["state"],
            s["store_type"],
            s["sales_fmt"],
        ]
        for s in analytics["store_table"]
    ]
    _write_styled_table(
        ws4,
        4,
        ["Rank", "Store", "City", "State", "Type", "Total Sales (₹)"],
        store_rows,
    )
    _auto_fit_columns(ws4)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = EXPORTS_DIR / f"SalesCast_Analytics_Report_{timestamp}.xlsx"
    wb.save(output_path)
    return output_path


def generate_forecast_excel_report(
    store_nbr: int,
    family: str,
    horizon_days: int = 14,
    promo_mode: str = "normal",
) -> Path:
    """
    Create a custom multi-sheet AI Forecast Excel workbook with a native Excel LineChart.
    """
    EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
    fc = generate_sales_forecast(
        store_nbr=store_nbr,
        family=family,
        horizon_days=horizon_days,
        promo_mode=promo_mode,
    )

    wb = Workbook()
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M")
    sel = fc["selection"]

    # ---- Sheet 1: Forecast Summary & Weekly Rollup ----
    ws1 = wb.active
    ws1.title = "Forecast Summary"
    _style_sheet_banner(
        ws1,
        f"SalesCast AI — Demand Forecast: Store {sel['store_nbr']} ({sel['city']}) · {sel['family']}",
        f"Generated: {generated_at} | Model: XGBoost Regressor | Horizon: {sel['horizon_days']} Days | Scenario: {sel['promo_label']}",
        num_cols=5,
    )

    summary_rows = [
        ["Store & Location", f"Store {sel['store_nbr']} — {sel['city']}, {sel['state']} (Type {sel['store_type']})"],
        ["Product Category", sel["family"]],
        ["Forecast Horizon", f"{sel['horizon_days']} Days"],
        ["Promotion Scenario", sel["promo_label"]],
        ["Total Predicted Sales", f"{fc['kpis']['total_forecast_fmt']} ({fc['kpis']['total_forecast_exact']})"],
        ["Average Daily Forecast", f"{fc['kpis']['avg_daily_fmt']} ({fc['kpis']['demand_change_pct']:+.1f}% vs. 28-day avg)"],
        ["Peak Forecast Day", f"{fc['kpis']['peak_day']} ({fc['kpis']['peak_date']}) — {fc['kpis']['peak_value_fmt']}"],
        ["Segment 31-Day Validation Error", fc["kpis"]["local_accuracy_text"]],
        ["Inventory Recommendation", fc["business_summary"]],
    ]
    last_summary_row = _write_styled_table(ws1, 4, ["Forecast Parameter / KPI", "Value"], summary_rows)

    # Weekly Rollup Table right below summary
    weekly_start = last_summary_row + 2
    ws1.cell(row=weekly_start - 1, column=1, value="Weekly Forecast Rollup").font = FONT_BOLD
    weekly_rows = [
        [w["week_label"], w["date_range"], w["days"], w["daily_avg_fmt"], w["exact_fmt"]]
        for w in fc["weekly_summary"]
    ]
    _write_styled_table(
        ws1,
        weekly_start,
        ["Period", "Date Window", "Days", "Daily Avg (₹)", "Weekly Total (₹)"],
        weekly_rows,
    )
    _auto_fit_columns(ws1, max_width=58)

    # ---- Sheet 2: Daily Forecast Schedule + Native Excel Line Chart ----
    ws2 = wb.create_sheet("Daily Forecast")
    _style_sheet_banner(
        ws2,
        f"Daily AI Forecast Schedule — Store {sel['store_nbr']} · {sel['family']}",
        f"Recursive XGBoost predictions for the next {sel['horizon_days']} days in INR (₹)",
        num_cols=5,
    )
    daily_table_rows = [
        [
            r["date_str"],
            r["day_name"],
            ", ".join(r["tags"]) if r["tags"] else "Regular Day",
            float(r["predicted_sales"]),
            f"{r['vs_avg_pct']:+.1f}%",
        ]
        for r in fc["daily_rows"]
    ]
    last_daily_row = _write_styled_table(
        ws2,
        4,
        ["Date", "Day of Week", "Calendar Signals", "Predicted Sales (₹)", "vs. 28-Day Avg"],
        daily_table_rows,
    )

    # Apply native INR numeric format to Predicted Sales column
    for row_num in range(5, last_daily_row + 1):
        ws2.cell(row=row_num, column=4).number_format = "₹#,##0.00"

    _auto_fit_columns(ws2)

    # Embed native Excel LineChart right next to the daily table
    chart = LineChart()
    chart.title = f"{sel['horizon_days']}-Day AI Forecast: Store {sel['store_nbr']} ({sel['family']})"
    chart.style = 10
    chart.y_axis.title = "Predicted Sales (₹)"
    chart.x_axis.title = "Date"
    chart.width = 18
    chart.height = 10

    data_ref = Reference(ws2, min_col=4, min_row=4, max_row=last_daily_row)
    cats_ref = Reference(ws2, min_col=1, min_row=5, max_row=last_daily_row)
    chart.add_data(data_ref, titles_from_data=True)
    chart.set_categories(cats_ref)
    if chart.series:
        chart.series[0].graphicalProperties.line.solidFill = "0B3D91"
        chart.series[0].graphicalProperties.line.width = 24000  # ~2 pt line
    ws2.add_chart(chart, "G4")

    safe_fam = sel["family"].replace("/", "_").replace(" ", "_")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = EXPORTS_DIR / f"SalesCast_Forecast_Store{store_nbr}_{safe_fam}_{horizon_days}d_{timestamp}.xlsx"
    wb.save(output_path)
    return output_path


def generate_executive_pdf_report(
    store_nbr: int = 44,
    family: str = "GROCERY I",
    horizon_days: int = 14,
    promo_mode: str = "normal",
) -> Path:
    """
    Generate a clean 2-page Ocean Breeze Executive PDF Report using Matplotlib PdfPages:
      Page 1: Executive KPIs, 4-Model Benchmark Table & Top 8 Categories
      Page 2: Selected Store/Category AI Forecast Chart, Weekly Rollup & Business Takeaway
    """
    EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
    dash = get_dashboard_data()
    perf = get_model_performance_data()
    prod = get_product_performance_data()
    fc = generate_sales_forecast(
        store_nbr=store_nbr,
        family=family,
        horizon_days=horizon_days,
        promo_mode=promo_mode,
    )

    safe_fam = family.replace("/", "_").replace(" ", "_")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = EXPORTS_DIR / f"SalesCast_Executive_Report_Store{store_nbr}_{safe_fam}_{timestamp}.pdf"
    generated_at = datetime.now().strftime("%d %b %Y, %I:%M %p")

    with PdfPages(output_path) as pdf:
        # ==================================================================
        # PAGE 1: Executive KPIs + Model Benchmarks + Top 8 Product Families
        # ==================================================================
        fig1 = plt.figure(figsize=(8.27, 11.69), facecolor="#FFFFFF")  # A4 Portrait

        # Top Ocean Breeze Header Banner
        banner_ax = fig1.add_axes([0.0, 0.90, 1.0, 0.10], facecolor=OCEAN_PRIMARY)
        banner_ax.set_xticks([])
        banner_ax.set_yticks([])
        for spine in banner_ax.spines.values():
            spine.set_visible(False)
        banner_ax.text(0.05, 0.62, "SalesCast AI — Executive Analytics & Forecast Report",
                       color="#FFFFFF", fontsize=15, fontweight="bold", transform=banner_ax.transAxes)
        banner_ax.text(0.05, 0.25,
                       f"Generated: {generated_at}   |   Historical Span: {dash['kpis']['date_min']} to {dash['kpis']['date_max']}   |   Values in INR",
                       color=OCEAN_TERTIARY, fontsize=9, transform=banner_ax.transAxes)

        # KPI Grid (6 clean cards across 2 rows x 3 cols)
        kpi_cards = [
            ("TOTAL HISTORICAL SALES", _pdf_safe(dash["kpis"]["total_sales_fmt"]), f"{dash['kpis']['total_records_fmt']} records"),
            ("AVERAGE DAILY SALES", _pdf_safe(dash["kpis"]["avg_daily_sales_fmt"]), f"{dash['kpis']['unique_dates']} trading days"),
            ("ACTIVE RETAIL NETWORK", f"{dash['kpis']['num_stores']} Stores", f"{dash['kpis']['num_cities']} cities · {dash['kpis']['num_families']} families"),
            ("BEST PRODUCT CATEGORY", dash["kpis"]["best_category"], f"{dash['kpis']['best_category_share']}% revenue share"),
            ("YOY GROWTH (YTD)", f"+{dash['kpis']['yoy_growth_pct']}%", "Jan–Aug 2017 vs. 2016"),
            ("WINNING AI MODEL", perf["kpis"]["best_model"], f"WAPE: {perf['kpis']['best_wape']}% (-{perf['kpis']['wape_reduction_pct']}% vs baseline)"),
        ]

        for idx, (label, value, note) in enumerate(kpi_cards):
            row = idx // 3
            col = idx % 3
            left = 0.05 + col * 0.31
            bottom = 0.77 - row * 0.105
            card_ax = fig1.add_axes([left, bottom, 0.285, 0.088], facecolor="#F4FAFF")
            card_ax.set_xticks([])
            card_ax.set_yticks([])
            for sp_name, spine in card_ax.spines.items():
                spine.set_edgecolor(OCEAN_SECONDARY if sp_name == "top" else "#D4E8F7")
                spine.set_linewidth(2.5 if sp_name == "top" else 0.9)
            card_ax.text(0.07, 0.72, label, fontsize=7.5, fontweight="bold", color="#64748B", transform=card_ax.transAxes)
            card_ax.text(0.07, 0.36, value, fontsize=11.5, fontweight="bold", color=OCEAN_PRIMARY, transform=card_ax.transAxes)
            card_ax.text(0.07, 0.12, note, fontsize=7.5, color="#475569", transform=card_ax.transAxes)

        # Section: Model Comparison Table
        fig1.text(0.05, 0.625, "1. Chronological Validation — ML Model Comparison", fontsize=11.5, fontweight="bold", color=OCEAN_PRIMARY)
        fig1.text(0.05, 0.605, f"Evaluated on unseen window {perf['kpis']['val_start']} to {perf['kpis']['val_end']} ({perf['kpis']['val_rows_fmt']} records)",
                  fontsize=8.5, color="#64748B")

        tbl1_ax = fig1.add_axes([0.05, 0.43, 0.90, 0.16])
        tbl1_ax.axis("off")
        m_headers = ["Rank", "Model", "MAE", "RMSE", "WAPE", "Accuracy", "Train Time"]
        m_data = [
            [
                f"#{m['rank']}",
                m["model"],
                _pdf_safe(m["mae_fmt"]),
                _pdf_safe(m["rmse_fmt"]),
                f"{m['wape_pct']}%",
                f"{m['accuracy_pct']}%",
                f"{m['train_seconds']}s",
            ]
            for m in perf["models_table"]
        ]
        table1 = tbl1_ax.table(cellText=m_data, colLabels=m_headers, loc="center", cellLoc="center")
        table1.auto_set_font_size(False)
        table1.set_fontsize(8.5)
        table1.scale(1.0, 1.55)
        for (r, c), cell in table1.get_celld().items():
            cell.set_edgecolor("#D4E8F7")
            if r == 0:
                cell.set_facecolor(OCEAN_PRIMARY)
                cell.set_text_props(color="#FFFFFF", fontweight="bold")
            elif r == 1:
                cell.set_facecolor("#E8F6FF")
                cell.set_text_props(color=OCEAN_PRIMARY, fontweight="bold")
            else:
                cell.set_facecolor("#FFFFFF" if r % 2 == 1 else "#F8FBFF")
                cell.set_text_props(color=OCEAN_TEXT)

        # Section: Top 8 Product Categories Bar Chart
        fig1.text(0.05, 0.385, "2. Top 8 Revenue-Driving Product Categories (ABC Tier A & B)", fontsize=11.5, fontweight="bold", color=OCEAN_PRIMARY)
        cat_ax = fig1.add_axes([0.23, 0.08, 0.72, 0.28], facecolor="#FFFFFF")
        top8 = prod["categories_table"][:8][::-1]
        cat_names = [c["family"] for c in top8]
        cat_vals_cr = [round(c["total_sales"] / 10_000_000, 2) for c in top8]
        bars = cat_ax.barh(cat_names, cat_vals_cr, color=OCEAN_SECONDARY, edgecolor=OCEAN_PRIMARY, linewidth=0.5)
        for bar, val in zip(bars, cat_vals_cr):
            cat_ax.text(val + 0.4, bar.get_y() + bar.get_height() / 2, f"INR {val:.2f} Cr",
                        va="center", fontsize=8, color=OCEAN_PRIMARY, fontweight="bold")
        cat_ax.set_xlim(0, max(cat_vals_cr) * 1.24)
        cat_ax.set_xlabel("Cumulative Sales (INR Crores)", fontsize=8.5, color=OCEAN_TEXT)
        cat_ax.tick_params(labelsize=8, colors=OCEAN_TEXT)
        cat_ax.grid(axis="x", color="#E2EEF8", linestyle="--", linewidth=0.7)
        cat_ax.set_axisbelow(True)
        for sp in ("top", "right"):
            cat_ax.spines[sp].set_visible(False)

        fig1.text(0.05, 0.025, "SalesCast AI | Page 1 of 2 — Executive Retail Analytics", fontsize=8, color="#64748B")
        pdf.savefig(fig1)
        plt.close(fig1)

        # ==================================================================
        # PAGE 2: Custom AI Forecast Chart + Weekly Rollup + Inventory Advice
        # ==================================================================
        fig2 = plt.figure(figsize=(8.27, 11.69), facecolor="#FFFFFF")
        sel = fc["selection"]

        banner2 = fig2.add_axes([0.0, 0.90, 1.0, 0.10], facecolor=OCEAN_PRIMARY)
        banner2.set_xticks([])
        banner2.set_yticks([])
        for spine in banner2.spines.values():
            spine.set_visible(False)
        banner2.text(0.05, 0.62, f"AI Demand Forecast — Store {sel['store_nbr']} ({sel['city']}) · {sel['family']}",
                     color="#FFFFFF", fontsize=14, fontweight="bold", transform=banner2.transAxes)
        banner2.text(0.05, 0.25,
                     f"Horizon: {sel['horizon_days']} Days   |   Scenario: {sel['promo_label']}   |   Segment Validation: {fc['kpis']['local_accuracy_text']}",
                     color=OCEAN_TERTIARY, fontsize=9, transform=banner2.transAxes)

        # Forecast Summary Strip (3 cards)
        fc_cards = [
            (f"{sel['horizon_days']}-DAY TOTAL FORECAST", _pdf_safe(fc["kpis"]["total_forecast_fmt"]), _pdf_safe(fc["kpis"]["total_forecast_exact"])),
            ("AVERAGE DAILY FORECAST", _pdf_safe(fc["kpis"]["avg_daily_fmt"]), f"{fc['kpis']['demand_change_pct']:+.1f}% vs. recent 28-day avg"),
            ("PEAK FORECAST DAY", _pdf_safe(fc["kpis"]["peak_value_fmt"]), f"{fc['kpis']['peak_day']} ({fc['kpis']['peak_date']})"),
        ]
        for idx, (label, value, note) in enumerate(fc_cards):
            left = 0.05 + idx * 0.31
            c_ax = fig2.add_axes([left, 0.77, 0.285, 0.095], facecolor="#F4FAFF")
            c_ax.set_xticks([])
            c_ax.set_yticks([])
            for sp_name, spine in c_ax.spines.items():
                spine.set_edgecolor(OCEAN_PRIMARY if sp_name == "top" else "#D4E8F7")
                spine.set_linewidth(2.5 if sp_name == "top" else 0.9)
            c_ax.text(0.07, 0.72, label, fontsize=7.5, fontweight="bold", color="#64748B", transform=c_ax.transAxes)
            c_ax.text(0.07, 0.38, value, fontsize=11.5, fontweight="bold", color=OCEAN_PRIMARY, transform=c_ax.transAxes)
            c_ax.text(0.07, 0.13, note, fontsize=7.5, color="#475569", transform=c_ax.transAxes)

        # Matplotlib Forecast Line Chart
        fig2.text(0.05, 0.725, f"1. Projected Daily Demand Curve ({sel['horizon_days']}-Day XGBoost Forecast)",
                  fontsize=11.5, fontweight="bold", color=OCEAN_PRIMARY)
        fc_ax = fig2.add_axes([0.11, 0.44, 0.84, 0.26], facecolor="#FFFFFF")
        fc_dates = [r["date_str"][5:] for r in fc["daily_rows"]]  # MM-DD for clean x-axis
        fc_vals = [r["predicted_sales"] for r in fc["daily_rows"]]
        fc_ax.plot(range(len(fc_dates)), fc_vals, color=OCEAN_PRIMARY, linewidth=2.2, marker="o", markersize=4, label="Predicted Daily Sales")
        fc_ax.fill_between(range(len(fc_dates)), fc_vals, color=OCEAN_TERTIARY, alpha=0.28)
        step = max(1, len(fc_dates) // 10)
        fc_ax.set_xticks(range(0, len(fc_dates), step))
        fc_ax.set_xticklabels([fc_dates[i] for i in range(0, len(fc_dates), step)], rotation=30, ha="right", fontsize=8)
        fc_ax.set_ylabel("Predicted Sales (INR)", fontsize=8.5, color=OCEAN_TEXT)
        fc_ax.tick_params(axis="y", labelsize=8, colors=OCEAN_TEXT)
        fc_ax.grid(axis="y", color="#E2EEF8", linestyle="--", linewidth=0.7)
        for sp in ("top", "right"):
            fc_ax.spines[sp].set_visible(False)

        # Weekly Rollup Table
        fig2.text(0.05, 0.375, "2. Weekly Forecast Rollup (For Replenishment Planning)", fontsize=11.5, fontweight="bold", color=OCEAN_PRIMARY)
        w_ax = fig2.add_axes([0.05, 0.20, 0.90, 0.16])
        w_ax.axis("off")
        w_headers = ["Period", "Date Window", "Days", "Daily Avg", "Weekly Total"]
        w_data = [
            [w["week_label"], w["date_range"], str(w["days"]), _pdf_safe(w["daily_avg_fmt"]), _pdf_safe(w["exact_fmt"])]
            for w in fc["weekly_summary"][:6]
        ]
        table2 = w_ax.table(cellText=w_data, colLabels=w_headers, loc="center", cellLoc="center")
        table2.auto_set_font_size(False)
        table2.set_fontsize(8.5)
        table2.scale(1.0, 1.5)
        for (r, c), cell in table2.get_celld().items():
            cell.set_edgecolor("#D4E8F7")
            if r == 0:
                cell.set_facecolor(OCEAN_PRIMARY)
                cell.set_text_props(color="#FFFFFF", fontweight="bold")
            else:
                cell.set_facecolor("#FFFFFF" if r % 2 == 1 else "#F4FAFF")
                cell.set_text_props(color=OCEAN_TEXT)

        # Business Takeaway Callout Box
        note_ax = fig2.add_axes([0.05, 0.07, 0.90, 0.105], facecolor="#E8F6FF")
        note_ax.set_xticks([])
        note_ax.set_yticks([])
        for spine in note_ax.spines.values():
            spine.set_edgecolor(OCEAN_SECONDARY)
            spine.set_linewidth(1.2)
        note_ax.text(0.025, 0.74, "Inventory & Business Recommendation:", fontsize=9.5, fontweight="bold",
                     color=OCEAN_PRIMARY, transform=note_ax.transAxes)
        note_ax.text(0.025, 0.16, _pdf_safe(fc["business_summary"]), fontsize=8.5, color=OCEAN_TEXT,
                     wrap=True, va="bottom", transform=note_ax.transAxes)

        fig2.text(0.05, 0.025, "SalesCast AI | Page 2 of 2 — AI Demand Forecast & Inventory Plan", fontsize=8, color="#64748B")
        pdf.savefig(fig2)
        plt.close(fig2)

    return output_path


def list_eda_charts() -> List[Dict[str, Any]]:
    """Return metadata for the 6 Ocean Breeze EDA PNG charts generated in Phase 4."""
    if not EDA_CHARTS_DIR.exists():
        return []

    friendly_titles = {
        "01_monthly_sales_trend.png": "Monthly Total Sales Trend (2013 – Jul 2017)",
        "02_day_of_week_sales.png": "Average Daily Sales by Day of Week",
        "03_top_bottom_categories.png": "Top 10 vs. Bottom 10 Product Categories",
        "04_store_performance.png": "Top 10 Stores & Store Type Comparison",
        "05_promotion_impact.png": "Promotional Sales Lift Analysis",
        "06_sales_distribution_and_holidays.png": "Sales Distribution & National Holiday Impact",
    }

    charts = []
    for f in sorted(EDA_CHARTS_DIR.glob("*.png")):
        charts.append(
            {
                "filename": f.name,
                "title": friendly_titles.get(f.name, f.stem.replace("_", " ").title()),
                "size_kb": round(f.stat().st_size / 1024.0, 1),
            }
        )
    return charts


if __name__ == "__main__":
    print("Testing Report Service exports...")
    p1 = generate_analytics_excel_report()
    print(f"  1. Analytics Excel created: {p1.name} ({p1.stat().st_size / 1024:.1f} KB)")
    p2 = generate_forecast_excel_report(store_nbr=44, family="GROCERY I", horizon_days=14)
    print(f"  2. Forecast Excel created:  {p2.name} ({p2.stat().st_size / 1024:.1f} KB)")
    p3 = generate_executive_pdf_report(store_nbr=44, family="GROCERY I", horizon_days=14)
    print(f"  3. Executive PDF created:   {p3.name} ({p3.stat().st_size / 1024:.1f} KB)")
    print(f"  4. EDA charts detected:     {len(list_eda_charts())} PNG files")
    print("All report exports verified!")