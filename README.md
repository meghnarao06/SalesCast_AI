# SalesCast AI — AI-Powered Retail Sales Forecasting & Analytics Platform

**SalesCast AI** is a full-stack retail analytics and demand-forecasting web application built with **Python, Flask, XGBoost, Scikit-learn, Plotly, and SQLite**. Designed with a clean **Ocean Breeze** SaaS interface and localized to **Indian Rupee (₹ / Crores & Lakhs)** formatting, it transforms over 3 million historical retail records into interactive analytics, recursive multi-day demand forecasts, and downloadable Excel/PDF business reports.

---

## Key Features (8 Modules)

1. **User Authentication (`/login`, `/register`, `/logout`)** — SQLite-backed accounts with Werkzeug password hashing, signed session cookies, and `@login_required` route protection.
2. **Executive Dashboard (`/`)** — Real-time KPI summary cards (`₹107.36 Cr` historical sales, `₹6.38 L` avg daily demand, `+10.0%` YoY YTD growth, winning model badge) plus interactive Plotly monthly trends, top categories, weekday patterns, and top stores.
3. **Retail Data Upload & Validator (`/upload`)** — Upload `.csv` or `.xlsx` retail datasets (up to 25 MB) with automated 5-point health checks, schema profiling, 15-row preview, instant Plotly trend visualization, SQLite upload history, and a 1-click sample CSV template.
4. **Sales Analytics Explorer (`/analytics`)** — Filter by Year (`2013–2017`), Store Type (`A–E`), and Time-Series Granularity (`Daily`, `Weekly`, `Monthly`) to inspect seasonal patterns, store leaderboards, category volume, and promotional lift.
5. **Live AI Demand Forecasting (`/forecasting`)** — Select any of 54 stores, 33 product families, forecast horizon (`7`, `14`, `30`, or `60` days), and promotion scenario to generate recursive XGBoost forecasts alongside historical validation fit, weekly replenishment rollups, and plain-English inventory recommendations.
6. **Product Performance & ABC Analysis (`/products`)** — Top 10 vs. Bottom 10 category charts, Pareto ABC inventory classification (`Tier A / B / C`), and an interactive single-category demand pattern inspector.
7. **ML Model Performance & Benchmarks (`/models`)** — Side-by-side chronological validation benchmarks, Top 12 XGBoost feature importances, network-wide Actual vs. Predicted curve, and category-level WAPE breakdown.
8. **Reports & Business Exports (`/reports`)** — Export a 4-sheet Ocean Breeze–styled Excel workbook (OpenPyXL), a custom AI Forecast Excel file with a native Excel Line Chart, a 2-page A4 Executive PDF briefing, and 6 high-DPI EDA PNG charts.

---
---

## Visual Showcase

### Executive Dashboard (`₹` / Crores & Lakhs)
![Executive Dashboard](screenshots/dashboard.png)

### Live AI Demand Forecasting (XGBoost)
![AI Demand Forecasting](screenshots/forecasting.png)

### Product Performance & ABC Tiers
![Product Performance](screenshots/product_performance.png)

### ML Model Benchmarks & Feature Importance
![Model Performance](screenshots/model_performance.png)

## Dataset & Machine Learning Pipeline

* **Source Dataset:** Kaggle *Store Sales — Time Series Forecasting* (Corporación Favorita) — `3,000,888` rows spanning `2013-01-01` to `2017-08-15` across `54` stores (`22` cities, `16` states) and `33` product families.
* **Leak-Free Feature Engineering:** `24` predictive features including calendar/payday indicators, national/regional/local holiday flags, forward-filled oil prices, past sales lags (`1, 7, 14, 28` days), and strictly shifted rolling statistics (`7-day` mean/std, `28-day` mean).
* **Validation Strategy:** Strict chronological train/validation split (zero random shuffling, zero future leakage):
  * **Training Set:** `949,806` rows (`2016-01-29` to `2017-07-15`)
  * **Validation Set:** `55,242` rows (`2017-07-16` to `2017-08-15` — 31 unseen days)

### Chronological Validation Benchmarks

| Rank | Model | MAE (₹) | RMSE (₹) | WAPE (%) | Volume Accuracy |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **#1** | **XGBoost Regressor (Selected)** | **58.22** | **202.24** | **12.33%** | **87.67%** |
| #2 | Random Forest Regressor | 59.63 | 212.00 | 12.63% | 87.37% |
| #3 | Linear Regression | 73.71 | 217.85 | 15.61% | 84.39% |
| #4 | Seasonal Naive Baseline (Lag-7) | 84.63 | 310.16 | 17.92% | 82.08% |

* **Relative Error Reduction:** XGBoost cut validation WAPE by **31.2%** compared to the Seasonal Naive baseline.
* **Primary Metric Choice:** **WAPE** is prioritized over standard MAPE because `31.30%` of raw retail rows contain zero sales (where standard MAPE divides by zero).

---

## Technology Stack

* **Backend & Database:** Python 3, Flask, SQLite, Werkzeug Security
* **Machine Learning & Data Analytics:** Pandas, NumPy, Scikit-learn, XGBoost, Joblib
* **Visualization & Reporting:** Plotly, Matplotlib, Seaborn, OpenPyXL
* **Frontend:** HTML5, CSS3 (Ocean Breeze CSS variables), Bootstrap 5, JavaScript

---

## Project Structure

```text
SalesCast_AI/
├── app.py                              # Flask application & protected routes
├── requirements.txt                    # Production Python dependencies
├── data/
│   ├── raw/holidays_events.csv         # Holiday calendar for live forecasting
│   └── processed/                      # Cached JSON summaries & validation files
├── models/
│   ├── best_sales_model.joblib         # Trained XGBoost pipeline
│   ├── model_comparison.json           # 4-model chronological validation metrics
│   └── feature_importance.json         # Ranked XGBoost feature importances
├── reports/eda_charts/                 # 6 high-DPI Ocean Breeze EDA PNGs
├── src/
│   ├── clean_and_merge.py              # Phase 3.1: Data cleaning & safe m:1 merges
│   ├── feature_engineering.py          # Phase 3.2: Leak-free lags & chronological split
│   ├── eda_analysis.py                 # Phase 4: Ocean Breeze EDA chart generator
│   ├── train_baseline_models.py        # Phase 5.1: Naive, Linear & Random Forest
│   ├── train_xgboost_and_select.py     # Phase 5.2: XGBoost & automatic winner selection
│   ├── database.py                     # SQLite users & uploads management
│   ├── analytics_service.py            # Dashboard cache & INR formatting
│   ├── sales_analytics_service.py      # Interactive Year/Store/Granularity analytics
│   ├── forecast_service.py             # Recursive multi-day XGBoost inference engine
│   ├── product_performance_service.py  # 33-category ABC matrix & demand inspector
│   ├── model_performance_service.py    # Validation benchmark visualizations
│   ├── upload_service.py               # CSV/Excel 5-point validator & preview engine
│   ├── report_service.py               # OpenPyXL Excel & Matplotlib PDF report builder
│   └── test_end_to_end.py              # 11-point automated Flask E2E verification suite
├── static/css/style.css                # Centralized Ocean Breeze design system
└── templates/                          # Jinja2 HTML templates (8 pages)