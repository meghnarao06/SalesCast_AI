import os
from functools import wraps

from flask import (
    Flask,
    Response,
    flash,
    redirect,
    render_template,
    request,
    send_file,
    send_from_directory,
    session,
    url_for,
)
from werkzeug.exceptions import RequestEntityTooLarge
from werkzeug.security import check_password_hash, generate_password_hash

from src.analytics_service import format_indian_currency, get_dashboard_data
from src.database import (
    create_user,
    get_upload_by_id,
    get_user_by_email,
    get_user_uploads,
    init_db,
    record_upload,
)
from src.forecast_service import generate_sales_forecast, get_forecast_options
from src.model_performance_service import get_model_performance_data
from src.product_performance_service import get_product_performance_data
from src.report_service import (
    EDA_CHARTS_DIR,
    generate_analytics_excel_report,
    generate_executive_pdf_report,
    generate_forecast_excel_report,
    list_eda_charts,
)
from src.sales_analytics_service import get_sales_analytics_data
from src.upload_service import (
    UPLOADS_DIR,
    analyze_uploaded_file,
    generate_sample_template_csv,
    save_and_validate_upload,
)

app = Flask(__name__)
app.secret_key = os.environ.get("SALESCAST_SECRET_KEY", "salescast-ai-dev-secret-key-2026")
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024  # 25 MB upload safety limit

# Ensure SQLite database and tables (users, uploads) exist on startup
init_db()


@app.errorhandler(RequestEntityTooLarge)
def handle_file_too_large(_error):
    """Show a clean message if a user uploads a file larger than 25 MB."""
    flash("Uploaded file is too large. Maximum allowed file size is 25 MB.", "danger")
    return redirect(url_for("data_upload"))


def login_required(view_func):
    """Decorator that redirects unauthenticated visitors to the login page."""
    @wraps(view_func)
    def wrapped_view(*args, **kwargs):
        if "user_id" not in session:
            flash("Please sign in to access SalesCast AI.", "warning")
            return redirect(url_for("login"))
        return view_func(*args, **kwargs)
    return wrapped_view


def _format_upload_history(user_id: int):
    """Fetch and format a user's recent uploads for display in Page 3."""
    rows = get_user_uploads(user_id)
    return [
        {
            "id": r["id"],
            "original_filename": r["original_filename"],
            "file_size_kb": r["file_size_kb"],
            "row_count": r["row_count"],
            "col_count": r["col_count"],
            "date_range": r["date_range"],
            "total_sales_fmt": format_indian_currency(float(r["total_sales"])),
            "quality_status": r["quality_status"],
            "uploaded_at": r["uploaded_at"],
        }
        for r in rows
    ]


def _parse_forecast_params(source):
    """Validate store_nbr, family, horizon, and promo_mode from GET or POST parameters."""
    store_options, family_options = get_forecast_options()
    store_nbr = source.get("store_nbr", default=44, type=int)
    family = source.get("family", default="GROCERY I", type=str)
    horizon = source.get("horizon", default=14, type=int)
    promo_mode = source.get("promo_mode", default="normal", type=str)

    valid_stores = {s["store_nbr"] for s in store_options}
    if store_nbr not in valid_stores:
        store_nbr = store_options[0]["store_nbr"]
    if family not in family_options:
        family = family_options[0]
    if promo_mode not in {"normal", "none", "boosted"}:
        promo_mode = "normal"

    return store_nbr, family, horizon, promo_mode, store_options, family_options


@app.route("/register", methods=["GET", "POST"])
def register():
    """Handle new user registration with password hashing."""
    if "user_id" in session:
        return redirect(url_for("dashboard"))

    if request.method == "POST":
        full_name = request.form.get("full_name", "").strip()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        confirm_password = request.form.get("confirm_password", "")

        if not full_name or not email or not password:
            flash("All fields are required.", "danger")
            return render_template("register.html")

        if len(password) < 6:
            flash("Password must be at least 6 characters long.", "danger")
            return render_template("register.html")

        if password != confirm_password:
            flash("Passwords do not match. Please try again.", "danger")
            return render_template("register.html")

        password_hash = generate_password_hash(password)
        success, error_msg = create_user(full_name, email, password_hash)

        if not success:
            flash(error_msg, "danger")
            return render_template("register.html")

        flash("Account created successfully! Please sign in.", "success")
        return redirect(url_for("login"))

    return render_template("register.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    """Authenticate an existing user against SQLite."""
    if "user_id" in session:
        return redirect(url_for("dashboard"))

    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")

        user = get_user_by_email(email)
        if user is None or not check_password_hash(user["password_hash"], password):
            flash("Invalid email or password. Please try again.", "danger")
            return render_template("login.html")

        session["user_id"] = user["id"]
        session["user_name"] = user["full_name"]
        session["user_email"] = user["email"]

        flash(f"Welcome back, {user['full_name']}!", "success")
        return redirect(url_for("dashboard"))

    return render_template("login.html")


@app.route("/logout")
def logout():
    """Clear the user session and return to the login screen."""
    session.clear()
    flash("You have been signed out safely.", "info")
    return redirect(url_for("login"))


@app.route("/")
@login_required
def dashboard():
    """Render Page 2: Executive Sales Dashboard with real KPIs & Plotly charts."""
    dashboard_data = get_dashboard_data()
    return render_template("dashboard.html", active_page="dashboard", data=dashboard_data)


@app.route("/upload", methods=["GET", "POST"])
@login_required
def data_upload():
    """Render Page 3: CSV/Excel Data Upload, Validation & Preview."""
    report = None

    if request.method == "POST":
        uploaded_file = request.files.get("dataset_file")
        report, stored_filename, error_msg = save_and_validate_upload(uploaded_file)

        if error_msg or report is None or stored_filename is None:
            flash(error_msg or "File validation failed.", "danger")
        else:
            info = report["file_info"]
            record_upload(
                user_id=session["user_id"],
                original_filename=info["original_filename"],
                stored_filename=stored_filename,
                file_size_kb=info["file_size_kb"],
                row_count=info["row_count"],
                col_count=info["col_count"],
                date_range=info["date_range"],
                total_sales=info["total_sales"],
                quality_status=info["quality_status"],
            )
            flash(
                f"Validated '{info['original_filename']}' successfully ({info['row_count_fmt']} rows).",
                "success",
            )

    history = _format_upload_history(session["user_id"])
    return render_template(
        "data_upload.html",
        active_page="data_upload",
        report=report,
        upload_history=history,
    )


@app.route("/upload/inspect/<int:upload_id>")
@login_required
def inspect_upload(upload_id: int):
    """Re-open and inspect a previously uploaded dataset from SQLite history."""
    record = get_upload_by_id(upload_id, session["user_id"])
    if record is None:
        flash("Upload record not found.", "warning")
        return redirect(url_for("data_upload"))

    file_path = UPLOADS_DIR / record["stored_filename"]
    if not file_path.exists():
        flash("The stored file is no longer available on disk.", "warning")
        return redirect(url_for("data_upload"))

    report, error_msg = analyze_uploaded_file(file_path, record["original_filename"])
    if error_msg:
        flash(error_msg, "danger")
        return redirect(url_for("data_upload"))

    history = _format_upload_history(session["user_id"])
    return render_template(
        "data_upload.html",
        active_page="data_upload",
        report=report,
        upload_history=history,
    )


@app.route("/upload/sample-template")
@login_required
def download_sample_template():
    """Download a clean 30-day sample CSV template for testing Page 3."""
    csv_text = generate_sample_template_csv()
    return Response(
        csv_text,
        mimetype="text/csv",
        headers={
            "Content-Disposition": "attachment; filename=sample_retail_sales_template.csv"
        },
    )


@app.route("/analytics")
@login_required
def sales_analytics():
    """Render Page 4: Interactive Sales Analytics Explorer."""
    year = request.args.get("year", default="all", type=str)
    store_type = request.args.get("store_type", default="all", type=str)
    granularity = request.args.get("granularity", default="monthly", type=str)

    analytics_data = get_sales_analytics_data(
        year_filter=year,
        store_type_filter=store_type,
        granularity=granularity,
    )
    return render_template(
        "sales_analytics.html",
        active_page="sales_analytics",
        analytics=analytics_data,
    )


@app.route("/forecasting")
@login_required
def forecasting():
    """Render Page 5: Interactive AI Forecasting powered by the trained XGBoost model."""
    store_nbr, family, horizon, promo_mode, store_options, family_options = _parse_forecast_params(
        request.args
    )
    forecast_data = generate_sales_forecast(
        store_nbr=store_nbr,
        family=family,
        horizon_days=horizon,
        promo_mode=promo_mode,
    )
    return render_template(
        "forecasting.html",
        active_page="forecasting",
        store_options=store_options,
        family_options=family_options,
        forecast=forecast_data,
    )


@app.route("/products")
@login_required
def product_performance():
    """Render Page 6: Product Performance, ABC Tiers & Category Demand Inspector."""
    family = request.args.get("family", default="GROCERY I", type=str)
    prod_data = get_product_performance_data(selected_family=family)
    return render_template(
        "product_performance.html",
        active_page="product_performance",
        prod=prod_data,
    )


@app.route("/models")
@login_required
def model_performance():
    """Render Page 7: Model Performance & Chronological Validation Benchmarks."""
    perf_data = get_model_performance_data()
    return render_template(
        "model_performance.html",
        active_page="model_performance",
        perf=perf_data,
    )


@app.route("/reports")
@login_required
def reports():
    """Render Page 8: Reports & Business Exports Hub."""
    store_options, family_options = get_forecast_options()
    eda_charts = list_eda_charts()
    return render_template(
        "reports.html",
        active_page="reports",
        store_options=store_options,
        family_options=family_options,
        eda_charts=eda_charts,
    )


@app.route("/reports/excel/analytics")
@login_required
def download_analytics_excel():
    """Generate and download the 4-sheet Executive Analytics Excel workbook."""
    report_path = generate_analytics_excel_report()
    return send_file(report_path, as_attachment=True, download_name=report_path.name)


@app.route("/reports/excel/forecast", methods=["POST"])
@login_required
def download_forecast_excel():
    """Generate and download a custom AI Forecast Excel workbook with native chart."""
    store_nbr, family, horizon, promo_mode, _, _ = _parse_forecast_params(request.form)
    report_path = generate_forecast_excel_report(
        store_nbr=store_nbr,
        family=family,
        horizon_days=horizon,
        promo_mode=promo_mode,
    )
    return send_file(report_path, as_attachment=True, download_name=report_path.name)


@app.route("/reports/pdf/executive", methods=["POST"])
@login_required
def download_executive_pdf():
    """Generate and download a 2-page Ocean Breeze Executive PDF Report."""
    store_nbr, family, horizon, promo_mode, _, _ = _parse_forecast_params(request.form)
    report_path = generate_executive_pdf_report(
        store_nbr=store_nbr,
        family=family,
        horizon_days=horizon,
        promo_mode=promo_mode,
    )
    return send_file(report_path, as_attachment=True, download_name=report_path.name)


@app.route("/reports/chart/<path:filename>")
@login_required
def download_eda_chart(filename: str):
    """Safely download one of the high-DPI Ocean Breeze EDA PNG charts."""
    allowed_names = {c["filename"] for c in list_eda_charts()}
    if filename not in allowed_names:
        flash("Requested chart file was not found.", "warning")
        return redirect(url_for("reports"))
    return send_from_directory(EDA_CHARTS_DIR, filename, as_attachment=True)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)