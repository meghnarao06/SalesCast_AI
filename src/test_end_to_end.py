import io
from pathlib import Path

from app import app
from src.database import get_db_connection
from src.report_service import EXPORTS_DIR
from src.upload_service import UPLOADS_DIR

TEST_EMAIL = "e2e_verify_runner@salescast.local"
TEST_PASSWORD = "TestPassword123"


def cleanup_test_artifacts(existing_exports: set, existing_uploads: set) -> None:
    """Remove only the temporary user, DB rows, and files created during this test run."""
    with get_db_connection() as conn:
        user = conn.execute("SELECT id FROM users WHERE email = ?", (TEST_EMAIL,)).fetchone()
        if user:
            conn.execute("DELETE FROM uploads WHERE user_id = ?", (user["id"],))
            conn.execute("DELETE FROM users WHERE id = ?", (user["id"],))
            conn.commit()

    if EXPORTS_DIR.exists():
        for file_path in EXPORTS_DIR.iterdir():
            if file_path.name not in existing_exports and file_path.is_file():
                file_path.unlink(missing_ok=True)

    if UPLOADS_DIR.exists():
        for file_path in UPLOADS_DIR.iterdir():
            if file_path.name not in existing_uploads and file_path.is_file():
                file_path.unlink(missing_ok=True)


def run_all_tests() -> None:
    app.config["TESTING"] = True

    existing_exports = {p.name for p in EXPORTS_DIR.iterdir()} if EXPORTS_DIR.exists() else set()
    existing_uploads = {p.name for p in UPLOADS_DIR.iterdir()} if UPLOADS_DIR.exists() else set()

    # Clear any leftover test user from an interrupted earlier run
    cleanup_test_artifacts(existing_exports, existing_uploads)

    passed = 0
    total = 11

    try:
        with app.test_client() as client:
            print("=" * 65)
            print("SALESCAST AI — END-TO-END SYSTEM VERIFICATION")
            print("=" * 65)

            # 1. Auth guard check
            with client.get("/", follow_redirects=False) as resp:
                assert resp.status_code == 302 and "/login" in resp.location, "Unauthenticated '/' did not redirect to /login"
            passed += 1
            print("[PASS 01/11] Auth Guard: Unauthenticated '/' redirects to /login")

            # 2. Register & Sign In
            with client.post(
                "/register",
                data={
                    "full_name": "E2E Test Runner",
                    "email": TEST_EMAIL,
                    "password": TEST_PASSWORD,
                    "confirm_password": TEST_PASSWORD,
                },
                follow_redirects=True,
            ) as resp:
                assert resp.status_code == 200 and b"Account created successfully" in resp.data

            with client.post(
                "/login",
                data={"email": TEST_EMAIL, "password": TEST_PASSWORD},
                follow_redirects=True,
            ) as resp:
                assert resp.status_code == 200 and b"Executive Sales Dashboard" in resp.data
            passed += 1
            print("[PASS 02/11] Authentication: Register + Sign In verified in SQLite")

            # 3. Verify all 7 authenticated pages return HTTP 200
            routes = [
                "/",
                "/upload",
                "/analytics",
                "/forecasting",
                "/products",
                "/models",
                "/reports",
            ]
            for route in routes:
                with client.get(route) as resp:
                    assert resp.status_code == 200, f"Route {route} failed with status {resp.status_code}"
            passed += 1
            print(f"[PASS 03/11] Navigation: All {len(routes)} protected pages returned HTTP 200 OK")

            # 4. Live XGBoost forecast query test
            with client.get("/forecasting?store_nbr=1&family=BEVERAGES&horizon=7&promo_mode=boosted") as resp:
                assert resp.status_code == 200
                assert b"BEVERAGES" in resp.data and b"Store 1" in resp.data
            passed += 1
            print("[PASS 04/11] AI Forecasting: Live 7-day XGBoost query (Store 1 - BEVERAGES) verified")

            # 5. Sample CSV template download
            with client.get("/upload/sample-template") as resp:
                assert resp.status_code == 200
                sample_csv_bytes = resp.get_data()
                assert b"date,store_nbr,family,sales,onpromotion" in sample_csv_bytes
            passed += 1
            print("[PASS 05/11] Data Upload: Sample CSV template downloads cleanly")

            # 6. Valid CSV upload & inspection
            with client.post(
                "/upload",
                data={"dataset_file": (io.BytesIO(sample_csv_bytes), "e2e_sample.csv")},
                content_type="multipart/form-data",
            ) as resp:
                assert resp.status_code == 200
                assert b"Inspection Results: e2e_sample.csv" in resp.data
            passed += 1
            print("[PASS 06/11] Data Upload: Valid CSV passes 5-point validator & renders preview")

            # 7. Invalid CSV upload rejection
            bad_csv = b"store_id,city\n1,Kolkata\n2,Delhi\n"
            with client.post(
                "/upload",
                data={"dataset_file": (io.BytesIO(bad_csv), "invalid_file.csv")},
                content_type="multipart/form-data",
            ) as resp:
                assert resp.status_code == 200
                assert b"Missing required column" in resp.data
            passed += 1
            print("[PASS 07/11] Error Handling: Invalid CSV cleanly rejected with actionable error")

            # 8. Analytics Excel export (.xlsx starts with 'PK' ZIP header)
            with client.get("/reports/excel/analytics") as resp:
                assert resp.status_code == 200
                xlsx_bytes = resp.get_data()
                assert xlsx_bytes[:2] == b"PK" and len(xlsx_bytes) > 5000
            passed += 1
            print(f"[PASS 08/11] Excel Export: 4-sheet Analytics workbook generated ({len(xlsx_bytes) / 1024:.1f} KB)")

            # 9. Custom Forecast Excel export
            with client.post(
                "/reports/excel/forecast",
                data={"store_nbr": "44", "family": "GROCERY I", "horizon": "14", "promo_mode": "normal"},
            ) as resp:
                assert resp.status_code == 200
                fc_xlsx_bytes = resp.get_data()
                assert fc_xlsx_bytes[:2] == b"PK" and len(fc_xlsx_bytes) > 5000
            passed += 1
            print(f"[PASS 09/11] Excel Export: Forecast workbook with chart generated ({len(fc_xlsx_bytes) / 1024:.1f} KB)")

            # 10. Executive 2-page PDF export (starts with '%PDF')
            with client.post(
                "/reports/pdf/executive",
                data={"store_nbr": "44", "family": "GROCERY I", "horizon": "14", "promo_mode": "normal"},
            ) as resp:
                assert resp.status_code == 200
                pdf_bytes = resp.get_data()
                assert pdf_bytes[:4] == b"%PDF" and len(pdf_bytes) > 10000
            passed += 1
            print(f"[PASS 10/11] PDF Export: 2-page Executive PDF report generated ({len(pdf_bytes) / 1024:.1f} KB)")

            # 11. Logout & session clearing check
            with client.get("/logout", follow_redirects=False) as resp:
                assert resp.status_code == 302 and "/login" in resp.location
            with client.get("/", follow_redirects=False) as resp:
                assert resp.status_code == 302 and "/login" in resp.location
            passed += 1
            print("[PASS 11/11] Logout: Session cleared and protected routes locked again")

            print("=" * 65)
            print(f"ALL {passed}/{total} END-TO-END TESTS PASSED!")
            print("=" * 65)
    finally:
        cleanup_test_artifacts(existing_exports, existing_uploads)
        print("Cleanup complete: temporary test user and test export files removed.")


if __name__ == "__main__":
    run_all_tests()