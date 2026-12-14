import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_PATH = BASE_DIR / "data" / "processed"
MODELS_PATH = BASE_DIR / "models"

# Feature groups (strictly leak-free features created in Phase 3)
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
TARGET_COL = "sales"


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Compute retail forecasting metrics: MAE, RMSE, WAPE, and safe MAPE (sales >= 1)."""
    # Retail sales can never be negative, so clip negative predictions to 0
    y_pred = np.clip(y_pred, 0, None)

    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(root_mean_squared_error(y_true, y_pred))

    # WAPE: Total absolute error / Total actual sales (handles zero-sales rows cleanly)
    wape = float((np.abs(y_true - y_pred).sum() / np.abs(y_true).sum()) * 100)

    # MAPE computed strictly where actual sales >= 1 to avoid division-by-zero blowups
    mask = y_true >= 1.0
    mape_nz = float((np.abs((y_true[mask] - y_pred[mask]) / y_true[mask]).mean()) * 100)

    return {
        "MAE": round(mae, 2),
        "RMSE": round(rmse, 2),
        "WAPE_pct": round(wape, 2),
        "MAPE_ge1_pct": round(mape_nz, 2),
    }


def main() -> None:
    MODELS_PATH.mkdir(parents=True, exist_ok=True)

    print("1. Loading training and validation feature sets...")
    train_df = pd.read_csv(PROCESSED_PATH / "train_features.csv")
    val_df = pd.read_csv(PROCESSED_PATH / "val_features.csv")

    # Cast numeric features to float32 to keep RAM usage low and training fast
    for col in NUMERIC_FEATURES + [TARGET_COL]:
        train_df[col] = train_df[col].astype("float32")
        val_df[col] = val_df[col].astype("float32")

    X_train = train_df[ALL_FEATURES]
    y_train = train_df[TARGET_COL].to_numpy()
    X_val = val_df[ALL_FEATURES]
    y_val = val_df[TARGET_COL].to_numpy()

    print(f"   Train shape:      {X_train.shape[0]:,} rows x {X_train.shape[1]} features")
    print(f"   Validation shape: {X_val.shape[0]:,} rows x {X_val.shape[1]} features")

    results = []

    # ------------------------------------------------------------------
    # MODEL 1: Seasonal Naive Baseline (Predict = Sales 7 Days Ago)
    # ------------------------------------------------------------------
    print("\n2. Evaluating Model 1: Seasonal Naive Baseline (sales_lag_7)...")
    t0 = time.time()
    naive_preds = X_val["sales_lag_7"].to_numpy()
    naive_metrics = evaluate_predictions(y_val, naive_preds)
    naive_metrics["model"] = "Seasonal Naive (Lag-7)"
    naive_metrics["train_seconds"] = round(time.time() - t0, 2)
    results.append(naive_metrics)
    print(f"   Done in {naive_metrics['train_seconds']}s -> WAPE: {naive_metrics['WAPE_pct']}% | MAE: {naive_metrics['MAE']}")

    # ------------------------------------------------------------------
    # MODEL 2: Linear Regression (One-Hot Categories + Scaled Numerics)
    # ------------------------------------------------------------------
    print("\n3. Training Model 2: Linear Regression...")
    t0 = time.time()
    linear_preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32),
                CATEGORICAL_FEATURES,
            ),
        ]
    )
    linear_pipeline = Pipeline([
        ("preprocessor", linear_preprocessor),
        ("regressor", LinearRegression()),
    ])
    linear_pipeline.fit(X_train, y_train)
    linear_preds = linear_pipeline.predict(X_val)
    linear_metrics = evaluate_predictions(y_val, linear_preds)
    linear_metrics["model"] = "Linear Regression"
    linear_metrics["train_seconds"] = round(time.time() - t0, 2)
    results.append(linear_metrics)
    print(f"   Done in {linear_metrics['train_seconds']}s -> WAPE: {linear_metrics['WAPE_pct']}% | MAE: {linear_metrics['MAE']}")

    # ------------------------------------------------------------------
    # MODEL 3: Random Forest Regressor (Tree Ensemble)
    # ------------------------------------------------------------------
    print("\n4. Training Model 3: Random Forest Regressor (takes ~20-45 seconds)...")
    t0 = time.time()
    tree_preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", NUMERIC_FEATURES),
            (
                "cat",
                OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                CATEGORICAL_FEATURES,
            ),
        ]
    )
    rf_pipeline = Pipeline([
        ("preprocessor", tree_preprocessor),
        (
            "regressor",
            RandomForestRegressor(
                n_estimators=50,        # 50 decision trees
                max_depth=16,           # Prevents trees from memorizing noise (overfitting)
                min_samples_leaf=10,    # Each leaf needs at least 10 samples
                max_samples=0.20,       # Each tree samples 20% of rows (~190K) for fast, low-RAM training
                n_jobs=-1,              # Uses all CPU cores on your laptop
                random_state=42,
            ),
        ),
    ])
    rf_pipeline.fit(X_train, y_train)
    rf_preds = rf_pipeline.predict(X_val)
    rf_metrics = evaluate_predictions(y_val, rf_preds)
    rf_metrics["model"] = "Random Forest Regressor"
    rf_metrics["train_seconds"] = round(time.time() - t0, 2)
    results.append(rf_metrics)
    print(f"   Done in {rf_metrics['train_seconds']}s -> WAPE: {rf_metrics['WAPE_pct']}% | MAE: {rf_metrics['MAE']}")

    # ------------------------------------------------------------------
    # COMPARISON TABLE & SAVE METRICS
    # ------------------------------------------------------------------
    results_df = pd.DataFrame(results)[
        ["model", "MAE", "RMSE", "WAPE_pct", "MAPE_ge1_pct", "train_seconds"]
    ].sort_values(by="WAPE_pct")

    print("\n" + "=" * 75)
    print("PHASE 5 (STEP 1) — VALIDATION MODEL COMPARISON (2017-07-16 to 2017-08-15)")
    print("=" * 75)
    print(results_df.to_string(index=False))
    print("=" * 75)

    metrics_file = MODELS_PATH / "baseline_metrics.json"
    with open(metrics_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"\nSaved metrics to: {metrics_file}")
    print("Phase 5 Step 1 complete!")


if __name__ == "__main__":
    main()