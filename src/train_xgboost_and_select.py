import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder
from xgboost import XGBRegressor

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_PATH = BASE_DIR / "data" / "processed"
MODELS_PATH = BASE_DIR / "models"

# Exact same leak-free feature set used in Step 1 (fair apples-to-apples comparison)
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
    """Compute MAE, RMSE, WAPE, and safe MAPE (for rows where actual sales >= 1)."""
    y_pred = np.clip(y_pred, 0, None)

    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(root_mean_squared_error(y_true, y_pred))
    wape = float((np.abs(y_true - y_pred).sum() / np.abs(y_true).sum()) * 100)

    mask = y_true >= 1.0
    mape_nz = float((np.abs((y_true[mask] - y_pred[mask]) / y_true[mask]).mean()) * 100)

    return {
        "MAE": round(mae, 2),
        "RMSE": round(rmse, 2),
        "WAPE_pct": round(wape, 2),
        "MAPE_ge1_pct": round(mape_nz, 2),
    }


def build_tree_preprocessor() -> ColumnTransformer:
    """Encode text categories into integers while leaving numeric columns untouched."""
    return ColumnTransformer(
        transformers=[
            ("num", "passthrough", NUMERIC_FEATURES),
            (
                "cat",
                OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                CATEGORICAL_FEATURES,
            ),
        ]
    )


def main() -> None:
    MODELS_PATH.mkdir(parents=True, exist_ok=True)

    print("1. Loading baseline metrics and feature datasets...")
    with open(MODELS_PATH / "baseline_metrics.json", "r", encoding="utf-8") as f:
        baseline_results = json.load(f)

    train_df = pd.read_csv(PROCESSED_PATH / "train_features.csv")
    val_df = pd.read_csv(PROCESSED_PATH / "val_features.csv")

    for col in NUMERIC_FEATURES + [TARGET_COL]:
        train_df[col] = train_df[col].astype("float32")
        val_df[col] = val_df[col].astype("float32")

    X_train = train_df[ALL_FEATURES]
    y_train = train_df[TARGET_COL].to_numpy()
    X_val = val_df[ALL_FEATURES]
    y_val = val_df[TARGET_COL].to_numpy()

    # ------------------------------------------------------------------
    # MODEL 4: XGBoost Regressor (Histogram-based Gradient Boosting)
    # ------------------------------------------------------------------
    print("2. Training Model 4: XGBoost Regressor (takes ~10-25 seconds)...")
    t0 = time.time()

    xgb_pipeline = Pipeline([
        ("preprocessor", build_tree_preprocessor()),
        (
            "regressor",
            XGBRegressor(
                n_estimators=300,       # 300 sequential boosting rounds
                learning_rate=0.08,     # Step size for each correction tree
                max_depth=8,            # Balanced tree depth to capture interactions
                min_child_weight=10,    # Prevents overfitting on tiny leaf groups
                subsample=0.8,          # Uses 80% of rows per tree for generalization
                colsample_bytree=0.8,   # Uses 80% of features per tree
                tree_method="hist",     # Fast histogram algorithm for large datasets
                n_jobs=-1,              # Uses all CPU cores
                random_state=42,
            ),
        ),
    ])

    xgb_pipeline.fit(X_train, y_train)
    xgb_preds = np.clip(xgb_pipeline.predict(X_val), 0, None)
    xgb_metrics = evaluate_predictions(y_val, xgb_preds)
    xgb_metrics["model"] = "XGBoost Regressor"
    xgb_metrics["train_seconds"] = round(time.time() - t0, 2)

    print(
        f"   Done in {xgb_metrics['train_seconds']}s -> "
        f"WAPE: {xgb_metrics['WAPE_pct']}% | MAE: {xgb_metrics['MAE']} | RMSE: {xgb_metrics['RMSE']}"
    )

    # ------------------------------------------------------------------
    # COMPARE ALL 4 MODELS & SELECT THE TRUE WINNER BY LOWEST WAPE
    # ------------------------------------------------------------------
    all_results = baseline_results + [xgb_metrics]
    results_df = pd.DataFrame(all_results)[
        ["model", "MAE", "RMSE", "WAPE_pct", "MAPE_ge1_pct", "train_seconds"]
    ].sort_values(by="WAPE_pct").reset_index(drop=True)

    winner_name = results_df.loc[0, "model"]
    winner_wape = results_df.loc[0, "WAPE_pct"]

    print("\n" + "=" * 75)
    print("PHASE 5 (FINAL) — FULL MODEL COMPARISON (2017-07-16 to 2017-08-15)")
    print("=" * 75)
    print(results_df.to_string(index=False))
    print("=" * 75)
    print(f"SELECTED BEST MODEL: {winner_name} (Validation WAPE: {winner_wape}%)")

    # Determine which trained pipeline to save
    if winner_name == "XGBoost Regressor":
        best_pipeline = xgb_pipeline
        best_preds = xgb_preds
    else:
        print(f"\n3. Re-fitting winning model ({winner_name}) to save for production...")
        best_pipeline = Pipeline([
            ("preprocessor", build_tree_preprocessor()),
            (
                "regressor",
                RandomForestRegressor(
                    n_estimators=50,
                    max_depth=16,
                    min_samples_leaf=10,
                    max_samples=0.20,
                    n_jobs=-1,
                    random_state=42,
                ),
            ),
        ])
        best_pipeline.fit(X_train, y_train)
        best_preds = np.clip(best_pipeline.predict(X_val), 0, None)

    # ------------------------------------------------------------------
    # SAVE MODEL, COMPARISON METRICS, FEATURE IMPORTANCE & PREDICTIONS
    # ------------------------------------------------------------------
    print("\n4. Saving winning model and web-app artifacts...")

    model_file = MODELS_PATH / "best_sales_model.joblib"
    joblib.dump(best_pipeline, model_file, compress=3)

    comparison_file = MODELS_PATH / "model_comparison.json"
    with open(comparison_file, "w", encoding="utf-8") as f:
        json.dump(results_df.to_dict(orient="records"), f, indent=2)

    # Extract top feature importances from the winning tree model
    importances = best_pipeline.named_steps["regressor"].feature_importances_
    fi_df = (
        pd.DataFrame({"feature": ALL_FEATURES, "importance": importances})
        .sort_values(by="importance", ascending=False)
        .reset_index(drop=True)
    )
    fi_df["importance_pct"] = (fi_df["importance"] * 100).round(2)

    fi_file = MODELS_PATH / "feature_importance.json"
    with open(fi_file, "w", encoding="utf-8") as f:
        json.dump(
            fi_df[["feature", "importance_pct"]].to_dict(orient="records"),
            f,
            indent=2,
        )

    # Save Actual vs. Predicted validation records for Dashboard / Forecast comparison
    val_preds_df = pd.DataFrame({
        "date": val_df["date"],
        "store_nbr": val_df["store_nbr"].astype("int32"),
        "family": val_df["family"],
        "actual_sales": np.round(y_val, 2),
        "predicted_sales": np.round(best_preds, 2),
    })
    val_preds_file = PROCESSED_PATH / "val_predictions.csv"
    val_preds_df.to_csv(val_preds_file, index=False)

    print(f"   Saved model:              {model_file}")
    print(f"   Saved comparison metrics: {comparison_file}")
    print(f"   Saved feature importance: {fi_file}")
    print(f"   Saved val predictions:    {val_preds_file}")

    print("\nTOP 10 MOST IMPORTANT FEATURES IN WINNING MODEL:")
    print(fi_df[["feature", "importance_pct"]].head(10).to_string(index=False))
    print("\nPhase 5 complete!")


if __name__ == "__main__":
    main()