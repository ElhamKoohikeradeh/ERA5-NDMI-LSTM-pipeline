from __future__ import annotations

import pandas as pd

from src.config import (
    EXTRACTED_CLIMATE_CSV,
    EXTRACTED_NDMI_CSV,
    FIGURES_DIR,
    MERGED_DATASET_CSV,
    MODEL_DIR,
    PARCEL_COORDS_CSV,
    PARCEL_SHAPEFILES,
    TENSIOMETER_CSV_PATH,
    VSM_EXCEL_PATH,
    RAW_DIR,
)
from src.download import run_era5_download
from src.evaluate import compute_regression_metrics, plot_predictions, plot_scatter_with_fit, save_metrics_report
from src.extract import extract_ndmi_for_parcels, extract_precip_et_for_parcels, merge_extracted_tables
from src.geometry import load_all_parcels
from src.models import build_multivariate_lstm, compile_model, predict_model, train_model
from src.preprocess import (
    add_cyclical_time_features,
    build_sequence_windows,
    inverse_transform_targets,
    scale_inputs_outputs,
    split_train_val_test,
)
from src.utils import get_logger

logger = get_logger("pipeline")


def run_pipeline():
    logger.info("Starting ERA5/NDMI/LSTM starter pipeline")

    # 1) Download ERA5 raw monthly files / stubs
    run_era5_download(
        parcel_coords_csv=PARCEL_COORDS_CSV,
        vsm_excel_path=VSM_EXCEL_PATH,
        out_dir=RAW_DIR / "era5"
    )

    # 2) Load parcel geometries
    parcels = load_all_parcels(PARCEL_SHAPEFILES)

    # 3) Read timestamps
    if not TENSIOMETER_CSV_PATH.exists():
        raise FileNotFoundError(f"Tensiometer CSV not found: {TENSIOMETER_CSV_PATH}")

    timestamps_df = pd.read_csv(TENSIOMETER_CSV_PATH)
    time_col = "timestamp" if "timestamp" in timestamps_df.columns else timestamps_df.columns[0]
    timestamps = pd.to_datetime(timestamps_df[time_col], errors="coerce").dropna()

    # 4) Extract climate + NDMI starter tables
    climate_df = extract_precip_et_for_parcels(parcels, timestamps)
    ndmi_df = extract_ndmi_for_parcels(parcels, timestamps)
    merged_df = merge_extracted_tables(climate_df, ndmi_df)

    # Starter: create placeholder target if not present
    if "target" not in merged_df.columns:
        merged_df["target"] = 0.0

    merged_df = add_cyclical_time_features(merged_df, time_col="timestamp")
    merged_df.to_csv(MERGED_DATASET_CSV, index=False)
    logger.info("Saved merged dataset to %s", MERGED_DATASET_CSV)

    # 5) Minimal modeling-ready selection
    feature_cols = ["day_sin", "day_cos", "year_sin", "year_cos"]
    working_df = merged_df[["timestamp"] + feature_cols + ["target"]].copy().sort_values("timestamp")
    working_df = working_df.fillna(0)

    X, y = build_sequence_windows(
        working_df,
        feature_cols=feature_cols,
        target_cols=["target"],
        window_size=5,
    )

    if len(X) == 0:
        logger.warning("No sequence windows produced. Check timestamps and input table.")
        return

    X_train, y_train, X_val, y_val, X_test, y_test = split_train_val_test(X, y)
    (
        X_train_s,
        X_val_s,
        X_test_s,
        y_train_s,
        y_val_s,
        y_test_s,
        scaling,
    ) = scale_inputs_outputs(X_train, X_val, X_test, y_train, y_val, y_test)

    # 6) Train model
    model = build_multivariate_lstm(window_size=X_train_s.shape[1], n_features=X_train_s.shape[2])
    model = compile_model(model)
    train_model(model, X_train_s, y_train_s, X_val_s, y_val_s, MODEL_DIR, "starter_lstm.keras")

    # 7) Predict + evaluate
    y_pred_s = predict_model(model, X_test_s)
    y_pred = inverse_transform_targets(y_pred_s, scaling.y_scaler)
    y_true = inverse_transform_targets(y_test_s, scaling.y_scaler)

    metrics = compute_regression_metrics(y_true, y_pred)
    logger.info("Metrics: %s", metrics)

    plot_predictions(y_true, y_pred, FIGURES_DIR / "predictions.png")
    plot_scatter_with_fit(y_true, y_pred, FIGURES_DIR / "scatter_fit.png")
    save_metrics_report(metrics, FIGURES_DIR / "metrics.txt")

    logger.info("Pipeline completed successfully")