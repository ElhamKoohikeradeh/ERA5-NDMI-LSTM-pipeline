from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.config import TEST_RATIO, TRAIN_RATIO, VAL_RATIO, WINDOW_SIZE
from src.utils import get_logger

logger = get_logger("preprocess")


def add_cyclical_time_features(df: pd.DataFrame, time_col: str = "timestamp") -> pd.DataFrame:
    df = df.copy()
    ts = pd.to_datetime(df[time_col], errors="coerce")
    seconds = ts.astype("int64") // 10**9

    day = 24 * 60 * 60
    year = int(365.2425 * day)

    df["day_sin"] = np.sin(seconds * (2 * np.pi / day))
    df["day_cos"] = np.cos(seconds * (2 * np.pi / day))
    df["year_sin"] = np.sin(seconds * (2 * np.pi / year))
    df["year_cos"] = np.cos(seconds * (2 * np.pi / year))
    return df


def build_sequence_windows(
    df: pd.DataFrame,
    feature_cols: list[str],
    target_cols: list[str],
    window_size: int = WINDOW_SIZE,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Generalized sequence builder replacing df_to_X_y, df_to_X_y2, df_to_X_y3...
    """
    values_x = df[feature_cols].to_numpy(dtype=float)
    values_y = df[target_cols].to_numpy(dtype=float)

    X, y = [], []
    for i in range(len(df) - window_size):
        X.append(values_x[i : i + window_size])
        y.append(values_y[i + window_size])

    X_arr = np.array(X)
    y_arr = np.array(y)
    return X_arr, y_arr


def split_train_val_test(X: np.ndarray, y: np.ndarray):
    n = len(X)
    n_train = int(n * TRAIN_RATIO)
    n_val = int(n * VAL_RATIO)
    n_test = n - n_train - n_val

    X_train = X[:n_train]
    y_train = y[:n_train]

    X_val = X[n_train : n_train + n_val]
    y_val = y[n_train : n_train + n_val]

    X_test = X[n_train + n_val :]
    y_test = y[n_train + n_val :]

    logger.info(
        "Data split | train=%d val=%d test=%d",
        len(X_train), len(X_val), len(X_test)
    )
    return X_train, y_train, X_val, y_val, X_test, y_test


@dataclass
class ScalingArtifacts:
    x_scaler: StandardScaler
    y_scaler: StandardScaler | None


def scale_inputs_outputs(
    X_train: np.ndarray,
    X_val: np.ndarray,
    X_test: np.ndarray,
    y_train: np.ndarray,
    y_val: np.ndarray,
    y_test: np.ndarray,
    scale_y: bool = True,
):
    """
    Standardize X and optionally y.
    """
    x_scaler = StandardScaler()

    n_train, w, f = X_train.shape
    X_train_2d = X_train.reshape(-1, f)
    X_val_2d = X_val.reshape(-1, f)
    X_test_2d = X_test.reshape(-1, f)

    X_train_scaled = x_scaler.fit_transform(X_train_2d).reshape(n_train, w, f)
    X_val_scaled = x_scaler.transform(X_val_2d).reshape(X_val.shape[0], w, f)
    X_test_scaled = x_scaler.transform(X_test_2d).reshape(X_test.shape[0], w, f)

    y_scaler = None
    if scale_y:
        y_train_2d = y_train.reshape(len(y_train), -1)
        y_val_2d = y_val.reshape(len(y_val), -1)
        y_test_2d = y_test.reshape(len(y_test), -1)

        y_scaler = StandardScaler()
        y_train_scaled = y_scaler.fit_transform(y_train_2d)
        y_val_scaled = y_scaler.transform(y_val_2d)
        y_test_scaled = y_scaler.transform(y_test_2d)
    else:
        y_train_scaled, y_val_scaled, y_test_scaled = y_train, y_val, y_test

    artifacts = ScalingArtifacts(x_scaler=x_scaler, y_scaler=y_scaler)
    return (
        X_train_scaled,
        X_val_scaled,
        X_test_scaled,
        y_train_scaled,
        y_val_scaled,
        y_test_scaled,
        artifacts,
    )


def inverse_transform_targets(y_scaled: np.ndarray, y_scaler: StandardScaler | None) -> np.ndarray:
    if y_scaler is None:
        return y_scaled
    return y_scaler.inverse_transform(y_scaled)