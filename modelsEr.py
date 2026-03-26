from __future__ import annotations

from pathlib import Path

from src.config import BATCH_SIZE, EPOCHS, LEARNING_RATE, PATIENCE
from src.utils import get_logger

logger = get_logger("models")

try:
    from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
    from tensorflow.keras.layers import Conv1D, Dense, Flatten, GRU, InputLayer, LSTM
    from tensorflow.keras.losses import MeanSquaredError
    from tensorflow.keras.metrics import RootMeanSquaredError
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.optimizers import Adam

    TENSORFLOW_AVAILABLE = True
except Exception:
    TENSORFLOW_AVAILABLE = False


def _ensure_tensorflow():
    if not TENSORFLOW_AVAILABLE:
        raise ImportError(
            "TensorFlow/Keras is not installed. Install tensorflow before training models."
        )


def build_univariate_lstm(window_size: int, n_features: int = 1):
    _ensure_tensorflow()
    model = Sequential([
        InputLayer((window_size, n_features)),
        LSTM(64),
        Dense(32, activation="relu"),
        Dense(1),
    ])
    return model


def build_univariate_gru(window_size: int, n_features: int = 1):
    _ensure_tensorflow()
    model = Sequential([
        InputLayer((window_size, n_features)),
        GRU(64),
        Dense(32, activation="relu"),
        Dense(1),
    ])
    return model


def build_univariate_cnn(window_size: int, n_features: int = 1):
    _ensure_tensorflow()
    model = Sequential([
        InputLayer((window_size, n_features)),
        Conv1D(64, kernel_size=2, activation="relu"),
        Flatten(),
        Dense(32, activation="relu"),
        Dense(1),
    ])
    return model


def build_multivariate_lstm(window_size: int, n_features: int):
    _ensure_tensorflow()
    model = Sequential([
        InputLayer((window_size, n_features)),
        LSTM(64),
        Dense(32, activation="relu"),
        Dense(1),
    ])
    return model


def build_multitarget_lstm(window_size: int, n_features: int, n_targets: int = 2):
    _ensure_tensorflow()
    model = Sequential([
        InputLayer((window_size, n_features)),
        LSTM(128, return_sequences=True),
        LSTM(64),
        Dense(64, activation="relu"),
        Dense(n_targets),
    ])
    return model


def compile_model(model):
    _ensure_tensorflow()
    model.compile(
        loss=MeanSquaredError(),
        optimizer=Adam(learning_rate=LEARNING_RATE),
        metrics=[RootMeanSquaredError()],
    )
    return model


def train_model(
    model,
    X_train,
    y_train,
    X_val,
    y_val,
    model_dir: Path,
    model_name: str = "best_model.keras",
):
    _ensure_tensorflow()
    model_dir.mkdir(parents=True, exist_ok=True)
    best_model_path = model_dir / model_name

    callbacks = [
        ModelCheckpoint(filepath=str(best_model_path), save_best_only=True),
        EarlyStopping(monitor="val_loss", patience=PATIENCE, restore_best_weights=True),
    ]

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=callbacks,
        verbose=1,
    )
    return history, best_model_path


def predict_model(model, X):
    _ensure_tensorflow()
    return model.predict(X)