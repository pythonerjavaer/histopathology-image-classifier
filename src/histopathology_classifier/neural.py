"""Optional TensorFlow MLP and CNN architectures."""

from __future__ import annotations

from typing import Any


def _tensorflow() -> tuple[Any, Any, Any]:
    try:
        import tensorflow as tf
        from tensorflow.keras import Sequential, layers, regularizers
    except ImportError as exc:
        raise RuntimeError("Install the optional deep-learning dependencies with: pip install '.[deep]'") from exc
    return tf, Sequential, (layers, regularizers)


def build_mlp(input_shape: tuple[int, ...], classes: int, dropout: float = 0.4) -> Any:
    tf, Sequential, helpers = _tensorflow()
    layers, regularizers = helpers
    model = Sequential(
        [
            layers.Input(shape=input_shape),
            layers.Flatten(),
            layers.Dense(256, activation="relu", kernel_regularizer=regularizers.l2(1e-4)),
            layers.BatchNormalization(),
            layers.Dropout(dropout),
            layers.Dense(128, activation="relu", kernel_regularizer=regularizers.l2(1e-4)),
            layers.Dropout(dropout),
            layers.Dense(classes, activation="softmax"),
        ]
    )
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def build_cnn(input_shape: tuple[int, ...], classes: int, dropout: float = 0.4) -> Any:
    tf, Sequential, helpers = _tensorflow()
    layers, regularizers = helpers
    model = Sequential(
        [
            layers.Input(shape=input_shape),
            layers.Conv2D(32, 3, padding="same", activation="relu"),
            layers.BatchNormalization(),
            layers.MaxPooling2D(),
            layers.Conv2D(64, 3, padding="same", activation="relu"),
            layers.BatchNormalization(),
            layers.MaxPooling2D(),
            layers.GlobalAveragePooling2D(),
            layers.Dropout(dropout),
            layers.Dense(classes, activation="softmax", kernel_regularizer=regularizers.l2(1e-4)),
        ]
    )
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model

