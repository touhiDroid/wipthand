"""
Sakpoonsup CNN (Table 1), adapted for 6 WiPT-Hand classes.

Note: the paper's Table 1 lists ReLU on the final Dense layer; that is almost
certainly a typographical error for a multi-class classifier trained with
categorical cross-entropy. We use Softmax on the output (standard practice
and required for ``sparse_categorical_crossentropy``), matching the paper's
stated loss function.
"""
from __future__ import annotations

from tensorflow.keras import Sequential
from tensorflow.keras.layers import (Conv2D, Dense, Dropout, Flatten, Input,
                                     MaxPooling2D)
from tensorflow.keras.optimizers import Adam

from .config import DROPOUT_RATE, LEARNING_RATE


def build_sakpoonsup_cnn(input_shape, n_classes: int = 6, lr: float = LEARNING_RATE):
    # input_shape: (WINDOW_SIZE, n_subcarriers, 1)
    model = Sequential([
        Input(shape=input_shape),
        Conv2D(16, kernel_size=(3, 3), strides=(1, 1), padding="same", activation="relu"),
        MaxPooling2D(pool_size=(2, 2), strides=(2, 2)),
        Dropout(DROPOUT_RATE),

        Conv2D(16, kernel_size=(3, 3), strides=(1, 1), padding="same", activation="relu"),
        MaxPooling2D(pool_size=(2, 2), strides=(2, 2)),
        Dropout(DROPOUT_RATE),

        Flatten(),
        Dense(64, activation="relu"),
        Dropout(DROPOUT_RATE),
        Dense(n_classes, activation="softmax"),
    ])
    model.compile(
        optimizer=Adam(learning_rate=lr),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model
