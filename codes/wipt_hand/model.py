"""
Per-link 1-D CNN classifier (clinical_wipthand.pdf Section III-D-4, Fig. 2b):
two Conv1D blocks (kernel sizes 3 and 5, with batch-norm) followed by three
dense layers (256/128/64) with dropout and a 6-way softmax head.
"""
from __future__ import annotations

from tensorflow.keras import Sequential
from tensorflow.keras.layers import (BatchNormalization, Conv1D, Dense, Dropout,
                                     Flatten, Input)
from tensorflow.keras.optimizers import Adam

from .config import DROPOUT_RATE, LEARNING_RATE, MODEL_INPUT_LEN, N_PC


def build_wipt_hand_cnn(input_shape=(MODEL_INPUT_LEN, N_PC), n_classes: int = 6,
                         lr: float = LEARNING_RATE, dropout_rate: float = DROPOUT_RATE):
    model = Sequential([
        Input(shape=input_shape),
        Conv1D(filters=64, kernel_size=3, activation="relu", padding="same"),
        BatchNormalization(),

        Conv1D(filters=128, kernel_size=5, activation="relu", padding="same"),
        BatchNormalization(),

        Flatten(),

        Dense(256, activation="relu"),
        Dropout(dropout_rate),

        Dense(128, activation="relu"),
        Dropout(dropout_rate),

        Dense(64, activation="relu"),
        Dense(n_classes, activation="softmax"),
    ])

    model.compile(optimizer=Adam(learning_rate=lr), loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    return model
