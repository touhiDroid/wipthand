"""
ACM Wi-PT-Hand DNN (wipthand.pdf Sec. 3.4 / Fig. 5): four dense layers with
dropout between them. Input is a flattened 200 x 10 CSI window.
"""
from __future__ import annotations

from tensorflow.keras import Sequential
from tensorflow.keras.layers import BatchNormalization, Dense, Dropout, Flatten, Input
from tensorflow.keras.optimizers import Adam

from .config import DENSE_UNITS, DROPOUT_RATES, LEARNING_RATE, N_PC, WINDOW_SIZE


def build_wipthand_dnn(input_shape=(WINDOW_SIZE, N_PC), n_classes: int = 6,
                        lr: float = LEARNING_RATE):
    layers = [Input(shape=input_shape), Flatten()]
    for units, drop in zip(DENSE_UNITS, DROPOUT_RATES):
        layers.append(Dense(units, activation="relu"))
        layers.append(BatchNormalization())
        layers.append(Dropout(drop))
    layers.append(Dense(n_classes, activation="softmax"))

    model = Sequential(layers, name="wipthand_dnn")
    model.compile(
        optimizer=Adam(learning_rate=lr),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model
