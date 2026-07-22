"""
SignFi 9-layer CNN (Ma et al. 2018, Fig. 7 / Sec. 3.2):
  Input -> Conv2D(3x3, 3 kernels, pad=same) -> BN -> ReLU
        -> AvgPool(3x3, stride=3) -> Dropout(0.6)
        -> Dense(n_classes) -> Softmax
trained with SGDM (lr=0.01, momentum=0.9) + L2 weight decay 0.01.
"""
from __future__ import annotations

from tensorflow.keras import Sequential, regularizers
from tensorflow.keras.layers import (AveragePooling2D, BatchNormalization, Conv2D,
                                     Dense, Dropout, Flatten, Input, ReLU)
from tensorflow.keras.optimizers import SGD

from .config import (CONV_KERNEL_SIZE, DROPOUT_RATE, LEARNING_RATE, L2_REG,
                      MOMENTUM, NUM_CONV_KERNELS)


def build_signfi_cnn(input_shape, n_classes: int = 6, lr: float = LEARNING_RATE):
    reg = regularizers.l2(L2_REG)
    model = Sequential([
        Input(shape=input_shape),
        Conv2D(filters=NUM_CONV_KERNELS, kernel_size=CONV_KERNEL_SIZE,
               strides=(1, 1), padding="same", kernel_regularizer=reg),
        BatchNormalization(epsilon=1e-6),
        ReLU(),
        AveragePooling2D(pool_size=(3, 3), strides=(3, 3), padding="valid"),
        Dropout(DROPOUT_RATE),
        Flatten(),
        Dense(n_classes, activation="softmax", kernel_regularizer=reg),
    ])
    model.compile(
        optimizer=SGD(learning_rate=lr, momentum=MOMENTUM),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model
