"""
WiFine mini neural network (Xing et al. 2022, Sec. 3.4 / Fig. 12):

Each mini-block:
  Depthwise Conv1D (per-channel feature extraction)
  -> cheap linear (1x1 / Conv1D k=3) transform that synthesizes redundant
     feature maps (~50% compute of a full conv, Eq. 13)
  -> concatenate original + redundant maps
  -> pointwise Conv1D for cross-channel mixing
  -> BatchNorm + ReLU + Dropout

A stack of ``N_MINI_BLOCKS`` feeds a small dense head.
"""
from __future__ import annotations

from tensorflow.keras import Model
from tensorflow.keras.layers import (BatchNormalization, Concatenate, Conv1D,
                                     Dense, Dropout, Flatten, Input, ReLU)
from tensorflow.keras.optimizers import Adam

from .config import BASE_CHANNELS, DROPOUT_RATE, LEARNING_RATE, N_MINI_BLOCKS


def _mini_block(x, channels: int, name: str):
    """One WiFine mini-block operating on a (T, C) feature sequence."""
    # Depthwise: groups=channels when in_channels == channels; Keras
    # DepthwiseConv1D is available in TF >= 2.10. Fall back to grouped Conv1D.
    try:
        from tensorflow.keras.layers import DepthwiseConv1D
        dw = DepthwiseConv1D(kernel_size=3, padding="same", depth_multiplier=1,
                             name=f"{name}_dw")(x)
    except Exception:
        dw = Conv1D(channels, kernel_size=3, padding="same", groups=max(1, channels),
                    name=f"{name}_dw")(x)
    # Linear redundancy map (cheap 3-tap transform of each feature map)
    red = Conv1D(channels, kernel_size=3, padding="same", name=f"{name}_lin")(dw)
    fused = Concatenate(name=f"{name}_cat")([dw, red])  # 2 * channels
    # Pointwise mix + channel projection back to `channels`
    pw = Conv1D(channels, kernel_size=1, padding="same", name=f"{name}_pw")(fused)
    pw = BatchNormalization(name=f"{name}_bn")(pw)
    pw = ReLU(name=f"{name}_relu")(pw)
    return Dropout(DROPOUT_RATE, name=f"{name}_drop")(pw)


def build_wifine_cnn(input_shape, n_classes: int = 6, lr: float = LEARNING_RATE,
                      n_blocks: int = N_MINI_BLOCKS, base_ch: int = BASE_CHANNELS):
    inp = Input(shape=input_shape)
    # Stem: lift feature dim to base_ch
    x = Conv1D(base_ch, kernel_size=3, padding="same", name="stem")(inp)
    x = BatchNormalization(name="stem_bn")(x)
    x = ReLU(name="stem_relu")(x)

    ch = base_ch
    for i in range(n_blocks):
        x = _mini_block(x, ch, name=f"mini{i}")
        # Mild channel growth across blocks
        ch = min(ch * 2, 64)
        x = Conv1D(ch, kernel_size=1, padding="same", name=f"proj{i}")(x)

    x = Flatten()(x)
    x = Dense(128, activation="relu")(x)
    x = Dropout(DROPOUT_RATE)(x)
    out = Dense(n_classes, activation="softmax")(x)

    model = Model(inp, out, name="wifine_mini_net")
    model.compile(optimizer=Adam(learning_rate=lr),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model
