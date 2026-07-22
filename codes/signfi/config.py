"""Hyperparameters for the SignFi reconstruction (Ma et al. 2018, Sec. 3.2)."""

# Sliding window over the 100 Hz ESP32 stream. SignFi originally used 200
# CSI samples per gesture at ~Intel 5300 rates; we keep a comparable ~1.5 s
# window so all four projects see the same temporal footprint.
WINDOW_SIZE = 150
WINDOW_STRIDE_TRAIN = 20
WINDOW_STRIDE_EVAL = 30

# SignFi CNN / optimizer (Fig. 7 + Sec. 3.2)
NUM_CONV_KERNELS = 3
CONV_KERNEL_SIZE = (3, 3)
POOL_SIZE = (3, 3)
DROPOUT_RATE = 0.6
LEARNING_RATE = 0.01
MOMENTUM = 0.9
L2_REG = 0.01
EPOCHS = 30
BATCH_SIZE = 64

VOTING_WINDOW = max(1, round(100 / WINDOW_STRIDE_EVAL))
