"""Hyperparameters for the ACM Wi-PT-Hand DNN (wipthand.pdf Sec. 3.4).

User-specified comparative-study settings: 10 PCA components and a 200-frame
CSI window. Architecture follows the paper's four-dense-layer DNN (with
dropout) plus the Dense(192/128/64) widths used in the accompanying WiPT-ML
reference notebooks.
"""

N_PC = 10
WINDOW_SIZE = 200

HAMPEL_WINDOW = 10
ROLLING_WINDOW = 10
ROLLING_PASSES = 2

WINDOW_STRIDE_TRAIN = 10
WINDOW_STRIDE_EVAL = 10

# Dense widths (Fig. 5 / WiPT-ML ensemble notebooks)
DENSE_UNITS = (192, 128, 64)
DROPOUT_RATES = (0.8, 0.7, 0.5)
LEARNING_RATE = 1e-3
BATCH_SIZE = 1024   # paper Sec. 3.4
EPOCHS = 30

VOTING_WINDOW = 100
