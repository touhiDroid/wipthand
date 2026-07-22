"""Hyperparameters for the WiFine reconstruction (Xing et al. 2022)."""

WINDOW_SIZE = 150
WINDOW_STRIDE_TRAIN = 20
WINDOW_STRIDE_EVAL = 30

# Amplitude MCW (Algorithm 2): sliding window over subcarrier x "antenna"
MCW_SUBCARRIER_WIN = 3
# Kernel CCA: number of retained canonical components per view
N_CCA_COMPONENTS = 16

# Mini-net
N_MINI_BLOCKS = 2
BASE_CHANNELS = 16
DROPOUT_RATE = 0.3
LEARNING_RATE = 1e-3
EPOCHS = 30
BATCH_SIZE = 64

VOTING_WINDOW = max(1, round(100 / WINDOW_STRIDE_EVAL))
