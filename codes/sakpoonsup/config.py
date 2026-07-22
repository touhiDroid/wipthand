"""Hyperparameters for the Sakpoonsup et al. reconstruction (Tables 1-2)."""

# Paper uses 50 frames @ 10 Hz (= 5 s). At our 100 Hz rate that is 500 frames;
# for a fair same-temporal-footprint comparison with the other three projects
# we use a 150-frame (~1.5 s) window, matching SignFi/WiFine/wipt_hand.
WINDOW_SIZE = 150
WINDOW_STRIDE_TRAIN = 20
WINDOW_STRIDE_EVAL = 30

# Top fraction of subcarriers retained by mean-amplitude ranking (Sec. 3.2.1)
HIGH_ENERGY_FRACTION = 0.25

HAMPEL_WINDOW = 6
HAMPEL_NSIGMAS = 3.0
SAVGOL_WINDOW = 5
SAVGOL_POLY = 3

# Table 2 training params (adapted: n_classes=6 for WiPT-Hand exercises)
LEARNING_RATE = 1e-4
BATCH_SIZE = 16
EPOCHS = 60          # paper uses 300 with early-stopping; 60 is a practical default
DROPOUT_RATE = 0.3
EARLY_STOP_PATIENCE = 10

VOTING_WINDOW = max(1, round(100 / WINDOW_STRIDE_EVAL))
