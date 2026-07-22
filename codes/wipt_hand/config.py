"""Hyperparameters for the wipt_hand system, matching clinical_wipthand.pdf
Section III-D unless noted otherwise.
"""

N_PC = 32                 # PCA components retained after amplitude/Hampel/rolling-mean (Sec III-D-1)
HAMPEL_WINDOW = 10
ROLLING_WINDOW = 10
ROLLING_PASSES = 2

RAW_WINDOW_SIZE = 180      # frames per raw sliding window (Sec III-D-4)
DROP_FRAMES = 30           # frames randomly dropped per augmented sample
N_AUGS_TRAIN = 3           # augmented sequences generated per raw training window
MODEL_INPUT_LEN = RAW_WINDOW_SIZE - DROP_FRAMES  # 150, fixed CNN input length

# Sliding-window strides. The paper uses stride=1 over the full multi-hour,
# multi-participant corpus (16 training datasets); we only have a single
# ~40-minute session, so a larger stride is used by default to keep runtime
# tractable on a CPU while still producing thousands of training windows.
# Decrease these (down to 1) for closer-to-paper fidelity if more compute
# time is available.
WINDOW_STRIDE_TRAIN = 20
WINDOW_STRIDE_EVAL = 30

SAKOE_CHIBA_RADIUS = 50    # frames, Sec III-D-3 (500 ms @ 100 Hz)
FS_HZ = 100.0

# K windows for majority voting (Sec III-D-6). The paper's K=100 assumes
# near-continuous (stride~1) windows, i.e. K spans ~1s of real time. Since
# our WINDOW_STRIDE_EVAL=30 makes each *our* window span 30x more real time
# than a paper window, we scale K down by the same stride ratio so the vote
# covers a comparable real-time duration (~K windows * stride frames / 100Hz)
# instead of oversmoothing across the ~20-30-window action segments present
# in our single-session test split.
VOTING_WINDOW = max(1, round(100 / WINDOW_STRIDE_EVAL))  # ~= 3 windows (~0.9s)

EPOCHS = 20
BATCH_SIZE = 64
DROPOUT_RATE = 0.3
LEARNING_RATE = 1e-3
