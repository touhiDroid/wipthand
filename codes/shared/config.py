"""
Shared constants describing the WiPT-Hand dataset format.

These mirror the conventions used by ``WiPT-ML/core`` (class names, CSI CSV
column layout, sampling rate, train/val/test split ratios, WiFi-link naming)
so that the four from-scratch projects in this ``codes`` folder are trained
and evaluated on data that is structurally identical to the baseline
reference implementation, without importing/modifying any WiPT-ML code.
"""

# The six spatial hand-rehabilitation exercises (dish-to-dish transitions)
# collected in the `40f_touhid_Sg_1Oct2025` dataset.
CLASS_NAMES = [
    "Green to Yellow Dish",
    "Green to Blue Dish",
    "Blue to Yellow Dish",
    "Yellow to Red Dish",
    "Red to Blue Dish",
    "Red to Green Dish",
]
NUM_CLASSES = len(CLASS_NAMES)
LABEL_TO_ID = {name: idx for idx, name in enumerate(CLASS_NAMES)}
ID_TO_LABEL = {idx: name for idx, name in enumerate(CLASS_NAMES)}

# The four ESP32 Tx-Rx WiFi links arranged in the Faraday enclosure:
#   h  -> horizontal pair
#   v  -> vertical pair
#   lr -> left-to-right diagonal pair
#   rl -> right-to-left diagonal pair
LINK_NAMES = ["h", "v", "lr", "rl"]

# CSI capture filenames per link.
# Early sessions use named files (ttyUSB_h.csv …). Later / clinical sessions
# use numbered ttyUSB{0..3}.csv with the channel→link map recorded in notes.txt
# of session 1_D11_120524_boyd:
#   0 -> rl,  1 -> h,  2 -> v,  3 -> lr
LINK_CSI_FILENAMES = {
    "h":  ("ttyUSB_h.csv",  "ttyUSB1.csv"),
    "v":  ("ttyUSB_v.csv",  "ttyUSB2.csv"),
    "lr": ("ttyUSB_lr.csv", "ttyUSB3.csv"),
    "rl": ("ttyUSB_rl.csv", "ttyUSB0.csv"),
}


def resolve_csi_csv(data_dir, link_name: str):
    """Return the on-disk CSI CSV Path for ``link_name`` under ``data_dir``.

    Prefers the named ``ttyUSB_<link>.csv`` form; falls back to the numbered
    ``ttyUSB{0..3}.csv`` form used by most volunteer/clinical folders.
    """
    from pathlib import Path
    data_dir = Path(data_dir)
    candidates = LINK_CSI_FILENAMES.get(link_name)
    if not candidates:
        raise KeyError(f"Unknown link_name={link_name!r}; expected one of {LINK_NAMES}")
    for name in candidates:
        path = data_dir / name
        if path.is_file():
            return path
    tried = ", ".join(candidates)
    raise FileNotFoundError(
        f"No CSI file for link '{link_name}' under {data_dir} (tried: {tried})"
    )

# Column layout of the raw `ttyUSB_<link>.csv` CSI capture files produced by
# CSI-Pi / the ESP32 CSI Tx-Rx pairs.
CSI_COLUMN_TITLES = [
    "type", "role", "mac", "rssi", "rate", "sig_mode", "mcs", "bandwidth", "smoothing", "not_sounding",
    "aggregation", "stbc", "fec_coding", "sgi", "noise_floor", "ampdu_cnt", "channel",
    "secondary_channel", "local_timestamp", "ant", "sig_len", "rx_state", "real_time_set",
    "real_timestamp", "len", "CSI_DATA", "uuid", "timestamp", "exp_name",
]

# Each CSI_DATA string contains 64 subcarriers x (real, imag) = 128 int16 values.
N_RAW_SUBCARRIERS = 64
# Columns (0-indexed, into the 64-length amplitude/phase vector) that correspond
# to null/guard subcarriers and are dropped, leaving 52 usable subcarriers.
NULL_SUBCARRIER_IDX = [0, 1, 2, 3, 4, 5, 32, 59, 60, 61, 62, 63]
N_USABLE_SUBCARRIERS = N_RAW_SUBCARRIERS - len(NULL_SUBCARRIER_IDX)  # 52

FS_HZ = 100.0  # CSI sampling rate (Hz)

VAL_SPLIT = 0.2
TEST_SPLIT = 0.2

RANDOM_SEED = 42
