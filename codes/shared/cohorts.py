"""
WiPT-Hand multi-cohort session registry (clinical_wipthand.pdf Sec. IV / Fig. 7).

Maps the on-disk folder names (from the data-root screenshots) to the paper's
DXY / T-Y code names. The ``is_train`` flag matches the third column of the
user's dataset table: 1 = one of the 16 train+internal-validation sessions,
0 = held-out volunteer (external test). Clinical T-Y sessions are always eval-only.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence


@dataclass(frozen=True)
class SessionSpec:
    code: str                 # e.g. "D11", "T-1", "D0"
    folder: str               # exact directory name under --data_root
    relatable: str            # human-readable name from the table
    is_train: bool            # True => part of the 16 train/internal-val set
    is_clinical: bool = False


# ---------------------------------------------------------------------------
# Full volunteer (D*) roster — folder names match the attached screenshots.
# ---------------------------------------------------------------------------
VOLUNTEER_SESSIONS: List[SessionSpec] = [
    SessionSpec("D11",  "1_D11_120524_boyd",                          "120524_Boyd",           True),
    SessionSpec("D21",  "2_D21_120624_ALEXv2",                         "120624_AlexV2",          False),
    SessionSpec("D22",  "3_D22_120624_SOPHIEv2",                       "120624_SophieV2",        True),
    SessionSpec("D23",  "4_D23_120624_ZACH",                           "120624_Zach",            False),
    SessionSpec("D31",  "5_D31_1737578877.8562174_jd12225",            "jd12225",                False),
    SessionSpec("D41",  "6_D41_1737724544.0938048_jr12425a",           "jr12425a",               False),
    SessionSpec("D42",  "7_D42_1737727525.218212_lm12425a",            "lm12425a - SG2",         True),
    SessionSpec("D51",  "8_D51_1737997581.6169631_js12725",            "js12725",                False),
    SessionSpec("D61",  "9_D61_1738072995.9476743_TZ1282025",          "TZ1282025",              False),
    SessionSpec("D62",  "10_D62_1738083606.9993808_TS1282025",         "TS1282025",              False),
    SessionSpec("D71",  "11_D71_1738170215.0052009_KF12925",           "KF12925",                False),
    SessionSpec("D81",  "12_D81_1738257359.9860907_kk13025",           "kk13025",                True),
    SessionSpec("D91",  "13_D91_1738328800.2722316_ku13125",           "ku13125",                True),
    SessionSpec("D101", "14_D101_1738331391.5577807_me13125",          "me13125",                False),
    SessionSpec("D111", "15_D111_1738601997.5715458_SS232025",         "SS232025",               False),
    SessionSpec("D121", "16_D121_1738688596.1664362_JW2425",           "JW2425",                 True),
    SessionSpec("D131", "17_D131_1738774900.6626923_as2525",           "AS2525",                 False),
    SessionSpec("D141", "18_D141_1738861999.9318068_AF2625",           "AF2625",                 False),
    SessionSpec("D151", "19_D151_1738936596.5791924_bn2725c",          "BN2725c",                False),
    SessionSpec("D152", "20_D152_1738938901.7843802_ck2725",           "CK2725",                 True),
    SessionSpec("D161", "21_D161_1742487854.3072824_pp32025",          "PP32025",                False),
    SessionSpec("D171", "22_D171_1742562589.960634_jh32125",           "JH32125",                False),
    SessionSpec("D172", "23_D172_1742566248.0490007_bp32125a",         "BP32125a",               False),
    SessionSpec("D181", "24_D181_1742832629.0578237_mp32425",          "MP32425",                True),
    SessionSpec("D191", "25_D191_1742919026.7738779_cp32525",          "CP32525",                True),
    SessionSpec("D201", "26_D201_1743004715.5752492_WB32625",          "WB32625",                True),
    SessionSpec("D211", "27_D211_1743167036.085962_jd32825a",          "JD32825a",               False),
    SessionSpec("D212", "28_D212_1743171122.3464875_db32825a",         "DB32825a",               False),
    SessionSpec("D301", "29_D301_1756401000.550011_mw82825a",          "MW-82825",               False),
    SessionSpec("D302", "30_D302_1756404915.5735445_ep82825ab",        "EP-82825*",              False),
    SessionSpec("D401", "31_D401_1756487965.9037611_sm82925a",         "SM-82925-2",             True),
    SessionSpec("D402", "32_D402_1756490881.9946308_jm82925",          "JM-82925-2",             False),
    SessionSpec("D501", "33_D501_1756839965.5819051_zs90225",          "ZS-90225",               False),
    SessionSpec("D601", "34_D601_1756998705.2346919_me90425",          "ME-90425",               True),
    SessionSpec("D701", "35_D701_1757094342.6712909_ku90525",          "KU-90525-2",             False),
    SessionSpec("D801", "36_D801_1757506335.3533309_lm91025",          "LM-91025",               True),
    SessionSpec("D802", "37_D802_1757509043.5148644_gg91025",          "GG-91025*",              True),
    SessionSpec("D901", "38s_1756314709.0948076_me82725",              "ME82725 - slow",         True),
    SessionSpec("D902", "39s_1756318470.7830648_sl82725a",             "SL82725a - slow",        False),
    SessionSpec("D0",   "40f_touhid_Sg_1Oct2025",                      "touhid_sg_11025 - SG1",  True),
]

CLINICAL_SESSIONS: List[SessionSpec] = [
    SessionSpec("T-1",  "T1_1753110601.7500901_jt072125",                    "JT-072125",  False, True),
    SessionSpec("T-2",  "T2_1760384699.4437995_jj101325a",                   "JJ-072125",  False, True),
    SessionSpec("T-3",  "T3_1754335313.3301046_aja080425",                   "AJA-080425", False, True),
    SessionSpec("T-4",  "T4_1755785988.170797_dp082125",                     "DP-082125",  False, True),
    SessionSpec("T-5",  "T5_1756911958.9421163_nb090325",                    "NB-90325",   False, True),
    SessionSpec("T-6",  "T6_1760122927.8251321_singlePairIssue_sy101025",    "SY-101025",  False, True),
    SessionSpec("T-7",  "T7_1760469287.158042_rs101425",                     "RS-101425",  False, True),
    SessionSpec("T-8",  "T8_1760724853.3173032_im101725",                    "IM101725",   False, True),
    SessionSpec("T-9",  "T9_1760983800.0118327_cc102025a",                   "CC102025a",  False, True),
    SessionSpec("T-10", "T10_1760986911.9276536_or102025",                   "OR102025",   False, True),
    SessionSpec("T-11", "T11_1761048434.1759973_ag102125",                   "AG102125",   False, True),
]

TRAIN_SESSIONS: List[SessionSpec] = [s for s in VOLUNTEER_SESSIONS if s.is_train]
EXTERNAL_SESSIONS: List[SessionSpec] = [s for s in VOLUNTEER_SESSIONS if not s.is_train]
# Paper Fig. 7 "External Test" uses the held-out volunteers (flag=0). There are
# 24 such folders; the paper text's "40 datasets" refers to the full volunteer
# pool size. Internal Validation uses the 20% repetition-holdout of the 16
# train sessions.


def train_folders() -> List[str]:
    return [s.folder for s in TRAIN_SESSIONS]


def external_folders() -> List[str]:
    return [s.folder for s in EXTERNAL_SESSIONS]


def clinical_folders() -> List[str]:
    return [s.folder for s in CLINICAL_SESSIONS]


@dataclass
class CohortResolveResult:
    found: List[Path]
    missing_folders: List[str]
    incomplete: List[str]
    expected: int
    cohort_label: str = ""

    @property
    def n_present(self) -> int:
        return len(self.found)

    def summary_dict(self) -> dict:
        return {
            "cohort": self.cohort_label or None,
            "expected": self.expected,
            "present": self.n_present,
            "missing_count": len(self.missing_folders),
            "incomplete_count": len(self.incomplete),
            "present_folders": [p.name for p in self.found],
            "missing_folders": list(self.missing_folders),
            "incomplete": list(self.incomplete),
        }


def validate_session_dir(path: Path) -> List[str]:
    """Return list of missing required files inside a session folder.

    Accepts either named CSI files (``ttyUSB_h.csv`` …) or the numbered
    form (``ttyUSB0..3.csv``) used by most volunteer/clinical sessions.
    """
    from .config import LINK_NAMES, resolve_csi_csv

    missing: List[str] = []
    if not (path / "annotations.csv").is_file():
        missing.append("annotations.csv")
    bad_links = []
    for link in LINK_NAMES:
        try:
            resolve_csi_csv(path, link)
        except FileNotFoundError:
            bad_links.append(link)
    if bad_links:
        missing.append(f"CSI for links [{','.join(bad_links)}] (need ttyUSB_<link>.csv or ttyUSB0-3.csv)")
    return missing


def resolve_session_dirs(
    data_root: str | Path,
    sessions: Sequence[SessionSpec],
    *,
    skip_missing: bool = True,
    require_csi_files: bool = True,
    warn: bool = True,
) -> CohortResolveResult:
    """Resolve session folders under ``data_root``.

    Parameters
    ----------
    skip_missing
        If True (default), absent or incomplete folders are skipped with a
        warning instead of raising. If False, raises ``FileNotFoundError``
        when anything is missing (legacy strict mode).
    require_csi_files
        If True, a folder that exists but lacks ``annotations.csv`` or any of
        the four ``ttyUSB_*.csv`` links is treated as incomplete / skipped.
    """
    root = Path(data_root)
    found: List[Path] = []
    missing_folders: List[str] = []
    incomplete: List[str] = []

    for s in sessions:
        p = root / s.folder
        if not p.is_dir():
            missing_folders.append(s.folder)
            if warn:
                print(f"  [WARN] missing session folder — skipping: {s.folder}  ({s.code} / {s.relatable})")
            continue
        if require_csi_files:
            miss = validate_session_dir(p)
            if miss:
                incomplete.append(f"{s.folder} (missing: {', '.join(miss)})")
                if warn:
                    print(f"  [WARN] incomplete session — skipping: {s.folder}  "
                          f"(missing {', '.join(miss)})")
                continue
        found.append(p)

    if not skip_missing and (missing_folders or incomplete):
        raise FileNotFoundError(
            f"{len(missing_folders) + len(incomplete)} session(s) unavailable under {root}:\n  - "
            + "\n  - ".join((missing_folders + incomplete)[:12])
            + ("\n  ..." if len(missing_folders) + len(incomplete) > 12 else "")
        )

    result = CohortResolveResult(
        found=found,
        missing_folders=missing_folders,
        incomplete=incomplete,
        expected=len(sessions),
        cohort_label="",
    )
    if warn:
        print(f"  -> using {result.n_present}/{result.expected} listed sessions "
              f"({len(missing_folders)} missing, {len(incomplete)} incomplete)")
    return result


def resolve_cohort(
    data_root: str | Path,
    sessions: Sequence[SessionSpec],
    cohort_label: str,
    **kwargs,
) -> CohortResolveResult:
    """Convenience wrapper that stamps ``cohort_label`` onto the resolve result."""
    result = resolve_session_dirs(data_root, sessions, **kwargs)
    result.cohort_label = cohort_label
    return result


def summarize_cohorts(data_root: str | Path | None = None) -> dict:
    """Static registry summary; if ``data_root`` is given, also report on-disk availability."""
    out = {
        "train_internal": [{"code": s.code, "folder": s.folder, "name": s.relatable} for s in TRAIN_SESSIONS],
        "external_test": [{"code": s.code, "folder": s.folder, "name": s.relatable} for s in EXTERNAL_SESSIONS],
        "clinical_test": [{"code": s.code, "folder": s.folder, "name": s.relatable} for s in CLINICAL_SESSIONS],
        "n_train": len(TRAIN_SESSIONS),
        "n_external": len(EXTERNAL_SESSIONS),
        "n_clinical": len(CLINICAL_SESSIONS),
    }
    if data_root is not None:
        out["availability"] = {
            "train_internal": resolve_cohort(data_root, TRAIN_SESSIONS, "train_internal", warn=False).summary_dict(),
            "external_test": resolve_cohort(data_root, EXTERNAL_SESSIONS, "external_test", warn=False).summary_dict(),
            "clinical_test": resolve_cohort(data_root, CLINICAL_SESSIONS, "clinical_test", warn=False).summary_dict(),
        }
    return out
