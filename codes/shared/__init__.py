"""
shared
======
Common data-loading, feature-extraction, ensembling, voting, and evaluation
utilities used by all five from-scratch re-implementations that live next to
this package (``wipt_hand``, ``wipthand``, ``signfi``, ``wifine``, ``sakpoonsup``).

None of the code here touches or imports the ``WiPT-ML`` folder. It is an
independent re-implementation (using TensorFlow/Keras) that follows the same
data format and conventions used by ``WiPT-ML/core`` so that results are
directly comparable, as required for the comparative study in
``papers/clinical_wipthand.pdf``.
"""

from .config import (
    CLASS_NAMES,
    NUM_CLASSES,
    LINK_NAMES,
    CSI_COLUMN_TITLES,
    FS_HZ,
    N_RAW_SUBCARRIERS,
    VAL_SPLIT,
    TEST_SPLIT,
)

__all__ = [
    "CLASS_NAMES",
    "NUM_CLASSES",
    "LINK_NAMES",
    "CSI_COLUMN_TITLES",
    "FS_HZ",
    "N_RAW_SUBCARRIERS",
    "VAL_SPLIT",
    "TEST_SPLIT",
]
