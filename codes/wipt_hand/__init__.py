"""
wipt_hand
=========
From-scratch TensorFlow/Keras re-implementation of the full system described
in ``papers/clinical_wipthand.pdf``: per-link 1-D CNNs, drop-frame data
augmentation, speed-invariant downsampling + DTW alignment, a
validation-F1-weighted multinomial-logistic-regression ensemble, and
temporal majority voting.

This package only depends on ``shared`` and does not import or modify any
code from ``codes/WiPT-ML``.
"""
