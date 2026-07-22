"""
signfi
======
From-scratch TensorFlow/Keras reconstruction of SignFi (Ma et al., IMWUT
2018) adapted to the WiPT-Hand four-link ESP32 CSI dataset, for the fair
baseline comparison in clinical_wipthand.pdf Section IV-E.

Pipeline (SignFi Sec. 3):
  amplitude + STO/SFO-sanitized phase -> (T, n_sub, 2) CSI image
  -> 9-layer Conv2D CNN (3x3 / BN / ReLU / AvgPool / Dropout / Dense / Softmax)
  -> shared validation-weighted ensemble + majority voting across 4 links.
"""
