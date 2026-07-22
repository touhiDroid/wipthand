"""
wifine
======
From-scratch TensorFlow/Keras reconstruction of WiFine (Xing et al., TOSN
2022) adapted to the WiPT-Hand four-link ESP32 CSI dataset, for the fair
baseline comparison in clinical_wipthand.pdf Section IV-E.

Pipeline (WiFine Sec. 3):
  amplitude MCW calibration + temporal phase-difference selection
  -> kernel-CCA cross-dimensional fusion
  -> mini neural-network blocks (depthwise + linear redundancy + pointwise)
  -> shared validation-weighted ensemble + majority voting across 4 links.
"""
