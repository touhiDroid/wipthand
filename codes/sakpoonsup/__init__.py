"""
sakpoonsup
==========
From-scratch TensorFlow/Keras reconstruction of Sakpoonsup & Taparugssanagorn
(Applied Soft Computing, 2025/2026) adapted to the WiPT-Hand four-link ESP32
CSI dataset, for the fair baseline comparison in clinical_wipthand.pdf
Section IV-E.

Pipeline (Sakpoonsup Sec. 3.2-3.3 / Tables 1-2):
  null-subcarrier drop -> top-25% high-energy subcarrier selection
  -> min-max normalize -> Hampel (W=6) -> Savitzky-Golay (W=5, p=3)
  -> (frames x subcarriers) CSI-amplitude image
  -> Conv2D CNN (16/16 filters, MaxPool, Dropout, Dense-64, Softmax)
  -> shared validation-weighted ensemble + majority voting across 4 links.
"""
