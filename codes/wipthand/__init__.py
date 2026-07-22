"""
wipthand
========
From-scratch TensorFlow/Keras reconstruction of the lightweight **DNN**
classifier from ``papers/wipthand.pdf`` (Touhiduzzaman et al., ACM HEALTH
2025 / Wi-PT-Hand): amplitude -> denoise -> PCA (10 components) ->
fixed 200-frame windows -> 4-layer Dense network.

Used as a comparative baseline alongside the clinical ``wipt_hand`` CNN
pipeline (clinical_wipthand.pdf), SignFi, WiFine, and Sakpoonsup et al.
"""
