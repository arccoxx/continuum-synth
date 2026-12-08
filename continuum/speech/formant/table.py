"""Acoustic targets (adult male, Klatt 1980 / Peterson-Barney style) for Klatt synthesis.

vowels: (F1,F2,F3) and optionally a second target for diphthongs.
sonorants: (F1,F2,F3, av, nasal_zero_hz or None)
fricatives/stops: parallel-branch spectra as lists of (freq, bw, amp)."""
from __future__ import annotations

VOWELS = {
    "IY": [(310, 2020, 2960)], "IH": [(400, 1800, 2570)], "EH": [(530, 1680, 2500)], "AE": [(620, 1660, 2430)],
    "AA": [(700, 1220, 2600)], "AO": [(600, 990, 2570)], "AH": [(620, 1220, 2550)], "UH": [(450, 1100, 2350)],
    "UW": [(330, 1100, 2250)], "ER": [(470, 1270, 1540)],
    "EY": [(480, 1800, 2550), (360, 2050, 2800)],
    "AY": [(700, 1250, 2550), (400, 1900, 2600)],
    "OY": [(560, 900, 2500), (400, 1900, 2600)],
    "AW": [(700, 1300, 2550), (450, 1000, 2300)],
    "OW": [(500, 1000, 2400), (380, 900, 2300)],
}
SCHWA = (500, 1450, 2500)  # AH0
VOWEL_BW = (60, 90, 150)
F4, F5 = 3300.0, 3750.0
BW4, BW5 = 250.0, 200.0

# symbol: (F1,F2,F3, av, nasal_coupling, nasal_zero)
SONORANTS = {
    "L": (350, 1150, 2800, 0.8, 0.0, None), "R": (310, 1060, 1380, 0.8, 0.0, None),
    "W": (290, 610, 2150, 0.7, 0.0, None), "Y": (260, 2070, 3020, 2.1, 0.0, None),
    "M": (250, 1100, 2200, 1.2, 1.0, 1000.0), "N": (250, 1500, 2500, 0.85, 1.0, 1700.0),
    "NG": (250, 1900, 2600, 0.85, 1.0, 2300.0),
}
SONORANT_BW = {"M": (100, 100, 150), "N": (100, 100, 150), "NG": (100, 100, 150)}
NASAL_POLE, NASAL_POLE_BW, NASAL_ZERO_BW = 270.0, 100.0, 100.0

# frication spectra [(freq, bw, amp)], overall level, voiced flag
FRIC = {
    "S": ([(5200, 900, 1.0), (3900, 700, 0.55), (7600, 1500, 0.5)], 7.5),
    "Z": ([(5200, 900, 1.0), (3900, 700, 0.55), (7600, 1500, 0.5)], 7.2),
    "SH": ([(2700, 500, 1.0), (3700, 700, 0.55), (5200, 1200, 0.3)], 5.6),
    "ZH": ([(2700, 500, 1.0), (3700, 700, 0.55), (5200, 1200, 0.3)], 8.9),
    "F": ([(1500, 2500, 0.45), (5200, 3000, 0.55), (8000, 3000, 0.4)], 0.72),
    "V": ([(1500, 2500, 0.45), (5200, 3000, 0.55), (8000, 3000, 0.4)], 1.15),
    "TH": ([(1700, 2500, 0.4), (5200, 3000, 0.55), (8000, 3000, 0.45)], 0.7),
    "DH": ([(1700, 2500, 0.4), (5200, 3000, 0.55), (8000, 3000, 0.45)], 1.9),
}
FRIC_VOICED = {"Z", "ZH", "V", "DH"}

# stop bursts: place -> [(freq,bw,amp)]
BURST = {
    "bilabial": [(1300, 2200, 0.8), (3800, 3000, 0.45), (6500, 3000, 0.3)],
    "alveolar": [(4300, 1500, 1.0), (3000, 1600, 0.5), (6800, 2200, 0.7)],
    "velar": [(2000, 700, 1.0), (3100, 900, 0.5), (4600, 1500, 0.3)],
}
STOPS = {"P": ("bilabial", False), "B": ("bilabial", True), "T": ("alveolar", False), "D": ("alveolar", True),
         "K": ("velar", False), "G": ("velar", True)}
AFFRICATES = {"CH": ("SH", False), "JH": ("SH", True)}
STOP_LOCUS = {"bilabial": (220, 1000, 2200), "alveolar": (220, 1700, 2700), "velar": (220, 1900, 2400)}
STOP_PLACE_BURST_MS = {"bilabial": 8, "alveolar": 11, "velar": 12}

# locus targets for obstruents: symbol -> (F1, F2_locus, F3_locus, c2, c3). Target F_n = locus + c*(vowel F_n - locus):
# c is how much of the neighbouring vowel's value is retained (lower c => stronger place cue / longer transition)
_BIL = (220, 800, 2150, 0.45, 0.6)
_ALV = (230, 1800, 2900, 0.45, 0.6)
_VEL = (230, 2000, 2500, 0.45, 0.5)
_PAL = (280, 1900, 2550, 0.5, 0.6)
_LAB = (280, 1100, 2400, 0.6, 0.7)
_DEN = (280, 1600, 2700, 0.6, 0.7)
LOCUS = {"P": _BIL, "B": _BIL, "T": _ALV, "D": _ALV, "K": _VEL, "G": _VEL, "S": _ALV, "Z": _ALV,
         "SH": _PAL, "ZH": _PAL, "CH": _PAL, "JH": _PAL, "F": _LAB, "V": _LAB, "TH": _DEN, "DH": _DEN}

# intrinsic vowel level (relative gain on the voicing amplitude), calibrated once against LJSpeech aligned RMS levels
VOWEL_GAIN = {"AA": 0.65, "AE": 0.95, "AH": 1.0, "AO": 0.9, "AW": 0.8, "AY": 1.0, "EH": 1.45, "ER": 1.0, "EY": 1.3,
              "IH": 1.5, "IY": 1.3, "OW": 1.2, "OY": 1.9, "UH": 1.3, "UW": 1.0}
