"""The vowel inventory and published reference values used by the current page (pronunciation-map index.html).

`m` is [F1, F2] in Hz from the page's sources (RP: Hawkins & Midgley 2005, young males, hVd words; Russian: Fant
1960, Sorokin et al. 2009, MSU notes). `b`, `h`, `r` are the page's chart backness, openness and rounding (0..1).
These are kept only for the baseline; the harness builds its own targets from native speech.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Vowel:
    k: str
    lang: str  # "rp" or "ru"
    b: float
    h: float
    r: float
    m: tuple[float, float] | None
    long: bool = False
    words: str = ""


RP = [
    Vowel("iː", "rp", 0.06, 0.07, 0.0, (276, 2338), True, "sheep, need, clean"),
    Vowel("ɪ", "rp", 0.10, 0.20, 0.0, (393, 2174), False, "ship, sick, gym"),
    Vowel("e", "rp", 0.04, 0.64, 0.0, (600, 1926), False, "bread, bed"),
    Vowel("æ", "rp", 0.05, 0.97, 0.0, (916, 1473), False, "jam, bad, cat"),
    Vowel("ʌ", "rp", 0.62, 0.76, 0.0, (658, 1208), False, "bus, mud, mother"),
    Vowel("ɑː", "rp", 0.90, 0.90, 0.0, (604, 1040), True, "father, card, stars"),
    Vowel("ɒ", "rp", 1.00, 0.60, 0.6, (483, 865), False, "shot, knock, dog, collar"),
    Vowel("ɔː", "rp", 0.97, 0.32, 0.9, (392, 630), True, "caller, water, board"),
    Vowel("ʊ", "rp", 0.62, 0.22, 0.45, (413, 1287), False, "good, book, foot"),
    Vowel("uː", "rp", 0.42, 0.05, 0.7, (289, 1616), True, "news, food, you"),
    Vowel("ɜː", "rp", 0.60, 0.45, 0.0, (494, 1372), True, "birthday, Thursday, word"),
    Vowel("ə", "rp", 0.50, 0.60, 0.0, None, False, "around, litre, a, of"),
]

RU = [
    Vowel("и", "ru", 0.00, 0.00, 0.0, (240, 2250)),
    Vowel("ы", "ru", 0.60, 0.04, 0.0, (300, 1800)),
    Vowel("э", "ru", 0.20, 0.60, 0.0, (540, 1660)),
    Vowel("а", "ru", 0.66, 1.00, 0.0, (700, 1080)),
    Vowel("о", "ru", 0.90, 0.50, 0.75, (535, 780)),
    Vowel("у", "ru", 1.00, 0.00, 1.0, (300, 625)),
]

ALL = {v.k: v for v in RP + RU}

# The 11 stressed RP monophthongs the harness evaluates (schwa has no measured target).
RP_MONO = [v.k for v in RP if v.m is not None]
# Russian stressed vowels used as calibration anchors (ы is excluded, as on the page: its reference is an estimate).
RU_ANCHORS = ["и", "э", "а", "о", "у"]
# Minimal-pair partner for each RP vowel, as on the page.
PAIR = {
    "iː": "ɪ", "ɪ": "iː", "e": "æ", "æ": "e", "ʌ": "ɑː", "ɑː": "ʌ",
    "ɒ": "ɔː", "ɔː": "ɒ", "ʊ": "uː", "uː": "ʊ", "ɜː": "ɔː",
}
# English "corner" vowels a native's calibration can use in the leave-one-speaker-out test.
EN_ANCHORS = ["iː", "ɑː", "ɔː"]
