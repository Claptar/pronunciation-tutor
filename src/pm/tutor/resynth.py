"""Move the formants of one vowel in a recording: "how would my take sound with the vowel over there?"

Source-filter resynthesis with Praat (parselmouth). Inside the vowel the recording is resampled to twice the analysis
ceiling, an LPC inverse filter recovers the voice source, the measured Burg formants are scaled (F1 and F2 by their
own factors, F3 up by the same factor as F2 if asked), and the source is filtered with the scaled formants. The result
replaces the band below the ceiling inside the vowel only; the band above the ceiling and everything outside the vowel
stay the original recording, with short cross-fades, so the consonants and the voice are the speaker's own.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfiltfilt

RAMP = 0.025  # s: the shift fades in and out over this much at each edge of the vowel


def _weight(t: np.ndarray, t0: float, t1: float, ramp: float = RAMP) -> np.ndarray:
    """1 inside [t0, t1], linear ramps of `ramp` s outside it, 0 elsewhere."""
    w = np.clip((t - (t0 - ramp)) / ramp, 0, 1) * np.clip(((t1 + ramp) - t) / ramp, 0, 1)
    return w


def shift_vowel(x: np.ndarray, sr: int, t0: float, t1: float, f1: float, f2: float, ceiling_hz: float = 5500.0,
                f3: float | None = None) -> np.ndarray:
    """Return x with the vowel at [t0, t1] s moved: F1 times f1, F2 times f2 (F3 times f3, default unchanged).

    Factors are ratios, e.g. f1=1.2 raises F1 by 20% (a more open vowel). Outside the vowel and above the ceiling the
    original signal is kept."""
    import parselmouth
    from parselmouth.praat import call

    x = np.asarray(x, dtype=np.float64)
    f3 = 1.0 if f3 is None else f3
    pad = 0.06  # analyse a little either side so the LPC and formant windows are full at the edges
    a, b = max(0, int((t0 - RAMP - pad) * sr)), min(len(x), int((t1 + RAMP + pad) * sr))
    seg = parselmouth.Sound(x[a:b], sampling_frequency=sr)
    fs = 2 * ceiling_hz
    low = call(seg, "Resample", fs, 50)
    lpc = call(low, "To LPC (burg)", 12, 0.025, 0.005, 50)
    source = call([low, lpc], "Filter (inverse)")
    fmt = call(low, "To Formant (burg)", 0.005, 5, ceiling_hz, 0.025, 50)
    # times in the formant object are relative to the segment start
    s0, s1 = t0 - a / sr, t1 - a / sr

    def w(expr_factor: float) -> str:
        r = RAMP
        ramp = (f"(if x < {s0 - r} or x > {s1 + r} then 0 else if x < {s0} then (x - {s0 - r}) / {r} "
                f"else if x > {s1} then ({s1 + r} - x) / {r} else 1 fi fi fi)")
        return f"(1 + ({expr_factor} - 1) * {ramp})"

    call(fmt, "Formula (frequencies)",
         f"if row = 1 then self * {w(f1)} else if row = 2 then self * {w(f2)} "
         f"else if row = 3 then self * {w(f3)} else self fi fi fi")
    moved = call([source, fmt], "Filter")
    moved = call(moved, "Resample", sr, 50).values[0]
    n = min(len(moved), b - a)
    orig = x[a:b][:n]
    moved = moved[:n]
    # keep the original above the ceiling; take the resynthesis below it
    sos_lo = butter(8, ceiling_hz * 0.95, "low", fs=sr, output="sos")
    sos_hi = butter(8, ceiling_hz * 0.95, "high", fs=sr, output="sos")
    t = (np.arange(n) + a) / sr
    wv = _weight(t, t0, t1)
    lo_orig = sosfiltfilt(sos_lo, orig)
    lo_new = sosfiltfilt(sos_lo, moved)
    inside = wv > 0.5
    if inside.any():  # match the loudness of the low band inside the vowel
        lo_new *= np.sqrt(np.mean(lo_orig[inside] ** 2) / max(np.mean(lo_new[inside] ** 2), 1e-12))
    mix = sosfiltfilt(sos_hi, orig) + (1 - wv) * lo_orig + wv * lo_new
    # outside the ramps the filters' small phase/ripple differences are irrelevant: use the original samples there
    out = x.copy()
    edge = np.clip(wv * 4, 0, 1)  # reach the mixed signal well before the shift starts
    out[a:a + n] = (1 - edge) * orig + edge * mix
    return out.astype(np.float32)


def stretch_vowel(x: np.ndarray, sr: int, t0: float, t1: float, factor: float, ramp: float = 0.02) -> np.ndarray:
    """Return x with the vowel at [t0, t1] s made `factor` times as long (PSOLA, Praat's overlap-add), the rest at
    its own speed. Only a stretch around the vowel is resynthesised; it is joined to the original with short
    cross-fades, so the output is (factor - 1) * (t1 - t0) s longer than x."""
    import parselmouth
    from parselmouth.praat import call

    x = np.asarray(x, dtype=np.float64)
    pad = 0.12
    a, b = max(0, int((t0 - pad) * sr)), min(len(x), int((t1 + pad) * sr))
    seg = parselmouth.Sound(x[a:b], sampling_frequency=sr)  # starts at time 0
    s0, s1 = t0 - a / sr, t1 - a / sr
    man = call(seg, "To Manipulation", 0.01, 60, 500)
    tier = call("Create DurationTier", "stretch", 0, seg.xmax)
    for t, v in ((max(0.001, s0 - ramp), 1.0), (s0, factor), (s1, factor), (min(seg.xmax - 0.001, s1 + ramp), 1.0)):
        call(tier, "Add point", t, v)
    call([man, tier], "Replace duration tier")
    out = call(man, "Get resynthesis (overlap-add)").values[0]
    nf = min(int(0.01 * sr), len(out) // 4)
    fade = np.linspace(0, 1, nf)
    out = out.copy()
    out[:nf] = (1 - fade) * x[a:a + nf] + fade * out[:nf]  # both start at the segment's first sample
    out[-nf:] = fade[::-1] * out[-nf:] + (1 - fade[::-1]) * x[b - nf:b]
    return np.concatenate([x[:a], out, x[b:]]).astype(np.float32)
