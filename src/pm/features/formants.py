"""Praat Burg formant tracking with Fast Track-style choice of analysis ceiling (Barreda 2021).

For every token the vowel is tracked at several ceilings (maximum formant, 4500-6500 Hz). For each ceiling a smooth
curve is fitted to each of F1-F3 over the vowel; the analysis whose tracks the curves fit best is the most plausible,
because wrong ceilings make tracks jump between resonances. Selection can be per token, or per speaker (one ceiling
per voice, then per token within one step of it), which is steadier when tokens are short.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import parselmouth

CEILINGS = np.arange(4500, 6501, 250).astype(float)
POS = (0.2, 0.5, 0.8)


@dataclass
class TokenTracks:
    """All ceilings for one token: mid[c, i] is F(i+1) at ceiling c (median over 35-65%); fit[c, i, p] is the
    smoothed value at 20/50/80%; err[c] is the Fast Track error (inf if the analysis is implausible)."""

    mid: np.ndarray  # (C, 4)
    fit: np.ndarray  # (C, 4, 3)
    err: np.ndarray  # (C,)


def _poly_fit(t: np.ndarray, y: np.ndarray, order: int) -> tuple[np.ndarray, float]:
    ok = np.isfinite(y)
    if ok.sum() < order + 2:
        return np.full(3, np.nan), np.inf
    c = np.polyfit(t[ok], y[ok], order)
    resid = np.abs(np.polyval(c, t[ok]) - y[ok])
    return np.polyval(c, np.array(POS)), float(resid.mean())


def track_token(snd: parselmouth.Sound, t0: float, t1: float, ceilings=CEILINGS, step: float = 0.005,
                win: float = 0.025) -> TokenTracks:
    pad = 0.04
    part = snd.extract_part(from_time=max(snd.xmin, t0 - pad), to_time=min(snd.xmax, t1 + pad),
                            preserve_times=True)
    n = max(5, int(round((t1 - t0) / step)))
    times = t0 + (np.arange(n) + 0.5) * (t1 - t0) / n
    tn = (times - t0) / (t1 - t0)
    C = len(ceilings)
    mid = np.full((C, 4), np.nan)
    fit = np.full((C, 4, 3), np.nan)
    err = np.full(C, np.inf)
    order = 2 if n >= 8 else 1
    core = (tn >= 0.35) & (tn <= 0.65)
    for ci, ceil in enumerate(ceilings):
        fo = part.to_formant_burg(time_step=step, max_number_of_formants=5, maximum_formant=float(ceil),
                                  window_length=win, pre_emphasis_from=50.0)
        F = np.array([[fo.get_value_at_time(i, t) for t in times] for i in range(1, 5)])
        e = 0.0
        for i in range(4):
            fit[ci, i], ei = _poly_fit(tn, F[i], order)
            if i < 3:
                e += ei
            sel = F[i][core]
            sel = sel[np.isfinite(sel)]
            mid[ci, i] = np.median(sel) if len(sel) else np.nanmedian(F[i]) if np.isfinite(F[i]).any() else np.nan
        missing = np.mean(~np.isfinite(F[:3]))
        plausible = missing <= 0.2 and np.isfinite(mid[ci, :3]).all() and mid[ci, 0] < 1200
        if np.isfinite(mid[ci, 3]):
            plausible = plausible and mid[ci, 3] > 2900
        err[ci] = e if plausible else np.inf
    return TokenTracks(mid=mid, fit=fit, err=err)


def choose_per_token(err: np.ndarray) -> np.ndarray:
    """err: (T, C) -> chosen ceiling index per token (argmin; falls back to the middle ceiling)."""
    out = np.argmin(err, axis=1)
    out[~np.isfinite(err).any(axis=1)] = err.shape[1] // 2
    return out


def speaker_ceiling(err: np.ndarray) -> int:
    """One speaker's ceiling index from their tokens' errors (T, C): the lowest summed relative error."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        best = np.nanmin(np.where(np.isfinite(err), err, np.nan), axis=1, keepdims=True)
    rel = np.where(np.isfinite(err), np.log(err / np.where(np.isfinite(best), best, 1) + 1e-9), 3.0)
    return int(np.argmin(rel.sum(axis=0)))


def pick_near(err: np.ndarray, sc: int, window: int = 1) -> np.ndarray:
    """Each token's best ceiling within +-window steps of the speaker's ceiling `sc` (err: (T, C))."""
    lo, hi = max(0, sc - window), min(err.shape[1], sc + window + 1)
    sub = err[:, lo:hi]
    pick = np.argmin(sub, axis=1) + lo
    pick[~np.isfinite(sub).any(axis=1)] = sc
    return pick


def choose_per_speaker(err: np.ndarray, speakers: np.ndarray, window: int = 1) -> np.ndarray:
    """One ceiling per speaker (lowest summed relative error), then each token's best within +-window steps."""
    out = np.empty(len(err), dtype=int)
    for s in np.unique(speakers):
        idx = np.where(speakers == s)[0]
        out[idx] = pick_near(err[idx], speaker_ceiling(err[idx]), window)
    return out


def fixed(ceiling: float = 5500.0) -> int:
    """Index of a fixed ceiling (Praat's usual default is 5500 Hz for 5 formants)."""
    return int(np.argmin(np.abs(CEILINGS - ceiling)))
