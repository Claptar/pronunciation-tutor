"""Synthetic vowels with known formants: ground truth for testing formant trackers.

A vectorised numpy port of the page's synth.js: a polynomial glottal pulse with a band-limited closure step,
spectral tilt, breath noise and pitch drift, then five cascaded two-pole resonators and a DC blocker. Formants are
held still, so the resonator frequencies are the exact truth a tracker should report.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import lfilter

from .reference import ALL, RP, RU

BW = np.array([80.0, 100.0, 160.0, 300.0, 450.0])


@dataclass(frozen=True)
class Stimulus:
    vowel: str
    k: float  # vocal-tract scale: 1.0 adult male, ~1.15-1.2 adult female, ~1.3+ child
    f0: float
    F: tuple[float, float, float, float, float]
    fs: int
    x: np.ndarray


def _blep(p: np.ndarray, dt: np.ndarray) -> np.ndarray:
    out = np.zeros_like(p)
    lo = p < dt
    t = p[lo] / dt[lo]
    out[lo] = t + t - t * t - 1
    hi = p > 1 - dt
    t = (p[hi] - 1) / dt[hi]
    out[hi] = t * t + t + t + 1
    return out


def glottal_source(n: int, fs: int, f0: float, rng: np.random.Generator, oq=0.6, tilt=0.45, breath=0.07,
                   declination=0.1) -> np.ndarray:
    """Phase-accumulated glottal flow derivative with per-period jitter, shimmer and drift (as in synth.js)."""
    T = 1.0 / fs
    f0_track = f0 * (1.03 - declination * np.linspace(0, 1, n))
    x = np.empty(n)
    dx = np.empty(n)
    amp = np.empty(n)
    ph, drift, i = 0.0, 0.0, 0
    while i < n:
        drift = 0.94 * drift + 0.004 * rng.standard_normal()
        f = max(50.0, f0_track[i] * (1 + drift)) * (1 + 0.005 * rng.standard_normal())
        d = f * T
        a = 1 + 0.035 * rng.standard_normal()
        m = int(np.ceil((1 - ph) / d))
        j = min(n, i + m)
        k = np.arange(j - i)
        x[i:j] = ph + d * (k + 1)
        dx[i:j] = d
        amp[i:j] = a
        ph = x[j - 1] - 1 if x[j - 1] >= 1 else x[j - 1]
        x[i:j] = np.where(x[i:j] >= 1, x[i:j] - 1, x[i:j])
        i = j
    oqp = min(0.85, max(0.35, oq))
    u = x / oqp
    gl = np.where(x < oqp, 2 * u - 3 * u * u, 0.0)
    p = x - oqp
    p = np.where(p < 0, p + 1, p)
    gl = gl + 0.5 * _blep(p, dx)
    tl = lfilter([1 - tilt], [1, -tilt], gl * amp)
    nz = lfilter([0.6], [1, -0.4], 0.5 * rng.standard_normal(n))
    open_ = np.where(x < oqp, 1.0, 0.3)
    return tl + nz * breath * open_


def resonate(src: np.ndarray, fs: int, F, B) -> np.ndarray:
    T = 1.0 / fs
    y = src
    for f, bw in zip(F, B):
        r = np.exp(-np.pi * bw * T)
        c = -r * r
        b = 2 * r * np.cos(2 * np.pi * f * T)
        a = 1 - b - c
        y = lfilter([a], [1, -b, -c], y)
    return lfilter([1, -1], [1, -0.995], y)


def true_formants(vowel: str, k: float) -> tuple[float, float, float, float, float]:
    """F1, F2 from the reference table; F3 from the page's own model; F4, F5 fixed; all scaled by k."""
    v = ALL[vowel]
    F1, F2 = v.m
    F3 = max((2500 + 500 * (1 - v.b) * (1 - v.h)) * (1 - v.r * (0.08 + 0.2 * (1 - v.b))), F2 + 250)
    return tuple(float(f * k) for f in (F1, F2, F3, 3500.0, 4500.0))


def make(vowel: str, k: float = 1.0, f0: float = 110.0, dur: float = 0.45, fs: int = 48000,
         seed: int = 0, snr_db: float | None = 45.0) -> Stimulus:
    rng = np.random.default_rng(seed)
    n = int(dur * fs)
    F = true_formants(vowel, k)
    breath = 0.13 if f0 >= 180 else 0.07
    oq = 0.7 if f0 >= 180 else 0.6
    src = glottal_source(n, fs, f0, rng, oq=oq, tilt=0.5, breath=breath)
    y = resonate(src, fs, F, BW * k)
    ramp = int(0.03 * fs)
    env = np.ones(n)
    env[:ramp] = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, ramp))
    env[-ramp:] = env[:ramp][::-1]
    y = y * env
    y = 0.3 * y / (np.max(np.abs(y)) + 1e-12)
    # A short silence either side, as in a real take, plus a little background noise.
    pad = np.zeros(int(0.15 * fs))
    y = np.concatenate([pad, y, pad])
    if snr_db is not None:
        rms = np.sqrt(np.mean(y[y != 0] ** 2))
        y = y + rng.standard_normal(len(y)) * rms * 10 ** (-snr_db / 20)
    return Stimulus(vowel, k, f0, F, fs, y.astype(np.float32))


def grid(ks=(1.0, 1.15, 1.3), f0s=(90, 120, 160, 200, 250, 300), vowels=None, seed=0):
    """Every measured RP and Russian vowel at each vocal-tract scale and pitch."""
    vowels = vowels or [v.k for v in RP + RU if v.m is not None]
    out = []
    for i, (v, k, f0) in enumerate((v, k, f0) for v in vowels for k in ks for f0 in f0s):
        out.append(make(v, k=k, f0=f0, seed=seed + i))
    return out
