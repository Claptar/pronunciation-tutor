"""Faithful Python port of the page's formant analysis (pronunciation-map index.html, pinned in pm.paths).

Ported functions: firLP, decim, anFrame (LPC order 12 plus periodicity), lowBand (order-8 fit at half rate) and
measureTake (one back/front decision per take, median over the middle 60%). The page finds polynomial roots with
Durand-Kerner; numpy.roots finds the same roots. tests/test_lpc_parity.py checks this port against the JavaScript.

`measure_interval` is the one addition: the same per-take logic applied to an aligned vowel inside running speech,
where a vowel is often shorter than the 12 voiced frames a take needs.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

NSR = 11025
NF = 512


def fir_lp(fc: float, L: int) -> np.ndarray:
    n = np.arange(L)
    M = (L - 1) / 2
    t = n - M
    with np.errstate(invalid="ignore", divide="ignore"):
        x = np.where(t == 0, 2 * fc, np.sin(2 * np.pi * fc * t) / (np.pi * t))
    h = x * (0.54 - 0.46 * np.cos(2 * np.pi * n / (L - 1)))
    return h / h.sum()


def decimate(x: np.ndarray, sr: float) -> tuple[np.ndarray, float]:
    """The page's decim(): integer factor to about 11 kHz with a windowed-sinc low-pass, zero initial history."""
    D = max(1, round(sr / NSR))
    fs = sr / D
    if D == 1:
        return np.asarray(x, dtype=np.float64), fs
    L = 8 * D + 1
    h = fir_lp(0.42 / D, L)
    y = np.convolve(np.asarray(x, dtype=np.float64), h)[: len(x)]
    return y[::D], fs


def _lpc(r: np.ndarray, p: int) -> np.ndarray | None:
    a = np.zeros(p + 1)
    a[0] = 1.0
    e = r[0]
    if not e > 0:
        return None
    for i in range(1, p + 1):
        c = r[i] + np.dot(a[1:i], r[i - 1:0:-1]) if i > 1 else r[i]
        k = -c / e
        t = a.copy()
        for j in range(1, i):
            a[j] = t[j] + k * t[i - j]
        a[i] = k
        e *= 1 - k * k
        if not e > 0:
            return None
    return a


def _autocorr(w: np.ndarray, p: int) -> np.ndarray:
    N = len(w)
    return np.array([np.dot(w[: N - l], w[l:]) for l in range(p + 1)])


def _hamming(N: int) -> np.ndarray:
    return 0.54 - 0.46 * np.cos(2 * np.pi * np.arange(N) / (N - 1))


@dataclass
class Frame:
    rms: float
    per: float
    F: list[float] | None = None
    c1: float = 0.0
    lo: float = 0.0
    hi: float = 0.0
    lb1: float = 0.0
    lb2: float = 0.0
    v: bool = False


_LBF = fir_lp(0.22, 31)


def low_band(x: np.ndarray, fs: float) -> tuple[float, float] | None:
    N = len(x)
    M = N >> 1
    xp = np.concatenate([np.zeros(15), x, np.zeros(31)])
    # y[m] = sum_k LBF[k] * x[2m - k + 15], indices outside x count as zero
    y = np.array([np.dot(_LBF, xp[2 * m + 30 - np.arange(31)]) for m in range(M)])
    w = np.empty(M)
    w[0] = y[0]
    w[1:] = y[1:] - 0.9 * y[:-1]
    w *= _hamming(M)
    p = 8
    r = _autocorr(w, p)
    r[0] *= 1.0001
    a = _lpc(r, p)
    if a is None:
        return None
    z = np.roots(a)
    f2 = fs / 2
    o = []
    for zz in z:
        if zz.imag <= 0:
            continue
        f = np.arctan2(zz.imag, zz.real) * f2 / (2 * np.pi)
        bw = -np.log(abs(zz)) * f2 / np.pi
        if 150 < f < 2400:
            o.append((f, bw))
    o.sort()
    a1 = next((c for c in o if c[0] < 1000 and c[1] < 500), None)
    if a1 is None:
        return None
    a2 = next((c for c in o if a1[0] + 150 < c[0] < 1000 and c[1] < 350), None)
    return (a1[0], a2[0]) if a2 else None


def an_frame(x: np.ndarray, fs: float) -> Frame:
    x = np.asarray(x, dtype=np.float64)
    N = len(x)
    r0 = float(np.dot(x, x))
    rms = np.sqrt(r0 / N)
    w = np.empty(N)
    w[0] = x[0]
    w[1:] = x[1:] - 0.97 * x[:-1]
    w *= _hamming(N)
    per = 0.0
    l0, l1 = int(np.floor(fs / 400)), int(np.ceil(fs / 70))
    for l in range(l0, l1 + 1):
        if l >= N - 40:
            break
        s = float(np.dot(x[: N - l], x[l:]))
        v = s / (r0 + 1e-12) * N / (N - l)
        if v > per:
            per = v
    res = Frame(rms=rms, per=per)
    if rms < 1e-4:
        return res
    p = 12
    r = _autocorr(w, p)
    r[0] *= 1.0001
    a = _lpc(r, p)
    if a is None:
        return res
    z = np.roots(a)
    fm = []
    k = np.arange(p + 1)
    for zz in z:
        if zz.imag <= 0:
            continue
        m = abs(zz)
        f = np.arctan2(zz.imag, zz.real) * fs / (2 * np.pi)
        bw = -np.log(m) * fs / np.pi
        if 180 < f < fs / 2 - 250 and bw < 700:
            w0 = 2 * np.pi * f / fs
            er = np.dot(a, np.cos(w0 * k))
            ei = -np.dot(a, np.sin(w0 * k))
            fm.append({"f": f, "bw": bw, "amp": -10 * np.log10(er * er + ei * ei)})
    fm.sort(key=lambda c: c["f"])
    c1 = next((c for c in fm if c["f"] < 1100 and c["bw"] < 600), None)
    if c1:
        rest = [c for c in fm if c1["f"] + 150 < c["f"] < 3500]
        lo = next((c for c in rest if c["f"] < 1400 and c["bw"] < 650 and c1["amp"] - c["amp"] < 22), None)
        hi = next((c for c in rest if c["f"] >= 1400 and c["bw"] < 600), None)
        res.c1 = c1["f"]
        res.lo = lo["f"] if lo else 0.0
        res.hi = hi["f"] if hi else 0.0
        lb = None if lo else low_band(x, fs)
        if lb:
            res.lb1, res.lb2 = lb
        if lo:
            c3 = next((c for c in rest if c["f"] > lo["f"] + 150), None)
            res.F = [c1["f"], lo["f"], c3["f"] if c3 else lo["f"] + 800]
        elif lb:
            res.F = [lb[0], lb[1], hi["f"] if hi else lb[1] + 1500]
        elif hi:
            c3 = next((c for c in rest if c["f"] > hi["f"] + 150), None)
            res.F = [c1["f"], hi["f"], c3["f"] if c3 else hi["f"] + 800]
    return res


def frames(y: np.ndarray, fs: float) -> tuple[list[Frame], int, int]:
    """Analyse a decimated signal in 30 ms frames every 10 ms, as the page's upload path does."""
    N, H = round(0.03 * fs), round(0.01 * fs)
    out = [an_frame(y[p:p + N], fs) for p in range(0, len(y) - N + 1, H)]
    return out, N, H


def mark_voiced(fr: list[Frame], thr_ratio: float = 0.12) -> None:
    mx = max((f.rms for f in fr), default=0.0)
    thr = mx * thr_ratio
    for f in fr:
        f.v = bool(f.F and f.per > 0.45 and f.rms > thr)


def _mdn(v):
    s = sorted(v)
    return s[len(s) >> 1]


@dataclass
class Take:
    F: list[float]
    back: bool
    a: int
    b: int
    v0: int
    v1: int
    st: list[float] | None = None
    en: list[float] | None = None
    extra: dict = field(default_factory=dict)


def _measure(fr: list[Frame], vi: list[int], a: int, b: int) -> Take:
    mid = [fr[i] for i in vi if a <= i <= b]
    is_b = lambda f: f.lo > 0 or f.lb2 > 0  # noqa: E731
    back = sum(1 for f in mid if is_b(f)) >= 0.4 * len(mid)
    use = is_b if back else (lambda f: f.hi > 0)
    val = (lambda f: [f.c1, f.lo] if f.lo > 0 else [f.lb1, f.lb2]) if back else (lambda f: [f.c1, f.hi])

    def at(L):
        M = [f for f in L if use(f)]
        if not M:
            return None
        return [_mdn([val(f)[0] for f in M]), _mdn([val(f)[1] for f in M])]

    Fm = at(mid) or [_mdn([f.F[0] for f in mid]), _mdn([f.F[1] for f in mid])]
    f3s = [f.F[2] for f in mid if f.F[2] > Fm[1] + 150]
    F3 = _mdn(f3s) if f3s else Fm[1] + 800

    def ok(f):
        q = val(f)
        return abs(np.log(q[0] / Fm[0])) < 0.4 and abs(np.log(q[1] / Fm[1])) < 0.4

    def part(p0, p1):
        L = [fr[i] for i in vi[int(np.floor(len(vi) * p0)):int(np.ceil(len(vi) * p1))]]
        L = [f for f in L if use(f) and ok(f)]
        return at(L) if len(L) >= 3 else None

    return Take(F=[Fm[0], Fm[1], F3], back=back, a=a, b=b, v0=vi[0], v1=vi[-1], st=part(0.15, 0.35),
                en=part(0.65, 0.85))


def measure_take(fr: list[Frame]) -> Take | None:
    """The page's measureTake: needs at least 12 voiced frames."""
    vi = [i for i, f in enumerate(fr) if f.v]
    if len(vi) < 12:
        return None
    a = vi[int(np.floor(len(vi) * 0.2))]
    b = vi[int(np.ceil(len(vi) * 0.8)) - 1]
    return _measure(fr, vi, a, b)


def measure_interval(fr: list[Frame], i0: int, i1: int, min_voiced: int = 3) -> Take | None:
    """measureTake's logic on frames i0..i1 of an utterance (an aligned vowel); min voiced frames relaxed to 3."""
    vi = [i for i in range(max(0, i0), min(len(fr), i1 + 1)) if fr[i].v]
    if len(vi) < min_voiced:
        return None
    a = vi[int(np.floor(len(vi) * 0.2))]
    b = vi[max(0, int(np.ceil(len(vi) * 0.8)) - 1)]
    return _measure(fr, vi, a, b)


def analyse_take(x: np.ndarray, sr: float) -> tuple[Take | None, list[Frame], float]:
    """Whole-file path for a single isolated take (a synthetic vowel or a recorded word)."""
    y, fs = decimate(x, sr)
    fr, _, _ = frames(y, fs)
    mark_voiced(fr)
    return measure_take(fr), fr, fs


class Utterance:
    """Frame analysis of a whole utterance, cached so many aligned vowels can be measured from it."""

    def __init__(self, x: np.ndarray, sr: float):
        self.y, self.fs = decimate(x, sr)
        self.fr, self.N, self.H = frames(self.y, self.fs)
        mark_voiced(self.fr)

    def token(self, t0: float, t1: float) -> Take | None:
        # Frame i covers [i*H, i*H+N) samples; take frames whose centre lies inside the interval.
        c = lambda i: (i * self.H + self.N / 2) / self.fs  # noqa: E731
        idx = [i for i in range(len(self.fr)) if t0 <= c(i) <= t1]
        if not idx:
            return None
        return measure_interval(self.fr, idx[0], idx[-1])
