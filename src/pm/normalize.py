"""Speaker normalisation, in two steps that can be combined.

Step 1, identity-free: uses all of a speaker's vowel tokens without knowing which vowel each is. It works when
speakers read comparable text, which is how the product would calibrate (a fixed passage).
  - "none"
  - "z": per-speaker z-score of every dimension (Lobanov for formants; CMVN for embeddings)
  - "center": per-speaker mean removed only
  - "nearey": log-formants minus the speaker's grand mean log-formant (one uniform factor; formants only)
  - "deltaF": log-formants minus log of the speaker's formant spacing (Johnson 2020; formants only)

Step 2, anchors: the speaker says known vowels (Russian и, а, у for a Russian learner), and their means are mapped
onto the population means of the same vowels:
  - "uniform": one shift for all dimensions (the page's current calibration, in log-formant space)
  - "shift": one shift per dimension
  - "diag": per-dimension slope (shrunk towards 1) and shift
"""

from __future__ import annotations

import numpy as np


def delta_f(F: np.ndarray) -> np.ndarray:
    """Per-token formant spacing from F1-F4 (Hz): least-squares fit of F_i = (i - 1/2) * dF through the origin,
    using the formants present. Returns dF per token (Hz)."""
    w = np.arange(1, F.shape[1] + 1) - 0.5
    ok = np.isfinite(F)
    num = np.nansum(np.where(ok, F * w, 0), axis=1)
    den = np.sum(np.where(ok, w * w, 0), axis=1)
    return num / np.where(den > 0, den, np.nan)


def step1(X: np.ndarray, speakers: np.ndarray, kind: str, F_hz: np.ndarray | None = None) -> np.ndarray:
    """Identity-free per-speaker normalisation. For "nearey" and "deltaF", X must be log-formants and F_hz the
    matching F1-F4 in Hz (deltaF needs F4 where available)."""
    if kind == "none":
        return X.copy()
    out = np.empty_like(X, dtype=float)
    for s in np.unique(speakers):
        i = speakers == s
        Xi = X[i]
        if kind == "z":
            mu, sd = np.nanmean(Xi, 0), np.nanstd(Xi, 0)
            out[i] = (Xi - mu) / np.where(sd > 0, sd, 1)
        elif kind == "center":
            out[i] = Xi - np.nanmean(Xi, 0)
        elif kind == "nearey":
            out[i] = Xi - np.nanmean(Xi)
        elif kind == "deltaF":
            if F_hz is None:
                raise ValueError("deltaF needs F_hz")
            dF = np.exp(np.nanmean(np.log(delta_f(F_hz[i]))))
            out[i] = Xi - np.log(dF)
        else:
            raise ValueError(kind)
    return out


def step1_apply(X_ref: np.ndarray, X_new: np.ndarray, kind: str, F_ref: np.ndarray | None = None) -> np.ndarray:
    """Step 1 for new tokens of ONE speaker, with the statistics taken from that speaker's reference tokens."""
    if kind == "none":
        return X_new.copy()
    if kind == "z":
        mu, sd = np.nanmean(X_ref, 0), np.nanstd(X_ref, 0)
        return (X_new - mu) / np.where(sd > 0, sd, 1)
    if kind == "center":
        return X_new - np.nanmean(X_ref, 0)
    if kind == "nearey":
        return X_new - np.nanmean(X_ref)
    if kind == "deltaF":
        return X_new - np.nanmean(np.log(delta_f(F_ref)))
    raise ValueError(kind)


def fit_anchor(U: np.ndarray, P: np.ndarray, kind: str, shrink: float = 1.0):
    """U, P: (k, d) speaker and population means of the same k anchor vowels. Returns f(X) -> adjusted X."""
    if kind == "none" or len(U) == 0:
        return lambda X: X
    if kind == "uniform":
        b = float(np.nanmean(P - U))
        return lambda X: X + b
    if kind == "shift":
        b = np.nanmean(P - U, axis=0)
        return lambda X: X + b
    if kind == "diag":
        mu_u, mu_p = U.mean(0), P.mean(0)
        du, dp = U - mu_u, P - mu_p
        var = (du * du).sum(0)
        cov = (du * dp).sum(0)
        lam = shrink * np.maximum(var.mean(), 1e-12)
        a = (cov + lam) / (var + lam)
        return lambda X: mu_p + a * (X - mu_u)
    raise ValueError(kind)


def anchor_means(X: np.ndarray, vowels: np.ndarray, anchors) -> tuple[list[str], np.ndarray]:
    have = [v for v in anchors if (vowels == v).any()]
    return have, np.array([np.nanmean(X[vowels == v], 0) for v in have]).reshape(len(have), X.shape[1])
