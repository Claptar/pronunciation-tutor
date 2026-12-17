"""Evidence behind the tutor's design decisions (DECISIONS.md). `uv run pm tutor evidence` writes:

  results/tutor_calibration_value.csv  Does calibration help? Held-out natives graded with no calibration, with only
                                       the per-speaker formant ceiling, and with the full calibration, for several
                                       feature sets (F1+F2 as on the page; + F3, duration, movement).
  results/tutor_vowel_recall.csv       Per vowel: how often the 11-way decision names it, F1+F2 against all features.
  results/tutor_resynth_check.csv      Does resynthesis move a vowel where it was asked to? Native tokens moved to
                                       their minimal-pair partner's centre, then measured again by the same tracker.
  results/tutor_length.csv             Per native speaker and practised pair: how much longer one vowel is than the
                                       other (log ratio of the speaker's mean durations), the page's length reference.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from ..features import formants as fm
from ..reference import PAIR, RP_MONO
from . import core

SCHEMES = ["none, 5500 Hz", "none, best ceiling per token", "ceiling only", "calibrated"]
FEATURE_SETS = {"F1+F2": [0, 1], "F1+F2+F3": [0, 1, 2], "F1+F2+duration": [0, 1, 7],
                "F1+F2+movement": [0, 1, 3, 4, 5, 6], "F1+F2+F3+movement": list(range(7)), "all": list(range(8))}


def _features(nat: pd.DataFrame, F: dict, scheme: str) -> np.ndarray:
    """Per token: log F1, F2, F3 at the middle; F1 and F2 at 20% and 80% minus the middle; log duration.
    "calibrated" z-scores them with the speaker's passage (and centres duration on the passage's mean);
    the other schemes leave them raw, so one frame serves every speaker."""
    S, psg = nat.speaker.to_numpy(), (nat.sent <= core.PASSAGE_SENTENCES).to_numpy()
    dur = np.log((nat.t1 - nat.t0).to_numpy())
    c5500 = list(fm.CEILINGS).index(5500)
    X = np.full((len(nat), 8), np.nan)
    for s in np.unique(S):
        i = np.where(S == s)[0]
        p, e = psg[i], F["err"][i]
        if scheme == "none, 5500 Hz":
            pick = np.full(len(i), c5500)
        elif scheme == "none, best ceiling per token":
            ee = np.where(np.isfinite(e), e, np.inf)
            pick = np.where(np.isfinite(e).any(1), ee.argmin(1), c5500)
        else:
            pick = fm.pick_near(e, fm.speaker_ceiling(e[p]))
        L = core.log_mid(F["mid"][i], pick)
        T = core.log_track(F["fit"][i], pick)
        d = dur[i].copy()
        if scheme == "calibrated":
            mu, sd = np.nanmean(L[p], 0), np.nanstd(L[p], 0)
            L, T, d = (L - mu) / sd, (T - mu[:2]) / sd[:2], d - np.nanmean(d[p])
        X[i] = np.column_stack([L, T[:, 0] - T[:, 1], T[:, 2] - T[:, 1], d])
    return X


def calibration_value(n_folds: int = 8) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Held-out natives (speaker folds), graded on their tokens outside the passage (sentences 25+).
    Each vowel is a Gaussian (QDA, equal priors) fitted on the other speakers in the same frame."""
    from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis as QDA
    from sklearn.model_selection import GroupKFold

    from .bridge import gender

    nat, F = core.native_features()
    V = RP_MONO
    S = nat.speaker.to_numpy()
    spk = np.array(sorted(np.unique(S)))
    G = nat.speaker.map(nat.groupby("speaker").gender.first().map(gender)).to_numpy()
    y = np.array([V.index(v) for v in nat.vowel])
    part = np.array([V.index(PAIR[v]) for v in nat.vowel])
    test_rows = (nat.sent > core.PASSAGE_SENTENCES).to_numpy()
    rows, recall = [], []
    for scheme in SCHEMES:
        X = _features(nat, F, scheme)
        ok = np.isfinite(X).all(1)
        for name, cols in FEATURE_SETS.items():
            P = np.full((len(nat), len(V)), np.nan)
            for tr, te in GroupKFold(n_folds).split(spk, groups=spk):
                trm = np.isin(S, spk[tr]) & ok
                tem = np.isin(S, spk[te]) & ok & test_rows
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    m = QDA(reg_param=0.02, priors=np.full(len(V), 1 / len(V))).fit(X[trm][:, cols], y[trm])
                    P[tem] = m.predict_log_proba(X[tem][:, cols])
            t = np.isfinite(P).all(1)
            n = np.arange(len(P))
            pair = P[n, y] > P[n, part]
            top1 = P.argmax(1) == y
            top3 = (np.argsort(-P, 1)[:, :3] == y[:, None]).any(1)
            rec = {V[k]: float(top1[t & (y == k)].mean()) for k in range(len(V))}
            rows.append(dict(calibration=scheme, features=name, speakers=len(spk), tokens=int(t.sum()),
                             pair_acc=float(pair[t].mean()), pair_acc_women=float(pair[t & (G == "F")].mean()),
                             pair_acc_men=float(pair[t & (G == "M")].mean()), top1=float(top1[t].mean()),
                             top1_balanced=float(np.mean(list(rec.values()))), top3=float(top3[t].mean())))
            if scheme == "calibrated" and name in ("F1+F2", "all"):
                recall += [dict(features=name, vowel=k, top1=v, tokens=int((t & (y == V.index(k))).sum()))
                           for k, v in rec.items()]
    return pd.DataFrame(rows), pd.DataFrame(recall)


def resynth_check(per_vowel: int = 12, min_dur: float = 0.08, seed: int = 0) -> pd.DataFrame:
    """Move native tokens to their minimal-pair partner's centre (in the speaker's own calibrated frame) and measure
    them again with the same tracker at the same ceiling. Tokens from sentences 25+, at least min_dur long."""
    import parselmouth
    import soundfile as sf

    from .resynth import shift_vowel

    nat, F = core.native_features()
    T = core.Targets.load()
    sep = T.sep()
    _, _, profs = core.native_chart(nat, F, sorted(nat.speaker.unique()))
    rng = np.random.default_rng(seed)
    pick = nat[(nat.sent > core.PASSAGE_SENTENCES) & ((nat.t1 - nat.t0) >= min_dur)]
    idx = [rng.choice(g, min(per_vowel, len(g)), replace=False) for _, g in pick.groupby("vowel").groups.items()]
    pick = pick.loc[np.concatenate(idx)]
    out = []
    for r in pick.itertuples():
        prof = profs[r.speaker]
        x, sr = sf.read(r.path, dtype="float32", always_2d=False)
        if x.ndim > 1:
            x = x.mean(1)

        def measure(sig):
            tr = fm.track_token(parselmouth.Sound(sig.astype(np.float64), sampling_frequency=sr), r.t0, r.t1)
            ci = int(fm.pick_near(tr.err[None], prof.ceiling)[0])
            L = core.log_mid(tr.mid[None], np.array([ci]))[0]
            return L, prof.chart(L[None])[0]

        L0, D0 = measure(x)
        if not np.isfinite(D0).all():
            continue
        k, kp = T.vowels.index(r.vowel), T.vowels.index(PAIR[r.vowel])
        goal = T.mu[kp]  # chart (x = z log F2, y = z log F1)
        f1 = float(np.exp(prof.mu[0] + prof.sd[0] * goal[1] - L0[0]))
        f2 = float(np.exp(prof.mu[1] + prof.sd[1] * goal[0] - L0[1]))
        y = shift_vowel(x, sr, r.t0, r.t1, f1, f2, ceiling_hz=float(fm.CEILINGS[prof.ceiling]))
        L1, D1 = measure(y)
        ll0, ll1 = T.loglik(D0[None])[0], T.loglik(np.nan_to_num(D1)[None])[0]
        asked = float(np.linalg.norm(goal - D0))
        out.append(dict(speaker=r.speaker, word=r.word, vowel=r.vowel, partner=PAIR[r.vowel],
                        duration_ms=round(1000 * (r.t1 - r.t0)), f1_factor=f1, f2_factor=f2,
                        asked_sep=asked / sep, landed_off_sep=float(np.linalg.norm(goal - D1)) / sep,
                        moved_fraction=float(np.dot(D1 - D0, goal - D0) / max(asked ** 2, 1e-9)),
                        own_before=bool(ll0[k] > ll0[kp]), partner_after=bool(ll1[kp] > ll1[k]),
                        x0=D0[0], y0=D0[1], x1=D1[0], y1=D1[1], goal_x=goal[0], goal_y=goal[1]))
    return pd.DataFrame(out)


def length_contrast() -> pd.DataFrame:
    """Per native speaker and practised vowel pair (a, b): mean log duration of a minus that of b over all their
    tokens, with token counts. Positive: a is longer. core.native_length summarises these across speakers."""
    nat, _ = core.native_features()
    d = nat.assign(ld=np.log((nat.t1 - nat.t0).to_numpy()))
    m = d.groupby(["speaker", "vowel"]).ld.agg(["mean", "size"]).unstack()
    g = nat.groupby("speaker").gender.first()
    out = []
    for a, b in core.length_pairs():
        for s in m.index:
            if np.isfinite(m.loc[s, ("mean", a)]) and np.isfinite(m.loc[s, ("mean", b)]):
                out.append(dict(a=a, b=b, speaker=s, gender=g[s], contrast=m.loc[s, ("mean", a)] - m.loc[s, ("mean", b)],
                                ratio=float(np.exp(m.loc[s, ("mean", a)] - m.loc[s, ("mean", b)])),
                                n_a=int(m.loc[s, ("size", a)]), n_b=int(m.loc[s, ("size", b)])))
    return pd.DataFrame(out)
