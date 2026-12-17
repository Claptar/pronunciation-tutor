"""Metrics for every space x normalisation, on native speech.

A. Native placement (VCTK, southern England, speakers held out by group k-fold).
   Targets are trained on the other speakers. Each held-out native's vowels should land in their own target.
   Calibration modes:
     - step-1 normalisation over all of the speaker's vowels (identity-free);
     - step-2 anchors from the speaker's iː, ɑː, ɔː tokens.
   Scored only on the 8 non-anchor vowels, so every mode is compared on the same tokens.
     acc_full      vowel classification accuracy in the full space (shrinkage LDA)
     acc_chart     accuracy on the 2-D chart (Gaussian targets)
     on_target     share of tokens inside their vowel's 95% target ellipse on the chart
     false_accept  share of tokens inside the target of their minimal-pair partner (ɪ inside iː, e inside æ ...):
                   a learner who says the wrong vowel is told they hit the target
     discrim       on_target - false_accept (Youden's J for the pair) at the 95% cut-off
     pair_acc      share of tokens that the chart's targets place closer to their own vowel than to its
                   minimal-pair partner: does the chart tell sheep from ship? No cut-off; the headline score
     maha_chart    median Mahalanobis distance to the own target on the chart
     missing       share of tokens the pipeline could not measure (counted as wrong / off target)
B. Steadiness of the dot (same folds): per speaker, the mean within-vowel spread divided by the mean distance
   between that speaker's vowel means, on the chart and in the full space. Lower is steadier.
C. Calibration from anchors (Common Voice Russian, speakers held out):
   - 3 of the 5 anchor vowels и э а о у calibrate the held-out speaker; the other 2 test it (all 10 splits).
   - The error is how far the speaker's held-out vowel means sit from the population's:
       calib_err_chart  Mahalanobis distance on the chart (units of that vowel's own spread)
       calib_err_sep    distance on the chart as a share of the mean distance between neighbouring vowels
       calib_err_full   RMS z over the full space
   - Bootstrap of the и а у shift (the page's calibration words) against tokens per vowel gives the spread of
     the calibration itself, in units of within-vowel spread and of neighbouring-vowel distance on the chart.
"""

from __future__ import annotations

import itertools
import json
import warnings

import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.model_selection import GroupKFold

from . import normalize as nz
from .paths import RESULTS, ensure
from .pipeline import TOKENS
from .reference import EN_ANCHORS, PAIR, RP_MONO, RU_ANCHORS
from .spaces import Space, load_spaces

warnings.filterwarnings("ignore", category=RuntimeWarning)
CHI2_95_2D = 5.991


def _valid(X: np.ndarray) -> np.ndarray:
    return np.isfinite(X).all(1)


class Chart:
    """2-D chart for a space: the space's own display, or an LDA projection fitted on training tokens."""

    def __init__(self, sp: Space, Xtr: np.ndarray, ytr: np.ndarray):
        self.sp = sp
        if sp.disp_fn is None:
            self.lda = LDA(solver="eigen", shrinkage="auto", n_components=2).fit(Xtr, ytr)

    def __call__(self, X: np.ndarray) -> np.ndarray:
        if self.sp.disp_fn is not None:
            return self.sp.disp_fn(X)
        out = np.full((len(X), 2), np.nan)
        ok = _valid(X)
        if ok.any():
            out[ok] = self.lda.transform(X[ok])
        return out


class Targets:
    """Gaussian target per vowel on a 2-D chart (covariance lightly regularised)."""

    def __init__(self, D: np.ndarray, y: np.ndarray, classes):
        self.classes = list(classes)
        self.mu, self.icov, self.logdet = [], [], []
        ok = _valid(D)
        reg = 1e-3 * np.nanvar(D[ok], 0).mean()
        for c in self.classes:
            d = D[ok & (y == c)]
            cov = np.cov(d.T) + reg * np.eye(2) if len(d) > 2 else np.eye(2)
            self.mu.append(d.mean(0) if len(d) else np.zeros(2))
            self.icov.append(np.linalg.inv(cov))
            self.logdet.append(np.linalg.slogdet(cov)[1])
        self.mu = np.array(self.mu)

    def maha2(self, D: np.ndarray) -> np.ndarray:
        """(N, K) squared Mahalanobis distance to every target."""
        diff = D[:, None, :] - self.mu[None]
        return np.einsum("nki,kij,nkj->nk", diff, np.array(self.icov), diff)

    def predict(self, D: np.ndarray) -> np.ndarray:
        ll = -0.5 * (self.maha2(D) + np.array(self.logdet)[None])
        out = np.array(self.classes, dtype=object)[np.nanargmax(np.where(np.isfinite(ll), ll, -np.inf), 1)]
        out[~_valid(D)] = None
        return out


def _clf(Xtr, ytr):
    mu, sd = np.nanmean(Xtr, 0), np.nanstd(Xtr, 0)
    sd[sd == 0] = 1
    ok = _valid(Xtr)
    m = LDA(solver="lsqr", shrinkage="auto").fit((Xtr[ok] - mu) / sd, ytr[ok])

    def predict(X):
        out = np.full(len(X), None, dtype=object)
        v = _valid(X)
        if v.any():
            out[v] = m.predict((X[v] - mu) / sd)
        return out

    return predict


def _step1(sp: Space, X: np.ndarray, spk: np.ndarray, mode: str, F_hz=None) -> np.ndarray:
    return nz.step1(X, spk, mode, F_hz=F_hz)


def _spread_ratio(D: np.ndarray, y: np.ndarray, classes) -> float:
    ok = _valid(D)
    means, within = [], []
    for c in classes:
        d = D[ok & (y == c)]
        if len(d) >= 3:
            means.append(d.mean(0))
            within.append(np.sqrt(((d - d.mean(0)) ** 2).sum(1).mean()))
    if len(means) < 3:
        return np.nan
    M = np.array(means)
    between = np.mean([np.linalg.norm(a - b) for a, b in itertools.combinations(M, 2)])
    return float(np.mean(within) / between)


# --- A + B: natives ---------------------------------------------------------------------------------------------

def native_placement(sp: Space, toks: pd.DataFrame, n_folds: int = 8) -> tuple[list[dict], list[dict]]:
    m = (toks.corpus == "vctk").to_numpy() & toks.vowel.isin(RP_MONO).to_numpy()
    T = toks[m].reset_index(drop=True)
    X0 = sp.X[m]
    Fh = sp.F_hz[m] if sp.F_hz is not None else None
    spk, y = T.speaker.to_numpy(), T.vowel.to_numpy()
    evalv = ~np.isin(y, EN_ANCHORS)
    rows, per_spk = [], []
    folds = list(GroupKFold(n_splits=min(n_folds, len(np.unique(spk)))).split(X0, y, spk))
    for mode in sp.step1_modes:
        Xn = _step1(sp, X0, spk, mode, Fh)
        per = {a: [] for a in ("none", "uniform", "shift", "diag")}
        stab_chart, stab_full = [], []
        for tr, te in folds:
            trv = tr[_valid(Xn[tr])]
            clf = _clf(Xn[trv], y[trv])
            chart = Chart(sp, Xn[trv], y[trv])
            tg = Targets(chart(Xn[trv]), y[trv], RP_MONO)
            for s in np.unique(spk[te]):
                i = te[spk[te] == s]
                Xs = Xn[i]
                # steadiness is computed before any anchor adjustment
                stab_chart.append(_spread_ratio(chart(Xs), y[i], RP_MONO))
                mu, sd = np.nanmean(Xn[trv], 0), np.nanstd(Xn[trv], 0)
                stab_full.append(_spread_ratio((Xs - mu) / np.where(sd > 0, sd, 1), y[i], RP_MONO))
                for a in per:
                    if a == "uniform" and sp.kind != "formant":
                        continue
                    have, U = nz.anchor_means(Xs, y[i], EN_ANCHORS)
                    P = np.array([np.nanmean(Xn[trv][y[trv] == v], 0) for v in have]).reshape(len(have), -1)
                    f = nz.fit_anchor(U, P, a if len(have) >= 2 else "none")
                    Xa = f(Xs)
                    e = evalv[i]
                    pred = clf(Xa[e])
                    D = chart(Xa[e])
                    k = np.array([RP_MONO.index(v) for v in y[i][e]])
                    M2 = np.nan_to_num(tg.maha2(D), nan=np.inf)
                    d2 = M2[np.arange(len(D)), k]
                    kp = np.array([RP_MONO.index(PAIR[v]) for v in y[i][e]])
                    hit = float(np.mean(d2 < CHI2_95_2D))
                    fa = float(np.mean(M2[np.arange(len(D)), kp] < CHI2_95_2D))
                    ll = -0.5 * (M2 + np.array(tg.logdet)[None])
                    pair = float(np.mean(ll[np.arange(len(D)), k] > ll[np.arange(len(D)), kp]))
                    pc = tg.predict(D)
                    per[a].append(dict(speaker=s, n=int(e.sum()), acc_full=float(np.mean(pred == y[i][e])),
                                       acc_chart=float(np.mean(pc == y[i][e])),
                                       on_target=hit, false_accept=fa, discrim=hit - fa, pair_acc=pair,
                                       maha_chart=float(np.nanmedian(np.sqrt(d2))),
                                       missing=float(np.mean(~_valid(Xa[e])))))
        for a, lst in per.items():
            if not lst:
                continue
            df = pd.DataFrame(lst)
            per_spk += [dict(space=sp.name, step1=mode, anchors=a, **d) for d in lst]
            r = dict(space=sp.name, tier=sp.tier, kind=sp.kind, step1=mode, anchors=a, speakers=len(df))
            for c in ("acc_full", "acc_chart", "pair_acc", "on_target", "false_accept", "discrim", "maha_chart",
                      "missing"):
                r[c] = float(df[c].mean())
                lo, hi = _boot_ci(df[c].to_numpy())
                r[c + "_lo"], r[c + "_hi"] = lo, hi
            if a == "none":
                r["steady_chart"] = float(np.nanmean(stab_chart))
                r["steady_full"] = float(np.nanmean(stab_full))
            rows.append(r)
    return rows, per_spk


def _boot_ci(v: np.ndarray, n: int = 1000, seed: int = 0) -> tuple[float, float]:
    v = v[np.isfinite(v)]
    if len(v) < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    b = rng.choice(v, size=(n, len(v)), replace=True).mean(1)
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


# --- C: Russian calibration ------------------------------------------------------------------------------------

RU_ALL = ["и", "ы", "э", "а", "о", "у"]


def russian_calibration(sp: Space, toks: pd.DataFrame, n_folds: int = 10, hard_only: bool = True
                        ) -> tuple[list[dict], list[dict]]:
    m = (toks.corpus == "cv_ru").to_numpy() & toks.vowel.isin(RU_ALL).to_numpy()
    if hard_only:
        # A soft consonant fronts э а о у (пять, люди), so those anchors come from hard contexts only. и follows a
        # soft consonant almost always (that is its normal context), so it is kept everywhere.
        soft = toks.prev_soft.fillna(False).to_numpy().astype(bool)
        m &= ~(soft & toks.vowel.isin(["э", "а", "о", "у"]).to_numpy())
    T = toks[m].reset_index(drop=True)
    X0 = sp.X[m]
    Fh = sp.F_hz[m] if sp.F_hz is not None else None
    spk, y = T.speaker.to_numpy(), T.vowel.to_numpy()
    folds = list(GroupKFold(n_splits=min(n_folds, len(np.unique(spk)))).split(X0, y, spk))
    splits = list(itertools.combinations(RU_ANCHORS, 3))
    rows, per_spk = [], []
    for mode in sp.step1_modes:
        Xn = _step1(sp, X0, spk, mode, Fh)
        res = {a: [] for a in ("none", "uniform", "shift", "diag")}
        boot = []
        for tr, te in folds:
            trv = tr[_valid(Xn[tr])]
            chart = Chart(sp, Xn[trv], y[trv])
            Dtr = chart(Xn[trv])
            tg = Targets(Dtr, y[trv], RU_ALL)
            mu_full = {v: np.nanmean(Xn[trv][y[trv] == v], 0) for v in RU_ALL}
            sd_full = {v: np.nanstd(Xn[trv][y[trv] == v], 0) for v in RU_ALL}
            within_chart = np.sqrt(np.nanmean([np.trace(np.linalg.inv(ic)) / 2 for ic in tg.icov]))
            Md = np.linalg.norm(tg.mu[:, None] - tg.mu[None], axis=-1)
            np.fill_diagonal(Md, np.inf)
            sep = float(Md.min(1).mean())  # mean distance from a vowel to its nearest neighbour on the chart
            for s in np.unique(spk[te]):
                i = te[spk[te] == s]
                Xs, ys = Xn[i], y[i]
                for a in res:
                    if a == "uniform" and sp.kind != "formant":
                        continue
                    errs_c, errs_f, errs_s = [], [], []
                    for anc in splits:
                        test_v = [v for v in RU_ANCHORS if v not in anc and (ys == v).sum() >= 2]
                        have, U = nz.anchor_means(Xs, ys, anc)
                        if len(have) < 2 or not test_v:
                            continue
                        P = np.array([mu_full[v] for v in have])
                        Xa = nz.fit_anchor(U, P, a)(Xs)
                        Da = chart(Xa)
                        for v in test_v:
                            sel = (ys == v) & _valid(Xa)
                            if sel.sum() < 2:
                                continue
                            k = RU_ALL.index(v)
                            dm = Da[sel].mean(0) - tg.mu[k]
                            errs_c.append(float(np.sqrt(dm @ tg.icov[k] @ dm)))
                            errs_s.append(float(np.linalg.norm(dm) / sep))
                            z = (Xa[sel].mean(0) - mu_full[v]) / np.where(sd_full[v] > 0, sd_full[v], 1)
                            errs_f.append(float(np.sqrt(np.nanmean(z ** 2))))
                    if errs_c:
                        res[a].append(dict(speaker=s, calib_err_chart=np.mean(errs_c), calib_err_sep=np.mean(errs_s),
                                           calib_err_full=np.mean(errs_f)))
                boot.extend(_bootstrap_shift(chart, Xs, ys, mu_full, within_chart, sep, speaker=s))
        for a, lst in res.items():
            if not lst:
                continue
            df = pd.DataFrame(lst)
            per_spk += [dict(space=sp.name, step1=mode, anchors=a, **d) for d in lst]
            r = dict(space=sp.name, tier=sp.tier, kind=sp.kind, step1=mode, anchors=a, speakers=len(df))
            for c in ("calib_err_chart", "calib_err_sep", "calib_err_full"):
                r[c] = float(df[c].mean())
                r[c + "_lo"], r[c + "_hi"] = _boot_ci(df[c].to_numpy())
            rows.append(r)
        if boot:
            b = pd.DataFrame(boot).groupby("tokens_per_vowel")[["shift_spread_chart", "shift_spread_sep"]].median()
            for n_tok, v in b.iterrows():
                rows.append(dict(space=sp.name, tier=sp.tier, kind=sp.kind, step1=mode, anchors="boot_shift",
                                 tokens_per_vowel=int(n_tok), shift_spread_chart=float(v.shift_spread_chart),
                                 shift_spread_sep=float(v.shift_spread_sep)))
    return rows, per_spk


def _bootstrap_shift(chart, Xs, ys, mu_full, within_chart, sep, speaker, anchors=("и", "а", "у"), reps=40, seed=0):
    """Spread of the calibration shift (on the chart) when it is estimated from n tokens per anchor vowel."""
    rng = np.random.default_rng(seed)
    out = []
    pools = {v: np.where((ys == v) & _valid(Xs))[0] for v in anchors}
    if any(len(p) < 2 for p in pools.values()):
        return out
    for n in (1, 2, 3, 5, 8):
        shifts = []
        for _ in range(reps):
            U = np.array([Xs[rng.choice(pools[v], n, replace=True)].mean(0) for v in anchors])
            P = np.array([mu_full[v] for v in anchors])
            b = np.nanmean(P - U, 0)
            shifts.append(chart((Xs[pools[anchors[0]]][:1] + b)).ravel())
        spread = float(np.sqrt(np.nanvar(np.array(shifts), 0).sum()))
        out.append(dict(speaker=speaker, tokens_per_vowel=n, shift_spread_chart=spread / within_chart,
                        shift_spread_sep=spread / sep))
    return out


# --- driver -----------------------------------------------------------------------------------------------------

def main(names: list[str] | None = None) -> None:
    ensure(RESULTS)
    toks = pd.read_parquet(TOKENS)
    spaces = load_spaces(toks, names)
    A, C, Ap, Cp = [], [], [], []
    if names:  # re-running some spaces keeps the others' rows
        run = [s.name for s in spaces]

        def keep(f):
            if not (RESULTS / f).exists():
                return []
            d = pd.read_csv(RESULTS / f)
            return d[~d.space.isin(run)].to_dict("records")

        A, C = keep("native_placement.csv"), keep("russian_calibration.csv")
        Ap, Cp = keep("native_placement_per_speaker.csv"), keep("russian_calibration_per_speaker.csv")
    for sp in spaces:
        print(f"[{sp.name}] natives...", flush=True)
        r, p = native_placement(sp, toks)
        A, Ap = A + r, Ap + p
        print(f"[{sp.name}] russian calibration...", flush=True)
        r, p = russian_calibration(sp, toks)
        C, Cp = C + r, Cp + p
        pd.DataFrame(A).to_csv(RESULTS / "native_placement.csv", index=False)
        pd.DataFrame(C).to_csv(RESULTS / "russian_calibration.csv", index=False)
        pd.DataFrame(Ap).to_csv(RESULTS / "native_placement_per_speaker.csv", index=False)
        pd.DataFrame(Cp).to_csv(RESULTS / "russian_calibration_per_speaker.csv", index=False)
    meta = json.loads((RESULTS / "spaces.json").read_text(encoding="utf-8")) if names and (RESULTS / "spaces.json"
                                                                                       ).exists() else {}
    meta.update({s.name: dict(tier=s.tier, kind=s.kind, notes=s.notes, cost_key=s.cost_key, dims=int(s.X.shape[1]))
                 for s in spaces})
    (RESULTS / "spaces.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
    A = pd.DataFrame(A)
    best = A.sort_values("pair_acc", ascending=False).groupby("space").head(1)
    print(best[["space", "tier", "step1", "anchors", "acc_full", "acc_chart", "pair_acc", "on_target", "false_accept",
                "discrim", "missing"]].sort_values("pair_acc", ascending=False).round(3).to_string(index=False))
