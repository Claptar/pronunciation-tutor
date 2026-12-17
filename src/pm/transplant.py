"""Vowel transplant: does a pipeline hear the vowel, or infer it from the word around it?

Native speakers say the dictionary vowel, so on native speech a model that guesses the vowel from its word scores
as well as one that listens to it. A tutor must listen: a learner who says "ship" for "sheep" has to be told.

For each held-out native speaker, the middle of a vowel (20-80% of its duration) is replaced by the middle of another
token said by the same speaker, with short crossfades:
  swap   a token of the minimal-pair partner (ɪ into a word with iː). A listening pipeline follows the sound.
  self   another token of the same vowel: a control for splicing artefacts.
Every measurement window (35-65%) lies inside the transplanted part, so a purely local measure sees only the donor.
The surrounding word, the consonant transitions and the vowel's edges stay the recipient's.

  uv run python -m pm.transplant build      hybrids -> data/transplant, results/transplant/tokens.parquet
  uv run python -m pm.transplant extract    every pipeline on the hybrids
  uv run python -m pm.transplant evaluate   -> results/transplant.csv (+ per speaker)
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd
import soundfile as sf
from sklearn.model_selection import GroupKFold

from . import normalize as nz
from .evaluate import Chart, Targets, _boot_ci, _clf, _valid
from .paths import DATA, FEATURES, RESULTS, ensure
from .pipeline import TOKENS, extract_all, load
from .reference import EN_ANCHORS, PAIR, RP_MONO
from .spaces import load_spaces

HYB = DATA / "transplant"
OUT = RESULTS / "transplant"
HTOK = OUT / "tokens.parquet"
HFEAT = OUT / "features"
PAD = 1.0  # seconds of context kept on each side of the vowel
XF = 0.008  # crossfade


def _seg(x, sr, a, b):
    return x[int(round(a * sr)): int(round(b * sr))]


def _hybrid(rec: pd.Series, don: pd.Series) -> tuple[np.ndarray, int, float, float] | None:
    x, sr = load(rec.path)
    y, sry = load(don.path)
    if sry != sr:
        return None
    c0, c1 = max(0.0, rec.t0 - PAD), min(len(x) / sr, rec.t1 + PAD)
    x = x[int(c0 * sr): int(c1 * sr)].copy()
    a0, a1 = rec.t0 - c0, rec.t1 - c0
    L = a1 - a0
    r0, r1 = a0 + 0.2 * L, a0 + 0.8 * L
    n = int(round((r1 - r0) * sr))
    mid = (don.t0 + don.t1) / 2
    d = y[int(round((mid - n / sr / 2) * sr)):][:n]
    if len(d) < n:
        return None
    i0 = int(round(r0 * sr))
    old = x[i0: i0 + n]
    g = np.sqrt(np.mean(old ** 2) / max(np.mean(d ** 2), 1e-12))
    d = d * g
    k = int(XF * sr)
    w = np.ones(n)
    ramp = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, k))
    w[:k], w[-k:] = ramp, ramp[::-1]
    x[i0: i0 + n] = w * d + (1 - w) * old
    return x, sr, a0, a1


def build(per_vowel: int = 4, min_dur: float = 0.07, seed: int = 0) -> pd.DataFrame:
    ensure(HYB, OUT)
    toks = pd.read_parquet(TOKENS)
    T = toks[(toks.corpus == "vctk") & toks.vowel.isin(RP_MONO)].copy()
    T["dur"] = T.t1 - T.t0
    T = T[T.dur >= min_dur]
    rng = np.random.default_rng(seed)
    rows = []
    for spk, S in T.groupby("speaker"):
        for v in RP_MONO:
            rec = S[S.vowel == v]
            if rec.empty:
                continue
            for _, r in rec.sample(min(per_vowel, len(rec)), random_state=int(rng.integers(1 << 30))).iterrows():
                for kind, dv in (("swap", PAIR[v]), ("self", v)):
                    # donor: another utterance, long enough that the transplanted part comes from its middle (17-83%)
                    D = S[(S.vowel == dv) & (S.utt_id != r.utt_id) & (S.dur >= 0.9 * r.dur)]
                    if D.empty:
                        continue
                    don = D.iloc[int(rng.integers(len(D)))]
                    h = _hybrid(r, don)
                    if h is None:
                        continue
                    x, sr, a0, a1 = h
                    hid = f"{kind}_{r.token_id}_{don.token_id}"
                    p = HYB / f"{hid}.wav"
                    sf.write(p, x, sr, subtype="PCM_16")
                    rows.append(dict(token_id=10_000_000 + len(rows), utt_id=hid, corpus="transplant", lang="en",
                                     speaker=spk, gender=r.gender, path=str(p), vowel=v, donor_vowel=dv, kind=kind,
                                     recipient=int(r.token_id), donor=int(don.token_id), word=r.word,
                                     donor_word=don.word, prev_soft=False, t0=a0, t1=a1))
    H = pd.DataFrame(rows)
    H.to_parquet(HTOK)
    print(H.groupby("kind").size().to_string(), H.speaker.nunique(), "speakers")
    return H


def extract() -> None:
    extract_all(None, tokens_path=HTOK, out_dir=HFEAT, timing_name="timing_transplant")


def evaluate(n_folds: int = 8) -> pd.DataFrame:
    toks = pd.read_parquet(TOKENS)
    H = pd.read_parquet(HTOK)
    allt = pd.concat([toks, H], ignore_index=True)
    best = (pd.read_csv(RESULTS / "native_placement.csv").sort_values("pair_acc", ascending=False)
            .groupby("space").head(1).set_index("space"))
    spaces = load_spaces(allt, None, dirs=[FEATURES, HFEAT])
    nat = ((allt.corpus == "vctk") & allt.vowel.isin(RP_MONO)).to_numpy()
    hyb = (allt.corpus == "transplant").to_numpy()
    spk_n, y_n = allt.speaker.to_numpy()[nat], allt.vowel.to_numpy()[nat]
    Hh = allt[hyb].reset_index(drop=True)
    folds = list(GroupKFold(n_splits=n_folds).split(np.zeros(nat.sum()), y_n, spk_n))
    rows, per = [], []
    for sp in spaces:
        if sp.name not in best.index:
            continue
        mode, anc = best.loc[sp.name, "step1"], best.loc[sp.name, "anchors"]
        Xn_all, Xh_all = sp.X[nat], sp.X[hyb]
        Fn = sp.F_hz[nat] if sp.F_hz is not None else None
        Xn = nz.step1(Xn_all, spk_n, mode, F_hz=Fn)
        Xh = np.full_like(Xh_all, np.nan, dtype=float)
        for s in Hh.speaker.unique():
            i, j = spk_n == s, (Hh.speaker == s).to_numpy()
            Xh[j] = nz.step1_apply(Xn_all[i], Xh_all[j], mode, F_ref=None if Fn is None else Fn[i])
        res = []
        for tr, te in folds:
            trv = tr[_valid(Xn[tr])]
            clf = _clf(Xn[trv], y_n[trv])
            chart = Chart(sp, Xn[trv], y_n[trv])
            tg = Targets(chart(Xn[trv]), y_n[trv], RP_MONO)
            for s in np.unique(spk_n[te]):
                i = te[spk_n[te] == s]
                have, U = nz.anchor_means(Xn[i], y_n[i], EN_ANCHORS)
                P = np.array([np.nanmean(Xn[trv][y_n[trv] == v], 0) for v in have]).reshape(len(have), -1)
                f = nz.fit_anchor(U, P, anc if len(have) >= 2 else "none")
                j = np.where((Hh.speaker == s).to_numpy())[0]
                Xa = f(Xh[j])
                D = chart(Xa)
                M2 = np.nan_to_num(tg.maha2(D), nan=np.inf)
                ll = -0.5 * (M2 + np.array(tg.logdet)[None])
                kv = np.array([RP_MONO.index(v) for v in Hh.vowel.iloc[j]])
                kd = np.array([RP_MONO.index(v) for v in Hh.donor_vowel.iloc[j]])
                kp = np.array([RP_MONO.index(PAIR[v]) for v in Hh.vowel.iloc[j]])
                n = np.arange(len(j))
                # the pair decision: own vowel (the word's) vs its partner; correct = the donor's vowel
                chose_donor = np.where(kd == kv, ll[n, kv] > ll[n, kp], ll[n, kd] > ll[n, kv])
                pf = clf(Xa)
                for kind in ("swap", "self"):
                    m = (Hh.kind.iloc[j] == kind).to_numpy()
                    if m.any():
                        res.append(dict(speaker=s, kind=kind, n=int(m.sum()),
                                        follows_chart=float(np.mean(chose_donor[m])),
                                        follows_full=float(np.mean(pf[m] == Hh.donor_vowel.iloc[j].to_numpy()[m])),
                                        word_full=float(np.mean(pf[m] == Hh.vowel.iloc[j].to_numpy()[m]))))
        df = pd.DataFrame(res)
        per += [dict(space=sp.name, **r) for r in res]
        for kind, d in df.groupby("kind"):
            r = dict(space=sp.name, tier=sp.tier, kind=kind, step1=mode, anchors=anc, speakers=len(d),
                     tokens=int(d.n.sum()))
            for c in ("follows_chart", "follows_full", "word_full"):
                r[c] = float(d[c].mean())
                r[c + "_lo"], r[c + "_hi"] = _boot_ci(d[c].to_numpy())
            rows.append(r)
        print(f"[{sp.name}]", {k: round(v["follows_chart"], 3) for k, v in df.groupby("kind").mean(numeric_only=True)
                               .to_dict("index").items()}, flush=True)
    A = pd.DataFrame(rows)
    A.to_csv(RESULTS / "transplant.csv", index=False)
    pd.DataFrame(per).to_csv(RESULTS / "transplant_per_speaker.csv", index=False)
    return A


def main(argv=None) -> None:
    step = (argv or sys.argv[1:] or ["all"])[0]
    if step in ("build", "all"):
        build()
    if step in ("extract", "all"):
        extract()
    if step in ("evaluate", "all"):
        print(evaluate().round(3).to_string(index=False))


if __name__ == "__main__":
    main()
