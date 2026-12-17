"""Calibrate from the learner's Russian, then place their English on the native English chart.

The English-passage calibration takes the learner's mean and spread from their own English. That keeps every
contrast between their vowels, but it absorbs anything that moves their whole English vowel system at once (all of
it too front, or squeezed together). Their Russian is native, so it says where their voice sits without their
English accent. No one in the data speaks both languages, so the bridge goes through the two native groups:

  voice offset   c = mean over Russian vowels of (learner's vowel mean - Russian natives' mean), in log F1-F3.
                 Russian э а о у are taken after hard consonants only (a soft one fronts them); и and ы always.
  English frame  mean = English natives' mean + c, spread = English natives' spread (log Hz, per formant).

Assumption, not testable here: the Russian group (Common Voice, 20 women, 20 men) and the English group (VCTK,
9 women, 7 men) have the same average voice once each is gender-balanced. A uniform scaling of all formants (vocal
tract length) is one additive shift in log Hz, so it carries over between languages under this assumption, and
it leaves the spread unchanged.

Comparing the two calibrations measures what the English one hides: the shift of the learner's whole English
system against what a native English speaker with their voice would produce, and its spread against natives'.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..features import formants as fm
from ..paths import FEATURES, RESULTS

RU_VOWELS = ["и", "ы", "э", "а", "о", "у"]
SOFT_FRONTED = {"э", "а", "о", "у"}
SOFT_PREV = ("j", "tɕ", "ɕ", "ʑ")


def is_soft(prev_phone: str) -> bool:
    return prev_phone.endswith("ʲ") or prev_phone in SOFT_PREV


def keep_ru(vowel: str, soft: bool) -> bool:
    return vowel in RU_VOWELS and not (soft and vowel in SOFT_FRONTED)


def gender(g) -> str:
    g = str(g or "").lower()
    return "F" if g.startswith("f") else "M" if g.startswith("m") else "?"


def balanced(values: np.ndarray, genders) -> np.ndarray:
    """Mean of the per-gender means (rows = speakers); a plain mean if only one gender is known."""
    g = np.asarray(genders)
    parts = [np.nanmean(values[g == k], 0) for k in ("F", "M") if (g == k).any()]
    return np.mean(parts, 0) if len(parts) == 2 else np.nanmean(values, 0)


def vowel_means(L: np.ndarray, vowels) -> dict:
    v = np.asarray(vowels)
    return {k: np.nanmean(L[v == k], 0) for k in RU_VOWELS if (v == k).any() and np.isfinite(L[v == k]).any()}


def offset(means: dict, pop: dict) -> np.ndarray:
    """Average deviation of a speaker's vowel means from the population's, over the vowels they have."""
    ks = [k for k in means if k in pop]
    return np.mean([np.asarray(means[k]) - np.asarray(pop[k]) for k in ks], 0)


def ru_native_features() -> tuple[pd.DataFrame, dict]:
    toks = pd.read_parquet(RESULTS / "tokens.parquet")
    z = np.load(FEATURES / "burg.npz")
    pos = pd.Series(np.arange(len(z["token_id"])), index=z["token_id"])
    ru = toks[toks.corpus == "cv_ru"].copy()
    ru = ru[[keep_ru(v, bool(s)) for v, s in zip(ru.vowel, ru.prev_soft.fillna(False))]].reset_index(drop=True)
    k = pos.loc[ru.token_id].to_numpy()
    return ru, dict(mid=z["mid"][k], fit=z["fit"][k], err=z["err"][k])


def ru_speaker(mid, err, vowels) -> tuple[int, np.ndarray, dict]:
    """One Russian speaker: their ceiling, log F1-F3 per token at it, and their vowel means."""
    from .core import log_mid

    sc = fm.speaker_ceiling(err)
    L = log_mid(mid, fm.pick_near(err, sc))
    return sc, L, vowel_means(L, vowels)


def build(nat: pd.DataFrame, F: dict, ru: pd.DataFrame, Fr: dict, en_speakers=None, ru_speakers=None) -> dict:
    """The bridge's statistics, and the Russian natives' vowels as 2-D Gaussians on the English chart."""
    from .core import Profile, native_chart

    en_spk = sorted(en_speakers if en_speakers is not None else nat.speaker.unique())
    _, _, profs = native_chart(nat, F, en_spk)
    eg = nat.groupby("speaker").gender.first()
    en = [dict(gender=gender(eg[s]), mu=np.round(profs[s].mu, 5).tolist(), sd=np.round(profs[s].sd, 5).tolist())
          for s in en_spk]
    en_mu = balanced(np.array([e["mu"] for e in en]), [e["gender"] for e in en])
    en_sd = balanced(np.array([e["sd"] for e in en]), [e["gender"] for e in en])

    ru_spk = sorted(ru_speakers if ru_speakers is not None else ru.speaker.unique())
    rg = ru.groupby("speaker").gender.first()
    spk_arr = ru.speaker.to_numpy()
    per, Ls = [], {}
    for s in ru_spk:
        i = np.where(spk_arr == s)[0]
        sc, L, means = ru_speaker(Fr["mid"][i], Fr["err"][i], ru.vowel.to_numpy()[i])
        Ls[len(per)] = (i, sc, L)
        per.append(dict(gender=gender(rg[s]), means={k: np.round(v, 5).tolist() for k, v in means.items()},
                        n={k: int((ru.vowel.to_numpy()[i] == k).sum()) for k in means}))
    ru_pop = {}
    for k in RU_VOWELS:
        have = [p for p in per if k in p["means"]]
        ru_pop[k] = balanced(np.array([p["means"][k] for p in have]), [p["gender"] for p in have]).tolist()

    # Russian natives on the English chart: each through the same bridge a learner goes through.
    D, y = [], []
    for j, p in enumerate(per):
        i, sc, L = Ls[j]
        c = offset(p["means"], ru_pop)
        D.append(Profile(sc, en_mu + c, en_sd, 0).chart(L))
        y.append(ru.vowel.to_numpy()[i])
    D, y = np.concatenate(D), np.concatenate(y)
    ok = np.isfinite(D).all(1)
    reg = 1e-3 * np.nanvar(D[ok], 0).mean()
    ru_vowels = []
    for k in RU_VOWELS:
        d = D[ok & (y == k)]
        ru_vowels.append(dict(k=k, n=int(len(d)), mean=d.mean(0).round(5).tolist(),
                              cov=(np.cov(d.T) + reg * np.eye(2)).round(6).tolist()))
    return dict(en_mu=np.round(en_mu, 5).tolist(), en_sd=np.round(en_sd, 5).tolist(),
                ru_pop={k: np.round(v, 5).tolist() for k, v in ru_pop.items()}, en_speakers=en, ru_speakers=per,
                ru_vowels=ru_vowels)


def frame(b: dict, means: dict, ceiling: int, n: int = 0, en_mu=None, en_sd=None, ru_pop=None):
    """The learner's English chart frame from their Russian vowel means."""
    from .core import Profile

    en_mu = np.asarray(b["en_mu"] if en_mu is None else en_mu)
    en_sd = np.asarray(b["en_sd"] if en_sd is None else en_sd)
    c = offset(means, b["ru_pop"] if ru_pop is None else ru_pop)
    return Profile(ceiling, en_mu + c, en_sd, n)


def resample_bridge(b: dict, rng) -> tuple[np.ndarray, np.ndarray, dict]:
    """The bridge refitted on speakers drawn with replacement within each gender (its sampling uncertainty)."""

    def draw(rows):
        out = []
        for g in ("F", "M", "?"):
            sub = [r for r in rows if r["gender"] == g]
            if sub:
                out += [sub[j] for j in rng.integers(0, len(sub), len(sub))]
        return out

    en = draw(b["en_speakers"])
    en_mu = balanced(np.array([e["mu"] for e in en]), [e["gender"] for e in en])
    en_sd = balanced(np.array([e["sd"] for e in en]), [e["gender"] for e in en])
    ru = draw(b["ru_speakers"])
    ru_pop = {}
    for k in RU_VOWELS:
        have = [p for p in ru if k in p["means"]]
        if have:
            ru_pop[k] = balanced(np.array([p["means"][k] for p in have]), [p["gender"] for p in have])
    return en_mu, en_sd, ru_pop


def compare(b: dict, L_en: np.ndarray, L_ru: np.ndarray, ru_vowels, ceiling: int, sep: float, reps: int = 300,
            seed: int = 0) -> dict:
    """What the English calibration hides: the learner's English passage mean and spread against the frame their
    Russian predicts. Shift in chart units (x = F2, y = F1, in native z); spread as a ratio to natives'.
    90% intervals resample the learner's tokens and the bridge's speakers."""
    rng = np.random.default_rng(seed)
    ru_vowels = np.asarray(ru_vowels)
    L_en = L_en[np.isfinite(L_en[:, :2]).all(1)]

    def one(Le, Lr, rv, en_mu, en_sd, ru_pop):
        pred = frame(b, vowel_means(Lr, rv), ceiling, en_mu=en_mu, en_sd=en_sd, ru_pop=ru_pop)
        mu, sd = np.nanmean(Le, 0), np.nanstd(Le, 0)
        d = (mu - pred.mu) / pred.sd
        return np.array([d[1], d[0], sd[1] / pred.sd[1], sd[0] / pred.sd[0]])

    est = one(L_en, L_ru, ru_vowels, None, None, None)
    boots = []
    for _ in range(reps):
        ie = rng.integers(0, len(L_en), len(L_en))
        ir = rng.integers(0, len(L_ru), len(L_ru))
        boots.append(one(L_en[ie], L_ru[ir], ru_vowels[ir], *resample_bridge(b, rng)))
    lo, hi = np.nanpercentile(boots, [5, 95], axis=0)
    names = ["shift_x", "shift_y", "spread_x", "spread_y"]
    out = {k: dict(est=float(e), lo=float(a), hi=float(z)) for k, e, a, z in zip(names, est, lo, hi)}
    out["shift_sep"] = float(np.hypot(est[0], est[1]) / sep)
    return out


def uncertainty(b: dict, sep: float, reps: int = 500, seed: int = 0) -> float:
    """How far an average Russian voice's English frame moves when the bridge's speakers are resampled (RMS on the
    chart, as a share of the gap between neighbouring vowels). The same for every learner."""
    rng = np.random.default_rng(seed)
    ref = {k: np.asarray(v) for k, v in b["ru_pop"].items()}
    base = frame(b, ref, 0)
    d = []
    for _ in range(reps):
        en_mu, en_sd, ru_pop = resample_bridge(b, rng)
        f = frame(b, ref, 0, en_mu=en_mu, en_sd=en_sd, ru_pop=ru_pop)
        d.append(((f.mu - base.mu) / base.sd)[[1, 0]])
    return float(np.sqrt(np.mean(np.sum(np.square(d), 1))) / sep)


def ru_wobble(b: dict, L: np.ndarray, vowels, ceiling: int, sep: float, reps: int = 200, seed: int = 0) -> float:
    """How far the learner's Russian-based frame would move if the Russian takes were read again (bootstrap of
    their Russian tokens; RMS on the chart, as a share of the gap between neighbouring vowels)."""
    rng = np.random.default_rng(seed)
    vowels = np.asarray(vowels)
    base = frame(b, vowel_means(L, vowels), ceiling)
    d = []
    for _ in range(reps):
        i = rng.integers(0, len(L), len(L))
        f = frame(b, vowel_means(L[i], vowels[i]), ceiling)
        d.append(((f.mu - base.mu) / base.sd)[[1, 0]])
    return float(np.sqrt(np.nanmean(np.nansum(np.square(d), 1))) / sep)


def validate(n_folds: int = 8, session_per_vowel: int = 5, seed: int = 0) -> dict:
    """What can be checked without bilingual speakers.

    frame_structure  held-out English natives graded in three frames: their own passage z (the English
                     calibration); their own mean with the natives' spread; and the bridge's structure within
                     English (offset from per-vowel deviations against the other natives, natives' spread).
    session_noise    Russian natives calibrated from a short session (`session_per_vowel` tokens per vowel, as the
                     word lists give) instead of all their speech: how far the frame moves.
    uncertainty      the bridge's own sampling error (resampled speakers).
    russian_on_chart where native Russian vowels land on the English chart, with the nearest English vowels.
    """
    from sklearn.model_selection import GroupKFold

    from ..reference import PAIR, RP_MONO
    from .core import Profile, Targets, build_targets, fit_profile, log_mid, native_chart, native_features

    nat, F = native_features()
    ru, Fr = ru_native_features()
    g = nat.groupby("speaker").gender.first().map(gender)
    spk = np.array(sorted(nat.speaker.unique()))
    res = {"english_z": [], "own_mean_native_spread": [], "offset_native_spread": []}
    for tr, te in GroupKFold(n_folds).split(spk, groups=spk):
        Tk = Targets(build_targets(exclude=spk[te], nat=nat, F=F, bridge=False))
        _, _, profs = native_chart(nat, F, spk[tr])
        mu_pop = balanced(np.array([profs[s].mu for s in spk[tr]]), g[spk[tr]].to_numpy())
        sd_pop = balanced(np.array([profs[s].sd for s in spk[tr]]), g[spk[tr]].to_numpy())
        vm = {}
        for s in spk[tr]:
            i = np.where((nat.speaker == s).to_numpy() & (nat.sent <= 24).to_numpy())[0]
            L = log_mid(F["mid"][i], fm.pick_near(F["err"][i], profs[s].ceiling))
            y = nat.vowel.to_numpy()[i]
            vm[s] = {k: np.nanmean(L[y == k], 0) for k in RP_MONO if (y == k).any()}
        pop_v = {k: balanced(np.array([vm[s][k] for s in spk[tr] if k in vm[s]]),
                             g[[s for s in spk[tr] if k in vm[s]]].to_numpy()) for k in RP_MONO}
        for s in spk[te]:
            i = np.where((nat.speaker == s).to_numpy())[0]
            pas, test = i[nat.sent.to_numpy()[i] <= 24], i[nat.sent.to_numpy()[i] > 24]
            prof = fit_profile(F["mid"][pas], F["err"][pas])
            Lp = log_mid(F["mid"][pas], fm.pick_near(F["err"][pas], prof.ceiling))
            yp = nat.vowel.to_numpy()[pas]
            own = {k: np.nanmean(Lp[yp == k], 0) for k in RP_MONO if (yp == k).any()}
            c = np.mean([own[k] - pop_v[k] for k in own], 0)
            Lt = log_mid(F["mid"][test], fm.pick_near(F["err"][test], prof.ceiling))
            yt = nat.vowel.to_numpy()[test]
            a = np.array([Tk.vowels.index(v) for v in yt])
            p = np.array([Tk.vowels.index(PAIR[v]) for v in yt])
            for name, P in (("english_z", prof), ("own_mean_native_spread", Profile(prof.ceiling, prof.mu, sd_pop, 0)),
                            ("offset_native_spread", Profile(prof.ceiling, mu_pop + c, sd_pop, 0))):
                D = P.chart(Lt)
                ok = np.isfinite(D).all(1)
                ll = Tk.loglik(D[ok])
                n = np.arange(ok.sum())
                res[name].append(float(np.mean(ll[n, a[ok]] > ll[n, p[ok]])))
    T = Targets(build_targets(nat=nat, F=F))
    b = T.d["bridge"]
    sep = T.sep()
    # short-session noise on Russian natives
    rng = np.random.default_rng(seed)
    moves = []
    for s in sorted(ru.speaker.unique()):
        i = np.where(ru.speaker.to_numpy() == s)[0]
        sc, L, means = ru_speaker(Fr["mid"][i], Fr["err"][i], ru.vowel.to_numpy()[i])
        full = frame(b, means, sc)
        y = ru.vowel.to_numpy()[i]
        for _ in range(20):
            pick = np.concatenate([rng.choice(np.where(y == k)[0], min(session_per_vowel, (y == k).sum()), replace=False)
                                   for k in RU_VOWELS if (y == k).any()])
            f = frame(b, vowel_means(L[pick], y[pick]), sc)
            moves.append(np.hypot(*((f.mu - full.mu) / full.sd)[[1, 0]]))
    on_chart = {}
    for v in b["ru_vowels"]:
        m = np.array(v["mean"])
        d = np.linalg.norm(T.mu - m, axis=1)
        j = np.argsort(d)[:2]
        on_chart[v["k"]] = dict(x=round(m[0], 3), y=round(m[1], 3),
                                nearest=[[T.vowels[q], round(float(d[q]) / sep, 2)] for q in j])
    return dict(
        frame_structure={k: dict(pair_acc=round(float(np.mean(v)), 4), lo=round(float(np.min(v)), 3),
                                 hi=round(float(np.max(v)), 3)) for k, v in res.items()},
        session_noise_sep=dict(per_vowel=session_per_vowel, rms=round(float(np.sqrt(np.mean(np.square(moves))) / sep), 3),
                               p90=round(float(np.percentile(moves, 90) / sep), 3)),
        uncertainty_sep=round(b["uncertainty_sep"], 3), russian_on_chart=on_chart, sep=round(sep, 4),
        speakers=dict(english=len(b["en_speakers"]), russian=len(b["ru_speakers"])))
