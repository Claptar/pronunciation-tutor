"""The v2 tutor: where a learner's vowel lands among native speakers, on a chart calibrated to their own voice.

This is the stack the evaluation recommends (results/report.md):

  measure    Praat Burg formants, F1-F3 at the vowel's middle (median over 35-65%). The analysis ceiling
             (4500-6500 Hz) is chosen once per voice from the calibration passage (Fast Track), then per token
             within one step of it.
  calibrate  The learner reads the passage: VCTK's shared sentences 1-24. The mean and SD of their log F1-F3 over
             its stressed monophthongs z-score every later token (Lobanov). The natives are normalised the same way,
             from the same sentences, so learner and natives share one space. There are no anchor words: in the
             evaluation they never beat this.
  targets    Each RP vowel is a 2-D Gaussian over the native speakers' tokens on the chart (x = z log F2,
             y = z log F1).
  grade      A minimal-pair decision: is the take closer to its own vowel than to its partner (sheep or ship)?
             In running speech, native vowels overlap too much for "inside the ellipse" to mean "right".

The neural aligner is used only to find where the vowel is.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ..features import formants as fm
from ..paths import FEATURES, RESULTS, ROOT
from ..reference import ALL, PAIR, RP_MONO

TARGETS = RESULTS / "tutor_targets.json"
PROMPTS = ROOT / "learner" / "prompts.json"
PASSAGE_SENTENCES = 24  # VCTK sentence ids 1-24 are the shared text every native read
MIN_DUR = 0.04
MIN_TOKENS = 40  # roughly 6 passage sentences
CHI2 = {50: 1.386, 95: 5.991}
VOWEL_CHARS = set("aeiouæɑɒɔəɛɜɪʊʌ")


def log_mid(mid: np.ndarray, pick: np.ndarray) -> np.ndarray:
    """mid (T, C, 4) Hz, pick (T,) ceiling index -> (T, 3) log F1-F3."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.log(mid[np.arange(len(pick)), pick, :3])


def log_track(fit: np.ndarray, pick: np.ndarray) -> np.ndarray:
    """fit (T, C, 4, 3) Hz -> (T, 3, 2): log F1, F2 at 20, 50 and 80% of the vowel."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.log(fit[np.arange(len(pick)), pick, :2, :]).transpose(0, 2, 1)


@dataclass
class Profile:
    """A voice's calibration: its Burg ceiling and the mean and SD of its log F1-F3 over the passage."""

    ceiling: int
    mu: np.ndarray
    sd: np.ndarray
    n: int

    def chart(self, L: np.ndarray) -> np.ndarray:
        """log [F1, F2] (..., 2+) -> chart (..., 2) = (z log F2, z log F1)."""
        z1 = (L[..., 0] - self.mu[0]) / self.sd[0]
        z2 = (L[..., 1] - self.mu[1]) / self.sd[1]
        return np.stack([z2, z1], -1)

    def to_json(self) -> dict:
        return dict(version=1, ceiling=int(self.ceiling), ceiling_hz=float(fm.CEILINGS[self.ceiling]),
                    mu=[float(v) for v in self.mu], sd=[float(v) for v in self.sd], n=int(self.n))

    @classmethod
    def from_json(cls, d: dict) -> "Profile":
        if not isinstance(d, dict) or d.get("version") != 1:
            raise ValueError("unknown profile version")
        try:
            mu, sd = np.array(d["mu"], float), np.array(d["sd"], float)
        except (KeyError, TypeError, ValueError):
            raise ValueError("malformed profile") from None
        if mu.shape != (3,) or sd.shape != (3,) or not (np.isfinite(mu).all() and (sd > 0).all()):
            raise ValueError("malformed profile")
        c = d.get("ceiling")
        if not isinstance(c, int) or not 0 <= c < len(fm.CEILINGS):
            raise ValueError("malformed profile")
        return cls(c, mu, sd, int(d.get("n", 0)))


def fit_profile(mid: np.ndarray, err: np.ndarray) -> Profile:
    """Calibrate from the passage's stressed monophthongs: mid (T, C, 4), err (T, C)."""
    sc = fm.speaker_ceiling(err)
    L = log_mid(mid, fm.pick_near(err, sc))
    mu, sd = np.nanmean(L, 0), np.nanstd(L, 0)
    return Profile(sc, mu, sd, int(np.isfinite(L).all(1).sum()))


class Targets:
    """Native Gaussian targets on the chart, loaded from the JSON that build_targets writes."""

    def __init__(self, d: dict):
        self.d = d
        self.vowels = [v["k"] for v in d["vowels"]]
        self.mu = np.array([v["mean"] for v in d["vowels"]])
        cov = np.array([v["cov"] for v in d["vowels"]])
        self.icov = np.linalg.inv(cov)
        self.logdet = np.linalg.slogdet(cov)[1]

    @classmethod
    def load(cls, path: Path = TARGETS) -> "Targets":
        if not path.exists():
            raise SystemExit(f"{path} is missing: run `uv run pm tutor build` first.")
        return cls(json.loads(path.read_text(encoding="utf-8")))

    def maha2(self, D: np.ndarray) -> np.ndarray:
        diff = D[:, None, :] - self.mu[None]
        return np.einsum("nki,kij,nkj->nk", diff, self.icov, diff)

    def loglik(self, D: np.ndarray) -> np.ndarray:
        return -0.5 * (self.maha2(D) + self.logdet[None])

    def sep(self) -> float:
        """Mean distance from each vowel's centre to its nearest neighbour's: the chart's natural unit."""
        d = np.linalg.norm(self.mu[:, None] - self.mu[None], axis=-1)
        np.fill_diagonal(d, np.inf)
        return float(d.min(1).mean())


# ---------------------------------------------------------------------------------------------------------------
# Native targets from the stored evaluation features (results/tokens.parquet + results/features/burg.npz)


def native_features() -> tuple[pd.DataFrame, dict]:
    toks = pd.read_parquet(RESULTS / "tokens.parquet")
    z = np.load(FEATURES / "burg.npz")
    pos = pd.Series(np.arange(len(z["token_id"])), index=z["token_id"])
    nat = toks[(toks.corpus == "vctk") & toks.vowel.isin(RP_MONO)].copy()
    nat["sent"] = nat.utt_id.str.extract(r"_(\d{3})$")[0].astype(int)
    k = pos.loc[nat.token_id].to_numpy()
    return nat.reset_index(drop=True), dict(mid=z["mid"][k], fit=z["fit"][k], err=z["err"][k])


def native_chart(nat: pd.DataFrame, F: dict, speakers) -> tuple[np.ndarray, np.ndarray, dict]:
    """Chart positions of the listed native speakers' tokens, each speaker calibrated from their own passage.
    Returns (rows, D, profiles)."""
    rows, Ds, profs = [], [], {}
    for s in speakers:
        i = np.where(nat.speaker.to_numpy() == s)[0]
        p = i[nat.sent.to_numpy()[i] <= PASSAGE_SENTENCES]
        prof = fit_profile(F["mid"][p], F["err"][p])
        pick = fm.pick_near(F["err"][i], prof.ceiling)
        rows.append(i)
        Ds.append(prof.chart(log_mid(F["mid"][i], pick)))
        profs[s] = prof
    return np.concatenate(rows), np.concatenate(Ds), profs


def build_targets(exclude=(), nat: pd.DataFrame | None = None, F: dict | None = None) -> dict:
    if nat is None:
        nat, F = native_features()
    spk = [s for s in sorted(nat.speaker.unique()) if s not in set(exclude)]
    rows, D, _ = native_chart(nat, F, spk)
    y = nat.vowel.to_numpy()[rows]
    ok = np.isfinite(D).all(1)
    reg = 1e-3 * np.nanvar(D[ok], 0).mean()  # as the evaluation's Targets
    vowels = []
    for k in RP_MONO:
        d = D[ok & (y == k)]
        v = ALL[k]
        vowels.append(dict(k=k, words=v.words, long=v.long, n=int(len(d)), mean=d.mean(0).round(5).tolist(),
                           cov=(np.cov(d.T) + reg * np.eye(2)).round(6).tolist()))
    return dict(
        about="Native RP vowel targets for the tutor: 2-D Gaussians on the chart x = z log F2, y = z log F1. "
              "Each speaker is z-scored over the stressed monophthongs of the passage (VCTK sentences 1-24); "
              "formants are Praat Burg with the ceiling chosen per speaker from the passage (Fast Track).",
        corpus="VCTK, speakers from southern England", speakers=spk, tokens=int(ok.sum()), vowels=vowels)


def wobble(prof: Profile, L: np.ndarray, T: Targets, reps: int = 200, seed: int = 0) -> float:
    """How far the chart would move if the passage were read again, as a share of the distance between
    neighbouring vowels. The passage tokens (log F1-F3 at the chosen ceilings) are resampled, the mean and SD
    refitted, and each native vowel centre's matching point is followed (RMS over vowels and resamples).
    The ceiling is held fixed."""
    rng = np.random.default_rng(seed)
    L = L[np.isfinite(L[:, :2]).all(1)]
    raw = np.stack([prof.mu[0] + prof.sd[0] * T.mu[:, 1], prof.mu[1] + prof.sd[1] * T.mu[:, 0]], -1)
    sq = []
    for _ in range(reps):
        b = L[rng.integers(0, len(L), len(L))]
        pb = Profile(prof.ceiling, np.nanmean(b, 0), np.nanstd(b, 0), len(b))
        sq.append(((pb.chart(raw) - T.mu) ** 2).sum(1))
    return float(np.sqrt(np.mean(sq)) / T.sep())


def validate(n_folds: int = 8) -> pd.DataFrame:
    """Held-out natives through the tutor's own path: targets from the other speakers, a profile from the held-out
    speaker's passage, and grades for their tokens outside the passage (sentences 25+)."""
    from sklearn.model_selection import GroupKFold

    nat, F = native_features()
    speakers = np.array(sorted(nat.speaker.unique()))
    out = []
    for tr, te in GroupKFold(n_splits=n_folds).split(speakers, groups=speakers):
        T = Targets(build_targets(exclude=speakers[te], nat=nat, F=F))
        rows, D, profs = native_chart(nat, F, speakers[te])
        sub = nat.iloc[rows]
        test = (sub.sent > PASSAGE_SENTENCES).to_numpy() & np.isfinite(D).all(1)
        own = np.array([T.vowels.index(v) for v in sub.vowel])
        part = np.array([T.vowels.index(PAIR[v]) for v in sub.vowel])
        ll, m2 = T.loglik(D), T.maha2(D)
        n = np.arange(len(D))
        for s in speakers[te]:
            i = test & (sub.speaker == s).to_numpy()
            p = np.where((sub.speaker == s).to_numpy() & (sub.sent <= PASSAGE_SENTENCES).to_numpy())[0]
            Lp = log_mid(F["mid"][rows[p]], fm.pick_near(F["err"][rows[p]], profs[s].ceiling))
            out.append(dict(speaker=s, tokens=int(i.sum()), passage_tokens=int(len(p)),
                            ceiling_hz=float(fm.CEILINGS[profs[s].ceiling]),
                            pair_acc=float(np.mean(ll[n[i], own[i]] > ll[n[i], part[i]])),
                            on_target_95=float(np.mean(m2[n[i], own[i]] < CHI2[95])),
                            false_accept_95=float(np.mean(m2[n[i], part[i]] < CHI2[95])),
                            nearest_acc=float(np.mean(np.argmax(ll[i], 1) == own[i])),
                            wobble_sep=wobble(profs[s], Lp, T)))
    return pd.DataFrame(out)


# ---------------------------------------------------------------------------------------------------------------
# Prompts and the minimal pairs the page practises

def prompts() -> dict:
    items = json.loads(PROMPTS.read_text(encoding="utf-8"))["items"]
    passage = [dict(item=i["item"], text=i["text"]) for i in items if i["session"] == "en_passage"]
    words = [dict(item=i["item"], text=i["text"], word=i["target"], vowel=i["vowel"], partner=i["partner"])
             for i in items if i["session"] == "en_word"]
    return dict(passage=passage, words=words)


def norm_word(w: str) -> str:
    return re.sub(r"[^a-z']", "", w.lower().replace("’", "'"))


# ---------------------------------------------------------------------------------------------------------------
# Audio: calibration and analysis of one take


class TakeError(ValueError):
    """A recording that cannot be used; the message is shown to the learner."""


class Analyzer:
    """Holds the aligner and the targets. Not thread-safe: the server serialises calls."""

    def __init__(self, targets: Targets | None = None, aligner=None):
        self.T = targets or Targets.load()
        self._al = aligner
        p = prompts()
        self.passage = {i["item"]: i for i in p["passage"]}
        self.words = {i["item"]: i for i in p["words"]}

    @property
    def al(self):
        if self._al is None:
            from ..align import Aligner

            self._al = Aligner()
        return self._al

    def _align(self, x: np.ndarray, sr: int, text: str) -> list[dict]:
        from ..align import align_utterance
        from ..pipeline import to16

        return align_utterance(self.al, to16(x, sr), text, "en")

    @staticmethod
    def _sound(x: np.ndarray, sr: int):
        import parselmouth

        return parselmouth.Sound(x.astype(np.float64), sampling_frequency=sr)

    def calibrate(self, takes: list[tuple[np.ndarray, int, str]]) -> dict:
        """takes: (audio, sample rate, passage item id). Returns the profile and the learner's passage vowels."""
        from ..align import vowel_label

        mids, errs, info = [], [], []
        for x, sr, item in takes:
            text = self.passage[item]["text"]
            snd = self._sound(x, sr)
            for r in self._align(x, sr, text):
                v = vowel_label(r["phone"], r["stress"], "en")
                if v is None or r["t1"] - r["t0"] < MIN_DUR:
                    continue
                tr = fm.track_token(snd, r["t0"], r["t1"])
                mids.append(tr.mid)
                errs.append(tr.err)
                info.append(dict(item=item, vowel=v, word=r["word"]))
        if len(info) < MIN_TOKENS:
            raise TakeError(f"Only {len(info)} stressed vowels were found; at least {MIN_TOKENS} are needed "
                                   "(about 6 sentences). Record more of the passage.")
        mid, err = np.array(mids), np.array(errs)
        prof = fit_profile(mid, err)
        L = log_mid(mid, fm.pick_near(err, prof.ceiling))
        D = prof.chart(L)
        ok = np.isfinite(D).all(1)
        y = np.array([t["vowel"] for t in info])
        means = []
        for k in self.T.vowels:
            d = D[ok & (y == k)]
            if len(d):
                means.append(dict(k=k, n=int(len(d)), x=float(d[:, 0].mean()), y=float(d[:, 1].mean())))
        toks = [dict(t, x=float(d[0]), y=float(d[1])) for t, d, o in zip(info, D, ok) if o]
        return dict(profile=prof.to_json(), tokens=toks, means=means, sentences=len({t[2] for t in takes}),
                    wobble_sep=wobble(prof, L, self.T))

    def analyze(self, x: np.ndarray, sr: int, item: str, profile: dict) -> dict:
        """Grade one take of a practice item ("Say sheep again.") for a calibrated voice."""
        it = self.words[item]
        partner = self.words[it["partner"]]
        prof = Profile.from_json(profile)
        warn = []
        peak = float(np.max(np.abs(x))) if len(x) else 0.0
        if peak < 0.02:
            warn.append("The recording is very quiet. Move closer to the microphone.")
        elif peak > 0.99:
            warn.append("The recording is clipped (too loud). Move back a little.")
        rows = self._align(x, sr, it["text"])
        target = norm_word(it["word"])
        mine = [r for r in rows if norm_word(r["word"]) == target]
        from ..align import EN_MAP

        vow = [r for r in mine if r["phone"] in EN_MAP] or [r for r in mine if VOWEL_CHARS & set(r["phone"])]
        if not vow:
            raise TakeError(f"Could not find the vowel of “{it['word']}” in the take. Say the whole "
                                   f"sentence: {it['text']}")
        r = max(vow, key=lambda r: (r["stress"] == 1, r["t1"] - r["t0"]))
        t0, t1 = r["t0"], r["t1"]
        if t1 - t0 < MIN_DUR:
            raise TakeError("The vowel was too short to measure. Say the word a little more slowly.")
        tr = fm.track_token(self._sound(x, sr), t0, t1)
        ci = int(fm.pick_near(tr.err[None], prof.ceiling)[0])
        L = log_mid(tr.mid[None], np.array([ci]))[0]
        if not np.isfinite(L[:2]).all():
            raise TakeError("The formants could not be measured in this take. Try again in a quieter "
                                   "place, a little closer to the microphone.")
        D = prof.chart(L[None])
        path = prof.chart(log_track(tr.fit[None], np.array([ci]))[0])  # 20, 50, 80%
        ll = self.T.loglik(D)[0]
        m2 = self.T.maha2(D)[0]
        k, kp = self.T.vowels.index(it["vowel"]), self.T.vowels.index(partner["vowel"])
        p_own = float(1 / (1 + np.exp(np.clip(ll[kp] - ll[k], -50, 50))))
        post = np.exp(ll - ll.max())
        post /= post.sum()
        order = np.argsort(-post)[:3]
        return dict(
            item=item, word=it["word"], vowel=it["vowel"], partner_word=partner["word"], partner_vowel=partner["vowel"],
            x=float(D[0, 0]), y=float(D[0, 1]),
            path=[[float(a), float(b)] for a, b in path] if np.isfinite(path).all() else None,
            p_own=p_own, verdict="own" if p_own >= 0.5 else "partner",
            inside={str(c): bool(m2[k] < v) for c, v in CHI2.items()},
            inside_partner={str(c): bool(m2[kp] < v) for c, v in CHI2.items()},
            nearest=[dict(k=self.T.vowels[j], p=float(post[j])) for j in order],
            formants_hz=[float(v) for v in tr.mid[ci, :3]], duration_ms=round(1000 * (t1 - t0)),
            span=[float(t0), float(t1)], align_conf=float(r["conf"]), warnings=warn)
