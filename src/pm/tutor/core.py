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
             The decision, and the "sounds most like" list over all 11 vowels, use a 7-D Gaussian per vowel: F1-F3
             at the middle plus how F1 and F2 move from 20% to 80% of the vowel (DECISIONS.md 16). The chart shows
             F1 and F2 only.
  length     Durations in "Say ___ again." cannot be compared with running speech, so length is checked as a
             contrast: the learner's two words of a pair against how much longer natives make one vowel than the
             other (DECISIONS.md 17).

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
QUALITY = ["z log F1", "z log F2", "z log F3", "F1 20-50%", "F2 20-50%", "F1 80-50%", "F2 80-50%"]
QDA_REG = 0.02  # as the evidence's QDA (scikit-learn reg_param): cov -> (1 - r) cov + r I
DEFAULT_F0 = (120.0, 200.0)  # synthetic voice before a calibration has measured pitch: lower and higher ceilings
VOWEL_CHARS = set("aeiouæɑɒɔəɛɜɪʊʌ")


def log_mid(mid: np.ndarray, pick: np.ndarray) -> np.ndarray:
    """mid (T, C, 4) Hz, pick (T,) ceiling index -> (T, 3) log F1-F3."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.log(mid[np.arange(len(pick)), pick, :3])


def log_track(fit: np.ndarray, pick: np.ndarray) -> np.ndarray:
    """fit (T, C, 4, 3) Hz -> (T, 3, 2): log F1, F2 at 20, 50 and 80% of the vowel."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.log(fit[np.arange(len(pick)), pick, :2, :]).transpose(0, 2, 1)


def quality(prof: "Profile", L: np.ndarray, T: np.ndarray) -> np.ndarray:
    """The decision's features in a frame: (..., 3) log F1-F3 at the middle and (..., 3, 2) log F1, F2 at 20, 50 and
    80% -> (..., 7): z log F1-F3, then F1 and F2 at 20% minus 50%, then at 80% minus 50% (in z units)."""
    z = (L - prof.mu) / prof.sd
    t = (T - prof.mu[:2]) / prof.sd[:2]
    return np.concatenate([z, t[..., 0, :] - t[..., 1, :], t[..., 2, :] - t[..., 1, :]], -1)


@dataclass
class Profile:
    """A voice's calibration: its Burg ceiling and the mean and SD of its log F1-F3 over the passage."""

    ceiling: int
    mu: np.ndarray
    sd: np.ndarray
    n: int
    f0: float | None = None  # median pitch of the calibration takes, for the synthetic vowel

    def chart(self, L: np.ndarray) -> np.ndarray:
        """log [F1, F2] (..., 2+) -> chart (..., 2) = (z log F2, z log F1)."""
        z1 = (L[..., 0] - self.mu[0]) / self.sd[0]
        z2 = (L[..., 1] - self.mu[1]) / self.sd[1]
        return np.stack([z2, z1], -1)

    def to_json(self) -> dict:
        d = dict(version=1, ceiling=int(self.ceiling), ceiling_hz=float(fm.CEILINGS[self.ceiling]),
                 mu=[float(v) for v in self.mu], sd=[float(v) for v in self.sd], n=int(self.n))
        if self.f0:
            d["f0"] = round(float(self.f0), 1)
        return d

    def voice_f0(self) -> float:
        return float(self.f0) if self.f0 else DEFAULT_F0[int(fm.CEILINGS[self.ceiling] >= 5500)]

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
        f0 = d.get("f0")
        f0 = float(f0) if isinstance(f0, (int, float)) and 50 <= f0 <= 500 else None
        return cls(c, mu, sd, int(d.get("n", 0)), f0)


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
        return _sep(self.mu)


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


def native_space(nat: pd.DataFrame, F: dict, speakers) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """The listed native speakers' tokens, each speaker calibrated from their own passage: chart positions D (n, 2)
    and the decision's features X (n, 7). Returns (rows, D, X, profiles)."""
    rows, Ds, Xs, profs = [], [], [], {}
    for s in speakers:
        i = np.where(nat.speaker.to_numpy() == s)[0]
        p = i[nat.sent.to_numpy()[i] <= PASSAGE_SENTENCES]
        prof = fit_profile(F["mid"][p], F["err"][p])
        pick = fm.pick_near(F["err"][i], prof.ceiling)
        L = log_mid(F["mid"][i], pick)
        rows.append(i)
        Ds.append(prof.chart(L))
        Xs.append(quality(prof, L, log_track(F["fit"][i], pick)))
        profs[s] = prof
    return np.concatenate(rows), np.concatenate(Ds), np.concatenate(Xs), profs


def native_chart(nat: pd.DataFrame, F: dict, speakers) -> tuple[np.ndarray, np.ndarray, dict]:
    """Chart positions of the listed native speakers' tokens. Returns (rows, D, profiles)."""
    rows, D, _, profs = native_space(nat, F, speakers)
    return rows, D, profs


def gaussians(X: np.ndarray, y: np.ndarray, reg: float) -> list[dict]:
    """One Gaussian per RP vowel, covariance as scikit-learn's QDA (1.10): (1 - reg) cov + reg I, cov over n."""
    out = []
    for k in RP_MONO:
        d = X[np.isfinite(X).all(1) & (y == k)]
        cov = (1 - reg) * np.cov(d.T, bias=True) + reg * np.eye(X.shape[1])  # QDA divides by n
        out.append(dict(k=k, n=int(len(d)), mean=d.mean(0).round(5).tolist(), cov=cov.round(6).tolist()))
    return out


def length_pairs() -> list[tuple[str, str]]:
    """The vowel pairs the practice words contrast, each once."""
    seen = []
    words = {w["item"]: w for w in prompts()["words"]}
    for w in words.values():
        a, b = w["vowel"], words[w["partner"]]["vowel"]
        if (a, b) not in seen and (b, a) not in seen:
            seen.append((a, b) if RP_MONO.index(a) < RP_MONO.index(b) else (b, a))
    return seen


def native_length(nat: pd.DataFrame, speakers=None) -> list[dict]:
    """How much longer natives make one vowel of each practised pair than the other: per speaker, the difference of
    their mean log durations over all their tokens of the two vowels; then its spread across speakers. A within-
    speaker contrast, so their reading speed cancels out."""
    d = nat if speakers is None else nat[nat.speaker.isin(list(speakers))]
    m = d.assign(ld=np.log((d.t1 - d.t0).to_numpy())).groupby(["speaker", "vowel"]).ld.mean().unstack()
    out = []
    for a, b in length_pairs():
        c = (m[a] - m[b]).dropna().to_numpy()
        out.append(dict(a=a, b=b, n=int(len(c)), mean=round(float(c.mean()), 4), sd=round(float(c.std(ddof=1)), 4),
                        p10=round(float(np.percentile(c, 10)), 4), p90=round(float(np.percentile(c, 90)), 4),
                        min=round(float(c.min()), 4), max=round(float(c.max()), 4),
                        a_longer=round(float((c > 0).mean()), 4)))
    return out


def build_targets(exclude=(), nat: pd.DataFrame | None = None, F: dict | None = None, bridge: bool = True) -> dict:
    if nat is None:
        nat, F = native_features()
    spk = [s for s in sorted(nat.speaker.unique()) if s not in set(exclude)]
    rows, D, X, _ = native_space(nat, F, spk)
    y = nat.vowel.to_numpy()[rows]
    ok = np.isfinite(D).all(1)
    reg = 1e-3 * np.nanvar(D[ok], 0).mean()  # as the evaluation's Targets
    vowels = []
    for k in RP_MONO:
        d = D[ok & (y == k)]
        v = ALL[k]
        vowels.append(dict(k=k, words=v.words, long=v.long, n=int(len(d)), mean=d.mean(0).round(5).tolist(),
                           cov=(np.cov(d.T) + reg * np.eye(2)).round(6).tolist()))
    b = None
    if bridge:
        from . import bridge as br

        ru, Fr = br.ru_native_features()
        b = br.build(nat, F, ru, Fr, en_speakers=spk)
        b["uncertainty_sep"] = br.uncertainty(b, sep=_sep(np.array([v["mean"] for v in vowels])))
    return dict(
        about="Native RP vowel targets for the tutor: 2-D Gaussians on the chart x = z log F2, y = z log F1. "
              "Each speaker is z-scored over the stressed monophthongs of the passage (VCTK sentences 1-24); "
              "formants are Praat Burg with the ceiling chosen per speaker from the passage (Fast Track).",
        corpus="VCTK, speakers from southern England", speakers=spk, tokens=int(ok.sum()), vowels=vowels,
        quality=dict(about="The decision: a 7-D Gaussian per vowel over the same tokens, in the same per-speaker z.",
                     features=QUALITY, reg=QDA_REG, vowels=gaussians(X, y, QDA_REG)),
        length=native_length(nat, spk), bridge=b)


def _sep(mu: np.ndarray) -> float:
    d = np.linalg.norm(mu[:, None] - mu[None], axis=-1)
    np.fill_diagonal(d, np.inf)
    return float(d.min(1).mean())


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
        T = Targets(build_targets(exclude=speakers[te], nat=nat, F=F, bridge=False))
        Q = Targets(T.d["quality"])
        rows, D, X, profs = native_space(nat, F, speakers[te])
        sub = nat.iloc[rows]
        test = (sub.sent > PASSAGE_SENTENCES).to_numpy() & np.isfinite(D).all(1) & np.isfinite(X).all(1)
        own = np.array([T.vowels.index(v) for v in sub.vowel])
        part = np.array([T.vowels.index(PAIR[v]) for v in sub.vowel])
        ll, m2 = T.loglik(D), T.maha2(D)
        lq = Q.loglik(np.nan_to_num(X))
        top3 = (np.argsort(-lq, 1)[:, :3] == own[:, None]).any(1)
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
                            decision_pair_acc=float(np.mean(lq[n[i], own[i]] > lq[n[i], part[i]])),
                            decision_top1=float(np.mean(np.argmax(lq[i], 1) == own[i])),
                            decision_top3=float(np.mean(top3[i])),
                            wobble_sep=wobble(profs[s], Lp, T)))
    return pd.DataFrame(out)


# ---------------------------------------------------------------------------------------------------------------
# Prompts: the English passage, the Russian calibration takes, and the minimal pairs the page practises

# Russian calibration word lists: five words per vowel, each after a hard consonant (a soft one fronts э а о у).
RU_LISTS = ["мир, сад, дом, суп, сыр, это", "пил, там, кот, дуб, мыл, шест", "бит, дам, сон, тут, дым, цех",
            "кит, зал, нос, бук, сын, жест", "вид, мак, ток, звук, сыт, мэр"]
MIN_RU_TOKENS = 20
MIN_RU_VOWELS = 4


def prompts() -> dict:
    items = json.loads(PROMPTS.read_text(encoding="utf-8"))["items"]
    passage = [dict(item=i["item"], text=i["text"]) for i in items if i["session"] == "en_passage"]
    # The lists are read twice: five tokens per vowel move the chart by about 0.29 of the gap between neighbouring
    # vowels (tutor_bridge.json, session_noise_sep), ten by about 0.2.
    ru = [dict(item=f"ru_w{j + 1}", text=t) for j, t in enumerate(RU_LISTS + RU_LISTS)]
    ru += [dict(item=i["item"], text=i["text"]) for i in items if i["session"] == "ru_passage"]
    words = [dict(item=i["item"], text=i["text"], word=i["target"], vowel=i["vowel"], partner=i["partner"])
             for i in items if i["session"] == "en_word"]
    return dict(passage=passage, ru=ru, words=words)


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
        self.B = self.T.d.get("bridge")
        self.Q = Targets(self.T.d["quality"]) if self.T.d.get("quality") else None
        self._al = aligner
        p = prompts()
        self.passage = {i["item"]: i for i in p["passage"]}
        self.ru = {i["item"]: i for i in p["ru"]}
        self.words = {i["item"]: i for i in p["words"]}
        self.calib = {**{k: dict(v, lang="en") for k, v in self.passage.items()},
                      **{k: dict(v, lang="ru") for k, v in self.ru.items()}}

    @property
    def al(self):
        if self._al is None:
            from ..align import Aligner

            self._al = Aligner()
        return self._al

    def _align(self, x: np.ndarray, sr: int, text: str, lang: str = "en") -> list[dict]:
        from ..align import align_utterance
        from ..pipeline import to16

        return align_utterance(self.al, to16(x, sr), text, lang)

    @staticmethod
    def _sound(x: np.ndarray, sr: int):
        import parselmouth

        return parselmouth.Sound(x.astype(np.float64), sampling_frequency=sr)

    def calibrate(self, takes: list[tuple[np.ndarray, int, str]]) -> dict:
        """takes: (audio, sample rate, item id) for English passage sentences and Russian calibration takes.

        Returns a chart frame ("profile") for each language with enough vowels: "en" from the English passage's
        own mean and spread, "ru" from the Russian vowels through the bridge (bridge.py). With both, also how the
        learner's whole English system sits against the frame their Russian predicts."""
        from ..align import vowel_label
        from . import bridge as br

        mids, errs, info, pitch = [], [], [], []
        for x, sr, item in takes:
            c = self.calib[item]
            snd = self._sound(x, sr)
            f = snd.to_pitch(time_step=0.01, pitch_floor=60.0, pitch_ceiling=500.0).selected_array["frequency"]
            pitch.append(f[f > 0])
            for r in self._align(x, sr, c["text"], c["lang"]):
                v = vowel_label(r["phone"], r["stress"], c["lang"])
                if v is None or r["t1"] - r["t0"] < MIN_DUR:
                    continue
                if c["lang"] == "ru" and not br.keep_ru(v, br.is_soft(r.get("prev_phone", ""))):
                    continue
                tr = fm.track_token(snd, r["t0"], r["t1"])
                mids.append(tr.mid)
                errs.append(tr.err)
                info.append(dict(item=item, lang=c["lang"], vowel=v, word=r["word"]))
        lang = np.array([t["lang"] for t in info], dtype=object)
        y = np.array([t["vowel"] for t in info], dtype=object)
        en, ru = lang == "en", lang == "ru"
        ok_en = en.sum() >= MIN_TOKENS
        ok_ru = self.B is not None and ru.sum() >= MIN_RU_TOKENS and len(set(y[ru])) >= MIN_RU_VOWELS
        if not (ok_en or ok_ru):
            raise TakeError(f"Found {int(ru.sum())} Russian and {int(en.sum())} English stressed vowels. Calibrating "
                            f"from Russian needs at least {MIN_RU_TOKENS}, covering {MIN_RU_VOWELS} of и ы э а о у "
                            f"(about four word lists); from English, at least {MIN_TOKENS} (about six sentences).")
        mid, err = np.array(mids), np.array(errs)
        sc = fm.speaker_ceiling(err)
        L = log_mid(mid, fm.pick_near(err, sc))
        voiced = np.concatenate(pitch) if pitch else np.array([])
        f0 = float(np.median(voiced)) if len(voiced) >= 20 else None
        profiles, wob = {}, {}
        if ok_ru:
            profiles["ru"] = br.frame(self.B, br.vowel_means(L[ru], y[ru]), sc, int(ru.sum()))
            profiles["ru"].f0 = f0
            wob["ru"] = br.ru_wobble(self.B, L[ru], y[ru], sc, self.T.sep())
        if ok_en:
            Le = L[en]
            profiles["en"] = Profile(sc, np.nanmean(Le, 0), np.nanstd(Le, 0), int(en.sum()), f0)
            wob["en"] = wobble(profiles["en"], Le, self.T)
        cmp = br.compare(self.B, L[en], L[ru], y[ru], sc, self.T.sep()) if ok_en and ok_ru else None
        vowels = {}
        for g, m in (("en", en), ("ru", ru)):
            out = []
            for k in (self.T.vowels if g == "en" else br.RU_VOWELS):
                d = L[m & (y == k)][:, :2]
                d = d[np.isfinite(d).all(1)]
                if len(d):
                    out.append(dict(k=k, n=int(len(d)), L=d.mean(0).round(5).tolist()))
            vowels[g] = out
        return dict(profiles={k: p.to_json() for k, p in profiles.items()}, vowels=vowels, wobble=wob,
                    bridge_sep=self.B.get("uncertainty_sep") if self.B else None, compare=cmp,
                    tokens={"en": int(en.sum()), "ru": int(ru.sum())},
                    takes={g: len({i for _, _, i in takes if self.calib[i]["lang"] == g}) for g in ("en", "ru")})

    def analyze(self, x: np.ndarray, sr: int, item: str, profiles: dict) -> dict:
        """Grade one take of a practice item ("Say sheep again.") in every calibrated frame given."""
        it = self.words[item]
        partner = self.words[it["partner"]]
        if not isinstance(profiles, dict) or not profiles:
            raise ValueError("no calibration")
        profs = {str(k): Profile.from_json(v) for k, v in profiles.items()}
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
        # Length relative to the take's own speed: the vowel against the mean of the sentence's other sounds.
        others = [q["t1"] - q["t0"] for q in rows if q is not r and q["t1"] > q["t0"]]
        rel = float(np.log(t1 - t0) - np.log(np.mean(others))) if len(others) >= 3 else None
        tr = fm.track_token(self._sound(x, sr), t0, t1)
        k, kp = self.T.vowels.index(it["vowel"]), self.T.vowels.index(partner["vowel"])
        frames = {}
        for name, prof in profs.items():
            ci = int(fm.pick_near(tr.err[None], prof.ceiling)[0])
            L = log_mid(tr.mid[None], np.array([ci]))[0]
            if not np.isfinite(L[:2]).all():
                raise TakeError("The formants could not be measured in this take. Try again in a quieter "
                                "place, a little closer to the microphone.")
            D = prof.chart(L[None])
            T3 = log_track(tr.fit[None], np.array([ci]))[0]  # log F1, F2 at 20, 50, 80%
            path = prof.chart(T3)
            ll = self.T.loglik(D)[0]
            m2 = self.T.maha2(D)[0]
            X = quality(prof, L, T3)
            # the decision: F1-F3 and movement when they were measured, the chart's F1 and F2 otherwise
            lq = self.Q.loglik(X[None])[0] if self.Q is not None and np.isfinite(X).all() else ll
            p_own = _pair(lq, k, kp)
            frames[name] = dict(
                x=float(D[0, 0]), y=float(D[0, 1]),
                path=[[float(a), float(b)] for a, b in path] if np.isfinite(path).all() else None,
                p_own=p_own, verdict="own" if p_own >= 0.5 else "partner", chart_p_own=_pair(ll, k, kp),
                decision="F1-F3 and movement" if lq is not ll else "F1 and F2",
                inside={str(c): bool(m2[k] < v) for c, v in CHI2.items()},
                inside_partner={str(c): bool(m2[kp] < v) for c, v in CHI2.items()},
                heard=self._top(lq), nearest=self._top(ll), ceiling_index=ci,
                formants_hz=[float(v) for v in tr.mid[ci, :3]])
        return dict(item=item, word=it["word"], vowel=it["vowel"], partner_word=partner["word"],
                    partner_vowel=partner["vowel"], duration_ms=round(1000 * (t1 - t0)), span=[float(t0), float(t1)],
                    rel_duration=rel, align_conf=float(r["conf"]), warnings=warn, frames=frames)

    def _top(self, ll: np.ndarray, n: int = 3) -> list[dict]:
        post = np.exp(ll - ll.max())
        post /= post.sum()
        return [dict(k=self.T.vowels[j], p=float(post[j])) for j in np.argsort(-post)[:n]]

    # -----------------------------------------------------------------------------------------------------------
    # Hearing a point on the chart

    def move(self, x: np.ndarray, sr: int, t0: float, t1: float, profile: dict, to: tuple[float, float],
             stretch: float = 1.0) -> tuple[np.ndarray, dict]:
        """The take with its vowel at [t0, t1] moved to chart point `to` (x = z log F2, y = z log F1) in this
        frame, and its length times `stretch`. Measures the vowel again before and after: the reply says where
        the resynthesis actually landed, which can differ from where it was asked to go."""
        from .resynth import shift_vowel, stretch_vowel

        prof = Profile.from_json(profile)
        if not (0 <= t0 < t1 <= len(x) / sr) or t1 - t0 < MIN_DUR:
            raise TakeError("The vowel's time span does not fit this take.")

        def where(sig):
            tr = fm.track_token(self._sound(sig, sr), t0, t1)
            ci = int(fm.pick_near(tr.err[None], prof.ceiling)[0])
            return ci, prof.chart(log_mid(tr.mid[None], np.array([ci])))[0]

        ci, D0 = where(x)
        if not np.isfinite(D0).all():
            raise TakeError("The formants could not be measured in this take, so it cannot be moved.")
        tx, ty = float(to[0]), float(to[1])
        f1 = float(np.clip(np.exp(prof.sd[0] * (ty - D0[1])), 0.5, 2.0))
        f2 = float(np.clip(np.exp(prof.sd[1] * (tx - D0[0])), 0.5, 2.0))
        y = shift_vowel(x, sr, t0, t1, f1, f2, ceiling_hz=float(fm.CEILINGS[ci]))
        _, D1 = where(y)
        k = float(np.clip(stretch, 0.5, 2.5))
        if abs(k - 1) > 0.02:
            y = stretch_vowel(y, sr, t0, t1, k)
        return y, dict(asked=[tx, ty], before=[float(v) for v in D0],
                       landed=[float(v) for v in D1] if np.isfinite(D1).all() else None,
                       f1_factor=round(f1, 3), f2_factor=round(f2, 3), stretch=round(k, 3))

    @staticmethod
    def synth(profile: dict, to: tuple[float, float], dur: float = 0.35, sr: int = 24000) -> tuple[np.ndarray, dict]:
        """A synthetic steady vowel at chart point `to` in this frame: F1 and F2 from the point, F3 from the voice's
        mean, at the voice's pitch. No take is needed."""
        from .. import synth as sy

        prof = Profile.from_json(profile)
        F1 = float(np.clip(np.exp(prof.mu[0] + prof.sd[0] * float(to[1])), 200, 1200))
        F2 = float(np.clip(np.exp(prof.mu[1] + prof.sd[1] * float(to[0])), F1 + 200, 3200))
        F3 = max(float(np.exp(prof.mu[2])), F2 + 300)
        # F4 and F5 scaled with this voice's analysis ceiling, as a vocal tract of its length would have them
        C = float(fm.CEILINGS[prof.ceiling])
        F4 = max(0.73 * C, F3 + 300)
        F = (F1, F2, F3, F4, max(0.9 * C, F4 + 400))
        k = float(np.clip(C / 5000, 1.0, 1.3))
        f0 = prof.voice_f0()
        n = int(dur * sr)
        src = sy.glottal_source(n, sr, f0, np.random.default_rng(0), oq=0.7 if f0 >= 180 else 0.6, tilt=0.5,
                                breath=0.13 if f0 >= 180 else 0.07)
        y = sy.resonate(src, sr, F, sy.BW * k)
        r = int(0.03 * sr)
        y[:r] *= 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, r))
        y[-r:] *= (0.5 - 0.5 * np.cos(np.linspace(0, np.pi, r)))[::-1]
        pad = np.zeros(int(0.05 * sr))
        y = np.concatenate([pad, 0.3 * y / (np.max(np.abs(y)) + 1e-12), pad])
        return y.astype(np.float32), dict(formants_hz=[round(F1), round(F2), round(F3)], f0=round(f0),
                                          f0_measured=bool(prof.f0))


def _pair(ll: np.ndarray, k: int, kp: int) -> float:
    """Equal-prior probability of vowel k against kp."""
    return float(1 / (1 + np.exp(np.clip(ll[kp] - ll[k], -50, 50))))
