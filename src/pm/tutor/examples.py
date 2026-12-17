"""Native example words for the page: click a vowel's label to hear a native speaker say a word with it.

`uv run pm tutor examples` picks, for each RP vowel, one word from a woman and one from a man among the VCTK
speakers behind the targets, cuts it out of their sentence and writes it to results/tutor_examples/ (git-ignored:
the clips are VCTK audio, CC BY 4.0, University of Edinburgh). The index keeps no speaker ids.

A word qualifies when it is a plain 3-8 letter word (no proper nouns), its stressed vowel lasts at least 90 ms, and
the aligner was at least as confident about it as about the median token of that vowel (the aligner is much less
sure of ɒ, ɔː and ɜː than of the rest, so one cut-off for all would leave those out). Among them, the decision model
in the speaker's own calibrated frame should name the vowel clearly: the shortest word whose probability is within
0.1 of the best word's (and at least 0.5 if any is) is kept, one from a woman and one from a man.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from ..paths import RESULTS
from ..reference import RP_MONO
from . import core

EXAMPLES = RESULTS / "tutor_examples"
INDEX = EXAMPLES / "index.json"


def candidates() -> pd.DataFrame:
    nat, F = core.native_features()
    T = core.Targets.load()
    Q = core.Targets(T.d["quality"])
    rows, _, X, _ = core.native_space(nat, F, sorted(nat.speaker.unique()))
    sub = nat.iloc[rows].reset_index(drop=True)
    ok = np.isfinite(X).all(1)
    ll = Q.loglik(np.nan_to_num(X))
    post = np.exp(ll - ll.max(1, keepdims=True))
    post /= post.sum(1, keepdims=True)
    own = np.array([RP_MONO.index(v) for v in sub.vowel])
    sub["p_own"] = np.where(ok, post[np.arange(len(sub)), own], 0.0)
    sub["dur"] = sub.t1 - sub.t0
    w = sub.word.astype(str)
    plain = w.str.fullmatch(r"[a-z]{3,8}") | (w.str.fullmatch(r"[A-Z][a-z]{2,7}") & (sub.word_idx == 0))
    sure = sub.conf >= sub.groupby("vowel").conf.transform("median")
    return sub[plain & (sub.dur >= 0.09) & sure]


def ranked(d: pd.DataFrame) -> pd.DataFrame:
    """One vowel and gender's candidates in the order they are tried."""
    if d.empty:
        return d
    top = d.p_own.max()
    near = d[d.p_own >= (max(0.5, top - 0.1) if top >= 0.5 else top - 0.1)]
    return near.assign(n=near.word.str.len()).sort_values(["n", "p_own"], ascending=[True, False])


def build() -> dict:
    import soundfile as sf

    from ..align import Aligner, align_utterance
    from ..pipeline import to16

    man = pd.read_parquet(core.ROOT / "data" / "vctk" / "manifest.parquet").set_index("utt_id")
    cand = candidates()
    al = Aligner()
    EXAMPLES.mkdir(parents=True, exist_ok=True)
    index = {}
    for vi, k in enumerate(RP_MONO):
        out = []
        for g in ("F", "M"):
            for r in ranked(cand[(cand.vowel == k) & (cand.gender == g)]).itertuples():
                x, sr = sf.read(r.path, dtype="float32", always_2d=False)
                if x.ndim > 1:
                    x = x.mean(1)
                rows = align_utterance(al, to16(x, sr), man.loc[r.utt_id, "text"], "en")
                hit = [q for q in rows if q["word"].lower() == r.word.lower() and abs(q["t0"] - r.t0) < 0.05]
                if not hit:
                    continue
                a = max(0, int((hit[0]["word_t0"] - 0.04) * sr))
                b = min(len(x), int((hit[0]["word_t1"] + 0.06) * sr))
                if not (a / sr <= r.t0 and r.t1 <= b / sr) or b - a > 1.2 * sr:
                    continue
                clip = x[a:b].copy()
                n = int(0.01 * sr)
                clip[:n] *= np.linspace(0, 1, n)
                clip[-n:] *= np.linspace(1, 0, n)
                clip = 0.8 * clip / (np.max(np.abs(clip)) + 1e-9)
                name = f"{vi:02d}_{g}.wav"
                sf.write(EXAMPLES / name, clip, sr, subtype="PCM_16")
                out.append(dict(g=g, word=r.word.lower(), file=name, p_own=round(float(r.p_own), 3),
                                vowel_ms=round(1000 * float(r.dur))))
                break
        index[k] = out
    d = dict(about="One native word per vowel and gender, cut from VCTK sentences (CC BY 4.0, University of "
                   "Edinburgh). Chosen by pm.tutor.examples.", vowels=index)
    INDEX.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
    return d


def load() -> dict | None:
    try:
        return json.loads(INDEX.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
