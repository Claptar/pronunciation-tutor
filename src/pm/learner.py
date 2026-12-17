"""Learner recordings: align, extract, cut clips for blind labelling, and score agreement with human ears.

  uv run pm learner prepare --speaker alex    recordings/alex/*.wav -> tokens, features, label/clips
  uv run pm learner score   --speaker alex    needs label/labels_*.csv from tools/label.html

Calibration modes compared for the learner (natives get the matching step-1 normalisation):
  none       raw features
  passage    identity-free normalisation from the learner's own read English passage (the same 24 sentences the
             VCTK natives read): formants by ΔF, other spaces by z-score
  ru_anchor  the learner's Russian anchor words (и э а о у) are mapped onto the Common Voice population's, and that
             shift is applied to their English (formants are ΔF-normalised first, from all of the learner's speech)
"""

from __future__ import annotations

import json
import random

import numpy as np
import pandas as pd
import soundfile as sf

from . import normalize as nz
from .evaluate import Chart, Targets, _clf, _valid
from .paths import FEATURES, RECORDINGS, RESULTS, ROOT, ensure
from .pipeline import TOKENS, extract_all, load
from .reference import RP_MONO, RU_ANCHORS
from .spaces import load_spaces

PROMPTS = ROOT / "learner" / "prompts.json"
CLIPS = ROOT / "label" / "clips"


def ldir(speaker: str):
    return RESULTS / "learner" / speaker


def manifest(speaker: str) -> pd.DataFrame:
    items = {it["item"]: it for it in json.loads(PROMPTS.read_text(encoding="utf-8"))["items"]}
    rows = []
    for p in sorted((RECORDINGS / speaker).glob("*.wav")):
        stem = p.stem
        item, _, rep = stem.rpartition("_r")
        it = items.get(item)
        if it is None:
            print(f"skipping {p.name}: not in prompts.json")
            continue
        rows.append(dict(utt_id=f"learner_{speaker}_{stem}", corpus="learner", lang=it["lang"],
                         speaker=f"learner_{speaker}", text=it["text"], path=str(p), accent="Russian L1",
                         region="", gender="", age="", session=it["session"], target=it.get("target", ""),
                         item=item, rep=int(rep or 1)))
    if not rows:
        raise SystemExit(f"No recordings found in {RECORDINGS / speaker}")
    return pd.DataFrame(rows)


def prepare(speaker: str) -> None:
    from .align import Aligner, align_manifest

    d = ldir(speaker)
    ensure(d, CLIPS)
    man = manifest(speaker)
    toks = align_manifest(man, Aligner())
    # Learner token ids continue after the natives' so the two tables can be concatenated.
    n0 = len(pd.read_parquet(TOKENS))
    toks["token_id"] = np.arange(n0, n0 + len(toks))
    toks["is_target"] = toks.word.str.lower().str.replace("’", "'") == toks.target.fillna("").str.lower()
    toks.to_parquet(d / "tokens.parquet")
    extract_all(tokens_path=d / "tokens.parquet", out_dir=d / "features", timing_name="timing_learner")
    # Blind clips: the target word of every English word item, shuffled, with opaque ids.
    tg = toks[(toks.session == "en_word") & toks.is_target]
    index = []
    for r in tg.itertuples():
        x, sr = load(r.path)
        a, b = max(0, int((r.word_t0 - 0.06) * sr)), min(len(x), int((r.word_t1 + 0.08) * sr))
        cid = f"{speaker}_{r.token_id}"
        sf.write(CLIPS / f"{cid}.wav", x[a:b], sr)
        index.append(dict(id=cid, file=f"{cid}.wav"))
    random.Random(0).shuffle(index)
    old = json.loads((CLIPS / "index.json").read_text()) if (CLIPS / "index.json").exists() else {"clips": []}
    keep = [c for c in old["clips"] if not c["id"].startswith(f"{speaker}_")]
    (CLIPS / "index.json").write_text(json.dumps({"clips": keep + index}, indent=1))
    print(f"{len(toks)} vowel tokens, {len(index)} clips for labelling in {CLIPS}")


def _labels() -> pd.DataFrame:
    files = sorted((ROOT / "label").glob("labels_*.csv"))
    if not files:
        raise SystemExit("No label/labels_*.csv yet: label the clips with tools/label.html and export.")
    lab = pd.concat([pd.read_csv(f, dtype={"clip_id": str}) for f in files])
    heard = lab[lab.heard.notna() & (lab.heard != "?")].groupby("clip_id").heard.agg(lambda s: s.mode().iloc[0])
    rating = lab.groupby("clip_id").rating.mean()
    return pd.DataFrame({"heard": heard, "rating": rating})


def _stats_apply(X, F_hz, mode, ref):
    """Identity-free normalisation with statistics from rows `ref`, applied to all rows."""
    if mode == "none":
        return X.copy()
    if mode == "z":
        mu, sd = np.nanmean(X[ref], 0), np.nanstd(X[ref], 0)
        return (X - mu) / np.where(sd > 0, sd, 1)
    if mode == "deltaF":
        dF = np.exp(np.nanmean(np.log(nz.delta_f(F_hz[ref]))))
        return X - np.log(dF)
    raise ValueError(mode)


def score(speaker: str) -> pd.DataFrame:
    from scipy.stats import spearmanr
    from sklearn.metrics import roc_auc_score

    d = ldir(speaker)
    nat = pd.read_parquet(TOKENS)
    lt = pd.read_parquet(d / "tokens.parquet")
    toks = pd.concat([nat, lt], ignore_index=True)
    spaces = load_spaces(toks, dirs=[FEATURES, d / "features"])
    lab = _labels()
    lt["clip_id"] = speaker + "_" + lt.token_id.astype(str)
    lab_t = lt.merge(lab, left_on="clip_id", right_index=True)
    if lab_t.empty:
        raise SystemExit("No labels match this speaker's clips.")
    N = len(nat)
    is_nat = (toks.corpus == "vctk").to_numpy() & toks.vowel.isin(RP_MONO).to_numpy()
    is_ru = (toks.corpus == "cv_ru").to_numpy()
    li = np.arange(N, len(toks))
    lsess = lt.session.to_numpy()
    rows = []
    for sp in spaces:
        formant = sp.kind == "formant"
        for calib in ("none", "passage", "ru_anchor"):
            mode = "none" if calib == "none" else ("deltaF" if formant else ("z" if calib == "passage" else "none"))
            Xn = nz.step1(sp.X, toks.speaker.to_numpy(), mode, F_hz=sp.F_hz)  # natives and Russians, per speaker
            ref = (lsess == "en_passage") if calib == "passage" else np.ones(len(lt), bool)
            if not ref.any():
                continue
            XL = _stats_apply(sp.X[li], None if sp.F_hz is None else sp.F_hz[li], mode, ref)
            if calib == "ru_anchor":
                anc = lsess == "ru_anchor"
                have, U = nz.anchor_means(XL[anc], lt.vowel.to_numpy()[anc], RU_ANCHORS)
                if len(have) < 2:
                    continue
                ry = toks.vowel.to_numpy()[is_ru]
                P = np.array([np.nanmean(Xn[is_ru][ry == v], 0) for v in have])
                XL = nz.fit_anchor(U, P, "shift")(XL)
            tr = np.where(is_nat & _valid(Xn))[0]
            y = toks.vowel.to_numpy()
            clf = _clf(Xn[tr], y[tr])
            chart = Chart(sp, Xn[tr], y[tr])
            tg = Targets(chart(Xn[tr]), y[tr], RP_MONO)
            pos = {tid: k for k, tid in enumerate(lt.token_id)}
            k = np.array([pos[t] for t in lab_t.token_id])
            Xk = XL[k]
            D = chart(Xk)
            m2 = tg.maha2(D)
            intended = lab_t.vowel.to_numpy()
            d_int = np.sqrt(m2[np.arange(len(k)), [RP_MONO.index(v) for v in intended]])
            heard = lab_t.heard.to_numpy()
            pc, pf = tg.predict(D), clf(Xk)
            ok = pd.notna(heard)
            agree = heard == intended
            r = dict(space=sp.name, tier=sp.tier, calib=calib, clips=int(len(k)),
                     heard_acc_chart=float(np.mean(pc[ok] == heard[ok])) if ok.any() else np.nan,
                     heard_acc_full=float(np.mean(pf[ok] == heard[ok])) if ok.any() else np.nan,
                     human_on_target=float(np.mean(agree[ok])) if ok.any() else np.nan)
            fin = np.isfinite(d_int)
            if ok.any() and len(set(agree[ok & fin])) == 2:
                r["auc_dist_vs_human_correct"] = float(roc_auc_score(agree[ok & fin], -d_int[ok & fin]))
            rt = lab_t.rating.to_numpy(float)
            sel = np.isfinite(rt) & fin
            if sel.sum() > 5:
                r["spearman_dist_vs_rating"] = float(spearmanr(-d_int[sel], rt[sel]).statistic)
            rows.append(r)
    out = pd.DataFrame(rows)
    out.to_csv(d / "agreement.csv", index=False)
    print(out.round(3).to_string(index=False))
    return out


def main(argv=None) -> None:
    import argparse

    ap = argparse.ArgumentParser(prog="pm learner")
    ap.add_argument("action", choices=["prepare", "score"])
    ap.add_argument("--speaker", required=True)
    a = ap.parse_args(argv)
    prepare(a.speaker) if a.action == "prepare" else score(a.speaker)
