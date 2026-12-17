"""Alignment and feature extraction over the native corpora.

Every pipeline turns each aligned stressed vowel into vectors at 20/50/80% of its duration:

  tier 0  lpc_page        the page's own analysis (ported), F1-F3
          burg            Praat Burg at 9 ceilings (variants chosen later: fixed 5500 Hz, Fast Track per token or
                          per speaker), F1-F4
  tier 1  wavlm_base      WavLM Base+ hidden states (94M params, small enough for ONNX in a browser)
          ema_distilled   12-d articulatory traces predicted from WavLM Base+ by a linear probe trained to imitate
                          SPARC on held-out speakers
  tier 2  sparc_ema       SPARC articulatory traces: WavLM-Large layer 9, 10 Hz low-pass, SPARC's linear map
          wavlm_large     WavLM-Large hidden states (316M params)
          posteriors      wav2vec2-lv-60-espeak phoneme log-posteriors, max-pooled over the vowel (317M params)
"""

from __future__ import annotations

import json
import time
from collections import defaultdict

import librosa
import numpy as np
import pandas as pd
import parselmouth
import soundfile as sf
from scipy.signal import butter, filtfilt
from tqdm import tqdm

from .features import formants as fm
from .features import lpc_baseline as lpc
from .features import neural as nn_
from .paths import DATA, FEATURES, RESULTS, ensure

TOKENS = RESULTS / "tokens.parquet"
SR = 16000
LARGE_LAYERS = (9, 12, 18)
BASE_LAYERS = (4, 6, 8, 10)
TIERS = {"lpc_page": 0, "burg": 0, "wavlm_base": 1, "ema_distilled": 1, "wavlm_base_local": 1, "sparc_ema": 2,
         "wavlm_large": 2, "wavlm_large_local": 2, "posteriors": 2}
LOCAL_MIN = 0.06  # s: a vowel shorter than this is widened around its centre for the *_local pipelines
EMA_NAMES = ["TDX", "TDY", "TBX", "TBY", "TTX", "TTY", "LIX", "LIY", "ULX", "ULY", "LLX", "LLY"]


def manifests() -> pd.DataFrame:
    parts = [pd.read_parquet(p) for p in (DATA / "vctk" / "manifest.parquet", DATA / "cv_ru" / "manifest.parquet")
             if p.exists()]
    return pd.concat(parts, ignore_index=True)


def load(path: str) -> tuple[np.ndarray, int]:
    x, sr = sf.read(path, dtype="float32", always_2d=False)
    if x.ndim > 1:
        x = x.mean(1)
    return x, sr


def to16(x: np.ndarray, sr: int) -> np.ndarray:
    return librosa.resample(x, orig_sr=sr, target_sr=SR) if sr != SR else x


def align_all() -> pd.DataFrame:
    from .align import Aligner, align_manifest

    ensure(RESULTS)
    toks = align_manifest(manifests(), Aligner())
    toks.to_parquet(TOKENS)
    print(toks.groupby(["corpus", "vowel"]).size().unstack(0).to_string())
    return toks


# --- SPARC, reimplemented on a shared WavLM-Large pass (checked against sparc.encode in tests) ---------------

_B, _A = butter(5, 10, fs=50, btype="low")


def lowpass(frames: np.ndarray) -> np.ndarray:
    """SPARC's 10 Hz low-pass along time (zero-phase), for any (T, D) frames."""
    if len(frames) <= 3 * max(len(_A), len(_B)):
        return frames
    return filtfilt(_B, _A, frames, axis=0)


class SparcLinear:
    """SPARC's articulatory map: nn.Linear(1024 -> 12) from the 'en' checkpoint."""

    def __init__(self):
        import torch
        from sparc import load_model

        coder = load_model("en", device="cpu")
        lin = coder.inverter.linear_model
        self.W = lin.weight.detach().numpy().astype(np.float64)
        self.b = lin.bias.detach().numpy().astype(np.float64)
        del coder
        torch.cuda.empty_cache()

    def __call__(self, layer9: np.ndarray) -> np.ndarray:
        return lowpass(layer9.astype(np.float64)) @ self.W.T + self.b


def zwav(x16: np.ndarray) -> np.ndarray:
    """SPARC's waveform normalisation (zero mean, unit variance); also used for the other SSL models."""
    return ((x16 - x16.mean()) / (x16.std() + 1e-9)).astype(np.float32)


class LargePass:
    """One WavLM-Large pass -> SPARC EMA frames and the large-model layers."""

    def __init__(self):
        import torch
        from transformers import WavLMModel

        self.torch = torch
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = WavLMModel.from_pretrained("microsoft/wavlm-large").to(self.dev).eval()
        self.sparc = SparcLinear()
        self.n_params = sum(p.numel() for p in self.model.parameters())

    def layers(self, x16: np.ndarray) -> dict[int, np.ndarray]:
        torch = self.torch
        inp = torch.from_numpy(zwav(x16))[None].to(self.dev)
        with torch.no_grad():
            hs = self.model(inp, output_hidden_states=True).hidden_states
        return {l: hs[l][0].float().cpu().numpy() for l in LARGE_LAYERS}

    def __call__(self, x16: np.ndarray) -> tuple[np.ndarray, dict[int, np.ndarray]]:
        layers = self.layers(x16)
        return self.sparc(layers[9]), layers


class BasePass:
    def __init__(self):
        import torch
        from transformers import WavLMModel

        self.torch = torch
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = WavLMModel.from_pretrained("microsoft/wavlm-base-plus").to(self.dev).eval()
        self.n_params = sum(p.numel() for p in self.model.parameters())

    def __call__(self, x16: np.ndarray) -> dict[int, np.ndarray]:
        torch = self.torch
        inp = torch.from_numpy(zwav(x16))[None].to(self.dev)
        with torch.no_grad():
            hs = self.model(inp, output_hidden_states=True).hidden_states
        return {l: hs[l][0].float().cpu().numpy() for l in range(len(hs))}


# --- the distilled articulatory probe (tier 1) ----------------------------------------------------------------

PROBE = RESULTS / "ema_probe.npz"


def train_probe(n_per_speaker: int = 30, alpha: float = 10.0) -> dict:
    """Fit ridge maps WavLM-Base+ layer -> SPARC EMA on VCTK speakers that are NOT in the evaluation (the
    non-southern England speakers), pick the layer with the best held-out-speaker R^2, and save it."""
    from sklearn.linear_model import Ridge

    from .data import vctk

    meta = vctk.query(n_per_speaker)
    south = set(vctk.choose(meta).speaker_id)
    probe = meta[~meta.speaker_id.isin(south)]
    ensure(DATA / "vctk_probe")
    large, base = LargePass(), BasePass()
    per_spk = defaultdict(lambda: ([], defaultdict(list)))
    for r in tqdm(list(probe.itertuples()), desc="probe frames"):
        p = DATA / "vctk_probe" / f"{r.speaker_id}_{r.text_id}.flac"
        if not p.exists():
            p.write_bytes(vctk._get(r.audio_url))
        x, sr = load(str(p))
        x16 = to16(x, sr)
        ema, _ = large(x16)
        hb = base(x16)
        T = min(len(ema), *(len(v) for v in hb.values()))
        Y, Xs = per_spk[r.speaker_id]
        Y.append(ema[:T])
        for l in BASE_LAYERS:
            Xs[l].append(lowpass(hb[l][:T].astype(np.float64)))
    spks = sorted(per_spk)
    folds = [spks[i::3] for i in range(3)]
    scores = {}
    for l in BASE_LAYERS:
        r2 = []
        for test in folds:
            tr = [s for s in spks if s not in test]
            Xtr = np.concatenate([np.concatenate(per_spk[s][1][l]) for s in tr])
            Ytr = np.concatenate([np.concatenate(per_spk[s][0]) for s in tr])
            Xte = np.concatenate([np.concatenate(per_spk[s][1][l]) for s in test])
            Yte = np.concatenate([np.concatenate(per_spk[s][0]) for s in test])
            m = Ridge(alpha=alpha).fit(Xtr, Ytr)
            P = m.predict(Xte)
            r2.append(1 - ((P - Yte) ** 2).sum(0) / ((Yte - Yte.mean(0)) ** 2).sum(0))
        scores[l] = np.mean(r2, axis=0)
    best = max(scores, key=lambda l: scores[l].mean())
    X = np.concatenate([np.concatenate(per_spk[s][1][best]) for s in spks])
    Y = np.concatenate([np.concatenate(per_spk[s][0]) for s in spks])
    m = Ridge(alpha=alpha).fit(X, Y)
    np.savez(PROBE, W=m.coef_, b=m.intercept_, layer=best)
    out = {"layer": int(best), "speakers": len(spks), "frames": int(len(X)),
           "r2_by_layer": {int(l): float(v.mean()) for l, v in scores.items()},
           "r2_by_channel": dict(zip(EMA_NAMES, map(float, scores[best])))}
    (RESULTS / "ema_probe.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    return out


# --- extraction -----------------------------------------------------------------------------------------------

def _pos3(frames: np.ndarray, t0: float, t1: float) -> np.ndarray:
    return nn_.pool(frames, t0, t1, how="mean")


def _local(x16: np.ndarray, t0: float, t1: float) -> np.ndarray:
    """The vowel's own audio, without the word around it (the *_local pipelines hear only this)."""
    c, h = (t0 + t1) / 2, max((t1 - t0) / 2, LOCAL_MIN / 2)
    return x16[max(0, int((c - h) * SR)): int((c + h) * SR)]


def extract_all(pipelines: list[str] | None = None, tokens_path=TOKENS, out_dir=FEATURES, timing_name="timing_gpu",
                ) -> None:
    ensure(out_dir)
    toks = pd.read_parquet(tokens_path)
    want = set(pipelines or TIERS)
    by_utt = toks.groupby("utt_id")
    N = len(toks)
    timing = defaultdict(float)
    audio_s = 0.0
    store: dict[str, dict] = defaultdict(dict)

    if "lpc_page" in want:
        store["lpc_page"]["X"] = np.full((N, 3, 3), np.nan, dtype=np.float32)
    if "burg" in want:
        C = len(fm.CEILINGS)
        store["burg"].update(mid=np.full((N, C, 4), np.nan, np.float32), fit=np.full((N, C, 4, 3), np.nan,
                                                                                         np.float32),
                             err=np.full((N, C), np.inf, np.float32))
    large = base = post = None
    probe = None
    if want & {"sparc_ema", "wavlm_large"}:
        large = LargePass()
        store["sparc_ema"]["X"] = np.full((N, 3, 12), np.nan, np.float32)
        for l in LARGE_LAYERS:
            store["wavlm_large"][f"L{l}"] = np.full((N, 1024), np.nan, np.float16)
    if want & {"wavlm_base", "ema_distilled"}:
        base = BasePass()
        for l in BASE_LAYERS:
            store["wavlm_base"][f"L{l}"] = np.full((N, 768), np.nan, np.float16)
        if PROBE.exists():
            pz = np.load(PROBE)
            probe = (pz["W"], pz["b"], int(pz["layer"]))
            store["ema_distilled"]["X"] = np.full((N, 3, 12), np.nan, np.float32)
    lbase = llarge = None
    if "wavlm_base_local" in want:
        lbase = base or BasePass()
        for l in BASE_LAYERS:
            store["wavlm_base_local"][f"L{l}"] = np.full((N, 768), np.nan, np.float16)
    if "wavlm_large_local" in want:
        llarge = large or LargePass()
        for l in LARGE_LAYERS:
            store["wavlm_large_local"][f"L{l}"] = np.full((N, 1024), np.nan, np.float16)
    if "posteriors" in want:
        post = nn_.Posteriors()
        store["posteriors"]["X"] = np.full((N, len(nn_.VOWEL_TOKENS)), np.nan, np.float32)

    for utt, grp in tqdm(by_utt, total=by_utt.ngroups, desc="extract"):
        x, sr = load(grp.path.iloc[0])
        audio_s += len(x) / sr
        x16 = to16(x, sr)
        idx = grp.index.to_numpy()
        spans = grp[["t0", "t1"]].to_numpy()

        if "lpc_page" in store:
            t = time.perf_counter()
            u = lpc.Utterance(x, sr)
            for i, (t0, t1) in zip(idx, spans):
                tk = u.token(t0, t1)
                if tk:
                    X = store["lpc_page"]["X"]
                    X[i, 1] = tk.F
                    if tk.st:
                        X[i, 0, :2] = tk.st
                    if tk.en:
                        X[i, 2, :2] = tk.en
            timing["lpc_page"] += time.perf_counter() - t
        if "burg" in store:
            t = time.perf_counter()
            snd = parselmouth.Sound(x.astype(np.float64), sampling_frequency=sr)
            for i, (t0, t1) in zip(idx, spans):
                tr = fm.track_token(snd, t0, t1)
                store["burg"]["mid"][i], store["burg"]["fit"][i], store["burg"]["err"][i] = tr.mid, tr.fit, tr.err
            timing["burg"] += time.perf_counter() - t
        if large is not None:
            t = time.perf_counter()
            ema, layers = large(x16)
            timing["wavlm_large+sparc"] += time.perf_counter() - t
            for i, (t0, t1) in zip(idx, spans):
                store["sparc_ema"]["X"][i] = _pos3(ema, t0, t1)
                for l, fr in layers.items():
                    store["wavlm_large"][f"L{l}"][i] = _pos3(fr, t0, t1)[1]
        if base is not None:
            t = time.perf_counter()
            hb = base(x16)
            timing["wavlm_base"] += time.perf_counter() - t
            sm = lowpass(hb[probe[2]].astype(np.float64)) if probe else None
            for i, (t0, t1) in zip(idx, spans):
                for l in BASE_LAYERS:
                    store["wavlm_base"][f"L{l}"][i] = _pos3(hb[l], t0, t1)[1]
                if probe:
                    store["ema_distilled"]["X"][i] = _pos3(sm, t0, t1) @ probe[0].T + probe[1]
        for pas, key, layers in ((lbase, "wavlm_base_local", BASE_LAYERS), (llarge, "wavlm_large_local", LARGE_LAYERS)):
            if pas is None:
                continue
            t = time.perf_counter()
            for i, (t0, t1) in zip(idx, spans):
                seg = _local(x16, t0, t1)
                hs = pas.layers(seg) if key == "wavlm_large_local" else pas(seg)
                for l in layers:
                    store[key][f"L{l}"][i] = hs[l].mean(0)
            timing[key] += time.perf_counter() - t
        if post is not None:
            t = time.perf_counter()
            lp = post(x16)
            timing["posteriors"] += time.perf_counter() - t
            for i, (t0, t1) in zip(idx, spans):
                store["posteriors"]["X"][i] = post.token_vector(lp, t0, t1)

    for name, arrs in store.items():
        np.savez_compressed(out_dir / f"{name}.npz", token_id=toks.token_id.to_numpy(), **arrs)
    n_params = {"wavlm_large+sparc": getattr(large, "n_params", None), "wavlm_base": getattr(base, "n_params", None),
                "wavlm_base_local": getattr(lbase, "n_params", None), "wavlm_large_local": getattr(llarge, "n_params", None),
                "posteriors": getattr(post, "n_params", None)}
    tpath = RESULTS / f"{timing_name}.json"
    prev = json.loads(tpath.read_text()) if tpath.exists() else {}
    prev.update({k: {"seconds_per_audio_second": v / audio_s, "params": n_params.get(k)} for k, v in timing.items()})
    tpath.write_text(json.dumps(prev, indent=1))
    print(json.dumps(prev, indent=1))
