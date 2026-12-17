"""Turn stored features into comparable "spaces": a full vector per token, an optional 2-D display (what the
learner would see on a chart), and the normalisations each space supports.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .features import formants as fm
from .paths import FEATURES
from .pipeline import EMA_NAMES, TIERS


@dataclass
class Space:
    name: str
    tier: int
    X: np.ndarray  # (N, d) the vowel's middle
    kind: str  # "formant" | "ema" | "embedding" | "posterior"
    disp_fn: object = None  # f(X normalised) -> (N, 2) chart coordinates, or None -> LDA-2D fitted on natives
    F_hz: np.ndarray | None = None  # formant spaces: F1..F4 in Hz (for deltaF)
    X20: np.ndarray | None = None
    X80: np.ndarray | None = None
    cost_key: str = ""
    notes: str = ""
    step1_modes: tuple[str, ...] = ("none", "z")
    meta: dict = field(default_factory=dict)


def _formant_space(name, F, F20=None, F80=None, tier=0, cost="", notes="") -> Space:
    """Formants are used as log Hz; display = (log F2, log F1)."""
    F = np.asarray(F, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        L = np.log(F)
    d = F.shape[1]
    X = L[:, : min(d, 3)]  # F1-F3 for the full space (F4 is too often missing in running speech)
    Fh = np.full((len(F), 4), np.nan)
    Fh[:, :d] = F
    return Space(name, tier, X, "formant", disp_fn=lambda Xn: Xn[:, [1, 0]], F_hz=Fh,
                 X20=None if F20 is None else np.log(F20[:, :2]), X80=None if F80 is None else np.log(F80[:, :2]),
                 cost_key=cost, notes=notes, step1_modes=("none", "nearey", "deltaF", "z"))


def _loader(dirs):
    """Features for a pipeline, concatenated across directories (natives first, then e.g. a learner)."""

    def get(name):
        zs = [np.load(d / f"{name}.npz") for d in dirs if (d / f"{name}.npz").exists()]
        if len(zs) != len(dirs):
            return None
        keys = [k for k in zs[0].files if k != "token_id"]
        return _Arrays({k: np.concatenate([z[k] for z in zs]) for k in keys})

    return get


class _Arrays(dict):
    @property
    def files(self):
        return list(self.keys())


def load_spaces(toks: pd.DataFrame, names: list[str] | None = None, dirs=None) -> list[Space]:
    """All spaces available on disk (optionally filtered by name prefix). `toks` must list the tokens of all
    `dirs` in the same order."""
    _load = _loader(dirs or [FEATURES])
    out: list[Space] = []
    z = _load("lpc_page")
    if z is not None:
        X = z["X"]
        out.append(_formant_space("lpc_page", X[:, 1], X[:, 0], X[:, 2], 0, "lpc_page",
                                  "the page's current analysis (ported exactly)"))
    z = _load("burg")
    if z is not None:
        mid, fit, err = z["mid"], z["fit"], z["err"]
        n = np.arange(len(mid))
        spk = toks.speaker.to_numpy()
        for vname, ci, note in (
            ("burg_5500", np.full(len(mid), fm.fixed(5500)), "Praat Burg, fixed 5500 Hz ceiling"),
            ("burg_fasttrack", fm.choose_per_token(err), "Praat Burg, ceiling chosen per token (Fast Track)"),
            ("burg_fasttrack_spk", fm.choose_per_speaker(err, spk), "Praat Burg, ceiling chosen per speaker"),
        ):
            out.append(_formant_space(vname, mid[n, ci], fit[n, ci, :, 0], fit[n, ci, :, 2], 0, "burg", note))
    z = _load("sparc_ema")
    if z is not None:
        X = z["X"].astype(float)
        out.append(_ema_space("sparc_ema", X, 2, "wavlm_large+sparc", "SPARC: WavLM-Large L9 -> 12 EMA channels; "
                              "chart = tongue body position"))
        out.append(Space("sparc_ema_lda", 2, X[:, 1], "ema", cost_key="wavlm_large+sparc",
                         notes="SPARC EMA, all 12 channels; chart = LDA (learned)"))
    z = _load("ema_distilled")
    if z is not None:
        X = z["X"].astype(float)
        out.append(_ema_space("ema_distilled", X, 1, "wavlm_base",
                              "WavLM Base+ -> linear probe imitating SPARC (trained on other speakers); "
                              "chart = tongue body position"))
        out.append(Space("ema_distilled_lda", 1, X[:, 1], "ema", cost_key="wavlm_base",
                         notes="distilled EMA, all 12 channels; chart = LDA (learned)"))
    z = _load("wavlm_large")
    if z is not None:
        for k in z.files:
            if k.startswith("L"):
                out.append(Space(f"wavlm_large_{k}", 2, z[k].astype(float), "embedding", cost_key="wavlm_large+sparc",
                                 notes=f"WavLM-Large layer {k[1:]}, LDA display"))
    z = _load("wavlm_base")
    if z is not None:
        for k in z.files:
            if k.startswith("L"):
                out.append(Space(f"wavlm_base_{k}", 1, z[k].astype(float), "embedding", cost_key="wavlm_base",
                                 notes=f"WavLM Base+ layer {k[1:]}, LDA display"))
    for key, tier, cost, label in (("wavlm_base_local", 1, "wavlm_base_local", "WavLM Base+"),
                                   ("wavlm_large_local", 2, "wavlm_large_local", "WavLM-Large")):
        z = _load(key)
        if z is not None:
            for k in z.files:
                if k.startswith("L"):
                    out.append(Space(f"{key}_{k}", tier, z[k].astype(float), "embedding", cost_key=cost,
                                     notes=f"{label} layer {k[1:]} on the vowel's audio alone (no word context), "
                                           "LDA display"))
    z = _load("posteriors")
    if z is not None:
        out.append(Space("posteriors", 2, z["X"].astype(float), "posterior", cost_key="posteriors",
                         notes="wav2vec2-lv-60-espeak vowel log-posteriors, LDA display"))
    if names:
        out = [s for s in out if any(s.name.startswith(n) for n in names)]
    return out


def _ema_space(name, X3, tier, cost, notes) -> Space:
    """Display: tongue body position, the mean of the tongue-dorsum and tongue-body sensors (x forward, y up)."""
    ix = {n: i for i, n in enumerate(EMA_NAMES)}

    def disp(Xn):
        return np.stack([(Xn[:, ix["TDX"]] + Xn[:, ix["TBX"]]) / 2, (Xn[:, ix["TDY"]] + Xn[:, ix["TBY"]]) / 2], 1)

    return Space(name, tier, X3[:, 1], "ema", disp_fn=disp, X20=X3[:, 0], X80=X3[:, 2], cost_key=cost,
                 notes=notes)


__all__ = ["Space", "load_spaces", "TIERS"]
