"""Neural feature extractors: self-supervised layer features, phoneme posteriors and SPARC articulatory traces.

All of them run on whole utterances at 16 kHz and give 50 Hz frames; `pool` turns frames into per-token vectors at
20/50/80% of the vowel (the 50% value is the median over the 35-65% frames).
"""

from __future__ import annotations

import numpy as np

SR = 16000
HOP = 0.02

POSITIONS = (0.2, 0.5, 0.8)

# Vowel-ish tokens of the espeak phoneme vocabulary used as the posterior feature vector.
VOWEL_TOKENS = ["iː", "i", "ɪ", "e", "ɛ", "a", "æ", "ʌ", "ɑː", "ɑ", "ɒ", "ɔː", "ɔ", "o", "ʊ", "uː", "u", "ɜː", "ɜ",
                "ə", "ɐ", "ɨ", "ʉ", "y", "ø", "œ", "eɪ", "aɪ", "ɔɪ", "əʊ", "oʊ", "aʊ", "iə", "eə", "ʊə", "ɑːɹ",
                "ɔːɹ", "ɚ", "ᵻ", "ɵ", 'u"']
EN_CLASSES = {"iː": ["iː"], "ɪ": ["ɪ"], "e": ["ɛ", "e"], "æ": ["a", "æ"], "ʌ": ["ʌ"], "ɑː": ["ɑː", "ɑːɹ"],
              "ɒ": ["ɒ"], "ɔː": ["ɔː", "ɔːɹ"], "ʊ": ["ʊ"], "uː": ["uː"], "ɜː": ["ɜː", "ɜ", "ɚ"]}
RU_CLASSES = {"и": ["i"], "ы": ["ɨ", "y"], "э": ["ɛ", "e"], "а": ["a", "ɑ", "æ"], "о": ["o"],
              "у": ["u", "ʉ", 'u"']}


def frame_index(n_frames: int, t0: float, t1: float, pos: float, halfwidth: float = 0.15) -> np.ndarray:
    """Frames whose centres lie within +-halfwidth of position `pos` of [t0, t1] (at least the nearest one)."""
    centres = (np.arange(n_frames) + 0.5) * HOP
    d = t1 - t0
    lo, hi = t0 + (pos - halfwidth) * d, t0 + (pos + halfwidth) * d
    idx = np.where((centres >= lo) & (centres <= hi))[0]
    if len(idx) == 0:
        idx = np.array([int(np.clip(np.argmin(np.abs(centres - (t0 + pos * d))), 0, n_frames - 1))])
    return idx


def pool(frames: np.ndarray, t0: float, t1: float, how: str = "median") -> np.ndarray:
    """frames: (T, D) -> (3, D) at 20/50/80%."""
    out = []
    for p in POSITIONS:
        idx = frame_index(len(frames), t0, t1, p, 0.15 if p == 0.5 else 0.1)
        sel = frames[idx]
        out.append(np.median(sel, 0) if how == "median" else sel.mean(0))
    return np.stack(out)


class SSL:
    """Hidden states of a self-supervised model (WavLM Base+ or Large) at chosen layers."""

    def __init__(self, name: str, layers: tuple[int, ...], device: str | None = None):
        import torch
        from transformers import AutoFeatureExtractor, AutoModel

        self.torch = torch
        self.name, self.layers = name, layers
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.fe = AutoFeatureExtractor.from_pretrained(name)
        self.model = AutoModel.from_pretrained(name).to(self.device).eval()
        self.n_params = sum(p.numel() for p in self.model.parameters())

    def __call__(self, x16: np.ndarray) -> np.ndarray:
        """-> (len(layers), T, D) float32"""
        torch = self.torch
        inp = self.fe(x16, sampling_rate=SR, return_tensors="pt").input_values.to(self.device)
        with torch.no_grad(), torch.autocast(self.device, enabled=self.device == "cuda"):
            hs = self.model(inp, output_hidden_states=True).hidden_states
        return np.stack([hs[l][0].float().cpu().numpy() for l in self.layers])


class Posteriors:
    """Frame log-posteriors of a multilingual espeak phoneme CTC model, max-pooled over each vowel."""

    def __init__(self, name: str = "facebook/wav2vec2-lv-60-espeak-cv-ft", device: str | None = None):
        import torch
        from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC

        from ..align import load_vocab

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.fe = Wav2Vec2FeatureExtractor.from_pretrained(name)
        self.model = Wav2Vec2ForCTC.from_pretrained(name).to(self.device).eval()
        if self.device == "cuda":
            self.model.half()
        vocab = load_vocab(name)
        self.cols = [vocab[t] for t in VOWEL_TOKENS]
        self.vocab = vocab
        self.n_params = sum(p.numel() for p in self.model.parameters())

    def __call__(self, x16: np.ndarray) -> np.ndarray:
        """-> (T, V) log-posteriors over the full vocabulary."""
        torch = self.torch
        inp = self.fe(x16, sampling_rate=SR, return_tensors="pt").input_values.to(self.device)
        if self.device == "cuda":
            inp = inp.half()
        with torch.no_grad():
            lg = self.model(inp).logits[0].float()
        return torch.log_softmax(lg, -1).cpu().numpy()

    def token_vector(self, lp: np.ndarray, t0: float, t1: float) -> np.ndarray:
        """Max log-posterior of each vowel token within the vowel (frames overlapping [t0, t1])."""
        a = max(0, int(np.floor(t0 / HOP)))
        b = min(len(lp), max(a + 1, int(np.ceil(t1 / HOP))))
        return lp[a:b][:, self.cols].max(0)

    @staticmethod
    def class_scores(vec: np.ndarray, classes: dict[str, list[str]]) -> dict[str, float]:
        idx = {t: i for i, t in enumerate(VOWEL_TOKENS)}
        return {k: float(max(vec[idx[t]] for t in ts if t in idx)) for k, ts in classes.items()}


class Sparc:
    """SPARC articulatory analysis (Cho et al. 2024): 12-d EMA at 50 Hz plus pitch and loudness."""

    def __init__(self, device: str | None = None):
        import torch
        from sparc import load_model

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.coder = load_model("en", device=self.device)

    def __call__(self, x16: np.ndarray) -> dict:
        return self.coder.encode(x16)
