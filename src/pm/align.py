"""Find the stressed vowels in read speech: espeak-ng phonemisation plus CTC forced alignment.

Transcripts are phonemised word by word with espeak-ng (en-gb for VCTK, ru for Common Voice), keeping stress marks.
The phone string is aligned to the audio with a multilingual phoneme CTC model whose vocabulary is espeak IPA
(facebook/wav2vec2-xlsr-53-espeak-cv-ft; the scoring pipeline uses a different checkpoint, lv-60). A phone's interval
runs from its first frame to the next phone's first frame, cut short where the audio falls silent, at 20 ms
resolution. That is coarse but enough to measure a vowel's middle; it is a known limit compared with MFA.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd

from .reference import RP_MONO

ALIGN_MODEL = "facebook/wav2vec2-xlsr-53-espeak-cv-ft"
FRAME = 0.02
SR = 16000

# espeak-ng phones of stressed vowels -> the harness's vowel labels.
EN_MAP = {"iː": "iː", "ɪ": "ɪ", "ɛ": "e", "e": "e", "a": "æ", "æ": "æ", "ʌ": "ʌ", "ɑː": "ɑː", "ɑːɹ": "ɑː",
          "ɒ": "ɒ", "ɔː": "ɔː", "ɔːɹ": "ɔː", "ʊ": "ʊ", "uː": "uː", "ɜː": "ɜː", "ɜ": "ɜː"}
# espeak-ng ru writes stressed а as ɑ, stressed и after ш/ж/ц as ɪ, ы as y or ɨ, and fronted у after soft consonants
# as u" (a token the phoneme model's vocabulary also has).
RU_MAP = {"i": "и", "ɪ": "и", "ɨ": "ы", "y": "ы", "ɛ": "э", "e": "э", "a": "а", "ɑ": "а", "æ": "а", "o": "о",
          "u": "у", 'u"': "у", "ʉ": "у"}
assert set(EN_MAP.values()) <= set(RP_MONO)

# en-gb-x-rp keeps RP's BATH-TRAP split (ask, dance with ɑː); plain en-gb gives them the northern short a.
ESPEAK_LANG = {"en": "en-gb-x-rp", "ru": "ru"}


@lru_cache(maxsize=None)
def _backend(lang: str):
    import espeakng_loader
    from phonemizer.backend import EspeakBackend
    from phonemizer.backend.espeak.wrapper import EspeakWrapper

    EspeakWrapper.set_library(espeakng_loader.get_library_path())
    if hasattr(EspeakWrapper, "set_data_path"):
        EspeakWrapper.set_data_path(espeakng_loader.get_data_path())
    return EspeakBackend(ESPEAK_LANG[lang], with_stress=True, preserve_punctuation=False,
                         language_switch="remove-flags")


def load_vocab(model: str) -> dict[str, int]:
    """The CTC vocabulary (espeak IPA phones -> ids), read from vocab.json without the phonemizer tokenizer."""
    import json

    from huggingface_hub import hf_hub_download

    v = json.loads(open(hf_hub_download(model, "vocab.json"), encoding="utf-8").read())
    if v and all(isinstance(x, dict) for x in v.values()):
        v = next(iter(v.values()))
    return v


def words_of(text: str, lang: str) -> list[str]:
    pat = r"[a-zA-Z']+" if lang == "en" else r"[а-яА-ЯёЁ\-]+"
    return [w.strip("'-") for w in re.findall(pat, text) if w.strip("'-")]


@dataclass
class Phone:
    phone: str  # espeak phone without stress marks
    stress: int  # 1 primary, 2 secondary, 0 none
    word: str
    word_idx: int


def phonemize(words: list[str], lang: str) -> list[Phone]:
    from phonemizer.separator import Separator

    if not words:
        return []
    be = _backend(lang)
    # Whole sentence first, so espeak sees context (Russian proclitics such as в, к and unstressed и, а); fall back
    # to word by word when espeak merges words and the counts no longer match.
    sent = be.phonemize([" ".join(words)], separator=Separator(phone=" ", word=" | ", syllable=""), strip=True)[0]
    out = [p.strip() for p in sent.split("|")]
    if len(out) != len(words):
        out = be.phonemize(words, separator=Separator(phone=" ", word="", syllable=""), strip=True)
    phones = []
    for wi, (w, ph) in enumerate(zip(words, out)):
        for p in ph.split():
            stress = 1 if "ˈ" in p else 2 if "ˌ" in p else 0
            p = p.replace("ˈ", "").replace("ˌ", "").strip()
            if p:
                phones.append(Phone(p, stress, w, wi))
    return phones


class Aligner:
    def __init__(self, model: str = ALIGN_MODEL, device: str | None = None):
        import torch
        from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.fe = Wav2Vec2FeatureExtractor.from_pretrained(model)
        self.model = Wav2Vec2ForCTC.from_pretrained(model).to(self.device).eval()
        if self.device == "cuda":
            self.model.half()
        vocab = self.model.config.vocab_size
        self.vocab = {t: i for t, i in load_vocab(model).items() if i < vocab}
        self.blank = self.model.config.pad_token_id
        self._by_len = sorted(self.vocab, key=len, reverse=True)

    def log_probs(self, x16: np.ndarray) -> np.ndarray:
        torch = self.torch
        inp = self.fe(x16, sampling_rate=SR, return_tensors="pt").input_values.to(self.device)
        if self.device == "cuda":
            inp = inp.half()
        with torch.no_grad():
            logits = self.model(inp).logits[0].float()
        return torch.log_softmax(logits, -1).cpu().numpy()

    def tokens_for(self, phone: str) -> list[int]:
        if phone in self.vocab:
            return [self.vocab[phone]]
        out, i = [], 0
        while i < len(phone):
            m = next((t for t in self._by_len if t and phone.startswith(t, i) and t not in ("<pad>", "<s>",
                                                                                         "</s>", "<unk>")), None)
            if m is None:
                i += 1
                continue
            out.append(self.vocab[m])
            i += len(m)
        return out


def ctc_viterbi(lp: np.ndarray, tokens: list[int], blank: int) -> np.ndarray | None:
    """Best CTC path for `tokens`; returns the token index (0..L-1) owning each frame, or -1 for blank."""
    T, L = len(lp), len(tokens)
    S = 2 * L + 1
    if L == 0 or T < L:
        return None
    lab = np.full(S, blank)
    lab[1::2] = tokens
    skip = np.zeros(S, dtype=bool)
    skip[3::2] = np.array(tokens[1:]) != np.array(tokens[:-1])
    NEG = -1e30
    a = np.full(S, NEG)
    a[0] = lp[0, blank]
    a[1] = lp[0, tokens[0]]
    back = np.zeros((T, S), dtype=np.int8)
    for t in range(1, T):
        stay = a
        step = np.concatenate([[NEG], a[:-1]])
        jump = np.where(skip, np.concatenate([[NEG, NEG], a[:-2]]), NEG)
        best = np.maximum(stay, np.maximum(step, jump))
        back[t] = np.where(best == stay, 0, np.where(best == step, 1, 2))
        a = best + lp[t, lab]
    s = S - 1 if a[S - 1] >= a[S - 2] else S - 2
    if a[s] <= NEG / 2:
        return None
    path = np.empty(T, dtype=int)
    for t in range(T - 1, -1, -1):
        path[t] = s
        s -= int(back[t, s])
    return np.where(path % 2 == 1, path // 2, -1)


def _frame_energy(x16: np.ndarray, T: int) -> np.ndarray:
    hop = int(FRAME * SR)
    e = np.array([np.sqrt(np.mean(x16[t * hop:t * hop + 400] ** 2) + 1e-12) for t in range(T)])
    return e


def align_utterance(al: Aligner, x16: np.ndarray, text: str, lang: str) -> list[dict]:
    phones = phonemize(words_of(text, lang), lang)
    toks, owner = [], []
    for pi, ph in enumerate(phones):
        for t in al.tokens_for(ph.phone):
            toks.append(t)
            owner.append(pi)
    if not toks:
        return []
    lp = al.log_probs(x16)
    path = ctc_viterbi(lp, toks, al.blank)
    if path is None:
        return []
    T = len(lp)
    energy = _frame_energy(x16, T)
    loud = energy > 0.1 * energy.max()
    first = {}
    last = {}
    for t, j in enumerate(path):
        if j >= 0:
            first.setdefault(j, t)
            last[j] = t
    starts = [first.get(j) for j in range(len(toks))]
    rows = []
    for pi, ph in enumerate(phones):
        js = [j for j, o in enumerate(owner) if o == pi and starts[j] is not None]
        if not js:
            continue
        t0 = starts[js[0]]
        nxt = next((starts[j] for j in range(js[-1] + 1, len(toks)) if starts[j] is not None), T)
        t1 = last[js[-1]] + 1
        while t1 < nxt and loud[t1]:
            t1 += 1
        conf = float(np.mean([lp[t, toks[j]] for j in js for t in range(first[j], last[j] + 1)]))
        prev_phone = phones[pi - 1].phone if pi > 0 else ""
        next_phone = phones[pi + 1].phone if pi + 1 < len(phones) else ""
        rows.append(dict(phone=ph.phone, stress=ph.stress, word=ph.word, word_idx=ph.word_idx,
                         t0=t0 * FRAME, t1=t1 * FRAME, conf=conf, prev_phone=prev_phone, next_phone=next_phone))
    spans = {}
    for r in rows:
        a, b = spans.get(r["word_idx"], (r["t0"], r["t1"]))
        spans[r["word_idx"]] = (min(a, r["t0"]), max(b, r["t1"]))
    for r in rows:
        r["word_t0"], r["word_t1"] = spans[r["word_idx"]]
    return rows


def vowel_label(phone: str, stress: int, lang: str) -> str | None:
    if stress != 1:
        return None
    return (EN_MAP if lang == "en" else RU_MAP).get(phone)


def align_manifest(man: pd.DataFrame, al: Aligner | None = None, min_dur: float = 0.04) -> pd.DataFrame:
    """Align every utterance; return one row per stressed monophthong token."""
    import librosa
    import soundfile as sf
    from tqdm import tqdm

    al = al or Aligner()
    out = []
    for r in tqdm(man.itertuples(), total=len(man), desc="align"):
        x, sr = sf.read(r.path, dtype="float32", always_2d=False)
        if x.ndim > 1:
            x = x.mean(1)
        x16 = librosa.resample(x, orig_sr=sr, target_sr=SR) if sr != SR else x
        for ph in align_utterance(al, x16, r.text, r.lang):
            v = vowel_label(ph["phone"], ph["stress"], r.lang)
            if v is None or ph["t1"] - ph["t0"] < min_dur:
                continue
            extra = {k: getattr(r, k) for k in ("session", "target", "item", "rep") if hasattr(r, k)}
            out.append(dict(utt_id=r.utt_id, corpus=r.corpus, lang=r.lang, speaker=r.speaker, gender=r.gender,
                            path=r.path, vowel=v, prev_soft=ph["prev_phone"].endswith("ʲ") or
                            ph["prev_phone"] in ("j", "tɕ", "ɕ", "ʑ"), **ph, **extra))
    df = pd.DataFrame(out)
    df.insert(0, "token_id", np.arange(len(df)))
    return df
