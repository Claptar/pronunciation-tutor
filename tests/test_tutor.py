"""The tutor's calibration and grading. Alignment is stubbed out, so no models or corpora are needed: a synthetic
speaker (KlattGrid-style vowels with known formants) reads a "passage" of every RP vowel, then says practice words."""

from __future__ import annotations

import io
import json

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from pm import synth
from pm.reference import RP_MONO
from pm.tutor import core, server

PHONE = {"iː": "iː", "ɪ": "ɪ", "e": "ɛ", "æ": "a", "ʌ": "ʌ", "ɑː": "ɑː", "ɒ": "ɒ", "ɔː": "ɔː", "ʊ": "ʊ", "uː": "uː",
         "ɜː": "ɜː"}
STEP = 0.75  # synth.make: 0.15 s silence, 0.45 s vowel, 0.15 s silence
# One calibration take: 39 vowels in about the proportions of the passage's stressed monophthongs (a z-score from
# all 11 vowels equally often would sit elsewhere than the natives', whose passage has many ɪ and e and few ʊ).
MIX = {"iː": 4, "ɪ": 8, "e": 7, "æ": 4, "ʌ": 3, "ɑː": 1, "ɒ": 4, "ɔː": 4, "ʊ": 1, "uː": 2, "ɜː": 1}
SEQ = [v for v, n in MIX.items() for _ in range(n)]
np.random.default_rng(0).shuffle(SEQ)


def _row(v, i=0, word="w"):
    return dict(phone=PHONE[v], stress=1, word=word, t0=STEP * i + 0.17, t1=STEP * i + 0.58, conf=-0.1)


class Stub(core.Analyzer):
    """Each calibration take is SEQ in a row; each practice take is one vowel in the target word."""

    def __init__(self):
        super().__init__(aligner=object())
        self.word_vowel = None

    def _align(self, x, sr, text):
        if text in {p["text"] for p in self.passage.values()}:
            return [_row(v, i, f"w{i}") for i, v in enumerate(SEQ)]
        word = next(w["word"] for w in self.words.values() if w["text"] == text)
        return [_row(self.word_vowel, 0, word)]


def _passage_take(k, f0, seed):
    return np.concatenate([synth.make(v, k=k, f0=f0, seed=seed + i).x for i, v in enumerate(SEQ)])


@pytest.fixture(scope="module")
def calibrated():
    an = Stub()
    items = list(an.passage)[:4]
    takes = [(_passage_take(1.15, 190 + 10 * j, 100 * j), 48000, it) for j, it in enumerate(items)]
    return an, an.calibrate(takes)


def test_profile_round_trip_and_rejects_bad_input():
    p = core.Profile(3, np.array([6.2, 7.3, 7.9]), np.array([0.25, 0.3, 0.1]), 120)
    q = core.Profile.from_json(json.loads(json.dumps(p.to_json())))
    assert q.ceiling == 3 and np.allclose(q.mu, p.mu) and np.allclose(q.sd, p.sd)
    good = p.to_json()
    for bad in (None, {}, {"version": 1}, {**good, "ceiling": 99}, {**good, "ceiling": "2"},
                {**good, "sd": [1, 0, 1]}, {**good, "mu": "x"}, {**good, "mu": [1, 2]}):
        with pytest.raises(ValueError):
            core.Profile.from_json(bad)


def test_chart_is_z_of_log_f2_and_log_f1():
    p = core.Profile(0, np.array([6.0, 7.0, 8.0]), np.array([0.5, 0.25, 1.0]), 1)
    assert np.allclose(p.chart(np.array([[6.5, 7.5, 8.0]])), [[2.0, 1.0]])


def test_targets_file_matches_inventory():
    T = core.Targets.load()
    assert T.vowels == RP_MONO and np.isfinite(T.mu).all()
    i, a = T.mu[RP_MONO.index("iː")], T.mu[RP_MONO.index("ɑː")]
    assert i[0] > a[0] and i[1] < a[1]  # iː is front and close, ɑː back and open
    assert 0.2 < T.sep() < 2


def test_prompts_pair_every_practice_word():
    p = core.prompts()
    words = {w["item"]: w for w in p["words"]}
    assert len(p["passage"]) == core.PASSAGE_SENTENCES
    for w in words.values():
        assert w["vowel"] in RP_MONO and w["partner"] in words
        assert words[w["partner"]]["vowel"] != w["vowel"]
        assert core.norm_word(w["word"]) in core.norm_word(w["text"])


def test_wobble_shrinks_with_more_passage_tokens():
    T = core.Targets.load()
    rng = np.random.default_rng(0)
    prof = core.Profile(0, np.array([6.2, 7.3, 7.9]), np.array([0.25, 0.3, 0.1]), 0)
    L = lambda n: prof.mu + prof.sd * rng.standard_normal((n, 3))  # noqa: E731
    assert core.wobble(prof, L(400), T) < core.wobble(prof, L(25), T)


def test_calibration_needs_enough_vowels():
    an = Stub()
    with pytest.raises(core.TakeError):
        an.calibrate([(_passage_take(1.0, 120, 0), 48000, "en_s01")])  # 39 vowels < MIN_TOKENS


def test_calibration_places_the_synthetic_speaker(calibrated):
    an, cal = calibrated
    assert cal["profile"]["n"] == 4 * len(SEQ) and cal["sentences"] == 4
    means = {m["k"]: (m["x"], m["y"]) for m in cal["means"]}
    assert means["iː"][0] > means["ɔː"][0]  # front of back
    assert means["iː"][1] < means["æ"][1]  # close above open


# Pairs whose synthetic vowels sit clearly apart. Synthetic ɪ, ʌ, ɑː and ɒ use the page's published hVd values,
# which sit near the native boundary (ɑː even has a lower F1 than ʌ there), so they make no fair pass/fail test.
@pytest.mark.parametrize("item,said,own", [("en_sheep", "iː", True), ("en_ship", "iː", False), ("en_bed", "e", True),
                                           ("en_bad", "e", False), ("en_bad", "æ", True), ("en_short", "ɔː", True),
                                           ("en_shot", "ɔː", False), ("en_work", "ɜː", True)])
def test_minimal_pair_grade(calibrated, item, said, own):
    an, cal = calibrated
    an.word_vowel = said
    x = synth.make(said, k=1.15, f0=205, seed=999).x
    r = an.analyze(x, 48000, item, cal["profile"])
    assert (r["p_own"] > 0.5) == own
    assert r["duration_ms"] == 410 and len(r["path"]) == 3 and not r["warnings"]


def test_server_routes(calibrated):
    an, cal = calibrated
    server._an = an
    c = TestClient(server.app)
    s = c.get("/api/setup").json()
    assert len(s["words"]) == 23 and len(s["targets"]["vowels"]) == 11
    assert "Where does your vowel land?" in c.get("/").text
    buf = io.BytesIO()
    sf.write(buf, synth.make("iː", k=1.15, f0=205, seed=5).x, 48000, format="WAV", subtype="PCM_16")
    an.word_vowel = "iː"
    ok = c.post("/api/analyze", files={"file": ("t.wav", buf.getvalue(), "audio/wav")},
                data={"item": "en_sheep", "profile": json.dumps(cal["profile"])})
    assert ok.status_code == 200 and ok.json()["verdict"] == "own"
    bad = c.post("/api/analyze", files={"file": ("t.wav", buf.getvalue(), "audio/wav")},
                 data={"item": "en_sheep", "profile": '{"version": 1}'})
    assert bad.status_code == 422 and "Calibrate again" in bad.json()["detail"]
    junk = c.post("/api/analyze", files={"file": ("t.wav", b"not audio", "audio/wav")},
                  data={"item": "en_sheep", "profile": json.dumps(cal["profile"])})
    assert junk.status_code == 415
    unknown = c.post("/api/calibrate", files={"files": ("a.wav", buf.getvalue(), "audio/wav")},
                     data={"items": ["nope"]})
    assert unknown.status_code == 422
    server._an = None
