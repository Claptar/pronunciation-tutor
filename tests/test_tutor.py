"""The tutor's calibration and grading. Alignment is stubbed out, so no models or corpora are needed: a synthetic
speaker (KlattGrid-style vowels with known formants) reads a "passage" of every RP vowel and Russian takes of every
Russian vowel, then says practice words."""

from __future__ import annotations

import io
import json

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from pm import synth
from pm.reference import RP_MONO
from pm.tutor import bridge as br
from pm.tutor import core, server

PHONE = {"iː": "iː", "ɪ": "ɪ", "e": "ɛ", "æ": "a", "ʌ": "ʌ", "ɑː": "ɑː", "ɒ": "ɒ", "ɔː": "ɔː", "ʊ": "ʊ", "uː": "uː",
         "ɜː": "ɜː"}
STEP = 0.75  # synth.make: 0.15 s silence, 0.45 s vowel, 0.15 s silence
# One calibration take: 39 vowels in about the proportions of the passage's stressed monophthongs (a z-score from
# all 11 vowels equally often would sit elsewhere than the natives', whose passage has many ɪ and e and few ʊ).
MIX = {"iː": 4, "ɪ": 8, "e": 7, "æ": 4, "ʌ": 3, "ɑː": 1, "ɒ": 4, "ɔː": 4, "ʊ": 1, "uː": 2, "ɜː": 1}
SEQ = [v for v, n in MIX.items() for _ in range(n)]
np.random.default_rng(0).shuffle(SEQ)


RU_PHONE = {"и": "i", "ы": "y", "э": "ɛ", "а": "a", "о": "o", "у": "u"}
# One Russian take: every vowel after a hard consonant, then an а after a soft one, which calibration must drop
# (a soft consonant fronts э а о у).
RU_SEQ = [(v, "t") for v in br.RU_VOWELS] + [("а", "tʲ")]


def _row(v, i=0, word="w"):
    return dict(phone=PHONE[v], stress=1, word=word, t0=STEP * i + 0.17, t1=STEP * i + 0.58, conf=-0.1)


def _ru_row(v, prev, i):
    return dict(phone=RU_PHONE[v], stress=1, word=f"с{i}", t0=STEP * i + 0.17, t1=STEP * i + 0.58, conf=-0.1,
                prev_phone=prev)


# The rest of "Say ___ again." around a practice take's vowel (0.17-0.58 s): six sounds of 30-110 ms.
CARRIER = [("s", "say", 0.0, 0.06), ("eɪ", "say", 0.06, 0.17), ("ə", "again", 0.58, 0.62), ("ɡ", "again", 0.62, 0.66),
           ("ɛ", "again", 0.66, 0.72), ("n", "again", 0.72, 0.75)]
CARRIER_REL = np.log(0.41) - np.log(np.mean([b - a for *_, a, b in CARRIER]))


class Stub(core.Analyzer):
    """Each English calibration take is SEQ in a row, each Russian one RU_SEQ; each practice take is one vowel in
    the target word, inside the carrier sentence."""

    def __init__(self):
        super().__init__(aligner=object())
        self.word_vowel = None

    def _align(self, x, sr, text, lang="en"):
        if text in {p["text"] for p in self.passage.values()}:
            return [_row(v, i, f"w{i}") for i, v in enumerate(SEQ)]
        if text in {p["text"] for p in self.ru.values()}:
            assert lang == "ru"
            return [_ru_row(v, prev, i) for i, (v, prev) in enumerate(RU_SEQ)]
        word = next(w["word"] for w in self.words.values() if w["text"] == text)
        rows = [dict(phone=ph, stress=0, word=w, t0=a, t1=b, conf=-0.1) for ph, w, a, b in CARRIER]
        return rows[:2] + [_row(self.word_vowel, 0, word)] + rows[2:]


def _passage_take(k, f0, seed):
    return np.concatenate([synth.make(v, k=k, f0=f0, seed=seed + i).x for i, v in enumerate(SEQ)])


def _ru_take(k, f0, seed):
    return np.concatenate([synth.make(v, k=k, f0=f0, seed=seed + i).x for i, (v, _) in enumerate(RU_SEQ)])


def _ru_takes(an, n=4):
    return [(_ru_take(1.15, 190 + 10 * j, 500 + 100 * j), 48000, it) for j, it in enumerate(list(an.ru)[:n])]


@pytest.fixture(scope="module")
def calibrated():
    """The same synthetic voice reading four English passage sentences and four Russian takes."""
    an = Stub()
    items = list(an.passage)[:4]
    takes = [(_passage_take(1.15, 190 + 10 * j, 100 * j), 48000, it) for j, it in enumerate(items)]
    return an, an.calibrate(takes + _ru_takes(an))


def test_profile_round_trip_and_rejects_bad_input():
    p = core.Profile(3, np.array([6.2, 7.3, 7.9]), np.array([0.25, 0.3, 0.1]), 120, 187.0)
    q = core.Profile.from_json(json.loads(json.dumps(p.to_json())))
    assert q.ceiling == 3 and np.allclose(q.mu, p.mu) and np.allclose(q.sd, p.sd) and q.f0 == 187.0
    assert core.Profile.from_json({**p.to_json(), "f0": 9000}).f0 is None  # implausible pitch: ignored
    old = {k: v for k, v in p.to_json().items() if k != "f0"}  # calibrations saved before pitch was measured
    assert core.Profile.from_json(old).voice_f0() == core.DEFAULT_F0[0]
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
    ru = [i["item"] for i in p["ru"]]
    assert len(ru) == len(set(ru)) == 2 * len(core.RU_LISTS) + 6 and not set(ru) & {i["item"] for i in p["passage"]}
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
    with pytest.raises(core.TakeError):
        an.calibrate(_ru_takes(an, n=3))  # 18 Russian vowels < MIN_RU_TOKENS


def test_calibration_places_the_synthetic_speaker(calibrated):
    an, cal = calibrated
    assert set(cal["profiles"]) == {"en", "ru"} and cal["takes"] == {"en": 4, "ru": 4}
    assert all(abs(p["f0"] - 205) < 30 for p in cal["profiles"].values())  # the takes are at 190-220 Hz
    assert cal["profiles"]["en"]["n"] == cal["tokens"]["en"] == 4 * len(SEQ)
    assert cal["tokens"]["ru"] == 4 * len(br.RU_VOWELS)  # the soft-context а is dropped
    assert cal["profiles"]["en"]["ceiling"] == cal["profiles"]["ru"]["ceiling"]  # one ceiling for the voice
    for g, vowels in cal["vowels"].items():
        p = core.Profile.from_json(cal["profiles"][g])
        xy = {m["k"]: p.chart(np.array([m["L"]]))[0] for m in cal["vowels"]["en"]}
        assert xy["iː"][0] > xy["ɔː"][0]  # front of back
        assert xy["iː"][1] < xy["æ"][1]  # close above open
    assert {m["k"] for m in cal["vowels"]["ru"]} == set(br.RU_VOWELS)
    assert all(m["n"] == 4 for m in cal["vowels"]["ru"])
    for k in ("shift_x", "shift_y", "spread_x", "spread_y"):
        c = cal["compare"][k]
        assert np.isfinite([c["est"], c["lo"], c["hi"]]).all() and c["lo"] <= c["hi"]
    assert 0 < cal["wobble"]["ru"] < 1 and 0 < cal["wobble"]["en"] < 1


def test_russian_alone_calibrates():
    an = Stub()
    cal = an.calibrate(_ru_takes(an))
    assert set(cal["profiles"]) == {"ru"} and cal["compare"] is None and cal["tokens"] == {"en": 0, "ru": 24}
    an.word_vowel = "iː"
    r = an.analyze(synth.make("iː", k=1.15, f0=205, seed=7).x, 48000, "en_sheep", cal["profiles"])
    assert set(r["frames"]) == {"ru"}


# Pairs whose synthetic vowels sit clearly apart. Synthetic ɪ, ʌ, ɑː and ɒ use the page's published hVd values,
# which sit near the native boundary (ɑː even has a lower F1 than ʌ there), so they make no fair pass/fail test.
@pytest.mark.parametrize("item,said,own", [("en_sheep", "iː", True), ("en_ship", "iː", False), ("en_bed", "e", True),
                                           ("en_bad", "e", False), ("en_bad", "æ", True), ("en_short", "ɔː", True),
                                           ("en_shot", "ɔː", False), ("en_work", "ɜː", True)])
def test_minimal_pair_grade(calibrated, item, said, own):
    an, cal = calibrated
    an.word_vowel = said
    x = synth.make(said, k=1.15, f0=205, seed=999).x
    r = an.analyze(x, 48000, item, cal["profiles"])
    assert set(r["frames"]) == {"en", "ru"}
    f = r["frames"]["en"]
    assert (f["p_own"] > 0.5) == own
    assert r["duration_ms"] == 410 and len(f["path"]) == 3 and not r["warnings"]
    assert f["decision"] == "F1-F3 and movement" and 0 <= f["chart_p_own"] <= 1
    assert len(f["heard"]) == 3 and f["heard"][0]["p"] >= f["heard"][1]["p"] >= f["heard"][2]["p"]
    assert r["rel_duration"] == pytest.approx(CARRIER_REL, abs=1e-9)


# ---------------------------------------------------------------------------------------------------------------
# The bridge from a learner's Russian to their English chart frame

RU_POP = {"и": [5.6, 7.7, 8.0], "ы": [5.8, 7.4, 7.9], "э": [6.2, 7.4, 7.9], "а": [6.6, 7.1, 7.9],
          "о": [6.3, 6.8, 7.9], "у": [5.8, 6.6, 7.8]}
EN_MU, EN_SD = np.array([6.2, 7.3, 7.9]), np.array([0.27, 0.27, 0.09])


def _bridge():
    en = [dict(gender=g, mu=EN_MU.tolist(), sd=EN_SD.tolist()) for g in "FFMM"]
    ru = [dict(gender=g, means=RU_POP, n=30) for g in "FFMM"]
    return dict(en_mu=EN_MU.tolist(), en_sd=EN_SD.tolist(), ru_pop=RU_POP, en_speakers=en, ru_speakers=ru)


def test_soft_context_and_gender_balance():
    assert br.is_soft("tʲ") and br.is_soft("j") and br.is_soft("ɕ") and not br.is_soft("t") and not br.is_soft("")
    assert br.keep_ru("а", False) and not br.keep_ru("а", True)
    assert br.keep_ru("и", True) and br.keep_ru("ы", False) and not br.keep_ru("ə", False)
    v = np.array([[1.0], [1.0], [1.0], [3.0]])
    assert br.balanced(v, ["F", "F", "F", "M"])[0] == 2.0  # three women and one man weigh equally
    assert br.balanced(v, ["F", "F", "F", "F"])[0] == 1.5


def test_frame_moves_the_native_frame_by_the_russian_offset():
    c = np.array([0.1, -0.05, 0.02])
    means = {k: np.array(v) + c for k, v in RU_POP.items() if k != "ы"}  # any subset of vowels
    assert np.allclose(br.offset(means, RU_POP), c)
    p = br.frame(_bridge(), means, ceiling=4, n=30)
    assert np.allclose(p.mu, EN_MU + c) and np.allclose(p.sd, EN_SD) and p.ceiling == 4


def test_compare_recovers_a_whole_system_shift():
    """A learner whose Russian sits c from the Russian population and whose English is shifted 0.5 SD front and
    0.3 SD closer than that predicts, with 1.2x natives' front-back spread."""
    rng = np.random.default_rng(1)
    c = np.array([0.08, 0.04, 0.03])
    vowels = np.repeat(br.RU_VOWELS, 10)
    L_ru = np.array([RU_POP[k] for k in vowels]) + c + 0.01 * rng.standard_normal((len(vowels), 3))
    z = rng.standard_normal((400, 3))
    z = (z - z.mean(0)) / z.std(0)
    L_en = EN_MU + c + EN_SD * (np.array([-0.3, 0.5, 0.0]) + z * np.array([1.0, 1.2, 1.0]))
    out = br.compare(_bridge(), L_en, L_ru, vowels, ceiling=4, sep=0.6, reps=100)
    assert out["shift_x"]["est"] == pytest.approx(0.5, abs=0.02)
    assert out["shift_y"]["est"] == pytest.approx(-0.3, abs=0.02)
    assert out["spread_x"]["est"] == pytest.approx(1.2, abs=0.02)
    assert out["spread_y"]["est"] == pytest.approx(1.0, abs=0.02)
    assert out["shift_x"]["lo"] > 0 and out["shift_y"]["hi"] < 0  # clear shifts, not noise


def test_stored_bridge_keeps_no_speaker_ids():
    b = core.Targets.load().d["bridge"]
    assert {r["k"] for r in b["ru_vowels"]} == set(br.RU_VOWELS)
    assert all(set(s) == {"gender", "mu", "sd"} for s in b["en_speakers"])
    assert all(set(s) == {"gender", "means", "n"} for s in b["ru_speakers"])
    assert 0 < b["uncertainty_sep"] < 0.5


def test_server_routes(calibrated):
    an, cal = calibrated
    server._an = an
    c = TestClient(server.app)
    s = c.get("/api/setup").json()
    assert len(s["words"]) == 23 and len(s["targets"]["vowels"]) == 11 and "bridge" not in s["targets"]
    assert len(s["ru"]) == 16 and len(s["ru_vowels"]) == 6 and s["bridge_sep"] > 0
    assert "Where does your vowel land?" in c.get("/").text
    buf = io.BytesIO()
    sf.write(buf, synth.make("iː", k=1.15, f0=205, seed=5).x, 48000, format="WAV", subtype="PCM_16")
    an.word_vowel = "iː"
    ok = c.post("/api/analyze", files={"file": ("t.wav", buf.getvalue(), "audio/wav")},
                data={"item": "en_sheep", "profiles": json.dumps(cal["profiles"])})
    assert ok.status_code == 200 and {f["verdict"] for f in ok.json()["frames"].values()} == {"own"}
    bad = c.post("/api/analyze", files={"file": ("t.wav", buf.getvalue(), "audio/wav")},
                 data={"item": "en_sheep", "profiles": '{"en": {"version": 1}}'})
    assert bad.status_code == 422 and "Calibrate again" in bad.json()["detail"]
    junk = c.post("/api/analyze", files={"file": ("t.wav", b"not audio", "audio/wav")},
                  data={"item": "en_sheep", "profiles": json.dumps(cal["profiles"])})
    assert junk.status_code == 415
    notjson = c.post("/api/analyze", files={"file": ("t.wav", buf.getvalue(), "audio/wav")},
                     data={"item": "en_sheep", "profiles": "{"})
    assert notjson.status_code == 422
    unknown = c.post("/api/calibrate", files={"files": ("a.wav", buf.getvalue(), "audio/wav")},
                     data={"items": ["nope"]})
    assert unknown.status_code == 422
    server._an = None


# ---------------------------------------------------------------------------------------------------------------
# Resynthesis: moving a vowel's formants inside a recording


def test_shift_vowel_moves_formants_and_keeps_the_rest():
    import parselmouth

    from pm.features import formants as fm
    from pm.tutor.resynth import shift_vowel

    sr = 48000
    s = synth.make("æ", k=1.15, f0=200, seed=3)  # 0.15 s silence, 0.45 s vowel, 0.15 s silence
    x = np.concatenate([0.01 * np.random.default_rng(0).standard_normal(int(0.3 * sr)), s.x]).astype(np.float32)
    t0, t1 = 0.3 + 0.17, 0.3 + 0.58

    def mid(sig):
        tr = fm.track_token(parselmouth.Sound(sig.astype(np.float64), sampling_frequency=sr), t0, t1)
        return tr.mid[fm.CEILINGS.tolist().index(5500), :2]

    before = mid(x)
    y = shift_vowel(x, sr, t0, t1, f1=0.8, f2=1.15, ceiling_hz=5500)
    after = mid(y)
    assert after[0] / before[0] == pytest.approx(0.8, abs=0.05)
    assert after[1] / before[1] == pytest.approx(1.15, abs=0.05)
    edge = int((t0 - 0.025 - 0.06) * sr) - 10  # before the analysis pad and the ramp: the original samples
    assert np.array_equal(y[:edge], x[:edge]) and len(y) == len(x)


# ---------------------------------------------------------------------------------------------------------------
# The decision model, length, and hearing a point on the chart


def test_decision_model_is_the_evidence_qda():
    """The stored 7-D Gaussians give the same log-probabilities as scikit-learn's QDA (reg_param 0.02, equal priors),
    the model the evidence measured."""
    from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis as QDA

    rng = np.random.default_rng(0)
    y = np.repeat(np.array(RP_MONO, dtype=object), 40)
    X = rng.standard_normal((len(y), 7)) * 0.5 + np.array([RP_MONO.index(v) for v in y])[:, None] * 0.2
    Q = core.Targets(dict(vowels=core.gaussians(X, y, core.QDA_REG)))
    m = QDA(reg_param=core.QDA_REG, priors=np.full(11, 1 / 11)).fit(X, np.array([RP_MONO.index(v) for v in y]))
    test = rng.standard_normal((50, 7))
    a, b = Q.loglik(test), m.predict_log_proba(test)
    a = a - np.log(np.exp(a - a.max(1, keepdims=True)).sum(1, keepdims=True)) - a.max(1, keepdims=True)
    assert np.allclose(a, b, atol=1e-3)


def test_stored_targets_have_the_decision_and_length():
    d = core.Targets.load().d
    q = d["quality"]
    assert q["features"] == core.QUALITY and [v["k"] for v in q["vowels"]] == RP_MONO
    assert all(np.array(v["cov"]).shape == (7, 7) for v in q["vowels"])
    L = {(x["a"], x["b"]): x for x in d["length"]}
    assert set(L) == set(core.length_pairs())
    assert L[("iː", "ɪ")]["p10"] > 0.2 and L[("iː", "ɪ")]["a_longer"] == 1.0  # every native: iː longer than ɪ
    assert L[("e", "æ")]["p10"] < 0 < L[("e", "æ")]["p90"]  # no length contrast between e and æ


def _take():
    """A synthetic æ inside 0.3 s of quiet: the vowel spans 0.47-0.88 s."""
    s = synth.make("æ", k=1.15, f0=200, seed=3)
    x = np.concatenate([0.01 * np.random.default_rng(0).standard_normal(int(0.3 * 48000)), s.x]).astype(np.float32)
    return x, 0.3 + 0.17, 0.3 + 0.58


def test_move_goes_where_asked_and_says_where_it_landed(calibrated):
    an, cal = calibrated
    x, t0, t1 = _take()
    prof = cal["profiles"]["en"]
    T = core.Targets.load()
    goal = T.mu[RP_MONO.index("e")]
    y, info = an.move(x, 48000, t0, t1, prof, goal)
    assert len(y) == len(x)
    before, landed = np.array(info["before"]), np.array(info["landed"])
    assert np.linalg.norm(landed - goal) < 0.35 * np.linalg.norm(before - goal)
    assert info["stretch"] == 1.0
    longer, info = an.move(x, 48000, t0, t1, prof, goal, stretch=1.5)
    assert len(longer) - len(x) == pytest.approx(0.5 * (t1 - t0) * 48000, rel=0.15) and info["stretch"] == 1.5
    with pytest.raises(core.TakeError):
        an.move(x, 48000, 2.0, 3.0, prof, goal)  # a span outside the take


def test_synth_vowel_sits_at_the_point(calibrated):
    """F1 and F2 come from the chart point in the voice's frame, and the sound's spectrum peaks there. (Burg on these
    sparse synthetic spectra often reports a spurious pole between F1 and F2, so the spectrum is checked instead.)"""
    from scipy.signal import welch

    _, cal = calibrated
    p = core.Profile.from_json(cal["profiles"]["en"])
    for xy in ([1.2, -1.2], [0.5, -0.5], [-1.0, 0.8]):
        y, info = core.Analyzer.synth(cal["profiles"]["en"], xy)
        F1 = np.exp(p.mu[0] + p.sd[0] * xy[1])
        F2 = np.exp(p.mu[1] + p.sd[1] * xy[0])
        assert info["formants_hz"][:2] == [round(F1), round(F2)] and info["f0"] == round(p.voice_f0())
        assert info["f0_measured"] == bool(p.f0)
        f, P = welch(np.diff(y.astype(np.float64)), fs=24000, nperseg=2048)  # pre-emphasised: the source tilt off
        band = (f > F1 + 300) & (f < 3300)
        assert abs(f[band][np.argmax(P[band])] - F2) < 0.08 * F2 + p.voice_f0() / 2, (xy, F2)


def test_server_hearing_routes(calibrated, monkeypatch):
    an, cal = calibrated
    server._an = an
    c = TestClient(server.app)
    x, t0, t1 = _take()
    buf = io.BytesIO()
    sf.write(buf, x, 48000, format="WAV", subtype="PCM_16")
    form = dict(t0=t0, t1=t1, profiles=json.dumps(cal["profiles"]), frame="ru", x=0.5, y=0.0)
    r = c.post("/api/move", files={"file": ("t.wav", buf.getvalue(), "audio/wav")}, data=form)
    assert r.status_code == 200 and r.headers["content-type"] == "audio/wav"
    info = json.loads(r.headers["x-move"])
    assert set(info) >= {"asked", "before", "landed", "f1_factor", "f2_factor", "stretch"}
    assert len(sf.read(io.BytesIO(r.content))[0]) == len(x)
    bad = c.post("/api/move", files={"file": ("t.wav", buf.getvalue(), "audio/wav")}, data={**form, "frame": "xx"})
    assert bad.status_code == 422
    s = c.post("/api/synth", data=dict(profiles=json.dumps(cal["profiles"]), frame="en", x=1.0, y=-1.0))
    assert s.status_code == 200 and sf.read(io.BytesIO(s.content))[1] == 24000
    monkeypatch.setattr(server.ex, "load", lambda: None)
    assert c.get("/api/setup").json()["examples"] is None and c.get("/api/example/0/F").status_code == 404
    setup = c.get("/api/setup").json()
    assert "quality" not in setup["targets"] and len(setup["length"]) == len(core.length_pairs())
    server._an = None
