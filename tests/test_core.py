from __future__ import annotations

import numpy as np
import parselmouth
import pytest

from pm import normalize as nz
from pm import synth
from pm.align import ctc_viterbi
from pm.features import formants as fm
from pm.features import neural


def test_delta_f_uniform_tube():
    # A uniform 17.5 cm tube: F_i = (2i - 1) c / 4L, so the spacing dF = c / 2L.
    c, L = 35300.0, 17.5
    F = np.array([[(2 * i - 1) * c / (4 * L) for i in range(1, 5)]])
    assert nz.delta_f(F)[0] == pytest.approx(c / (2 * L))


def test_delta_f_ignores_missing_formants():
    F = np.array([[500.0, 1500.0, 2500.0, np.nan]])
    assert nz.delta_f(F)[0] == pytest.approx(1000.0)


def test_step1_z_per_speaker():
    rng = np.random.default_rng(0)
    X = np.concatenate([rng.normal(5, 2, (50, 3)), rng.normal(-3, 0.5, (50, 3))])
    spk = np.array(["a"] * 50 + ["b"] * 50)
    Z = nz.step1(X, spk, "z")
    for s in "ab":
        assert np.allclose(Z[spk == s].mean(0), 0, atol=1e-9)
        assert np.allclose(Z[spk == s].std(0), 1, atol=1e-9)


@pytest.mark.parametrize("kind", ["shift", "diag", "uniform"])
def test_anchor_recovers_a_shift(kind):
    P = np.array([[0.0, 1.0], [2.0, -1.0], [1.0, 3.0]])
    U = P - 0.7  # the speaker sits 0.7 below the population on every axis
    f = nz.fit_anchor(U, P, kind)
    assert np.allclose(f(U), P, atol=1e-9)


def test_ctc_viterbi_recovers_order():
    blank, V, T = 0, 5, 30
    lp = np.full((T, V), -10.0)
    lp[:, blank] = -0.1
    seq = [3, 1, 4, 4]  # repeated token needs a blank in between
    peaks = [4, 10, 18, 24]
    for tok, t in zip(seq, peaks):
        lp[t, tok] = -0.01
        lp[t, blank] = -10
    path = ctc_viterbi(lp, seq, blank)
    owners = [path[t] for t in peaks]
    assert owners == [0, 1, 2, 3]


def test_burg_tracks_a_synthetic_male_vowel():
    st = synth.make("ɑː", k=1.0, f0=110, fs=16000)
    snd = parselmouth.Sound(st.x.astype(np.float64), sampling_frequency=st.fs)
    tr = fm.track_token(snd, 0.2, 0.55)
    ci = fm.fixed(5000)
    assert tr.mid[ci, 0] == pytest.approx(st.F[0], rel=0.08)
    assert tr.mid[ci, 1] == pytest.approx(st.F[1], rel=0.08)


def test_pool_positions():
    fr = np.arange(100, dtype=float)[:, None]  # frame i has value i; frames are 20 ms
    out = neural.pool(fr, 0.0, 2.0, how="mean")
    assert out[0, 0] == pytest.approx(20, abs=2)
    assert out[1, 0] == pytest.approx(50, abs=2)
    assert out[2, 0] == pytest.approx(80, abs=2)
