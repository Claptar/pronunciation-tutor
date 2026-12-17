"""The Python port of the page's LPC analysis must match the page's own JavaScript on the same audio."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from pm import synth
from pm.data.pmap import index_html
from pm.features import lpc_baseline as lpc

JS = Path(__file__).resolve().parents[1] / "js" / "lpc_reference.mjs"
NODE = shutil.which("node")

CASES = [("iː", 1.0, 110), ("ɑː", 1.0, 120), ("uː", 1.0, 100), ("ɔː", 1.15, 200), ("æ", 1.15, 220),
         ("e", 1.3, 260), ("о", 1.0, 130)]


def run_js(x: np.ndarray, sr: int, tmp_path: Path) -> dict:
    raw = tmp_path / "x.f32"
    raw.write_bytes(np.asarray(x, dtype="<f4").tobytes())
    out = subprocess.run([NODE, str(JS), str(index_html()), str(raw), str(sr)], capture_output=True, text=True,
                         check=True)
    return json.loads(out.stdout)


@pytest.mark.skipif(NODE is None, reason="node not installed (uv sync --group dev provides it)")
@pytest.mark.parametrize("vowel,k,f0", CASES)
@pytest.mark.parametrize("sr", [48000, 16000])
def test_port_matches_js(vowel, k, f0, sr, tmp_path):
    st = synth.make(vowel, k=k, f0=f0, fs=sr, seed=7)
    js = run_js(st.x, sr, tmp_path)
    take, fr, fs = lpc.analyse_take(st.x, sr)
    assert fs == pytest.approx(js["fs"])
    assert len(fr) == len(js["frames"])
    # Frame by frame: same voicing decisions and the same candidate resonances.
    vj = [f["v"] for f in js["frames"]]
    vp = [f.v for f in fr]
    assert sum(a != b for a, b in zip(vj, vp)) <= 1
    for fj, fp in zip(js["frames"], fr):
        for key in ("c1", "lo", "hi", "lb1", "lb2"):
            a, b = fj[key], getattr(fp, key)
            assert (a == 0) == (b == 0) or abs(a - b) < 1.0
            if a and b:
                assert b == pytest.approx(a, rel=0.01)
    # The take: F1, F2, F3 within 1%.
    if js["take"] is None:
        assert take is None
        return
    assert take is not None
    assert take.back == js["take"]["back"]
    np.testing.assert_allclose(take.F, js["take"]["F"], rtol=0.01)
