"""Metric 1: formant accuracy against known truth, on synthetic vowels across voice size and pitch.

Compares the page's LPC analysis (ported) with Praat Burg at a fixed 5500 Hz ceiling and with Fast Track-style
ceiling selection. Error is |log(estimate / truth)|, reported in percent.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
import parselmouth

from . import synth
from .features import formants as fm
from .features import lpc_baseline as lpc
from .paths import RESULTS, ensure


def _vowel_span(st: synth.Stimulus) -> tuple[float, float]:
    pad, ramp = 0.15, 0.03
    dur = len(st.x) / st.fs
    return pad + ramp, dur - pad - ramp


def run(ks=(1.0, 1.15, 1.3), f0s=(90, 120, 160, 200, 250, 300), seed=0) -> pd.DataFrame:
    rows = []
    stims = synth.grid(ks=ks, f0s=f0s, seed=seed)
    t_lpc = t_burg = 0.0
    audio_s = 0.0
    for st in stims:
        audio_s += len(st.x) / st.fs
        base = dict(vowel=st.vowel, k=st.k, f0=st.f0, F1=st.F[0], F2=st.F[1], F3=st.F[2])
        t = time.perf_counter()
        take, _, _ = lpc.analyse_take(st.x, st.fs)
        t_lpc += time.perf_counter() - t
        est = take.F[:2] if take else [np.nan, np.nan]
        rows.append(base | dict(method="lpc_page", e1=est[0], e2=est[1]))
        t = time.perf_counter()
        snd = parselmouth.Sound(st.x.astype(np.float64), sampling_frequency=st.fs)
        t0, t1 = _vowel_span(st)
        tr = fm.track_token(snd, t0, t1)
        t_burg += time.perf_counter() - t
        for name, ci in (("burg_5500", fm.fixed(5500)), ("burg_5000", fm.fixed(5000)),
                         ("burg_fasttrack", int(fm.choose_per_token(tr.err[None])[0]))):
            rows.append(base | dict(method=name, e1=tr.mid[ci, 0], e2=tr.mid[ci, 1], ceiling=fm.CEILINGS[ci]))
    df = pd.DataFrame(rows)
    for i in (1, 2):
        df[f"err{i}"] = 100 * np.abs(np.log(df[f"e{i}"] / df[f"F{i}"]))
    df.attrs["seconds_per_audio_second"] = {"lpc_page": t_lpc / audio_s, "burg_all_ceilings": t_burg / audio_s}
    return df


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(["method", "k"])
    out = g.agg(F1_median_err=("err1", "median"), F2_median_err=("err2", "median"),
                F2_gross_errors=("err2", lambda e: float(np.mean((e > 20) | e.isna()))),
                missing=("e1", lambda e: float(e.isna().mean())))
    return out.round(3)


def main() -> None:
    ensure(RESULTS)
    df = run()
    df.to_csv(RESULTS / "synthetic.csv", index=False)
    s = summarise(df)
    s.to_csv(RESULTS / "synthetic_summary.csv")
    print(s.to_string())
    by_f0 = df.groupby(["method", "f0"]).err2.median().unstack().round(1)
    by_f0.to_csv(RESULTS / "synthetic_f2_by_f0.csv")
    print("\nMedian F2 error (%) by pitch:\n" + by_f0.to_string())
    print("\nseconds per audio second:", df.attrs["seconds_per_audio_second"])


if __name__ == "__main__":
    main()
