"""Command line: `uv run pm <step>`.

  synth     formant accuracy on synthetic vowels (no downloads)
  data      download the native corpora (VCTK southern English, Common Voice Russian)
  align     phonemise and force-align them -> results/tokens.parquet
  extract   run every feature pipeline on the aligned tokens -> results/features/*.npz
  evaluate  metrics for every pipeline -> results/*.csv
  report    plots and results/report.md
  learner   prepare|score --speaker NAME   (learner recordings in recordings/NAME/)
  tutor     build|validate|serve   the v2 practice page: native targets, a held-out check, the local server
"""

from __future__ import annotations

import argparse
import os
import sys


def main(argv=None) -> None:
    os.environ.setdefault("PYTHONUTF8", "1")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(prog="pm")
    ap.add_argument("step", choices=["synth", "data", "align", "extract", "evaluate", "report", "learner", "tutor"])
    ap.add_argument("--pipelines", nargs="*", default=None)
    ap.add_argument("--vctk-sentences", type=int, default=100)
    ap.add_argument("--ru-speakers", type=int, default=40)
    a, rest = ap.parse_known_args(argv)

    if a.step == "synth":
        from . import bench_synth

        bench_synth.main()
    elif a.step == "data":
        from .data import cv_ru, vctk

        man_en = vctk.download(vctk.choose(vctk.query(a.vctk_sentences)))
        print(f"VCTK: {len(man_en)} utterances, {man_en.speaker.nunique()} speakers")
        man_ru = cv_ru.download(cv_ru.choose(cv_ru.clips(), n_speakers=a.ru_speakers))
        print(f"Common Voice ru: {len(man_ru)} utterances, {man_ru.speaker.nunique()} speakers")
    elif a.step == "align":
        from .pipeline import align_all

        align_all()
    elif a.step == "extract":
        from .pipeline import extract_all

        extract_all(a.pipelines)
    elif a.step == "evaluate":
        from .evaluate import main as ev

        ev(a.pipelines)
    elif a.step == "report":
        from .report import main as rep

        rep()
    elif a.step == "learner":
        from .learner import main as lm

        lm(rest)
    elif a.step == "tutor":
        from .tutor.cli import main as tm

        tm(rest)


if __name__ == "__main__":
    main()
