"""`uv run pm tutor build|validate|evidence|examples|serve`."""

from __future__ import annotations

import json

from ..paths import RESULTS


def main(argv=None) -> None:
    import argparse

    ap = argparse.ArgumentParser(prog="pm tutor")
    ap.add_argument("action", choices=["build", "validate", "evidence", "examples", "serve"])
    a, rest = ap.parse_known_args(argv)
    if a.action == "build":
        from .core import TARGETS, build_targets

        d = build_targets()
        TARGETS.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"{d['tokens']} native tokens from {len(d['speakers'])} speakers -> {TARGETS}")
    elif a.action == "validate":
        from .core import validate

        r = validate()
        r.to_csv(RESULTS / "tutor_validation.csv", index=False)
        print(r.round(3).to_string(index=False))
        cols = ["pair_acc", "on_target_95", "false_accept_95", "nearest_acc", "decision_pair_acc", "decision_top1",
                "decision_top3", "wobble_sep"]
        print("mean:", r[cols].mean().round(3).to_dict())
        from .bridge import validate as vb

        b = vb()
        (RESULTS / "tutor_bridge.json").write_text(json.dumps(b, ensure_ascii=False, indent=1), encoding="utf-8")
        print(json.dumps(b, ensure_ascii=False, indent=1))
    elif a.action == "examples":
        from .examples import INDEX, build

        d = build()
        print({k: [v["word"] for v in vs] for k, vs in d["vowels"].items()}, "->", INDEX)
    elif a.action == "evidence":
        from .evidence import calibration_value, length_contrast, resynth_check

        ln = length_contrast()
        ln.to_csv(RESULTS / "tutor_length.csv", index=False)
        print(ln.groupby(["a", "b"]).contrast.describe().round(3))

        cv, rec = calibration_value()
        cv.to_csv(RESULTS / "tutor_calibration_value.csv", index=False)
        rec.to_csv(RESULTS / "tutor_vowel_recall.csv", index=False)
        print(cv.round(3).to_string(index=False))
        rs = resynth_check()
        rs.to_csv(RESULTS / "tutor_resynth_check.csv", index=False)
        print(rs[["asked_sep", "landed_off_sep", "moved_fraction", "partner_after"]].describe().round(3))
        from .figures import make_all

        make_all()
        print("figures -> results/figures/tutor_*.png")
    else:
        from .server import main as serve

        serve(rest)
