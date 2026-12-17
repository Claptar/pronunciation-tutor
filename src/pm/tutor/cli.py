"""`uv run pm tutor build|validate|serve`."""

from __future__ import annotations

import json

from ..paths import RESULTS


def main(argv=None) -> None:
    import argparse

    ap = argparse.ArgumentParser(prog="pm tutor")
    ap.add_argument("action", choices=["build", "validate", "serve"])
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
        cols = ["pair_acc", "on_target_95", "false_accept_95", "nearest_acc", "wobble_sep"]
        print("mean:", r[cols].mean().round(3).to_dict())
    else:
        from .server import main as serve

        serve(rest)
