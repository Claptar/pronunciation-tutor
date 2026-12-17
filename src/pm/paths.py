"""Where things live on disk. Everything under data/, cache/ and recordings/ is git-ignored."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(os.environ.get("PM_ROOT", Path(__file__).resolve().parents[2]))
DATA = ROOT / "data"
CACHE = ROOT / "cache"
RESULTS = ROOT / "results"
FEATURES = RESULTS / "features"
RECORDINGS = ROOT / "recordings"

# The static page whose analysis is the baseline, pinned to the commit the port was checked against.
PMAP_REPO = "Claptar/pronunciation-map"
PMAP_COMMIT = "ec8ef075a189e125340d1eb453be43a455dd0b45"


def ensure(*dirs: Path) -> None:
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)
