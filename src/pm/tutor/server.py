"""A local web server for the tutor page: `uv run pm tutor serve`, then open http://127.0.0.1:8000.

  GET  /               the practice page
  GET  /api/setup      native targets, the calibration passage and the practice words
  POST /api/calibrate  passage takes (WAV) -> the voice's profile and its passage vowels on the chart
  POST /api/analyze    one take of a practice word + the profile -> where it lands and the minimal-pair grade

The server keeps no audio and no profiles: the page holds the profile (in the browser's localStorage) and sends it
with every take. It listens on 127.0.0.1 only.
"""

from __future__ import annotations

import io
import json
import threading
from pathlib import Path

import numpy as np
import soundfile as sf
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

from .core import Analyzer, TakeError

STATIC = Path(__file__).parent / "static"
MAX_BYTES = 20 * 1024 * 1024  # one take; a passage sentence at 48 kHz 16-bit is well under 2 MB
MAX_SECONDS = 30.0

app = FastAPI(title="Pronunciation tutor", docs_url=None, redoc_url=None)
_lock = threading.Lock()
_an: Analyzer | None = None


def analyzer() -> Analyzer:
    global _an
    with _lock:
        if _an is None:
            _an = Analyzer()
        return _an


def read_audio(data: bytes) -> tuple[np.ndarray, int]:
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "The recording is too large.")
    try:
        x, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=False)
    except Exception:
        raise HTTPException(415, "Could not read that audio. Send WAV (16-bit PCM), FLAC or OGG.") from None
    if x.ndim > 1:
        x = x.mean(1)
    if len(x) < 0.2 * sr:
        raise HTTPException(422, "The recording is too short.")
    if len(x) > MAX_SECONDS * sr:
        raise HTTPException(422, f"The recording is longer than {MAX_SECONDS:.0f} s.")
    return x, int(sr)


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html", media_type="text/html")


@app.get("/api/setup")
def setup():
    an = analyzer()
    return dict(targets=an.T.d, sep=an.T.sep(), passage=list(an.passage.values()), words=list(an.words.values()))


@app.post("/api/calibrate")
async def calibrate(files: list[UploadFile] = File(...), items: list[str] = Form(...)):
    an = analyzer()
    if len(files) != len(items):
        raise HTTPException(422, "Each file needs its passage item.")
    takes = []
    for f, item in zip(files, items):
        if item not in an.passage:
            raise HTTPException(422, f"Unknown passage item {item!r}.")
        x, sr = read_audio(await f.read())
        takes.append((x, sr, item))
    try:
        with _lock:
            return an.calibrate(takes)
    except TakeError as e:
        raise HTTPException(422, str(e)) from None


@app.post("/api/analyze")
async def analyze(file: UploadFile = File(...), item: str = Form(...), profile: str = Form(...)):
    an = analyzer()
    if item not in an.words:
        raise HTTPException(422, f"Unknown practice item {item!r}.")
    try:
        prof = json.loads(profile)
    except ValueError:
        raise HTTPException(422, "The calibration profile is not valid JSON.") from None
    x, sr = read_audio(await file.read())
    try:
        with _lock:
            return an.analyze(x, sr, item, prof)
    except TakeError as e:
        raise HTTPException(422, str(e)) from None
    except ValueError as e:
        raise HTTPException(422, f"Calibrate again: {e}.") from None


def main(argv=None) -> None:
    import argparse

    import uvicorn

    ap = argparse.ArgumentParser(prog="pm tutor serve")
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args(argv)
    analyzer().al  # load the aligner before the first request
    uvicorn.run(app, host="127.0.0.1", port=a.port)
