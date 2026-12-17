"""A local web server for the tutor page: `uv run pm tutor serve`, then open http://127.0.0.1:8000.

  GET  /               the practice page
  GET  /api/setup      native targets, the calibration passage and the practice words
  POST /api/calibrate  Russian and/or English calibration takes (WAV) -> a chart frame per language, the learner's
                       vowel means, and (with both) how their whole English system sits against their Russian
  POST /api/analyze    one take of a practice word + the frames -> where it lands and the minimal-pair grade in each
  POST /api/move       a take, its vowel's span, a frame and a chart point -> the take with the vowel moved there
                       (and optionally lengthened), as WAV; where it actually landed is in the X-Move header
  POST /api/synth      a frame and a chart point -> a synthetic vowel there in that voice, as WAV
  GET  /api/example/{i}/{g}  a native word with vowel i (RP_MONO order) from a woman (F) or a man (M), if built

The server keeps no audio and no profiles: the page holds the frames (in the browser's localStorage) and sends them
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
from fastapi.responses import FileResponse, Response

from . import examples as ex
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
    # no-cache: the browser revalidates, so an edited page is never served from a stale copy
    return FileResponse(STATIC / "index.html", media_type="text/html", headers={"Cache-Control": "no-cache"})


@app.get("/api/setup")
def setup():
    an = analyzer()
    t = {k: v for k, v in an.T.d.items() if k != "bridge"}
    b = an.B or {}
    t = {k: v for k, v in t.items() if k not in ("quality", "length")}
    e = ex.load()
    return dict(targets=t, sep=an.T.sep(), passage=list(an.passage.values()), ru=list(an.ru.values()),
                words=list(an.words.values()), ru_vowels=b.get("ru_vowels", []), bridge_sep=b.get("uncertainty_sep"),
                length=an.T.d.get("length", []), decision=an.T.d.get("quality", {}).get("features"),
                examples={k: [dict(g=v["g"], word=v["word"]) for v in vs] for k, vs in e["vowels"].items()} if e else None)


@app.post("/api/calibrate")
async def calibrate(files: list[UploadFile] = File(...), items: list[str] = Form(...)):
    an = analyzer()
    if len(files) != len(items):
        raise HTTPException(422, "Each file needs its passage item.")
    takes = []
    for f, item in zip(files, items):
        if item not in an.calib:
            raise HTTPException(422, f"Unknown calibration item {item!r}.")
        x, sr = read_audio(await f.read())
        takes.append((x, sr, item))
    try:
        with _lock:
            return an.calibrate(takes)
    except TakeError as e:
        raise HTTPException(422, str(e)) from None


@app.post("/api/analyze")
async def analyze(file: UploadFile = File(...), item: str = Form(...), profiles: str = Form(...)):
    an = analyzer()
    if item not in an.words:
        raise HTTPException(422, f"Unknown practice item {item!r}.")
    try:
        prof = json.loads(profiles)
    except ValueError:
        raise HTTPException(422, "The calibration is not valid JSON.") from None
    x, sr = read_audio(await file.read())
    try:
        with _lock:
            return an.analyze(x, sr, item, prof)
    except TakeError as e:
        raise HTTPException(422, str(e)) from None
    except ValueError as e:
        raise HTTPException(422, f"Calibrate again: {e}.") from None


def _profile(profiles: str, frame: str) -> dict:
    try:
        p = json.loads(profiles)[frame]
    except (ValueError, KeyError, TypeError):
        raise HTTPException(422, "Calibrate again: the page sent no usable calibration.") from None
    return p


def _wav(y: np.ndarray, sr: int, info: dict) -> Response:
    buf = io.BytesIO()
    sf.write(buf, np.clip(y, -1, 1), sr, format="WAV", subtype="PCM_16")
    return Response(buf.getvalue(), media_type="audio/wav",
                    headers={"X-Move": json.dumps(info), "Access-Control-Expose-Headers": "X-Move"})


@app.post("/api/move")
async def move(file: UploadFile = File(...), t0: float = Form(...), t1: float = Form(...), profiles: str = Form(...),
               frame: str = Form(...), x: float = Form(...), y: float = Form(...), stretch: float = Form(1.0)):
    an = analyzer()
    prof = _profile(profiles, frame)
    sig, sr = read_audio(await file.read())
    try:
        with _lock:
            out, info = an.move(sig, sr, t0, t1, prof, (x, y), stretch)
    except TakeError as e:
        raise HTTPException(422, str(e)) from None
    except ValueError as e:
        raise HTTPException(422, f"Calibrate again: {e}.") from None
    return _wav(out, sr, info)


@app.post("/api/synth")
async def synth(profiles: str = Form(...), frame: str = Form(...), x: float = Form(...), y: float = Form(...)):
    prof = _profile(profiles, frame)
    try:
        out, info = Analyzer.synth(prof, (x, y))
    except ValueError as e:
        raise HTTPException(422, f"Calibrate again: {e}.") from None
    return _wav(out, 24000, info)


@app.get("/api/example/{i}/{g}")
def example(i: int, g: str):
    e = ex.load()
    from ..reference import RP_MONO

    if e is None:
        raise HTTPException(404, "No native examples yet: run “uv run pm tutor examples” once.")
    if not 0 <= i < len(RP_MONO) or g not in ("F", "M"):
        raise HTTPException(404, "No such example.")
    hit = [v for v in e["vowels"].get(RP_MONO[i], []) if v["g"] == g]
    if not hit:
        raise HTTPException(404, "No such example.")
    return FileResponse(ex.EXAMPLES / hit[0]["file"], media_type="audio/wav")


def main(argv=None) -> None:
    import argparse

    import uvicorn

    ap = argparse.ArgumentParser(prog="pm tutor serve")
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args(argv)
    analyzer().al  # load the aligner before the first request
    uvicorn.run(app, host="127.0.0.1", port=a.port)
