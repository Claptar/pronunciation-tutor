"""CPU cost of the neural pipelines: how long one second of speech takes on this machine's CPU, and model size.

The GPU timings from `pm extract` say how fast a server can be. These say whether the model could run on a
learner's own device (a laptop CPU is a fair stand-in for WebGPU/ONNX in a browser, which is usually slower).
Run it while nothing else is using the CPU:  uv run python -m pm.cost
"""

from __future__ import annotations

import json
import time

import numpy as np

from .paths import RESULTS
from .pipeline import load, manifests, to16, zwav


def _clip(seconds: float) -> np.ndarray:
    """Real speech, cut or tiled to the wanted length."""
    man = manifests()
    x, sr = load(man.path.iloc[0])
    x = to16(x, sr)
    n = int(seconds * 16000)
    return np.tile(x, n // len(x) + 1)[:n].astype(np.float32)


def _time(fn, x, reps=3) -> float:
    fn(x)  # warm-up
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        fn(x)
        ts.append(time.perf_counter() - t)
    return float(np.median(ts))


def main() -> dict:
    import torch
    from transformers import Wav2Vec2ForCTC, WavLMModel

    torch.set_grad_enabled(False)
    out = {"threads": torch.get_num_threads()}
    models = {
        "wavlm_base": lambda: WavLMModel.from_pretrained("microsoft/wavlm-base-plus"),
        "wavlm_large+sparc": lambda: WavLMModel.from_pretrained("microsoft/wavlm-large"),
        "posteriors": lambda: Wav2Vec2ForCTC.from_pretrained("facebook/wav2vec2-lv-60-espeak-cv-ft"),
    }
    for name, mk in models.items():
        m = mk().eval()
        n_params = sum(p.numel() for p in m.parameters())
        row = {"params": n_params, "fp32_mb": n_params * 4 / 2**20}
        for secs in (2.0, 8.0):
            x = torch.from_numpy(zwav(_clip(secs)))[None]
            row[f"cpu_s_per_audio_s_{int(secs)}s"] = _time(lambda v: m(v), x) / secs
        out[name] = row
        print(name, json.dumps(row), flush=True)
        del m
    (RESULTS / "timing_cpu.json").write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    main()
