# Pronunciation tutor

An evaluation harness for the next version of [pronunciation-map](https://github.com/Claptar/pronunciation-map), a
page that shows a learner where their English vowel lands on a vowel chart.

The page measures formants with in-browser LPC, calibrates with one factor from three Russian vowels, and grades
against single-point targets from small published studies. This repository measures the alternatives on real
speech before any of them is built into the page:

| Tier | Pipelines | Runs where |
|---|---|---|
| 0 · signal processing | the page's LPC (ported exactly); Praat Burg with a fixed ceiling or one chosen per token or per speaker (Fast Track) | anywhere |
| 1 · small model (~95M) | WavLM Base+ layers, on the whole utterance or on the vowel alone; a linear probe from WavLM Base+ to articulator positions, trained to imitate SPARC | server, maybe the browser |
| 2 · large model (~300M) | SPARC articulator positions (WavLM-Large → 12 EMA channels); WavLM-Large layers, on the whole utterance or on the vowel alone; wav2vec2 phoneme posteriors | server |

Targets are distributions of real native speakers, not points: 16 Southern English speakers from VCTK for English
and 40 speakers from Common Voice for the Russian calibration vowels. Every metric is computed on speakers held out
from the targets, and a costlier pipeline only counts as better where a paired test over those speakers says so.

The report is `results/report.md` (with `results/figures/`) and `results/site/index.html` (`uv run python -m
pm.page`), after the steps below.

## Findings so far

- **Formants listen; deep speech models guess.** When the middle of a native vowel is replaced by its minimal-pair
  partner (ɪ spliced into a word with iː), Praat Burg formants follow the spliced vowel 84–85% of the time, as often
  as they keep a same-vowel splice. WavLM Base+ layer 10, the best pipeline on native speech (98% of minimal pairs),
  follows it 24% of the time: it recognises the word. Phoneme posteriors follow 38%, SPARC articulators 57–59%.
- **Calibration is what makes the current dot jump.** Calibrating from a few anchor words never beat per-speaker
  normalisation over a passage, for any pipeline. With two takes per anchor vowel the page's calibration shift alone
  wanders by 0.93 of the distance between neighbouring vowels.
- **Native vowels overlap in running speech**, so a 95% target ellipse also accepts the minimal-pair partner about
  64% of the time with formants. Grade as a pair decision ("closer to sheep or to ship"): 82% on natives.
- **Recommended v2 stack:** Burg formants with a per-speaker ceiling (Fast Track), z-normalised over a read passage,
  scored against native distributions as minimal-pair decisions. Keep neural models out of grading.
- **Not measured yet:** agreement with a listener on learner speech (see the recording protocol).

## Setup

Needs [uv](https://docs.astral.sh/uv/) and, for the neural pipelines, an NVIDIA GPU (CUDA 12.8 wheels; the CPU works
but is slow).

```powershell
uv sync
```

## Run

```powershell
uv run pm synth
```

```powershell
uv run pm data
```

```powershell
uv run pm align
```

```powershell
uv run pm extract
```

```powershell
uv run pm evaluate
```

```powershell
uv run python -m pm.transplant
```

```powershell
uv run python -m pm.cost
```

```powershell
uv run pm report
```

| Step | What it does | Time |
|---|---|---|
| `synth` | formant accuracy on synthetic vowels with known formants (the page's own synthesiser) | 30 s |
| `data` | downloads VCTK (CC BY 4.0) and Common Voice 17 Russian dev (CC0) into `data/` | 10 min |
| `align` | espeak-ng phonemes + wav2vec2 CTC forced alignment → `results/tokens.parquet` | 5 min |
| `extract` | every pipeline on every vowel token → `results/features/` | 20 min (GPU) |
| `evaluate` | metrics → `results/native_placement*.csv`, `results/russian_calibration*.csv` | 10 min |
| `pm.transplant` | splices a partner vowel into native words and checks which pipelines follow the sound → `results/transplant*.csv` | 10 min |
| `pm.cost` | CPU time per second of speech for the neural models → `results/timing_cpu.json` | 2 min |
| `report` | figures and `results/report.md` | 1 min |

The distilled probe (tier 1) is trained once with `uv run python -c "from pm.pipeline import train_probe; train_probe()"`
after `data`; it uses 10 VCTK speakers that are not in the evaluation set.

## Learner recordings

The one thing native corpora cannot tell is whether a verdict agrees with a human ear on learner speech. See
[RECORDING_PROTOCOL.md](RECORDING_PROTOCOL.md): record with `tools/record.html`, label blind with
`tools/label.html`, then `uv run pm learner score --speaker NAME`. Learner audio stays in `recordings/`, which is
git-ignored.

## Tests

```powershell
uv run pytest
```

`tests/test_lpc_parity.py` runs the page's JavaScript (pinned commit) under Node and checks that the Python port
matches it frame by frame.

## Layout

```
src/pm/
  reference.py        the page's RP and Russian tables
  synth.py            port of synth.js
  features/           lpc_baseline.py (page port), formants.py (Burg + Fast Track), neural.py
  data/               VCTK, Common Voice ru, the pinned page source
  align.py            espeak-ng + CTC forced alignment
  pipeline.py         alignment and feature extraction drivers, the distilled probe
  spaces.py           features → comparable spaces with a 2-D chart each
  normalize.py        speaker normalisation (z, Nearey, ΔF) and anchor calibration (shift, diagonal, uniform)
  evaluate.py         metrics on native speakers
  transplant.py       spliced-vowel test: does a pipeline hear the vowel or guess it from the word?
  cost.py             CPU time of the neural models
  learner.py          learner recordings: prepare, score against human labels
  report.py           figures and report
tools/                record.html, label.html (static pages)
learner/prompts.json  the recording script
```

## Licence

[PolyForm Noncommercial 1.0.0](LICENSE). You may use, change and share this project for any non-commercial
purpose: learning, teaching, research, personal practice. Commercial use needs the author's permission.

Third-party parts keep their own terms:
- Files in `results/` are derived from the [CSTR VCTK Corpus](https://datashare.ed.ac.uk/handle/10283/3443)
  (CC BY 4.0, Centre for Speech Technology Research, University of Edinburgh) and
  [Common Voice](https://commonvoice.mozilla.org/) Russian (CC0).
- Dependencies are installed separately under their own licences. praat-parselmouth, phonemizer and espeak-ng
  (through espeakng-loader) are GPL-3.0 or later, which matters if you ever bundle them with this code and
  distribute the result.
