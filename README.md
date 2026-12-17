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

Every decision, with its evidence and the command that remakes it, is in [DECISIONS.md](DECISIONS.md).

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
- **Calibration helps, and length helps as much.** On held-out natives, calibration raises minimal pairs right from
  77% to 82% and the right vowel out of all 11 from 39% to 51%. Adding vowel duration, F3 and the vowel's movement
  raises them to 87% and 59%. Even then a single "this is vowel X" label is right only about 6 times in 10.
- **Resynthesis can move a vowel where asked.** Native vowels moved to their partner's centre measure within half a
  vowel gap of it 80% of the time (median 0.27), and 97% are then graded as the partner. Whether a listener hears
  the partner is not tested.
- **Not measured yet:** agreement with a listener on learner speech (see the recording protocol).
- **Built:** a local practice page on that stack (below).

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

## Practice page (v2 prototype)

The recommended stack, built as a page you can use: you calibrate once from your Russian (and optionally the English
passage), then practise minimal pairs and see each take land among the native speakers' vowels.

```powershell
uv run pm tutor serve
```

Then open http://127.0.0.1:8000. The first start loads the alignment model (about 30 s). The server listens on this
computer only, keeps no audio, and the calibration stays in the browser.

- **Calibrate from Russian (the default):** read 16 short takes, five word lists of и ы э а о у read twice
  (`мир, сад, дом, суп, сыр, это`, …) and six sentences, at least 4 takes. Your Russian is native, so it says where
  your voice sits without your English accent in it. The server keeps и ы э а о у after hard consonants (a soft one
  fronts э а о у) and measures how far your vowels sit from 40 Common Voice Russian speakers' (20 women, 20 men),
  in log F1–F3. It then moves the native English frame (16 VCTK speakers) by the same amount. This "bridge"
  assumes the two groups have the same average voice, which no one in the data can test, because no one speaks
  both. Re-reading the Russian would move the chart by about 0.2 of the gap between neighbouring vowels, and the
  bridge adds about 0.17.
- **Calibrate from the English passage (optional):** read the 24 sentences (at least 8). This z-scores your log
  F1–F3 over your own English vowels, which keeps the contrasts between them but hides a shift or squeeze of your
  whole English vowel system. With both calibrations the page shows that shift directly: your English passage's
  average and spread against what your Russian predicts, with 90% intervals. You can switch the chart between the
  two calibrations.
- **Russian vowels on the chart:** the native Russian vowel centres through the bridge, and your own Russian and
  English vowel averages. Through the bridge, on the native English chart, the nearest English vowels are:
  и → iː, ы → ɪ, э → ɪ, а → ɜː, о → ɒ. у sits far behind uː, because the Southern British uː is fronted.
- **Practise:** say "Say sheep again." and so on. You get your dot with its 20–80% movement and:
  - which side of the minimal pair it is on (sheep or ship, as a probability), decided from F1, F2, F3 and how the
    vowel glides (84.0% of native pairs right, against 81.6% from the chart's F1 and F2 alone);
  - what it sounds most like out of all 11 vowels, as the top 3 (the right vowel is in natives' top 3 87.5% of the
    time; a single label is right only about half the time);
  - whether it is inside the natives' range, and a hint only when the take is not clearly on its own side;
  - for sheep/ship, cut/cart, shot/short and full/fool, whether you make one word's vowel longer than the other's as
    natives do (iː is 1.54× as long as ɪ, in 16 of 16 speakers). Russian has no long vowels, so this is shown
    separately. For bed/bad and work/walk the natives' difference is small or inconsistent, and the page says length does not
    tell them apart.
- **Hear it:** click anywhere on the chart to hear your take with its vowel moved to that point; the page measures
  where it actually landed and draws it. "▶ Yours, moved to ɪ" moves it to the target's centre, and stretches it too
  when the length is off. Click a vowel's symbol, or "▶ Native ɪ", for a native word with that vowel, a woman's and a
  man's in turn. Before your first take of a word, a click plays a synthetic vowel at that point at your voice's pitch.
- **Mouth view:** under the chart, the tongue drawn from where your take sits, against the target's, with the
  original page's drawing. It is a drawing, not a measurement: the chart cannot tell rounded lips from a tongue
  pulled back, so the lips are drawn as the target's.
- **Targets:** `results/tutor_targets.json`, from the 16 VCTK speakers, each calibrated from the same 24 sentences:
  the chart's ellipses, the 7-feature decision model, natives' length contrasts, and the bridge (per-gender speaker
  averages only, no speaker ids). Rebuild with `uv run pm tutor build` after `extract`.
- **Native examples:** `uv run pm tutor examples` cuts one word per vowel and voice from VCTK into
  `results/tutor_examples/` (git-ignored, under 1 MB). Without it the page works but has no native words to play.
- **Evidence:** `uv run pm tutor evidence` remakes `results/tutor_calibration_value.csv` (calibration and
  feature sets on held-out natives), `results/tutor_vowel_recall.csv`, `results/tutor_resynth_check.csv`,
  `results/tutor_length.csv` (natives' length contrasts) and `results/figures/tutor_*.png`.
- **Your recordings:** "Download my recordings" saves your takes and a manifest as one zip on your computer. Put it
  in `recordings/` (git-ignored) to analyse it offline.
- **Check:** `uv run pm tutor validate` runs held-out natives through the page's own path (targets from the other
  speakers, a profile from their passage, grades on their other sentences) → `results/tutor_validation.csv`.
  Minimal pairs right: 81.6% from the chart (the evaluation's 81.7%), 84.0% from the decision model, which also
  has the right vowel of 11 in its top 3 87.4% of the time. 95% ellipse hit: 91.5%. Partner's ellipse also hit:
  64.8%.
  The bridge's own checks go to `results/tutor_bridge.json`. A frame with the natives' average spread loses almost
  nothing against each speaker's own z-score (minimal pairs 80.9% against 81.6%). Five tokens per Russian vowel
  move the frame by about 0.29 of a vowel gap, which is why the lists are read twice.

Known limits:
- The targets come from read running speech, while the page asks for words in a carrier phrase, which are said more
  carefully. A take beyond the native range on the far side from the partner is reported as an overshoot, not an
  error.
- In "full" and "fool" the dark l pulls F2 down, so both can land near ɔː. The h_d words (hood, who'd) avoid this.
- Microphone recording in the page is untested here; file upload is tested. The Russian path is tested on Common
  Voice speakers' own clips, not on someone reading the page's lists.
- Russian native vowels are drawn as centres only. Their recordings are crowd-sourced, so their spread is not
  comparable with the studio English.
- A moved take is checked by the same formant tracker that moved it, so "landed close" means the tracker agrees,
  not that a listener hears the other vowel. How natural moved and stretched takes sound is untested.
- Natives' length contrasts come from read sentences; the learner's come from words in a carrier phrase.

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
  tutor/              the v2 practice page: core.py (calibrate, grade, native targets, move, synthesise),
                      bridge.py (Russian -> English frame), resynth.py (move a vowel's formants, stretch it),
                      examples.py (native example words), evidence.py and figures.py (DECISIONS.md's numbers),
                      server.py, static/index.html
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
