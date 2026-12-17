# Recording and labelling a learner

This produces the one metric the native corpora cannot: whether a pipeline's verdict agrees with a human ear on
learner speech. It takes about 15 minutes to record and about 20 minutes to label.

## 1. Record (about 15 minutes per learner)

Serve the repository folder, because the pages load `learner/prompts.json`:

```powershell
uv run python -m http.server 8000
```

Open <http://localhost:8000/tools/record.html> in Chrome or Edge, enter a short name for the learner (letters
only, for example `alex`), and work through the prompts:

| Session | What is said | Takes |
|---|---|---|
| `ru_anchor` | 18 Russian words with stressed и э а о у ы (мир, это, сад, дом, суп, сыр …) | 2 each |
| `ru_passage` | 6 Russian sentences | 1 each |
| `en_word` | 23 English words in the frame "Say ___ again." (heed, hid, head, had …, sheep/ship, full/fool …) | 2 each |
| `en_passage` | VCTK's shared sentences 1–24, the same ones the native speakers read | 1 each |

That is 112 takes in all.

- Use a quiet room and a headset or laptop microphone about 30 cm from the mouth. The page turns off echo
  cancellation, noise suppression and automatic gain, so the audio is unprocessed.
- Speak at your normal speed and do not exaggerate the vowel. A natural slip is more useful than a careful
  performance.
- The page moves to the next prompt after each take. If a take goes wrong (cough, restart), press **Back** and
  record it again: the new take replaces the old one. **Play last take** lets you check it.

When done, press **Download all (.zip)**. Unzip it into `recordings/` so the files sit in
`recordings/<name>/<item>_r<rep>.wav`. `recordings/` is git-ignored: learner audio is personal and never leaves the
machine.

## 2. Prepare

```powershell
uv run pm learner prepare --speaker alex
```

This aligns the takes, runs every feature pipeline, and cuts one clip per English vowel token into `label/clips/`
in a shuffled order that does not reveal the intended word.

## 3. Label (blind)

With the server still running, open <http://localhost:8000/tools/label.html>. For each clip:

1. Listen as often as you like.
2. Pick the vowel you actually **hear**, not the one you think was intended. Use "other / unsure" when none fits.
3. Rate how native-like (Southern British) it sounds, from 1 (clearly foreign) to 5 (native).

Answers are kept in the browser, so you can stop and come back. Press **Export CSV** at the end and save
`labels_<rater>.csv` into `label/`.

The best raters are a native Southern British listener, then a trained phonetician, then the learner. Each rater
labels on their own; disagreements between raters are informative and are kept (the score uses the majority vote).

## 4. Score

```powershell
uv run pm learner score --speaker alex
uv run pm report
```

`results/learner/alex/agreement.csv` compares every pipeline under three calibrations (none; the learner's own
English passage; the learner's Russian anchor words). It reports:

- **heard-as accuracy** (`heard_acc_chart`, `heard_acc_full`): how often the pipeline's nearest vowel, on the chart
  or in the full space, equals what the raters heard;
- **AUC** (`auc_dist_vs_human_correct`): how well the distance to the intended vowel's target separates tokens the
  raters heard as intended from the rest;
- **Spearman** (`spearman_dist_vs_rating`): correlation between closeness to the target and the nativeness rating.

`human_on_target` is the share of tokens the raters heard as intended. It describes the learner, not the pipeline,
and is the base rate against which the AUC should be read.
