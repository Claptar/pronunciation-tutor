# Decisions and evidence

Each decision has a date, the evidence behind it, the file that holds the numbers, and the command that remakes
that file. "Proposed" means not built yet. Numbers come from native speakers unless a line says otherwise; learner
speech is the main gap (see [What is not measured](#what-is-not-measured)).

Data used throughout:
- **English natives:** 16 VCTK speakers from Southern England, 9 women and 7 men, 5,666 stressed monophthongs.
  (The first evaluation report said 10 women and 6 men; the token table says 9 and 7.)
- **Russian natives:** 40 Common Voice 17 Russian speakers, 20 women and 20 men.
- **Held-out testing:** a speaker is always left out of the targets they are tested against, in 8 folds by speaker.
- **Chart unit:** distances are given in "vowel gaps", the mean distance from each native vowel centre to its nearest
  neighbour's. On the chart this is 0.594 z units.

| # | Date | Decision | Status |
|---|---|---|---|
| 1 | 2026-12-16 | Measure vowels with Praat Burg formants, ceiling chosen per speaker (Fast Track) | built |
| 2 | 2026-12-16 | Keep neural speech models out of grading; use one only to find the vowel | built |
| 3 | 2026-12-16 | Calibrate from read speech, not from a few anchor words | built |
| 4 | 2026-12-16 | Targets are native distributions (2-D Gaussians), not points | built |
| 5 | 2026-12-16 | Grade as a minimal-pair decision, not "inside the ellipse" | built |
| 6 | 2026-12-17 | Hints only for uncertain takes; an overshoot is called an overshoot | built |
| 7 | 2026-12-17 | Calibrate from the learner's Russian by default, through a bridge | built |
| 8 | 2026-12-17 | Keep the English-passage calibration as an option and compare the two | built |
| 9 | 2026-12-17 | Russian native vowels on the chart as centres only | built |
| 10 | 2026-12-17 | Calibration stays: it measurably helps | built |
| 11 | 2026-12-17 | Add vowel length and movement to the decision; show the top 3 of all 11 vowels | built as 16 and 17 |
| 12 | 2026-12-17 | "Hear it moved": resynthesise the learner's own take with the vowel moved | built (2026-12-17) |
| 13 | 2026-12-17 | Tongue and lips view as a schematic driven by the chart, labelled as such | built (2026-12-17) |
| 14 | 2026-12-17 | Privacy: no audio on the server; recordings saved only by the learner | built |
| 15 | 2026-12-17 | Licence: PolyForm Noncommercial 1.0.0 | done |
| 16 | 2026-12-17 | Decide with F1–F3 and movement (7-D Gaussians); leave duration out of it | built |
| 17 | 2026-12-17 | Length as a contrast between the learner's two words, against natives' contrast | built |
| 18 | 2026-12-17 | Native example words: one per vowel and voice, cut from VCTK | built |
| 19 | 2026-12-17 | Before any take, a chart click plays a synthetic vowel in the learner's frame | built |

---

## 1. Measure with Burg formants, ceiling per speaker

**Decision.** Use Praat's Burg formant tracker with the analysis ceiling chosen once per voice (Fast Track,
4500–6500 Hz in 250 Hz steps). Each token then uses the best ceiling within one step of it. A vowel's value is the
median over 35–65% of its duration.

**Evidence.** In the splice test, the middle 60% of a native vowel is replaced by the same speaker's
minimal-pair partner: 596 spliced words, plus as many same-vowel controls. The question is which vowel each
pipeline reports.

| Pipeline | Follows the spliced vowel | Notes |
|---|---|---|
| Burg, ceiling per speaker | 84% | same as its same-vowel control (84%) |
| The original page's LPC | 77% | |
| SPARC articulators | 59% | |
| Phoneme posteriors (wav2vec2) | 38% | 93% on natives |
| WavLM Base+ layer 10 | 24% | 98% on natives |

Burg costs 0.018 s of CPU per second of speech.

**Files.** `results/transplant*.csv`, `results/native_placement*.csv`, `results/report.md`, `results/timing_cpu.json`.
Remade by `uv run python -m pm.transplant`, `uv run pm evaluate` and `uv run pm report`.

## 2. Neural models only find the vowel

**Decision.** A CTC phoneme aligner (facebook/wav2vec2-xlsr-53-espeak-cv-ft with espeak-ng phonemes) finds where
the vowel is. It never decides which vowel was said.

**Evidence.** The same splice test (decision 1). Models that know the word report the word's vowel, so a learner
who says ɪ in "sheep" would be told iː.

## 3. Calibrate from read speech, not anchor words

**Decision.** Normalise each voice over many vowels of read speech, using z-scores of log F1–F3 (Lobanov). Anchor
words are not used.

**Evidence.** Calibration was tested on 40 Common Voice speakers: fit on three of и э а о у, test on the other two.
The error is the distance of the held-out vowels from where natives put them.

| Method | Error (vowel gaps) |
|---|---|
| The original page's single factor | 1.34 |
| Uncalibrated | 1.48 |
| Burg + normalising over the speaker's own speech | 0.47 |

Anchor words never beat normalisation alone, for any pipeline. With two takes per anchor vowel, the page's
calibration shift alone wanders by 0.93 of a vowel gap.

**Files.** `results/russian_calibration*.csv`, from `uv run pm evaluate`.

## 4. Native distributions as targets

**Decision.** Each of the 11 stressed RP monophthongs is a 2-D Gaussian on the chart, fitted to the 16 natives'
tokens. Each speaker is calibrated from their own reading of VCTK sentences 1–24. The ovals show 50% of the natives'
tokens (χ² 1.386); the dashed lines show 95% (χ² 5.991).

**Evidence.** Hand-picked point targets from small studies were the original page's main weakness. Counts per
vowel: iː 560, ɪ 1002, e 978, æ 620, ʌ 544, ɑː 231, ɒ 634, ɔː 454, ʊ 129, uː 343, ɜː 171.

**Files.** `results/tutor_targets.json`, from `uv run pm tutor build`.

## 5. Grade as a minimal-pair decision

**Decision.** The headline grade asks whether the take is closer to its own vowel than to its partner (sheep or
ship), as a probability with equal priors. It does not ask whether the take is inside the vowel's ellipse.

**Evidence.** Held-out natives, graded through the page's own code:

| Measure | Result |
|---|---|
| Minimal pair right | 81.6% (the evaluation's 81.7%) |
| Inside their own vowel's 95% ellipse | 91.5% |
| Also inside the partner's 95% ellipse | 64.8% |
| Right vowel out of all 11 | 50.8% |

Running-speech vowels overlap too much for "inside the ellipse" to mean "right".

**Files.** `results/tutor_validation.csv`, from `uv run pm tutor validate`.

## 6. Hints only for uncertain takes; overshoots called overshoots

**Decision.** A hint is shown only when the take is not clearly on its own side: outside the central 50%, and
either below 75% for its own vowel or outside the 95% range without being an overshoot. A take beyond the native
range on the far side from the partner is reported as going further than the natives, not as an error.

**Evidence.** When the page was tried with Windows text-to-speech voices, a strong iː was told to "open your jaw".
That is wrong advice for an overshoot. The natives' targets come from running speech, and practice words in a
carrier phrase are said more carefully.

## 7. Calibrate from the learner's Russian, through a bridge

**Decision.** The default calibration comes from the learner's native Russian, read as 16 short takes. There are
five word lists of и ы э а о у, each read twice, and six sentences. The steps:
- Keep и ы э а о у after hard consonants only (a soft consonant fronts э а о у). и and ы are always kept.
- Compute the voice offset c: the learner's Russian vowel means minus 40 native Russian speakers' means, averaged
  over vowels, in log F1–F3.
- The English frame is the native English mean plus c, with the native English SD.
- Both native groups are averaged per gender first, then across the two genders.

**Why.** The user is a native Russian speaker who wants to know how their English sounds. A calibration from
their own English uses that English's own average and spread. It keeps the contrasts between vowels but hides any
shift or squeeze of the whole English system.

**Evidence.**

| Check | Result |
|---|---|
| Natives' own z-scores | 81.6% pairs right |
| Each speaker's own mean with the natives' average spread | 81.5% |
| An offset frame with the natives' spread | 80.9% |
| Chart movement on re-reading, 5 tokens per vowel | 0.29 of a vowel gap (90th percentile 0.44), so the lists are read twice (about 0.2) |
| Sampling uncertainty of the bridge itself | 0.17 of a vowel gap |
| Live check | 25 clips from one Common Voice speaker through the server's code gave exactly the frame computed from stored features |

The first three rows grade natives with different chart frames: replacing a speaker's own spread with the natives'
average spread costs almost nothing.

**Untested assumption.** The Russian and English groups have the same average voice. No one in the data speaks
both, so it cannot be checked. The page says so.

**Files.** `results/tutor_bridge.json`, from `uv run pm tutor validate`. Code: `src/pm/tutor/bridge.py`.

## 8. Keep the English calibration as an option and compare

**Decision.** If the learner also reads the English passage, the page can switch between the two calibrations. It
also shows how the learner's English system as a whole sits against what their Russian predicts: position and
spread, with 90% intervals that resample both the learner's tokens and the bridge's speakers.

**Evidence.** Decision 7's "Why": only the comparison can show the shift that an English-only calibration hides.

## 9. Russian native vowels drawn as centres

**Decision.** Russian native vowels appear on the chart as centre points with Cyrillic labels, not as ellipses.

**Evidence.** Common Voice recordings are crowd-sourced, with many microphones and rooms, so their 50% ellipses are
far wider than the studio-recorded English ones. Drawing them would compare recording conditions as much as
vowels. Their centres through the bridge, with the nearest English vowel and the distance in vowel gaps:

| Russian | Nearest English | Distance |
|---|---|---|
| и | iː | 0.45 |
| ы | ɪ | 0.67 |
| э | ɪ | 0.52 |
| а | ɜː | 0.31 |
| о | ɒ | 0.86 |
| у | ɔː | 1.23 |

у sits far back of English uː, which is fronted in modern Southern English.

**Figure.** `results/figures/tutor_bridge.png`.

## 10. Calibration stays: it measurably helps

**Decision.** Keep calibration.

**Evidence.** Held-out natives, graded on sentences 25 onwards with Gaussian vowel models fitted on the other
speakers in the same frame:

| Calibration | Pair right (F1+F2) | Right of 11 | Top 3 of 11 |
|---|---|---|---|
| None, fixed 5500 Hz ceiling | 77.3% | 39.1% | 79.8% |
| None, best ceiling per token | 77.3% | 40.3% | 79.9% |
| Ceiling per speaker only | 78.7% | 41.7% | 81.3% |
| Full calibration (the page) | 81.6% | 50.9% | 85.8% |

With no calibration, men lose more than women (75.2% against 79.1% pairs right). These natives all share one
accent and similar voices, so this is the smallest benefit to expect. The further a voice is from the average,
the more calibration matters (not measured separately).

**Files.** `results/tutor_calibration_value.csv`, from `uv run pm tutor evidence`. Figure:
`results/figures/tutor_calibration_value.png`.

## 11. Add length and movement; show the top 3 of all 11 vowels

**Status (2026-12-17).** Built, but not as one model: movement and F3 joined the decision (decision 16), and length
became a separate contrast between the learner's two words (decision 17), which answers the open question below.
The page leads with "sounds most like" (top 3 of all 11).

**Proposal.**
- Decide with F1 and F2 plus vowel duration, F3, and how F1 and F2 move from 20% to 80% of the vowel.
- Lead with "sounds most like" over all 11 vowels, as the top 3 with probabilities.
- Keep the minimal pair as the exercise.

**Evidence.** Same test as decision 10:

| Features | Pair right | Right of 11 | Balanced | Top 3 |
|---|---|---|---|---|
| F1+F2 | 81.6% | 50.9% | 53.0% | 85.8% |
| + F3 | 82.0% | 51.9% | 53.0% | 86.2% |
| + duration | 85.2% | 59.8% | 60.2% | 88.5% |
| + movement | 83.7% | 51.6% | 56.8% | 87.2% |
| all | 86.8% | 59.4% | 62.6% | 89.6% |

"Balanced" is the mean of per-vowel recall. Recall gains with all features are biggest for the vowels formants
confuse most: ʌ 24% → 49%, uː 26% → 47%, ʊ 33% → 52%, ɜː 61% → 80%. Even so, a single "this is vowel X" label is
right only about 6 times in 10 on natives. That is why the top 3 is shown, not one label.

**Open question.** Duration was normalised by each speaker's passage. Practice words in a carrier phrase are
slower and stressed, so their durations need their own reference. One option is the learner's own takes of the
pair (sheep against ship). Native recordings of the carrier phrases would be better.

**Files.** `results/tutor_calibration_value.csv`, `results/tutor_vowel_recall.csv`. Figure:
`results/figures/tutor_vowel_recall.png`.

## 12. "Hear it moved": resynthesis of the learner's own take

**Status (2026-12-17).** Built. Clicking anywhere on the chart plays the selected take (by default the last) with its
vowel moved to that point; "▶ Yours, moved to X" does the same for the target's centre. `POST /api/move` does it in
`Analyzer.move`, which measures the moved vowel again and returns where it landed. The page draws the clicked point
(×), where it landed (□), and says how far apart they are in vowel gaps, so a move the method cannot reach is not
passed off as reached. When the length of the pair is off (decision 17), the button also stretches the vowel to the
natives' contrast, with PSOLA (`stretch_vowel`: Praat Manipulation and a DurationTier on the vowel only, 10 ms
crossfades at the joins). Checks:
- `test_move_goes_where_asked_and_says_where_it_landed`: a synthetic take moved to a point lands within 35% of its
  original distance; a 1.5× stretch adds half the vowel's length; a bad span is refused.
- In the page, a text-to-speech "ship" clicked towards iː landed close to the point (F1 ×1.08, F2 ×1.38); its "sheep"
  moved to native iː with a 1.47× stretch landed 0.56 vowel gaps away, which the page said.

The original proposal follows. The method is in `src/pm/tutor/resynth.py`:
- Recover the voice source with an LPC inverse filter.
- Scale F1 and F2 and filter the source with the scaled formants.
- Change only the band below the analysis ceiling, inside the vowel, with 25 ms fades. Consonants and
  everything above the ceiling stay the speaker's own recording.

**Evidence.** 132 native tokens (12 per vowel, at least 80 ms long, sentences 25 onwards) were moved to their
partner's centre and measured again with the same tracker:

| Measure | Result |
|---|---|
| Asked move, median | 1.73 vowel gaps |
| Landed from the target, median | 0.27 vowel gaps |
| Within half a vowel gap | 80% |
| Share of the asked move achieved, mean | 105% |
| Graded as the partner afterwards | 97% (84% were graded as their own vowel before) |
| Time per token | under 0.1 s, including reading the file and two measurements |

A unit test moves a synthetic vowel by known factors and checks the result within 5%.

**Caveat.** This shows that the tracker sees the move, not that a listener hears the partner vowel. The
resynthesis and the tracker both use Burg formants, so the check is partly circular. A listening test is needed.

**Files.** `results/tutor_resynth_check.csv`, from `uv run pm tutor evidence`. Figure:
`results/figures/tutor_resynth.png`. Test: `test_shift_vowel_moves_formants_and_keeps_the_rest`.

## 13. Tongue and lips as a schematic

**Status (2026-12-17).** Built, under the chart, titled "Mouth view (a drawing, not a measurement)". It reuses the
original page's geometry (palate, tongue curve, jaw drop, lips, front view of the lips). It draws the take's tongue
(filled), the target's (blue dashed) and the clicked point's (dotted). The mapping from chart to drawing:
- An affine least-squares fit from the 11 native vowel centres on the chart to the original page's textbook tongue
  positions (backness, height), plus inverse-distance-weighted residuals so each native centre lands on its textbook
  position exactly.
- Lips come from the target vowel's rounding, never from the take, and the text under the drawing says why.
- One line of advice compares the take's tongue with the target's when they differ by more than 0.12 of the drawing's
  range in height or backness.

The original proposal follows.

**Proposal.** Bring back the original page's mouth view, driven by the take's chart position: tongue height from
F1, front–back from F2. Lip rounding is shown from the target vowel's known rounding, not measured. The view is
labelled as a schematic.

**Evidence.**
- Formants do not identify articulation uniquely: rounding the lips lowers F2 just as backing the tongue does.
- The articulatory model tested (SPARC, tier 2) followed only 59% of spliced vowels, against 84% for formants.
- SPARC's tongue chart merges most vowels.

So a measured tongue position would be less trustworthy than the chart it illustrates.

**Files.** `results/transplant*.csv`, `results/report.md` (from the evaluation).

## 14. Privacy

**Decision.**
- The server listens on 127.0.0.1 only and keeps no audio.
- The calibration lives in the browser's localStorage.
- "Download my recordings" saves a zip of the takes and a manifest to the learner's computer, nothing more.
- Learner recordings go in `recordings/`, which is git-ignored.
- The stored bridge has no speaker ids.

## 15. Licence

**Decision.** PolyForm Noncommercial 1.0.0, added as a plain commit on `main` (a80273c) rather than by rewriting
history. The code published before it had no licence, so it already granted no rights.

Third-party terms still apply:
- VCTK is CC BY 4.0, so attribution is needed for the derived results.
- Common Voice is CC0.
- parselmouth, phonemizer and espeak-ng are GPL-3.0 or later, which matters if they are ever bundled and
  distributed with this code.

## 16. Decide with F1–F3 and movement; leave duration out of the decision

**Decision.** The verdict and "sounds most like" come from one Gaussian per vowel over 7 features, all in the
learner's calibrated frame: z log F1, F2 and F3 at the vowel's middle, and how F1 and F2 change from 20% to 50% and
from 50% to 80% of the vowel. Covariances are shrunk towards the identity (`QDA_REG` 0.02) and priors are equal. The
chart still shows the 2-D F1–F2 ellipses, so the page says when the chart alone would have decided otherwise.

**Evidence.** Held-out native speakers, calibrated, 3,152 tokens (`tutor_calibration_value.csv`):

| Features | Pair right | Right of 11 | Balanced | Top 3 |
|---|---|---|---|---|
| F1+F2 (the chart) | 81.6% | 50.9% | 53.0% | 85.8% |
| F1+F2+F3+movement (the decision) | 84.0% | 53.0% | 57.3% | 87.5% |
| all, with duration | 86.8% | 59.4% | 62.6% | 89.6% |

The page's own code path (`uv run pm tutor validate`, every speaker held out) gives 84.0% pairs right, 52.7% right
of 11 and 87.4% top 3, against 81.6% pairs for the chart alone. The stored model matches scikit-learn's
`QuadraticDiscriminantAnalysis` on the same data (`test_decision_model_is_the_evidence_qda`; the covariance divides by
n, as scikit-learn does).

**Why duration is left out.** Its gain was measured on read sentences, with durations normalised by each speaker's
passage. Practice words come in a carrier phrase ("Say ___ again."), where vowels are slower and stressed, so an
absolute duration from one would be judged against the wrong reference. Length is handled as a contrast instead
(decision 17).

**Files.** `results/tutor_calibration_value.csv`, `results/tutor_validation.csv`; `results/tutor_targets.json` key
`quality`. Commands: `uv run pm tutor evidence`, `uv run pm tutor build`, `uv run pm tutor validate`.

## 17. Length as a contrast between the learner's two words

**Decision.** For the pairs where natives reliably make one vowel longer, the page compares the learner's two words
with each other, not with an absolute duration:
- Each take's vowel duration is taken relative to the rest of its carrier phrase: log of the vowel's duration minus
  log of the mean duration of the other phones in "Say ___ again." (`rel_duration`; at least 3 other phones).
- The learner's contrast is the difference of the mean `rel_duration` of the two words' takes.
- It is compared with natives' within-speaker contrast: for each speaker, the mean log duration of vowel a minus that
  of vowel b, from read sentences.
- A pair counts as a length cue when the natives' 10th and 90th percentiles have the same sign and the mean is at
  least 0.2 in log units (a ratio of about 1.22).

**Evidence.** 16 speakers (`tutor_length.csv`):

| Pair | Natives' ratio, mean | 10th–90th percentile | Speakers in that direction | Cue |
|---|---|---|---|---|
| iː / ɪ | iː 1.54× longer | 1.38×–1.66× | 16 of 16 | yes |
| ʌ / ɑː | ɑː 1.53× longer | 1.40×–1.72× | 16 of 16 | yes |
| ɒ / ɔː | ɔː 1.46× longer | 1.27×–1.68× | 16 of 16 | yes |
| ʊ / uː | uː 1.66× longer | 1.39×–1.89× | 16 of 16 | yes |
| e / æ | about equal (0.97×) | 0.91×–1.05× | 12 of 16 | no |
| ɔː / ɜː | ɜː 1.16× longer | 1.01×–1.31× | 14 of 16 | no: under the 1.22× threshold |

Russian has no vowel length contrast, so this is the one cue the page can name that formants cannot show. When the
learner's difference is smaller than natives' 10th percentile, the page says to make the long word longer (or the
short one shorter), and "▶ Yours, moved to X" also stretches the vowel towards natives' mean contrast, by 0.6× to 2×
(decision 12). A difference larger than natives' is not flagged. For e/æ and ɔː/ɜː the page says length does not
tell the two apart.

**Caveat.** The native contrast comes from read sentences, the learner's from carrier phrases. A ratio of durations
should carry over better than absolute durations, but this has not been measured on native carrier phrases.

**Files.** `results/tutor_length.csv` (`uv run pm tutor evidence`); `results/tutor_targets.json` key `length`. Test:
`test_stored_targets_have_the_decision_and_length`.

## 18. Native example words

**Decision.** Clicking a vowel's symbol on the chart, or "▶ Native X", plays one word with that vowel, from a woman
and a man in turn. A woman's comes first when the learner's formant ceiling is 5500 Hz or more, a man's otherwise.
`uv run pm tutor examples` cuts them from VCTK sentences:
- Candidates: the vowel's tokens graded as their own vowel in that speaker's own frame by the decision model
  (decision 16), at least 90 ms long, in a plain word (3–8 lowercase letters, or capitalised only as a sentence's first
  word), and with an aligner confidence at least the median for that vowel.
- Among words within 0.1 of the best probability (and at least 0.5 when any is), the shortest word wins, then the
  highest probability.
- The cut runs from 40 ms before the word to 60 ms after, with 10 ms fades, normalised.

**Why a per-vowel confidence cut.** A fixed cut (−1.5) left ɒ, ɔː, ʊ and ɜː with no examples: the aligner's median
confidence is −8.4 for ɒ, −3.5 for ɔː and −2.1 for ɜː, far below the other vowels'. It is less sure of these vowels
for everyone, so the cut is relative.

**Result.** iː see/need, ɪ his/this, e end/end, æ man/act, ʌ must/club, ɑː ask/ask, ɒ long/long, ɔː war/war,
ʊ took/look, uː two/new, ɜː work/first (woman/man). The weakest is the man's ʊ in "look" (probability 0.23 of being
ʊ, the best that man's tokens allowed); the woman's "took" is 0.59. All others are 0.75 or more.

**Files.** `results/tutor_examples/` (git-ignored: it is VCTK audio, CC BY 4.0, credited in the page and in
`index.json`). The index keeps no speaker ids. Route: `GET /api/example/{vowel}/{F|M}`.

## 19. A synthetic vowel before the first take

**Decision.** Before the learner has a take of the current word, clicking the chart plays a synthetic steady vowel
at that point, so the chart can be explored by ear from the start:
- F1 and F2 come from the point in the learner's frame; F3 from the frame's mean F3 (at least F2 + 300 Hz); F4 and
  F5 from the formant ceiling.
- Pitch is the learner's median pitch measured during calibration. A calibration saved before pitch was measured
  falls back to 120 Hz or 200 Hz by formant ceiling, and the page says the pitch is a typical one, not theirs.

**Evidence.** `test_synth_vowel_sits_at_the_point` checks that the formants asked for are the point's and that the
sound's pre-emphasised spectrum peaks at F2 (within 8% plus half the pitch). Burg tracking is not used for this check:
on sparse synthetic spectra it often reports a spurious pole between F1 and F2.

**Caveat.** It is a buzzy, steady vowel. It shows where a point is, not how the learner's own voice would sound
there; once a take exists, clicks move the take instead (decision 12).

---

## What is not measured

- **Agreement with a listener on learner speech.** Every number above comes from natives. Whether the page's
  verdict on a learner's vowel matches what a person hears is the main open question. `RECORDING_PROTOCOL.md` and
  `tools/label.html` set up a blind labelling test; the learner's own recordings ("Download my recordings") can
  feed it.
- **The bridge's assumption** that Russian and English native groups share an average voice.
- **How resynthesised vowels sound** to a listener, moved or stretched.
- **Whether the mouth drawing helps** a learner to move their tongue, or misleads them.
- **Practice words in a carrier phrase** against the running speech the targets come from, for both the vowel
  quality and the length ratios (decision 17).
- **Microphone recording in the page.** Only file upload is tested here. The user's own recordings did calibrate
  and grade on 2026-12-17.
