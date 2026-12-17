# Pronunciation map v2: which pipeline is worth it?

## Worth the cost?

For each metric: the best pipeline, and the cheapest one that a paired test over held-out speakers cannot tell apart from it.

| metric | best | cheapest tied | all tied |
|---|---|---|---|
| follows a spliced-in partner vowel (hears, not guesses) | burg_fasttrack (0.85) | burg_fasttrack (0.85), tier 0 | burg_5500, burg_fasttrack, burg_fasttrack_spk |
| chart tells minimal pairs apart | wavlm_base_L10 (0.98) | wavlm_base_L10 (0.98), tier 1 | wavlm_base_L10 |
| vowel recognised in the full space | wavlm_base_L10 (0.99) | wavlm_base_L10 (0.99), tier 1 | wavlm_base_L10 |
| calibration from 3 Russian vowels (lower is better) | wavlm_large_L18 (0.16) | wavlm_large_L18 (0.16), tier 2 | wavlm_large_L18 |

## Does it hear the vowel, or guess it from the word?

![](figures/transplant.png)

The middle of a native vowel (20-80%) is replaced by the same speaker's minimal-pair partner (ɪ into a word with iː), or, as a control, by another token of the same vowel. follows = the chart picks the spliced-in vowel over the word's own (pair decision); full_follows = the full-space classifier names the spliced-in vowel (11-way); full_word = it names the word's vowel instead.

| space | tier | follows | control | full_follows | full_word | tokens |
|---|---|---|---|---|---|---|
| lpc_page | 0 | 77% | 86% | 55% | 13% | 596 |
| burg_5500 | 0 | 84% | 84% | 58% | 9% | 596 |
| burg_fasttrack | 0 | 85% | 84% | 61% | 10% | 596 |
| burg_fasttrack_spk | 0 | 84% | 84% | 63% | 10% | 596 |
| sparc_ema | 2 | 57% | 80% | 45% | 32% | 596 |
| sparc_ema_lda | 2 | 59% | 83% | 45% | 32% | 596 |
| ema_distilled | 1 | 52% | 79% | 34% | 36% | 596 |
| ema_distilled_lda | 1 | 50% | 81% | 32% | 38% | 596 |
| wavlm_large_L9 | 2 | 62% | 84% | 49% | 30% | 596 |
| wavlm_large_L12 | 2 | 64% | 87% | 52% | 30% | 596 |
| wavlm_large_L18 | 2 | 61% | 89% | 47% | 42% | 596 |
| wavlm_base_L4 | 1 | 69% | 84% | 49% | 26% | 596 |
| wavlm_base_L6 | 1 | 53% | 86% | 35% | 43% | 596 |
| wavlm_base_L8 | 1 | 42% | 85% | 29% | 55% | 596 |
| wavlm_base_L10 | 1 | 24% | 95% | 14% | 78% | 596 |
| wavlm_base_local_L4 | 1 | 75% | 83% | 44% | 19% | 596 |
| wavlm_base_local_L6 | 1 | 73% | 84% | 38% | 16% | 596 |
| wavlm_base_local_L8 | 1 | 66% | 81% | 32% | 16% | 596 |
| wavlm_base_local_L10 | 1 | 60% | 81% | 30% | 16% | 596 |
| wavlm_large_local_L9 | 2 | 58% | 88% | 43% | 21% | 596 |
| wavlm_large_local_L12 | 2 | 57% | 86% | 42% | 24% | 596 |
| wavlm_large_local_L18 | 2 | 63% | 88% | 41% | 22% | 596 |
| posteriors | 2 | 38% | 81% | 12% | 63% | 596 |

## Native placement (VCTK, 16 southern English speakers, each held out in turn)

![](figures/native_placement.png)

Each pipeline at its best calibration. pair = share of tokens the chart places closer to their own vowel than to its minimal-pair partner; on target = inside the own vowel's 95% ellipse; false accept = inside the partner's ellipse; J = on target - false accept; full = 11-way accuracy of shrinkage LDA in the full space; steadiness = within-vowel spread / distance between vowels on the chart (lower is steadier).

| space | tier | calibration | pair | on_target | false_accept | J | full | steadiness | missing |
|---|---|---|---|---|---|---|---|---|---|
| wavlm_base_L10 | 1 | none + none | 98% | 89% | 4% | 0.85 | 99% | 0.16 | 0% |
| wavlm_large_L18 | 2 | none + none | 95% | 88% | 11% | 0.77 | 98% | 0.17 | 0% |
| wavlm_base_L8 | 1 | z + diag | 95% | 86% | 10% | 0.75 | 98% | 0.17 | 0% |
| wavlm_large_L12 | 2 | z + none | 94% | 89% | 11% | 0.78 | 96% | 0.17 | 0% |
| wavlm_base_L6 | 1 | z + none | 94% | 90% | 14% | 0.77 | 94% | 0.19 | 0% |
| posteriors | 2 | z + none | 93% | 92% | 30% | 0.63 | 93% | 0.25 | 0% |
| wavlm_large_L9 | 2 | z + none | 89% | 89% | 21% | 0.68 | 94% | 0.19 | 0% |
| wavlm_large_local_L18 | 2 | z + none | 86% | 89% | 44% | 0.45 | 69% | 0.38 | 0% |
| wavlm_large_local_L9 | 2 | z + none | 85% | 89% | 42% | 0.47 | 75% | 0.33 | 0% |
| wavlm_base_L4 | 1 | z + none | 85% | 91% | 36% | 0.55 | 89% | 0.24 | 0% |
| wavlm_base_local_L4 | 1 | z + none | 85% | 91% | 49% | 0.41 | 66% | 0.41 | 0% |
| wavlm_large_local_L12 | 2 | z + none | 85% | 89% | 43% | 0.46 | 73% | 0.35 | 0% |
| ema_distilled_lda | 1 | z + none | 84% | 94% | 50% | 0.44 | 74% | 0.31 | 0% |
| wavlm_base_local_L6 | 1 | z + none | 83% | 90% | 57% | 0.33 | 57% | 0.50 | 0% |
| sparc_ema_lda | 2 | z + none | 83% | 94% | 51% | 0.42 | 73% | 0.33 | 0% |
| wavlm_base_local_L8 | 1 | z + none | 82% | 91% | 66% | 0.25 | 52% | 0.58 | 0% |
| burg_fasttrack_spk | 0 | z + none | 82% | 93% | 64% | 0.29 | 60% | 0.42 | 0% |
| burg_fasttrack | 0 | z + diag | 81% | 93% | 69% | 0.23 | 58% | 0.44 | 0% |
| wavlm_base_local_L10 | 1 | z + none | 80% | 91% | 77% | 0.14 | 46% | 0.64 | 0% |
| lpc_page | 0 | z + diag | 80% | 90% | 66% | 0.24 | 55% | 0.50 | 2% |
| burg_5500 | 0 | z + none | 79% | 94% | 75% | 0.19 | 55% | 0.49 | 0% |
| ema_distilled | 1 | none + diag | 78% | 94% | 63% | 0.31 | 74% | 0.52 | 0% |
| sparc_ema | 2 | none + shift | 78% | 94% | 63% | 0.32 | 73% | 0.55 | 0% |

![](figures/calibration_modes.png)

## Calibration from Russian anchor vowels (Common Voice, 40 speakers)

![](figures/russian_calibration.png)

Error = distance of a held-out vowel's mean from the native mean on the chart, as a share of the distance between neighbouring vowels (1.0 = a whole vowel away). uncalibrated = raw features; page_method = the page's calibration (one uniform factor from the anchor vowels, formants only); in_SD = the best error in units of that vowel's own spread.

| space | tier | calibration | calibrated | uncalibrated | page_method | in_SD |
|---|---|---|---|---|---|---|
| wavlm_large_L18 | 2 | none + none | 0.16 | 0.16 | – | 0.54 |
| wavlm_large_L12 | 2 | none + none | 0.18 | 0.18 | – | 0.60 |
| wavlm_base_L6 | 1 | none + none | 0.18 | 0.18 | – | 0.56 |
| wavlm_base_L8 | 1 | none + none | 0.18 | 0.18 | – | 0.54 |
| wavlm_base_L10 | 1 | none + none | 0.19 | 0.19 | – | 0.54 |
| wavlm_large_L9 | 2 | none + none | 0.19 | 0.19 | – | 0.64 |
| posteriors | 2 | z + none | 0.19 | 0.20 | – | 0.50 |
| wavlm_base_L4 | 1 | none + none | 0.20 | 0.20 | – | 0.57 |
| sparc_ema_lda | 2 | z + none | 0.22 | 0.26 | – | 0.43 |
| ema_distilled_lda | 1 | z + none | 0.22 | 0.25 | – | 0.45 |
| wavlm_large_local_L9 | 2 | z + none | 0.28 | 0.40 | – | 0.61 |
| wavlm_large_local_L12 | 2 | z + none | 0.28 | 0.39 | – | 0.60 |
| wavlm_large_local_L18 | 2 | z + none | 0.31 | 0.42 | – | 0.60 |
| wavlm_base_local_L4 | 1 | z + none | 0.36 | 0.42 | – | 0.56 |
| wavlm_base_local_L6 | 1 | z + none | 0.42 | 0.46 | – | 0.52 |
| sparc_ema | 2 | z + none | 0.43 | 0.56 | – | 0.38 |
| wavlm_base_local_L8 | 1 | z + none | 0.45 | 0.48 | – | 0.49 |
| burg_fasttrack_spk | 0 | z + none | 0.47 | 0.88 | 0.69 | 0.44 |
| wavlm_base_local_L10 | 1 | z + none | 0.48 | 0.54 | – | 0.48 |
| ema_distilled | 1 | z + none | 0.48 | 0.54 | – | 0.37 |
| burg_fasttrack | 0 | z + none | 0.50 | 0.83 | 0.75 | 0.41 |
| burg_5500 | 0 | z + none | 0.50 | 0.77 | 0.69 | 0.44 |
| lpc_page | 0 | z + none | 0.92 | 1.48 | 1.34 | 0.55 |

![](figures/shift_spread.png)

## Formant accuracy on synthetic vowels

![](figures/synthetic_f2.png)

The synthesiser is the page's own (synth.js), so this test flatters the page's LPC.

| method | k | F1_median_err | F2_median_err | F2_gross_errors | missing |
|---|---|---|---|---|---|
| burg_5000 | 1.0 | 2.804 | 1.294 | 0.176 | 0.0 |
| burg_5000 | 1.15 | 3.193 | 31.694 | 0.608 | 0.0 |
| burg_5000 | 1.3 | 2.912 | 44.132 | 0.696 | 0.0 |
| burg_5500 | 1.0 | 2.66 | 0.864 | 0.0 | 0.0 |
| burg_5500 | 1.15 | 2.753 | 1.687 | 0.343 | 0.0 |
| burg_5500 | 1.3 | 2.674 | 38.453 | 0.647 | 0.0 |
| burg_fasttrack | 1.0 | 2.509 | 0.937 | 0.059 | 0.0 |
| burg_fasttrack | 1.15 | 2.779 | 0.879 | 0.118 | 0.0 |
| burg_fasttrack | 1.3 | 2.494 | 2.553 | 0.373 | 0.0 |
| lpc_page | 1.0 | 2.657 | 0.653 | 0.0 | 0.0 |
| lpc_page | 1.15 | 2.612 | 0.539 | 0.029 | 0.0 |
| lpc_page | 1.3 | 2.707 | 0.564 | 0.137 | 0.059 |

## Cost

| pipeline | tier | params | gpu | cpu |
|---|---|---|---|---|
| lpc_page | 0 | – | – | 0.061 |
| burg | 0 | – | – | 0.018 |
| wavlm_large+sparc | 2 | 315M | 0.015 | 0.128 |
| wavlm_base | 1 | 94M | 0.006 | 0.045 |
| posteriors | 2 | 316M | 0.006 | 0.124 |
| wavlm_base_local | 1 | 94M | 0.014 | – |
| wavlm_large_local | 2 | 315M | 0.024 | – |

Seconds of compute per second of audio (lower is faster; below 1 is faster than real time).

## Agreement with the ear

Pending: record with tools/record.html, label with tools/label.html, then `uv run pm learner score --speaker NAME`.

## Native targets

![](figures/vowel_charts.png)
