"""The published report page: results/site/index.html (+ figures), built from results/report_data.json.

  uv run python -m pm.page
"""

from __future__ import annotations

import html
import json
import shutil

from .paths import RESULTS, ensure

SITE = RESULTS / "site"

LABEL = {
    "burg_fasttrack_spk": "Burg formants, ceiling per speaker",
    "burg_fasttrack": "Burg formants, ceiling per token",
    "burg_5500": "Burg formants, fixed 5500 Hz",
    "lpc_page": "The current page's LPC",
    "wavlm_base_local_L4": "WavLM Base+ L4, vowel only",
    "sparc_ema_lda": "SPARC articulators",
    "wavlm_large_L12": "WavLM-Large L12",
    "posteriors": "Phoneme posteriors (wav2vec2)",
    "wavlm_base_L10": "WavLM Base+ L10",
}
HERO = ["burg_fasttrack_spk", "lpc_page", "wavlm_base_local_L4", "sparc_ema_lda", "wavlm_large_L12", "posteriors",
        "wavlm_base_L10"]
TIER = {0: "tier 0", 1: "tier 1", 2: "tier 2"}


def e(x) -> str:
    return html.escape(str(x))


def pct(v) -> str:
    return f"{100 * v:.0f}%"


def main() -> None:
    d = json.loads((RESULTS / "report_data.json").read_text(encoding="utf-8"))
    ensure(SITE / "figures")
    for f in d["figures"].values():
        shutil.copy(RESULTS / f, SITE / f)
    T = {r["space"]: r for r in d["transplant"]}
    N = {r["space"]: r for r in d["native"]}
    R = {r["space"]: r for r in d["russian"]}
    S = {}
    for r in d["shift_spread"]:
        k = (r["space"], int(r["tokens_per_vowel"]))
        S[k] = min(S.get(k, 9), r["shift_spread_sep"])
    cost = {}
    for c in d["cost"]:
        cost.setdefault(c["cost_key"], c)
    rec = d["recommended"]
    loc = d["best_local"]
    syn = {(r["method"], r["k"]): r for r in d["synthetic_summary"]}
    f0 = {r["method"]: r for r in d["synthetic_f2_by_f0"]}
    n_hyb = sum(r["tokens"] for r in d["transplant"] if r["space"] == rec)
    worst = min(T, key=lambda s: T[s]["follows_chart"])

    rows = "".join(f"""
<div class="hr" title="{e(LABEL[s])}: {pct(N[s]['pair_acc'])} on natives, {pct(T[s]['follows_chart'])} when the vowel is swapped">
  <div class="hn">{e(LABEL[s])}<small>{TIER[N[s]['tier']]}</small></div>
  <div class="hb"><span class="tr"><i class="nat" style="width:{100 * N[s]['pair_acc']:.1f}%"></i></span><b>{pct(N[s]['pair_acc'])}</b></div>
  <div class="hb"><span class="tr"><i class="{'sw bad' if T[s]['follows_chart'] < 0.5 else 'sw'}" style="width:{100 * T[s]['follows_chart']:.1f}%"></i></span><b>{pct(T[s]['follows_chart'])}</b></div>
</div>""" for s in HERO)

    def num(v, fmt):
        return "–" if v is None or v != v else format(v, fmt)

    costrows = "".join(
        f"<tr><td>{e(k)}</td><td>{TIER[c['tier']]}</td><td>{num(c.get('params_m'), '.0f')}"
        f"{'M' if c.get('params_m') else ''}</td><td>{num(c.get('gpu_s_per_s'), '.3f')}</td>"
        f"<td>{num(c.get('cpu_s_per_s'), '.3f')}</td></tr>" for k, c in cost.items())
    verdict_rows = "".join(
        f"<tr><td>{e(v['metric'])}</td><td>{e(v['best'])} ({v['best_value']:.2f})</td>"
        f"<td>{e(v['cheapest_tied'])}, tier {v['cheapest_tier']}</td></tr>" for v in d["verdicts"])

    page_cal = R["lpc_page"]["page_method"]
    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Pronunciation pipeline evaluation</title>
<meta name="claude:search" content="An evaluation report comparing ways to place a learner's English vowel on a vowel chart: formant trackers, self-supervised speech models and articulatory inversion. It shows held-out native-speaker scores, a spliced-vowel test of whether each method hears the vowel or guesses it from the word, calibration error and compute cost, with charts and a recommendation. A research write-up in the style of a benchmark report.">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Inter+Tight:wght@700&family=Inter:wght@400;600&display=swap" rel="stylesheet">
<style>
:root{{color-scheme:light dark;--bg:light-dark(#ffffff,#0f1714);--ink:light-dark(#14201c,#e9efe9);--mut:light-dark(#4f5d58,#a7b3ad);--rule:light-dark(#dfe5e2,#2a3632);--g:#00463c;--lime:#e6f5c8;--coral:#ff6f59;--paper:#ffffff}}
:root[data-theme=light]{{color-scheme:light}}:root[data-theme=dark]{{color-scheme:dark}}
*{{box-sizing:border-box;min-width:0}}
html{{scroll-padding-top:72px}}
body{{margin:0;background:var(--bg);color:var(--ink);font:16px/1.55 Inter,system-ui,"Segoe UI",sans-serif;overflow-x:clip}}
h1,h2,h3{{font-family:"Inter Tight",Inter,system-ui,sans-serif;font-weight:700;line-height:1.08;margin:0}}
h1{{font-size:clamp(32px,5vw,52px);max-width:20ch}}
h2{{font-size:clamp(24px,3vw,32px);margin-bottom:14px}}
h3{{font-size:18px;margin:22px 0 6px}}
p,li{{max-width:70ch}}
a{{color:inherit}}
.band{{padding-block:clamp(28px,4vw,64px);padding-left:max(5vw,16px,env(safe-area-inset-left,0px));padding-right:max(5vw,16px,env(safe-area-inset-right,0px))}}
.wrap{{max-width:1240px;margin:0 auto}}
.hero{{background:var(--g);color:#fff}}
.hero p{{color:#d5e6df}}
.kick{{font-size:15px;color:var(--lime);margin:0 0 12px}}
.lead{{font-size:18px;margin:18px 0 0}}
.chart{{margin-top:30px;display:grid;gap:10px}}
.legend{{display:flex;flex-wrap:wrap;gap:8px 22px;font-size:14px;color:#d5e6df}}
.legend span::before{{content:"";display:inline-block;width:14px;height:10px;border-radius:3px;margin-right:7px;vertical-align:0}}
.legend .l1::before{{background:rgba(255,255,255,.34)}}.legend .l2::before{{background:var(--lime)}}.legend .l3::before{{background:var(--coral)}}
.hr{{display:grid;grid-template-columns:minmax(0,15em) minmax(0,1fr) minmax(0,1fr);gap:6px 18px;align-items:center;padding:8px 0;border-top:1px solid rgba(255,255,255,.16)}}
.hn{{font-weight:600;font-size:15px}}.hn small{{display:block;font-weight:400;color:#a9c7bc;font-size:13px}}
.hb{{display:flex;align-items:center;gap:8px}}
.tr{{flex:1;display:block;padding-block:4px;background:linear-gradient(90deg,transparent calc(50% - 1px),rgba(255,255,255,.45) calc(50% - 1px),rgba(255,255,255,.45) 50%,transparent 50%)}}
.hb i{{display:block;height:12px;border-radius:0 4px 4px 0}}
.hb .nat{{background:rgba(255,255,255,.34)}}.hb .sw{{background:var(--lime)}}.hb .bad{{background:var(--coral)}}
.hb b{{flex:none;width:3em;font-weight:600;font-size:14px;font-variant-numeric:tabular-nums}}
.colh{{display:grid;grid-template-columns:minmax(0,15em) minmax(0,1fr) minmax(0,1fr);gap:18px;font-size:13px;color:#a9c7bc}}
.figs{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,190px),1fr));border-top:1px solid rgba(255,255,255,.3);margin-top:34px}}
.figs div{{padding:16px 16px 0 0}}.figs strong{{display:block;font:700 clamp(28px,3.4vw,40px)/1 "Inter Tight",Inter,sans-serif;color:var(--lime)}}
.figs span{{font-size:14px;color:#d5e6df}}
nav.scroll{{display:flex;gap:18px;white-space:nowrap;border-bottom:1px solid var(--rule);font-size:15px;padding-block:12px}}
nav.scroll a{{text-decoration:none;color:var(--mut);flex:none}}nav.scroll a:hover,nav.scroll a:focus-visible{{color:var(--ink)}}
@media(min-width:900px){{nav.scroll{{position:sticky;top:0;background:var(--bg);z-index:2}}}}
section.band{{border-bottom:1px solid var(--rule)}}
.steps{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,260px),1fr));gap:0 32px;margin-top:8px}}
.steps div{{border-top:3px solid var(--g);padding-top:12px;margin-top:18px}}
:root[data-theme=dark] .steps div{{border-top-color:var(--lime)}}
@media(prefers-color-scheme:dark){{:root:not([data-theme=light]) .steps div{{border-top-color:var(--lime)}}}}
.steps h3{{margin-top:0}}
figure{{margin:22px 0 0}}
figure img{{display:block;max-width:100%;height:auto;background:var(--paper);border-radius:10px;padding:12px;border:1px solid var(--rule)}}
figcaption{{font-size:14px;color:var(--mut);margin-top:8px;max-width:80ch}}
.two{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,420px),1fr));gap:8px 40px;align-items:start}}
.scroll{{overflow-x:auto}}
table{{border-collapse:collapse;width:100%;font-size:15px;margin-top:12px}}
th,td{{text-align:left;padding:8px 12px 8px 0;border-bottom:1px solid var(--rule);vertical-align:top}}
th{{font-weight:600;color:var(--mut);font-size:14px}}
td:nth-child(n+3){{font-variant-numeric:tabular-nums}}
.big{{font:700 clamp(28px,3.4vw,40px)/1 "Inter Tight",Inter,sans-serif;color:var(--g)}}
:root[data-theme=dark] .big{{color:var(--lime)}}
@media(prefers-color-scheme:dark){{:root:not([data-theme=light]) .big{{color:var(--lime)}}}}
.facts{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,220px),1fr));gap:18px 32px;margin-top:18px}}
.facts p{{margin:6px 0 0;font-size:15px;color:var(--mut)}}
code{{font-size:14px;overflow-wrap:anywhere}}
@media(max-width:640px){{.hr,.colh{{grid-template-columns:minmax(0,1fr) minmax(0,1fr)}}.hn{{grid-column:1/-1}}.colh span:first-child{{display:none}}}}
@media(max-width:600px){{table{{font-size:13px}}}}
</style>
</head>
<body>
<header class="hero band"><div class="wrap">
<p class="kick">Pronunciation map v2 · evaluation of 23 vowel-placement pipelines</p>
<h1>Formants hear the vowel. The big speech models guess it from the word.</h1>
<p class="lead">On native speakers the large self-supervised models look nearly perfect, but splice an ɪ into "sheep" and the best of them usually still answers iː. A learner would be told they got it right. Praat Burg formants follow the sound as well as the control, at almost no cost. Build v2 on them, and fix the calibration, which is what makes the current dot jump.</p>
<div class="chart" id="hero-chart">
  <div class="legend"><span class="l1">tells minimal pairs apart on natives</span><span class="l2">picks the vowel actually spliced in</span><span class="l3">worse than a coin toss</span></div>
  <div class="colh"><span></span><span>Held-out native speakers (pair test)</span><span>Spliced-in partner vowel (line = coin toss)</span></div>
  {rows}
</div>
<div class="figs">
  <div><strong>{pct(T[rec]['follows_chart'])}</strong><span>of spliced-in vowels followed by Burg formants (control {pct(T[rec]['self_control'])})</span></div>
  <div><strong>{pct(T[worst]['word_full'])}</strong><span>of the time {e(LABEL[worst])} names the word's vowel instead</span></div>
  <div><strong>{page_cal:.2f}</strong><span>vowel-distances off after the page's anchor calibration (Burg + passage: {R[rec]['calib_err_sep']:.2f})</span></div>
  <div><strong>{cost['burg']['cpu_s_per_s']:.3f} s</strong><span>CPU per second of speech for Burg; no model to download</span></div>
</div>
</div></header>

<nav class="scroll band" style="padding-block:12px" aria-label="Sections"><a href="#build">What to build</a><a href="#hear">Hear or guess</a><a href="#calibration">Calibration</a><a href="#natives">Native speakers</a><a href="#synthetic">Synthetic vowels</a><a href="#cost">Cost</a><a href="#method">Method and caveats</a><a href="#next">Next</a></nav>

<section class="band" id="build"><div class="wrap">
<h2>What to build</h2>
<p>The cheapest pipeline that listens is also the best at listening. The expensive models only win where knowing the word is enough, which is never the case for a learner.</p>
<div class="steps">
<div><h3>Measure with Burg formants</h3><p>Praat's Burg tracker with the ceiling chosen per speaker from 4500–6500 Hz (Fast Track). It follows a spliced-in vowel {pct(T[rec]['follows_chart'])} of the time, as often as it keeps a same-vowel splice ({pct(T[rec]['self_control'])}); the page's LPC follows {pct(T['lpc_page']['follows_chart'])}.</p></div>
<div><h3>Calibrate from a passage, not three words</h3><p>Normalise each speaker over a short read passage (z-scores of log F1–F3). Anchor words made calibration worse for every pipeline, and with two takes per vowel the page's shift alone wanders by {S[('lpc_page', 2)]:.2f} of the distance between neighbouring vowels.</p></div>
<div><h3>Grade against people, as a pair decision</h3><p>Targets are the spread of 16 native speakers, not a point. Native vowels overlap: {pct(N[rec]['false_accept'])} of tokens fall inside their minimal-pair partner's 95% ellipse. So grade "closer to sheep or to ship", which is right {pct(N[rec]['pair_acc'])} of the time on natives' running speech.</p></div>
<div><h3>Keep big models out of grading</h3><p>Use a phoneme model only to check that the right word was read and to find the vowel. Fed only the vowel, the best small model ({e(LABEL[loc])}) follows {pct(T[loc]['follows_chart'])} of splices: less than formants, at {cost['wavlm_base']['params_m']:.0f}M parameters.</p></div>
</div>
</div></section>

<section class="band" id="hear"><div class="wrap">
<h2>Does it hear the vowel, or guess it from the word?</h2>
<p>Native speakers say the dictionary vowel, so on native speech a model that recognises the word scores as well as one that listens. To separate the two, the middle 60% of a vowel was replaced by the same speaker's minimal-pair partner (ɪ into a word with iː): {n_hyb} spliced words, plus as many same-vowel splices as a control. Every measurement window lies inside the spliced part; the word, its consonants and the vowel's edges stay the original's.</p>
<figure><img src="{d['figures']['transplant']}" alt="Dot plot of 23 pipelines: share of spliced-in partner vowels followed, against a same-vowel control. Burg formants follow about 85%, matching their control; deep WavLM layers and phoneme posteriors fall below 50%." width="1500" loading="lazy"><figcaption>Blue: tied with the best (paired bootstrap over 16 held-out speakers). Orange: worse. Grey: same-vowel control. The deeper the layer, the more it trusts the word: WavLM Base+ layer 4 follows {pct(T['wavlm_base_L4']['follows_chart'])}, layer 10 only {pct(T['wavlm_base_L10']['follows_chart'])}.</figcaption></figure>
</div></section>

<section class="band" id="calibration"><div class="wrap">
<h2>Why the page's dot jumps</h2>
<p>The page calibrates with one factor from a few Russian anchor words. On 40 Common Voice speakers, calibrating on three of и э а о у and testing on the other two, the page's method leaves a held-out vowel {page_cal:.2f} of a neighbouring-vowel distance from where natives put it (uncalibrated: {R['lpc_page']['uncalibrated']:.2f}). Burg formants normalised over the speaker's own speech: {R[rec]['calib_err_sep']:.2f}. For no pipeline did anchor words beat that normalisation alone.</p>
<div class="two">
<figure><img src="{d['figures']['shift']}" alt="Line chart: spread of the calibration shift against tokens per anchor vowel, for the page's LPC, Burg formants and vowel-only WavLM; it falls with more tokens and is highest for the page." width="1300" loading="lazy"><figcaption>How far the calibration itself moves when it is estimated from n takes of и, а, у: from {S[('lpc_page', 1)]:.2f} with one take to {S[('lpc_page', 8)]:.2f} with eight for the page's LPC; {S[(rec, 1)]:.2f} to {S[(rec, 8)]:.2f} for Burg.</figcaption></figure>
<figure><img src="{d['figures']['russian']}" alt="Dot plot per pipeline: calibration error with speaker normalisation only, and with anchor words added; anchor words never help." width="1300" loading="lazy"><figcaption>Grey: speaker normalisation only. Blue: plus the best anchor-word calibration (shift, per-dimension or the page's uniform factor). Lower is better.</figcaption></figure>
</div>
</div></section>

<section class="band" id="natives"><div class="wrap">
<h2>On native speakers the big models look best</h2>
<p>16 Southern English VCTK speakers, each held out in turn, 5,666 stressed vowels from read sentences. The deep layers separate minimal pairs almost perfectly, which the splice test shows is mostly word recognition. Among the pipelines that listen, Burg with a per-speaker ceiling separates the most.</p>
<figure><img src="{d['figures']['native']}" alt="Two-panel dot plot: minimal-pair accuracy on the chart and 11-way vowel accuracy for each pipeline, grouped by tier. WavLM Base+ layer 10 is best at 98% and 99%; formant pipelines score about 80% and 55-60%." width="1700" loading="lazy"><figcaption>Each pipeline at its best normalisation. The 11-way accuracy of formants (about {pct(N[rec]['acc_full'])}) is low because running-speech vowels overlap; the pair decision is what the tutor needs.</figcaption></figure>
<figure><img src="{d['figures']['charts']}" alt="Four vowel charts of native ellipses: the page's LPC, Burg formants, SPARC tongue position and WavLM layer 10; the last separates every vowel cleanly." width="2600" loading="lazy"><figcaption>Native vowels (central 50% of tokens). The clean WavLM chart is the word talking: it is the chart that follows only {pct(T['wavlm_base_L10']['follows_chart'])} of spliced vowels. SPARC's tongue chart, the articulatory view the page wants to show, merges most vowels; uː sits next to iː, as in modern Southern English.</figcaption></figure>
</div></section>

<section class="band" id="synthetic"><div class="wrap">
<h2>Synthetic vowels flatter the page</h2>
<p>On vowels from the page's own synthesiser, with known formants, its LPC has the smallest F2 error: {f0['lpc_page']['300']:.1f}% at 300 Hz pitch against {f0['burg_fasttrack']['300']:.1f}% for Burg Fast Track. For a short vocal tract (formants × 1.3) it makes gross F2 errors on {pct(syn[('lpc_page', 1.3)]['F2_gross_errors'])} of takes against {pct(syn[('burg_fasttrack', 1.3)]['F2_gross_errors'])}. The synthesiser is the same all-pole model the LPC assumes, so this is a best case for the page; on real speech Burg wins.</p>
<figure><img src="{d['figures']['synthetic']}" alt="Line chart of median F2 error against pitch from 90 to 300 Hz: the page's LPC 0.3 to 1.9 percent, Burg Fast Track 0.4 to 3.5, Burg 5500 Hz 0.8 to 4.2." width="1450" loading="lazy"></figure>
</div></section>

<section class="band" id="cost"><div class="wrap">
<h2>Cost</h2>
<p>Seconds of compute per second of speech (lower is faster). CPU: this desktop, {e(json.loads((RESULTS / 'timing_cpu.json').read_text())['threads'])} threads, fp32. GPU: the same machine's NVIDIA card. Every pipeline runs faster than real time, so cost does not decide this; what the model listens to does.</p>
<div class="scroll"><table><thead><tr><th>Pipeline</th><th>Tier</th><th>Size</th><th>GPU</th><th>CPU</th></tr></thead><tbody>{costrows}</tbody></table></div>
<p style="font-size:14px;color:var(--mut)">lpc_page is this harness's Python port; the page's JavaScript is faster. The vowel-only models were timed one vowel at a time, which is slower per second of audio but processes only the vowels.</p>
<h3>Best and cheapest-tied by metric</h3>
<div class="scroll"><table><thead><tr><th>Metric</th><th>Best</th><th>Cheapest tied with it</th></tr></thead><tbody>{verdict_rows}</tbody></table></div>
</div></section>

<section class="band" id="method"><div class="wrap">
<h2>Method and caveats</h2>
<div class="facts">
<div><span class="big">16</span><p>VCTK speakers from Southern England (10 women, 6 men), 5,666 stressed monophthongs, each speaker held out from the targets in turn.</p></div>
<div><span class="big">40</span><p>Common Voice Russian speakers (dev split), 6,535 stressed vowels, for calibration.</p></div>
<div><span class="big">23</span><p>pipelines in three cost tiers, each at its best of up to 16 normalisation settings.</p></div>
<div><span class="big">{n_hyb}</span><p>spliced words in the hear-or-guess test, with as many same-vowel controls.</p></div>
</div>
<ul>
<li>Alignment: espeak-ng phonemes (en-gb-x-rp, ru) and a wav2vec2 CTC aligner, 20 ms resolution; labels are dictionary vowels, primary stress only.</li>
<li>"Tied with the best": a paired bootstrap over held-out speakers of the per-speaker difference; tied when its 95% interval includes zero. Each pipeline's normalisation was chosen on the same speakers, which flatters all of them a little.</li>
<li>The splice test keeps the original vowel's edges, so it is harsher than a real error, which changes the whole vowel. It is harsher still on the vowel-only models, whose window includes those edges; formant windows do not.</li>
<li>Splices can sound unnatural, but every pipeline keeps 79–95% of same-vowel splices, so artefacts do not explain the drop.</li>
<li>Natives read sentences; practice words ("Say ___ again") should give cleaner vowels than running speech. Not measured here.</li>
<li>SPARC's articulator map was trained on one British male speaker. The Russian calibration test compares Russian with Russian; mapping a learner's Russian calibration onto English targets is untested without bilingual natives.</li>
</ul>
</div></section>

<section class="band" id="next"><div class="wrap">
<h2>Next: agreement with the ear</h2>
<p>Native speech cannot say whether a verdict on a learner's vowel matches what a listener hears. The repository has a recording page and a blind labelling page for that (<code>RECORDING_PROTOCOL.md</code>): about 15 minutes of recording per learner and 20 of labelling. Then <code>uv run pm learner score</code> reports, per pipeline, how often the chart's nearest vowel matches what raters heard and how well distance to target tracks their nativeness ratings.</p>
</div></section>
</body>
</html>
"""
    (SITE / "index.html").write_text(html_doc, encoding="utf-8")
    print(SITE / "index.html")


if __name__ == "__main__":
    main()
