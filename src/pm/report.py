"""Report: figures, results/report.md and results/report_data.json from the metric files.

"Worth the cost?" is decided with paired tests: every pipeline is scored on the same held-out speakers, so for each
metric the per-speaker difference from the best pipeline is bootstrapped. A pipeline is *tied with the best* when
the 95% interval of that difference includes zero. The recommendation is the cheapest tied pipeline.
"""

from __future__ import annotations

import json
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Ellipse  # noqa: E402

from .paths import RESULTS, ensure  # noqa: E402
from .reference import RP_MONO  # noqa: E402

FIG = RESULTS / "figures"

# --- style: the dataviz reference palette, light mode (static images need one mode) ---------------------------
INK, INK2, GRID, AXIS, SURF = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
MUTED = "#b4b4b4"
TIER_NAME = {0: "tier 0 · signal processing", 1: "tier 1 · small model (~95M)", 2: "tier 2 · large model (~300M)"}

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10, "text.color": INK,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.linewidth": 0.8, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "grid.linestyle": "-", "axes.axisbelow": True,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.major.size": 0, "ytick.major.size": 0,
    "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": SURF, "axes.facecolor": SURF,
    "savefig.dpi": 200, "savefig.bbox": "tight", "legend.frameon": False, "axes.titlesize": 11,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlecolor": INK,
})


def _read(name):
    p = RESULTS / name
    if not p.exists():
        return None
    return pd.read_csv(p) if p.suffix == ".csv" else json.loads(p.read_text(encoding="utf-8"))


# --- statistics -----------------------------------------------------------------------------------------------

def best_configs(summary: pd.DataFrame, metric: str, higher: bool, anchors_ok=None) -> pd.DataFrame:
    """Each space's best (step1, anchors) for the metric."""
    s = summary[summary.anchors.isin(anchors_ok)] if anchors_ok is not None else summary
    s = s.dropna(subset=[metric]).sort_values(metric, ascending=not higher)
    return s.groupby("space", sort=False).head(1).set_index("space")


def paired_vs_best(per: pd.DataFrame, cfg: pd.DataFrame, metric: str, higher: bool, n=4000, seed=0) -> pd.DataFrame:
    """Per-speaker paired bootstrap of (best - space). tied = the 95% interval of the difference includes 0."""
    cols = {}
    for sp, r in cfg.iterrows():
        d = per[(per.space == sp) & (per.step1 == r.step1) & (per.anchors == r.anchors)]
        cols[sp] = d.groupby("speaker")[metric].mean()
    P = pd.DataFrame(cols)
    means = P.mean()
    best = means.idxmax() if higher else means.idxmin()
    rng = np.random.default_rng(seed)
    out = []
    for sp in P.columns:
        both = P[[best, sp]].dropna()
        diff = (both[best] - both[sp]).to_numpy() * (1 if higher else -1)  # >0: best is better
        if sp == best or len(diff) < 3:
            lo = hi = 0.0
        else:
            b = rng.choice(diff, size=(n, len(diff)), replace=True).mean(1)
            lo, hi = np.percentile(b, [2.5, 97.5])
        out.append(dict(space=sp, mean=float(means[sp]), diff_vs_best=float(diff.mean()), diff_lo=float(lo),
                        diff_hi=float(hi), tied=bool(lo <= 0), best=sp == best, speakers=len(both)))
    return pd.DataFrame(out).set_index("space")


def cost_table(spaces: dict, gpu: dict | None, cpu: dict | None) -> pd.DataFrame:
    rows = []
    for sp, m in spaces.items():
        k = m.get("cost_key", "")
        g = (gpu or {}).get(k, {})
        c = (cpu or {}).get(k, {})
        cpu_s = c.get("cpu_s_per_audio_s_2s")
        if cpu_s is None and k in ("lpc_page", "burg"):
            cpu_s = g.get("seconds_per_audio_second")  # these run on the CPU anyway
        params = c.get("params") or g.get("params")
        rows.append(dict(space=sp, tier=m["tier"], cost_key=k, gpu_s_per_s=None if k in ("lpc_page", "burg") else
                         g.get("seconds_per_audio_second"), cpu_s_per_s=cpu_s,
                         params_m=None if not params else params / 1e6))
    cols = ["space", "tier", "cost_key", "gpu_s_per_s", "cpu_s_per_s", "params_m"]
    return pd.DataFrame(rows, columns=cols).set_index("space")


def recommended() -> str | None:
    """The pipeline to build on: among those tied with the best at following a spliced-in vowel (they listen),
    the one that best tells natives' minimal pairs apart."""
    T, Tp, A = _read("transplant.csv"), _read("transplant_per_speaker.csv"), _read("native_placement.csv")
    if T is None or A is None:
        return None
    sw = T[T.kind == "swap"].set_index("space")
    Tps = Tp[Tp.kind == "swap"].merge(sw[["step1", "anchors"]], left_on="space", right_index=True)
    cmp = paired_vs_best(Tps, sw[["step1", "anchors"]], "follows_chart", True)
    pa = A.groupby("space").pair_acc.max()
    return max(cmp[cmp.tied].index, key=lambda s: pa.get(s, 0))


def best_local() -> str | None:
    T = _read("transplant.csv")
    if T is None:
        return None
    sw = T[(T.kind == "swap") & T.space.str.contains("_local_")]
    return None if sw.empty else sw.sort_values("follows_chart").space.iloc[-1]


def cheapest_tied(cmp: pd.DataFrame, cost: pd.DataFrame) -> str:
    t = cmp[cmp.tied].join(cost[["tier", "cpu_s_per_s", "gpu_s_per_s"]], how="left")
    t = t.assign(c=t.cpu_s_per_s.fillna(t.gpu_s_per_s).fillna(np.inf))
    return t.sort_values(["tier", "c", "mean"], ascending=[True, True, False]).index[0]


# --- figures --------------------------------------------------------------------------------------------------

def _save(fig, name):
    ensure(FIG)
    fig.savefig(FIG / f"{name}.png")
    plt.close(fig)
    return f"figures/{name}.png"


def fig_synthetic(by_f0: pd.DataFrame) -> str:
    """Median F2 error against pitch. burg_5000 is left out of the plot (about 20% everywhere) and named in the
    subtitle, so the three usable methods keep a readable scale."""
    order = ["lpc_page", "burg_fasttrack", "burg_5500"]
    names = {"lpc_page": "current page (LPC)", "burg_fasttrack": "Burg, Fast Track", "burg_5500": "Burg, 5500 Hz"}
    f0 = np.array([int(c) for c in by_f0.columns if c != "method"])
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    for i, m in enumerate(order):
        r = by_f0.set_index("method").loc[m].to_numpy(float)
        ax.plot(f0, r, color=SLOTS[i], lw=1.5, marker="o", ms=5, mec=SURF, mew=1.2, label=names[m],
                solid_capstyle="round")
        ax.annotate(f"{names[m]}  {r[-1]:.1f}%", (f0[-1], r[-1]), xytext=(8, 0), textcoords="offset points",
                    va="center", color=INK, fontsize=9)
    ax.set_xlabel("pitch (F0, Hz)")
    ax.set_ylabel("median F2 error (%)")
    ax.set_ylim(0, None)
    ax.set_xlim(f0[0] - 10, f0[-1] + 10)
    ax.set_title("F2 error on synthetic vowels rises with pitch", pad=24)
    ax.text(0, 1.02, "Burg with a fixed 5000 Hz ceiling is off the chart: about 20% at every pitch.",
            transform=ax.transAxes, color=INK2, fontsize=9, va="bottom")
    return _save(fig, "synthetic_f2")  # lines are named at their well-separated ends, so no legend


def _rows_by_tier(cmp: pd.DataFrame, tiers: dict, higher: bool) -> list[str]:
    return sorted(cmp.index, key=lambda s: (tiers[s], -cmp.loc[s, "mean"] if higher else cmp.loc[s, "mean"]))


def fig_dots(panels, tiers, title, name) -> str:
    """Rows = spaces grouped by tier; one panel per metric. Blue = statistically tied with the best on that
    metric (paired test), grey = worse. Whiskers = 95% interval over speakers."""
    rows = panels[0]["rows"]
    fig, axes = plt.subplots(1, len(panels), figsize=(3.6 * len(panels) + 1.6, 0.34 * len(rows) + 1.4),
                             sharey=True, squeeze=False)
    y = np.arange(len(rows))[::-1]
    for ax, p in zip(axes[0], panels):
        s, cmp = p["summary"], p["cmp"]
        for yi, sp in zip(y, rows):
            r = s.loc[sp]
            col = SLOTS[0] if cmp.loc[sp, "tied"] else MUTED
            ax.plot([r[p["lo"]], r[p["hi"]]], [yi, yi], color=col, lw=1.5, solid_capstyle="round")
            ax.plot(r[p["m"]], yi, "o", color=col, ms=6, mec=SURF, mew=1.2)
            if cmp.loc[sp, "best"]:
                ax.annotate(p["fmt"](r[p["m"]]), (r[p["hi"]], yi), xytext=(6, 0), textcoords="offset points",
                            va="center", fontsize=9, color=INK)
        ax.set_title(p["title"], fontsize=10)
        ax.set_xlabel(p["xlabel"])
        ax.grid(axis="y", visible=False)
        if p.get("xlim"):
            ax.set_xlim(*p["xlim"])
    ax0 = axes[0][0]
    ax0.set_yticks(y)
    ax0.set_yticklabels(rows, color=INK)
    # tier separators
    prev = None
    for yi, sp in zip(y, rows):
        if prev is not None and tiers[sp] != prev:
            for ax in axes[0]:
                ax.axhline(yi + 0.5, color=AXIS, lw=0.8)
        prev = tiers[sp]
    for t in sorted(set(tiers[r] for r in rows)):
        ys = [yi for yi, sp in zip(y, rows) if tiers[sp] == t]
        axes[0][-1].annotate(TIER_NAME[t], (1.02, (max(ys) + 0.4 - y.min() + 0.5) / (len(rows))),
                             xycoords="axes fraction", fontsize=8.5, color=INK2, va="top")
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, fontweight="bold", color=INK)
    fig.text(0.01, -0.02, "Blue: tied with the best (paired bootstrap over held-out speakers). Grey: worse than the "
             "best. Lines: 95% interval.", fontsize=8.5, color=INK2)
    fig.tight_layout()
    return _save(fig, name)


def fig_calibration_modes(A: pd.DataFrame, rows: list[str]) -> str:
    """For each space, on-target rate with no calibration, speaker normalisation only, anchors only, and both."""
    labels = ["raw", "speaker normalisation", "anchors (iː ɑː ɔː)", "both"]
    fig, ax = plt.subplots(figsize=(7.6, 0.34 * len(rows) + 1.3))
    y = np.arange(len(rows))[::-1]
    for yi, sp in zip(y, rows):
        a = A[A.space == sp]
        vals = [
            a[(a.step1 == "none") & (a.anchors == "none")].pair_acc.max(),
            a[(a.step1 != "none") & (a.anchors == "none")].pair_acc.max(),
            a[(a.step1 == "none") & (a.anchors != "none")].pair_acc.max(),
            a[(a.step1 != "none") & (a.anchors != "none")].pair_acc.max(),
        ]
        v = np.array(vals, float) * 100
        ax.plot([np.nanmin(v), np.nanmax(v)], [yi, yi], color=GRID, lw=3, solid_capstyle="round", zorder=1)
        for i, x in enumerate(v):
            ax.plot(x, yi, "o", color=SLOTS[i], ms=6.5, mec=SURF, mew=1.2, zorder=2,
                    label=labels[i] if yi == y[0] else None)
    ax.set_yticks(y)
    ax.set_yticklabels(rows, color=INK)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("minimal pairs told apart on the chart (%)")
    ax.set_title("What calibration buys on native speakers")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.06 - 0.6 / len(rows)), ncol=4, fontsize=9)
    return _save(fig, "calibration_modes")


def fig_russian(C: pd.DataFrame, rows: list[str], tiers: dict) -> str:
    fig, ax = plt.subplots(figsize=(7.2, 0.34 * len(rows) + 1.3))
    y = np.arange(len(rows))[::-1]
    for k in range(1, len(rows)):
        if tiers[rows[k]] != tiers[rows[k - 1]]:
            ax.axhline(y[k] + 0.5, color=AXIS, lw=0.8)
    lab = {"none": "speaker normalisation only, no anchor words", "cal": "plus anchor-word calibration (best kind)"}
    for yi, sp in zip(y, rows):
        c = C[(C.space == sp) & C.calib_err_sep.notna()]
        if c.empty:
            continue
        none = c[c.anchors == "none"].sort_values("calib_err_sep").iloc[0]
        cal = c[c.anchors != "none"].sort_values("calib_err_sep").iloc[0]
        for r, col, k in ((none, MUTED, "none"), (cal, SLOTS[0], "cal")):
            ax.plot([r.calib_err_sep_lo, r.calib_err_sep_hi], [yi, yi], color=col, lw=1.5)
            ax.plot(r.calib_err_sep, yi, "o", color=col, ms=6, mec=SURF, mew=1.2,
                    label=lab[k] if yi == y[0] else None)
    ax.set_yticks(y)
    ax.set_yticklabels(rows, color=INK)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, None)
    ax.set_xlabel("held-out vowel's offset from natives, as a share of the distance to the nearest vowel")
    ax.set_title("Anchor words do not improve calibration (calibrate on 3 Russian vowels, test on the other 2)",
                 fontsize=10)
    ax.legend(loc="lower right", fontsize=9)
    return _save(fig, "russian_calibration")


def fig_shift_spread(C: pd.DataFrame, pick: list[str]) -> str:
    b = C[C.anchors == "boot_shift"]
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    for i, sp in enumerate(pick[:3]):
        d = b[b.space == sp]
        if d.empty:
            continue
        d = d[d.step1 == d.groupby("step1").shift_spread_sep.mean().idxmin()].sort_values("tokens_per_vowel")
        ax.plot(d.tokens_per_vowel, d.shift_spread_sep, color=SLOTS[i], lw=1.5, marker="o", ms=5, mec=SURF,
                mew=1.2, label=sp)
        ax.annotate(f"{sp}  {d.shift_spread_sep.iloc[-1]:.2f}", (d.tokens_per_vowel.iloc[-1],
                    d.shift_spread_sep.iloc[-1]), xytext=(8, 0), textcoords="offset points", va="center",
                    fontsize=9, color=INK)
    ax.axhline(0.25, color=INK2, lw=1.1, ls=(0, (6, 4)))
    ax.annotate("a quarter of the way to the nearest vowel", (1, 0.25), xytext=(0, 4), textcoords="offset points",
                fontsize=8.5, color=INK2)
    ax.set_xticks([1, 2, 3, 5, 8])
    ax.set_ylim(0, None)
    ax.set_xlabel("tokens per calibration vowel (и, а, у)")
    ax.set_ylabel("spread of the calibration shift\n(share of nearest-vowel distance)")
    ax.set_title("How many calibration words are enough")
    ax.set_xlim(0.6, 9.8)
    return _save(fig, "shift_spread")  # lines are named at their ends


def fig_transplant(T: pd.DataFrame, cmp: pd.DataFrame, rows: list[str], tiers: dict) -> str:
    """Per space: how often the chart follows a transplanted vowel (swap) and keeps a same-vowel transplant (self)."""
    fig, ax = plt.subplots(figsize=(7.6, 0.34 * len(rows) + 1.5))
    y = np.arange(len(rows))[::-1]
    lab = {"self": "same vowel spliced in (control)", "swap": "partner vowel spliced in"}
    prev = None
    for yi, sp in zip(y, rows):
        if prev is not None and tiers[sp] != prev:
            ax.axhline(yi + 0.5, color=AXIS, lw=0.8)
        prev = tiers[sp]
        for kind, col in (("self", MUTED), ("swap", SLOTS[0] if cmp.loc[sp, "tied"] else SLOTS[1])):
            r = T[(T.space == sp) & (T.kind == kind)]
            if r.empty:
                continue
            r = r.iloc[0]
            ax.plot([r.follows_chart_lo, r.follows_chart_hi], [yi, yi], color=col, lw=1.5)
            ax.plot(r.follows_chart, yi, "o", color=col, ms=6, mec=SURF, mew=1.2,
                    label=None if yi != y[0] else (lab[kind] if kind == "self" else None))
    ax.plot([], [], "o", color=SLOTS[0], ms=6, label="partner spliced in: tied with the best")
    ax.plot([], [], "o", color=SLOTS[1], ms=6, label="partner spliced in: worse than the best")
    ax.axvline(0.5, color=INK2, lw=1.1, ls=(0, (6, 4)))
    ax.annotate("coin toss", (0.5, y[0] + 0.45), xytext=(4, 0), textcoords="offset points", fontsize=8.5,
                color=INK2, va="center")
    ax.set_yticks(y)
    ax.set_yticklabels(rows, color=INK)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("chart picks the vowel that was actually spliced in (of the word's vowel and its partner)")
    ax.set_title("Does the chart hear the vowel, or guess it from the word?")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.06 - 0.6 / len(rows)), ncol=1, fontsize=9)
    return _save(fig, "transplant")


def fig_vowel_charts(picks: dict[str, str]) -> str:
    """Native vowel ellipses (central 50%) for a few spaces, trained on every VCTK speaker in the space's best mode."""
    from .evaluate import Chart, Targets, _step1, _valid
    from .pipeline import TOKENS
    from .spaces import load_spaces

    toks = pd.read_parquet(TOKENS)
    sps = {s.name: s for s in load_spaces(toks, list(picks))}
    names = [n for n in picks if n in sps]
    fig, axes = plt.subplots(1, len(names), figsize=(3.3 * len(names), 3.5), squeeze=False)
    m = (toks.corpus == "vctk").to_numpy() & toks.vowel.isin(RP_MONO).to_numpy()
    T = toks[m]
    spk, y = T.speaker.to_numpy(), T.vowel.to_numpy()
    r50 = math.sqrt(1.386)  # chi-square, 2 df, 50%: the core of each vowel (the scoring targets are 95%)
    for ax, n in zip(axes[0], names):
        sp = sps[n]
        Xn = _step1(sp, sp.X[m], spk, picks[n], sp.F_hz[m] if sp.F_hz is not None else None)
        ok = _valid(Xn)
        chart = Chart(sp, Xn[ok], y[ok])
        D = chart(Xn)
        tg = Targets(D, y, RP_MONO)
        mu = tg.mu.copy()
        fx = -1 if sp.kind == "formant" else (1 if mu[RP_MONO.index("iː"), 0] < mu[RP_MONO.index("ɔː"), 0] else -1)
        fy = -1 if sp.kind == "formant" else (1 if mu[RP_MONO.index("iː"), 1] > mu[RP_MONO.index("ɑː"), 1] else -1)
        if sp.kind == "formant":  # display is (log F2, log F1): front = high F2 on the left, high = low F1 on top
            fx, fy = -1, -1
        for k, v in enumerate(RP_MONO):
            cov = np.linalg.inv(tg.icov[k])
            w, V = np.linalg.eigh(cov)
            ang = math.degrees(math.atan2(V[1, 1] * fy, V[0, 1] * fx))
            ax.add_patch(Ellipse((mu[k, 0] * fx, mu[k, 1] * fy), 2 * r50 * math.sqrt(w[1]), 2 * r50 * math.sqrt(w[0]),
                                 angle=ang, fc=SLOTS[0] + "14", ec=SLOTS[0], lw=1.0))
            ax.text(mu[k, 0] * fx, mu[k, 1] * fy, v, ha="center", va="center", fontsize=10, color=INK)
        ax.autoscale_view()
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        ax.set_title(n, fontsize=10)
        ax.set_xlabel("front  →  back", fontsize=9)
        ax.set_ylabel("low  →  high", fontsize=9)
        ax.set_aspect("auto")
    fig.suptitle("Native vowels: the central 50% of tokens in each space", x=0.01, ha="left", fontsize=11,
                 fontweight="bold")
    fig.tight_layout()
    return _save(fig, "vowel_charts")


# --- report -----------------------------------------------------------------------------------------------------

def _pct(v):
    return "–" if v is None or not np.isfinite(v) else f"{100 * v:.0f}%"


def _num(v, d=2):
    return "–" if v is None or not np.isfinite(v) else f"{v:.{d}f}"


def _md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(out)


def main() -> None:
    ensure(FIG)
    data: dict = {}
    md: list[str] = ["# Pronunciation map v2: which pipeline is worth it?", ""]
    spaces = _read("spaces.json") or {}
    tiers = {k: v["tier"] for k, v in spaces.items()}
    cost = cost_table(spaces, _read("timing_gpu.json"), _read("timing_cpu.json"))
    A, Ap = _read("native_placement.csv"), _read("native_placement_per_speaker.csv")
    C, Cp = _read("russian_calibration.csv"), _read("russian_calibration_per_speaker.csv")
    figs = {}

    # synthetic
    by_f0, synth = _read("synthetic_f2_by_f0.csv"), _read("synthetic_summary.csv")
    if by_f0 is not None:
        figs["synthetic"] = fig_synthetic(by_f0)
        data["synthetic_f2_by_f0"] = by_f0.to_dict("records")
        data["synthetic_summary"] = synth.to_dict("records")

    verdicts = []
    if A is not None:
        cfg = best_configs(A, "pair_acc", True)
        cmp_on = paired_vs_best(Ap, cfg, "pair_acc", True)
        cfg_acc = best_configs(A, "acc_full", True)
        cmp_acc = paired_vs_best(Ap, cfg_acc, "acc_full", True)
        rows = _rows_by_tier(cmp_on, tiers, True)
        fmt_p = lambda v: f"{100 * v:.0f}%"  # noqa: E731
        s_on = cfg.copy()
        s_acc = cfg_acc.copy()
        figs["native"] = fig_dots([
            dict(rows=rows, summary=s_on, cmp=cmp_on, m="pair_acc", lo="pair_acc_lo", hi="pair_acc_hi",
                 title="Chart tells minimal pairs apart", xlabel="sheep vs ship correct (chance 50%)", fmt=fmt_p,
                 xlim=(0.5, 1)),
            dict(rows=rows, summary=s_acc, cmp=cmp_acc, m="acc_full", lo="acc_full_lo", hi="acc_full_hi",
                 title="Vowel recognised in the full space", xlabel="11-way accuracy (chance 9%)", fmt=fmt_p,
                 xlim=(0, 1)),
        ], tiers, "Held-out native speakers: where their vowels land", "native_placement")
        figs["calibration_modes"] = fig_calibration_modes(A, rows)
        for metric, cmpx, label in (("pair_acc", cmp_on, "chart tells minimal pairs apart"),
                                    ("acc_full", cmp_acc, "vowel recognised in the full space")):
            ct = cheapest_tied(cmpx, cost)
            verdicts.append(dict(metric=label, best=cmpx[cmpx.best].index[0], best_value=cmpx[cmpx.best]["mean"].iloc[0],
                                 cheapest_tied=ct, cheapest_value=cmpx.loc[ct, "mean"], cheapest_tier=tiers[ct],
                                 tied=sorted(cmpx[cmpx.tied].index, key=lambda s: tiers[s])))
        steady = []
        for sp in rows:
            r = A[(A.space == sp) & (A.anchors == "none") & (A.step1 == cfg.loc[sp, "step1"])]
            steady.append(dict(space=sp, steady_chart=float(r.steady_chart.iloc[0]),
                               steady_full=float(r.steady_full.iloc[0])))
        steady = pd.DataFrame(steady).set_index("space")
        data["native"] = (cfg[["tier", "step1", "anchors", "pair_acc", "pair_acc_lo", "pair_acc_hi", "on_target",
                               "false_accept", "discrim", "acc_chart", "maha_chart", "missing"]]
                          .join(cfg_acc[["acc_full", "acc_full_lo", "acc_full_hi"]]).join(steady)
                          .join(cmp_on[["tied"]].rename(columns={"tied": "tied_pair_acc"}))
                          .join(cmp_acc[["tied"]].rename(columns={"tied": "tied_acc_full"}))
                          .reset_index().to_dict("records"))
        data["native_rows"] = rows
    if C is not None and Cp is not None:
        Cs = C[C.anchors != "boot_shift"]
        cfg_c = best_configs(Cs, "calib_err_sep", False)
        cmp_c = paired_vs_best(Cp, cfg_c, "calib_err_sep", False)
        rows_c = _rows_by_tier(cmp_c, tiers, False)
        figs["russian"] = fig_russian(Cs, rows_c, tiers)
        ct = cheapest_tied(cmp_c, cost)
        verdicts.append(dict(metric="calibration from 3 Russian vowels (lower is better)",
                             best=cmp_c[cmp_c.best].index[0], best_value=cmp_c[cmp_c.best]["mean"].iloc[0],
                             cheapest_tied=ct, cheapest_value=cmp_c.loc[ct, "mean"], cheapest_tier=tiers[ct],
                             tied=sorted(cmp_c[cmp_c.tied].index, key=lambda s: tiers[s])))
        raw = Cs[(Cs.anchors == "none") & (Cs.step1 == "none")].set_index("space")
        page = Cs[(Cs.anchors == "uniform") & (Cs.step1 == "none")].set_index("space")
        data["russian"] = (cfg_c[["tier", "step1", "anchors", "calib_err_sep", "calib_err_sep_lo", "calib_err_sep_hi",
                                  "calib_err_chart", "calib_err_full"]]
                           .join(raw[["calib_err_sep"]].rename(columns={"calib_err_sep": "uncalibrated"}))
                           .join(page[["calib_err_sep"]].rename(columns={"calib_err_sep": "page_method"}))
                           .join(cmp_c[["tied"]]).reset_index().to_dict("records"))
        # the page, the recommended pipeline and the best vowel-only neural one
        figs["shift"] = fig_shift_spread(C, [s for s in ("lpc_page", recommended(), best_local()) if s])
        b = C[C.anchors == "boot_shift"]
        data["shift_spread"] = b[["space", "step1", "tokens_per_vowel", "shift_spread_chart",
                                  "shift_spread_sep"]].to_dict("records")
    if A is not None:
        tier1 = [s for s in rows if tiers[s] >= 1 and spaces[s]["kind"] == "embedding"]
        best_emb = max(tier1, key=lambda s: cmp_on.loc[s, "mean"]) if tier1 else None
        burg = max((s for s in rows if s.startswith("burg")), key=lambda s: cmp_on.loc[s, "mean"], default=None)
        picks = {k: cfg.loc[k, "step1"] for k in ["lpc_page", burg, "sparc_ema", best_emb] if k and k in cfg.index}
        figs["charts"] = fig_vowel_charts(picks)

    T, Tp = _read("transplant.csv"), _read("transplant_per_speaker.csv")
    if T is not None and Tp is not None:
        sw = T[T.kind == "swap"].set_index("space")
        cfg_t = sw[["step1", "anchors", "follows_chart", "follows_chart_lo", "follows_chart_hi"]]
        Tps = Tp[Tp.kind == "swap"].merge(cfg_t[["step1", "anchors"]], left_on="space", right_index=True)
        cmp_t = paired_vs_best(Tps, cfg_t, "follows_chart", True)
        rows_t = _rows_by_tier(cmp_t, tiers, True)
        figs["transplant"] = fig_transplant(T, cmp_t, rows_t, tiers)
        ct = cheapest_tied(cmp_t, cost)
        verdicts.insert(0, dict(metric="follows a spliced-in partner vowel (hears, not guesses)",
                                best=cmp_t[cmp_t.best].index[0], best_value=cmp_t[cmp_t.best]["mean"].iloc[0],
                                cheapest_tied=ct, cheapest_value=cmp_t.loc[ct, "mean"], cheapest_tier=tiers[ct],
                                tied=sorted(cmp_t[cmp_t.tied].index, key=lambda s: tiers[s])))
        sf_ = T[T.kind == "self"].set_index("space")
        data["transplant"] = (cfg_t.join(sf_[["follows_chart"]].rename(columns={"follows_chart": "self_control"}))
                              .join(sw[["follows_full", "word_full", "tokens"]]).join(cmp_t[["tied"]])
                              .join(pd.Series(tiers, name="tier")).reset_index().rename(columns={"index": "space"})
                              .to_dict("records"))
        data["transplant_rows"] = rows_t

    data["verdicts"] = verdicts
    data["recommended"] = recommended()
    data["best_local"] = best_local()
    data["cost"] = cost.reset_index().to_dict("records")
    data["spaces"] = spaces
    data["probe"] = _read("ema_probe.json")
    data["figures"] = figs

    # learner agreement, if any learner has been scored
    learner = []
    for p in sorted((RESULTS / "learner").glob("*/agreement.csv")) if (RESULTS / "learner").exists() else []:
        d = pd.read_csv(p)
        d.insert(0, "learner", p.parent.name)
        learner.append(d)
    data["learner"] = pd.concat(learner).to_dict("records") if learner else []

    # --- markdown ---
    if verdicts:
        md += ["## Worth the cost?", "",
               "For each metric: the best pipeline, and the cheapest one that a paired test over held-out speakers "
               "cannot tell apart from it.", ""]
        md.append(_md_table(pd.DataFrame([dict(
            metric=v["metric"], best=f"{v['best']} ({_num(v['best_value'])})",
            **{"cheapest tied": f"{v['cheapest_tied']} ({_num(v['cheapest_value'])}), tier {v['cheapest_tier']}"},
            **{"all tied": ", ".join(v["tied"])}) for v in verdicts])))
        md.append("")
    if "transplant" in data:
        md += ["## Does it hear the vowel, or guess it from the word?", "", f"![]({figs['transplant']})", "",
               "The middle of a native vowel (20-80%) is replaced by the same speaker's minimal-pair partner (ɪ into "
               "a word with iː), or, as a control, by another token of the same vowel. follows = the chart picks the "
               "spliced-in vowel over the word's own (pair decision); full_follows = the full-space classifier names "
               "the spliced-in vowel (11-way); full_word = it names the word's vowel instead.", ""]
        t = pd.DataFrame(data["transplant"])
        md += [_md_table(pd.DataFrame(dict(space=t.space, tier=t.tier, follows=t.follows_chart.map(_pct),
                                           control=t.self_control.map(_pct), full_follows=t.follows_full.map(_pct),
                                           full_word=t.word_full.map(_pct), tokens=t.tokens))), ""]
    if "native" in data:
        md += ["## Native placement (VCTK, 16 southern English speakers, each held out in turn)", "",
               f"![]({figs['native']})", "",
               "Each pipeline at its best calibration. pair = share of tokens the chart places closer to their own "
               "vowel than to its minimal-pair partner; on target = inside the own vowel's 95% ellipse; false accept "
               "= inside the partner's ellipse; J = on target - false accept; full = 11-way accuracy of shrinkage "
               "LDA in the full space; steadiness = within-vowel spread / distance between vowels on the chart "
               "(lower is steadier).", ""]
        t = pd.DataFrame(data["native"])
        t = pd.DataFrame(dict(space=t.space, tier=t.tier, calibration=t.step1 + " + " + t.anchors,
                              pair=t.pair_acc.map(_pct), on_target=t.on_target.map(_pct),
                              false_accept=t.false_accept.map(_pct), J=t.discrim.map(_num),
                              full=t.acc_full.map(_pct), steadiness=t.steady_chart.map(_num),
                              missing=t.missing.map(_pct)))
        md += [_md_table(t), "", f"![]({figs['calibration_modes']})", ""]
    if "russian" in data:
        md += ["## Calibration from Russian anchor vowels (Common Voice, 40 speakers)", "", f"![]({figs['russian']})",
               "", "Error = distance of a held-out vowel's mean from the native mean on the chart, as a share of the "
               "distance between neighbouring vowels (1.0 = a whole vowel away). uncalibrated = raw features; "
               "page_method = the page's calibration (one uniform factor from the anchor vowels, formants only); "
               "in_SD = the best error in units of that vowel's own spread.", ""]
        t = pd.DataFrame(data["russian"])
        md += [_md_table(pd.DataFrame(dict(space=t.space, tier=t.tier, calibration=t.step1 + " + " + t.anchors,
                                           calibrated=t.calib_err_sep.map(_num),
                                           uncalibrated=t.uncalibrated.map(_num),
                                           page_method=t.page_method.map(_num),
                                           in_SD=t.calib_err_chart.map(_num)))), "",
               f"![]({figs['shift']})", ""]
    if "synthetic" in figs:
        md += ["## Formant accuracy on synthetic vowels", "", f"![]({figs['synthetic']})", "",
               "The synthesiser is the page's own (synth.js), so this test flatters the page's LPC.", ""]
        md += [_md_table(synth), ""]
    ct = cost.reset_index().drop_duplicates("cost_key") if len(cost) else None
    md += ["## Cost", ""] if ct is not None else []
    md += [] if ct is None else [_md_table(pd.DataFrame(dict(pipeline=ct.cost_key, tier=ct.tier, params=ct.params_m.map(
        lambda v: "–" if not v or not np.isfinite(v) else f"{v:.0f}M"),
        gpu=ct.gpu_s_per_s.map(lambda v: _num(v, 3)), cpu=ct.cpu_s_per_s.map(lambda v: _num(v, 3))))),
        "", "Seconds of compute per second of audio (lower is faster; below 1 is faster than real time).", ""]
    if data["learner"]:
        md += ["## Agreement with the ear (learner recordings)", "", _md_table(pd.DataFrame(data["learner"]).round(3)),
               ""]
    else:
        md += ["## Agreement with the ear", "", "Pending: record with tools/record.html, label with "
               "tools/label.html, then `uv run pm learner score --speaker NAME`.", ""]
    if "charts" in figs:
        md += ["## Native targets", "", f"![]({figs['charts']})", ""]

    (RESULTS / "report.md").write_text("\n".join(md), encoding="utf-8")
    (RESULTS / "report_data.json").write_text(json.dumps(data, indent=1, ensure_ascii=False, default=_jd),
                                              encoding="utf-8")
    print("\n".join(md[:30]))


def _jd(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return str(o)


if __name__ == "__main__":
    main()
