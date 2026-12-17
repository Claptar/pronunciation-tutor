"""Figures and listening examples for the tutor's state report, from the evidence CSVs (`pm tutor evidence`)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..paths import RESULTS
from ..reference import RP_MONO
from . import core

INK, INK2, GRID, MUTED = "#191919", "#666666", "#e7e7e7", "#b4b4b4"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
FIG = RESULTS / "figures"


def _style(ax):
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#c2c2c2")
    ax.tick_params(colors=INK2, labelsize=10)


def _ellipse(mu, cov, chi2=1.386, n=80):
    w, v = np.linalg.eigh(np.asarray(cov))
    t = np.linspace(0, 2 * np.pi, n)
    pts = (v @ (np.sqrt(chi2 * w)[:, None] * np.stack([np.cos(t), np.sin(t)])))
    return mu[0] + pts[0], mu[1] + pts[1]


def _chart(ax, T: core.Targets, label=True, offset=(0.0, 0.0)):
    for v in T.d["vowels"]:
        x, y = _ellipse(np.array(v["mean"]), v["cov"])
        ax.plot(x, y, color=MUTED, lw=1)
        if label:
            ax.text(v["mean"][0] + offset[0], v["mean"][1] + offset[1], v["k"], ha="center", va="center", fontsize=12, color=INK2,
                    bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.8))
    ax.invert_xaxis()
    ax.invert_yaxis()
    ax.set_xlabel("◀ front   z log F2   back ▶", color=INK2)
    ax.set_ylabel("▲ close   z log F1   open ▼", color=INK2)
    ax.set_aspect("equal")
    _style(ax)


def calibration_value(cv: pd.DataFrame, path: Path):
    import matplotlib.pyplot as plt

    order = ["none, 5500 Hz", "none, best ceiling per token", "ceiling only", "calibrated"]
    names = ["No calibration\n(5500 Hz ceiling)", "No calibration\n(best ceiling per token)",
             "Ceiling per speaker only", "Full calibration\n(the page now)"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, (col, title) in zip(axes, [("pair_acc", "Minimal pair right (sheep or ship?)"),
                                       ("top1", "Right vowel out of all 11")]):
        for j, (feat, c, lab) in enumerate([("F1+F2", BLUE, "F1 + F2 (the page now)"),
                                             ("all", ORANGE, "+ F3, duration and movement")]):
            v = [cv[(cv.calibration == s) & (cv.features == feat)][col].iloc[0] for s in order]
            ax.scatter(v, np.arange(4), s=70, color=c, zorder=3, label=lab, edgecolor="white", lw=1.5)
            for i, val in enumerate(v):
                ax.text(val, i + (0.28 if j else -0.28), f"{100 * val:.0f}%", ha="center", va="center", fontsize=9,
                        color=INK)
        ax.set_title(title, loc="left", fontsize=12, color=INK)
        ax.xaxis.set_major_formatter(lambda x, _: f"{100 * x:.0f}%")
        _style(ax)
    axes[0].set_xlim(0.74, 0.9)
    axes[0].set_xticks([0.75, 0.8, 0.85, 0.9])
    axes[1].set_xlim(0.35, 0.65)
    axes[1].set_xticks([0.4, 0.5, 0.6])
    axes[0].set_yticks(np.arange(4), names)
    axes[0].set_ylim(-0.6, 3.6)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=2, frameon=False, fontsize=10)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def vowel_recall(rec: pd.DataFrame, path: Path):
    import matplotlib.pyplot as plt

    a = rec[rec.features == "F1+F2"].set_index("vowel")
    b = rec[rec.features == "all"].set_index("vowel")
    order = a.top1.sort_values().index
    fig, ax = plt.subplots(figsize=(6.5, 4.6))
    y = np.arange(len(order))
    ax.hlines(y, a.top1[order], b.top1[order], color=MUTED, lw=2)
    ax.scatter(a.top1[order], y, color=BLUE, s=60, zorder=3, label="F1 + F2 (the page now)", edgecolor="white")
    ax.scatter(b.top1[order], y, color=ORANGE, s=60, zorder=3, label="+ F3, duration and movement", edgecolor="white")
    ax.axvline(1 / 11, color=INK2, lw=1, ls=":")
    ax.text(1 / 11 + 0.01, len(order) - 0.6, "chance", color=INK2, fontsize=9)
    ax.set_yticks(y, order, fontsize=12)
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(lambda x, _: f"{100 * x:.0f}%")
    ax.set_title("How often the 11-way decision names each vowel", loc="left", fontsize=12, color=INK)
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def resynth(rs: pd.DataFrame, T: core.Targets, path: Path, per_vowel: int = 1):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), gridspec_kw=dict(width_ratios=[1.35, 1]))
    ax = axes[0]
    _chart(ax, T, offset=(0.0, -0.3))  # labels just above each centre, clear of the target crosses
    ex = rs.sort_values("landed_off_sep").groupby("vowel").head(per_vowel)
    for r in ex.itertuples():
        ax.annotate("", (r.x1, r.y1), (r.x0, r.y0),
                    arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=1.6, shrinkA=4, shrinkB=4))
        ax.scatter([r.x0], [r.y0], s=28, facecolor="white", edgecolor=BLUE, lw=1.5, zorder=4)
        ax.scatter([r.goal_x], [r.goal_y], s=40, marker="x", color=ORANGE, lw=1.8, zorder=4)
    from matplotlib.lines import Line2D

    ax.legend(handles=[Line2D([], [], marker="o", ls="", mfc="white", mec=BLUE, mew=1.5, label="measured before"),
                       Line2D([], [], color=BLUE, lw=1.6, marker=">", label="measured after resynthesis"),
                       Line2D([], [], marker="x", ls="", color=ORANGE, mew=1.8, label="target: the partner's centre")],
              loc="lower left", frameon=False, fontsize=9)
    ax.set_title("Native vowels moved to their partner (one per vowel)", loc="left", fontsize=12, color=INK)
    ax = axes[1]
    v = np.sort(rs.landed_off_sep.to_numpy())
    ax.plot(v, np.arange(1, len(v) + 1) / len(v), color=BLUE, lw=2)
    ax.axvline(0.5, color=INK2, lw=1, ls=":")
    share = (v < 0.5).mean()
    ax.text(0.52, 0.08, f"{100 * share:.0f}% land within half\na vowel gap of the target", fontsize=9, color=INK)
    ax.set_xlabel("distance from the target after resynthesis (vowel gaps)", color=INK2)
    ax.yaxis.set_major_formatter(lambda x, _: f"{100 * x:.0f}%")
    ax.set_xlim(0, 1.5)
    ax.set_title(f"All {len(v)} moved tokens", loc="left", fontsize=12, color=INK)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def bridge(T: core.Targets, path: Path):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.5, 6))
    _chart(ax, T)
    for v in T.d["bridge"]["ru_vowels"]:
        ax.scatter(*v["mean"], s=70, facecolor="white", edgecolor=AQUA, lw=2.5, zorder=4)
        ax.text(v["mean"][0] - 0.12, v["mean"][1] + 0.14, v["k"], fontsize=14, fontweight="bold", color=INK, zorder=5)
    ax.set_title("Russian vowels (40 speakers, centres) on the native English chart", loc="left", fontsize=12,
                 color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def listening_examples(rs: pd.DataFrame, out: Path, vowels=("iː", "ɪ", "æ", "ɑː", "ʊ")) -> list[dict]:
    """Original and moved clips of a few native words (VCTK, CC BY 4.0) for the report."""
    import soundfile as sf

    from ..features import formants as fm
    from .resynth import shift_vowel

    nat, F = core.native_features()
    _, _, profs = core.native_chart(nat, F, sorted(nat.speaker.unique()))
    out.mkdir(parents=True, exist_ok=True)
    made = []
    for k in vowels:  # per vowel, the largest move that landed within 0.35 of a vowel gap, tokens of 100 ms or more
        r = rs[(rs.vowel == k) & (rs.duration_ms >= 100) & (rs.landed_off_sep < 0.35)]
        r = r.sort_values("asked_sep", ascending=False).head(1)
        if r.empty:
            continue
        r = r.iloc[0]
        w = f"{r.word.lower()}_{RP_MONO.index(k)}"
        tok = nat[(nat.speaker == r.speaker) & (nat.word == r.word) & (nat.vowel == r.vowel)].iloc[0]
        x, sr = sf.read(tok.path, dtype="float32", always_2d=False)
        y = shift_vowel(x, sr, tok.t0, tok.t1, r.f1_factor, r.f2_factor,
                        ceiling_hz=float(fm.CEILINGS[profs[r.speaker].ceiling]))
        a, b = max(0, int((tok.t0 - 0.35) * sr)), min(len(x), int((tok.t1 + 0.35) * sr))
        for tag, sig in (("original", x), ("moved", y)):
            clip = sig[a:b] / max(1e-6, np.abs(sig[a:b]).max()) * 0.8
            sf.write(out / f"{w}_{tag}.wav", clip, sr, subtype="PCM_16")
        made.append(dict(file=w, word=r.word, vowel=r.vowel, partner=r.partner, speaker=r.speaker,
                         f1=float(r.f1_factor), f2=float(r.f2_factor), off=float(r.landed_off_sep)))
    return made


def make_all(audio_dir: Path | None = None) -> list[dict]:
    FIG.mkdir(parents=True, exist_ok=True)
    T = core.Targets.load()
    cv = pd.read_csv(RESULTS / "tutor_calibration_value.csv")
    rec = pd.read_csv(RESULTS / "tutor_vowel_recall.csv")
    rs = pd.read_csv(RESULTS / "tutor_resynth_check.csv")
    calibration_value(cv, FIG / "tutor_calibration_value.png")
    vowel_recall(rec, FIG / "tutor_vowel_recall.png")
    resynth(rs, T, FIG / "tutor_resynth.png")
    bridge(T, FIG / "tutor_bridge.png")
    return listening_examples(rs, audio_dir) if audio_dir else []
