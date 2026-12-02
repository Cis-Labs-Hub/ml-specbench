"""Figures for the ML-SpecBench README, drawn from results/specbench_results.json.

  fig1_accepted_length.{svg,png}   mean accepted length per language: MTP head, z-lab DFlash2, the fine-tune
  fig2_c8_vs_mtp.{svg,png}         output tok/s at concurrency 8 relative to the MTP head, per language
  fig3_en_vs_non_en.{svg,png}      English vs mean non-English accepted length, every method

Usage: python figures/make_figures.py      (needs matplotlib)
"""
from __future__ import annotations

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(os.path.dirname(HERE), "results", "specbench_results.json")

INK = "#0B0B0C"       # near-black: text, MTP reference
PAPER = "#FAF9F6"     # background
STONE = "#D9D4C7"     # grid, separators, connectors
MUTED = "#6F6A60"     # secondary text
DEEP = "#173885"      # fine-tune
ACCENT = "#3D63DD"    # best public drafter

LANG_NAMES = {"en": "English", "zh": "Chinese", "es": "Spanish", "fr": "French", "de": "German", "ja": "Japanese",
              "ar": "Arabic", "pt": "Portuguese", "ru": "Russian", "ko": "Korean", "hi": "Hindi", "tr": "Turkish",
              "vi": "Vietnamese", "pl": "Polish", "id": "Indonesian", "uk": "Ukrainian", "da": "Danish", "th": "Thai",
              "bn": "Bengali", "sw": "Swahili"}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 9.5,
    "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": INK,
    "axes.edgecolor": STONE, "axes.linewidth": 0.8,
    "figure.facecolor": PAPER, "axes.facecolor": PAPER, "savefig.facecolor": PAPER,
    "svg.fonttype": "path", "svg.hashsalt": "ml-specbench",
})


def load():
    d = json.load(open(RESULTS))
    return d, {(r["method"], r["lang"]): r for r in d["rows"]}


def _y(fig, inches: float) -> float:
    """Figure fraction for a distance in inches from the top edge (keeps headers fixed across figure heights)."""
    return 1 - inches / fig.get_figheight()


def header(fig, title: str, subtitle: str) -> None:
    fig.text(0.02, _y(fig, 0.12), title, ha="left", va="top", fontsize=12, fontweight="bold")
    fig.text(0.02, _y(fig, 0.38), subtitle, ha="left", va="top", fontsize=9, color=MUTED)


def lang_axis(ax, d) -> list[int]:
    """Languages top to bottom by resource class; returns y positions with a gap between classes."""
    ys, y, prev = [], 0.0, None
    for l in d["langs"]:
        j = d_rows[("mtp", l)]["joshi"]
        if prev is not None and j != prev:
            y += 0.6
            ax.axhline(y - 0.8, color=STONE, lw=0.8, zorder=0)
        ys.append(y)
        prev = j
        y += 1
    ax.set_yticks(ys)
    ax.set_yticklabels([LANG_NAMES[l] for l in d["langs"]])
    ax.set_ylim(ys[-1] + 0.8, ys[0] - 0.8)
    ax.tick_params(axis="y", length=0, pad=6)
    ax.tick_params(axis="x", length=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="x", color=STONE, lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    # resource class labels on the right edge
    groups: dict[int, list[float]] = {}
    for l, yy in zip(d["langs"], ys):
        groups.setdefault(d_rows[("mtp", l)]["joshi"], []).append(yy)
    for j, yy in groups.items():
        ax.text(1.01, (min(yy) + max(yy)) / 2, f"class {j}", transform=ax.get_yaxis_transform(),
                ha="left", va="center", fontsize=8.5, color=MUTED)
    return ys


def legend(fig, handles) -> None:
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.02, _y(fig, 0.62)), ncol=len(handles), frameon=False,
               fontsize=9, handletextpad=0.4, columnspacing=1.6)


def marker(label, color, m, filled=True, ms=7):
    return Line2D([], [], ls="none", marker=m, ms=ms, mec=color, mew=1.4,
                  mfc=color if filled else PAPER, label=label)


def fig1(d, out):
    fig, ax = plt.subplots(figsize=(7.2, 7.6))
    fig.subplots_adjust(left=0.15, right=0.88, top=_y(fig, 0.95), bottom=0.075)
    ys = lang_axis(ax, d)
    for l, y in zip(d["langs"], ys):
        m, z, c = (d_rows[(k, l)]["al"] for k in ("mtp", "dflash-zlab", "dflash-cis"))
        ax.plot([z, c], [y, y], color=STONE, lw=2.2, zorder=1, solid_capstyle="round")
        ax.plot(m, y, ls="none", marker="o", ms=8, mfc="none", mec=INK, mew=1.4, zorder=6)
        ax.plot(z, y, ls="none", marker="o", ms=7, mfc=ACCENT, mec=PAPER, mew=0.8, zorder=4)
        ax.plot(c, y, ls="none", marker="D", ms=6, mfc=DEEP, mec=PAPER, mew=0.8, zorder=5)
    ax.set_xlim(1.6, 4.1)
    ax.set_xlabel("mean accepted length (tokens per verification step, incl. the bonus token)", color=MUTED)
    header(fig, "Accepted length by language",
           "Qwen3.8-27B-FP8, vLLM 0.34, one H100; 25 prompts per language, greedy, concurrency 8")
    legend(fig, [marker("MTP head (k=3)", INK, "o", filled=False, ms=8),
                 marker("z-lab DFlash2 (k=7)", ACCENT, "o"),
                 marker("z-lab DFlash2, multilingual fine-tune (k=7)", DEEP, "D", ms=6)])
    save(fig, out)


def fig2(d, out):
    fig, ax = plt.subplots(figsize=(7.2, 7.6))
    fig.subplots_adjust(left=0.15, right=0.88, top=_y(fig, 0.95), bottom=0.075)
    ys = lang_axis(ax, d)
    ax.axvline(0, color=INK, lw=1.0, zorder=2)
    for l, y in zip(d["langs"], ys):
        mtp = d_rows[("mtp", l)]["tok_s_c8"]
        z = (d_rows[("dflash-zlab", l)]["tok_s_c8"] / mtp - 1) * 100
        c = (d_rows[("dflash-cis", l)]["tok_s_c8"] / mtp - 1) * 100
        ax.plot([z, c], [y, y], color=STONE, lw=2.2, zorder=1, solid_capstyle="round")
        ax.plot(z, y, ls="none", marker="o", ms=7, mfc=ACCENT, mec=PAPER, mew=0.8, zorder=4)
        ax.plot(c, y, ls="none", marker="D", ms=6, mfc=DEEP, mec=PAPER, mew=0.8, zorder=5)
    ax.set_xlim(-35, 25)
    ax.set_xticks(range(-30, 21, 10))
    ax.set_xticklabels([f"{v:+d}%" if v else "0" for v in range(-30, 21, 10)])
    ax.text(0.6, ys[-1] + 0.55, "MTP head", ha="left", va="center", fontsize=8.5, color=INK)
    ax.text(-34, ys[-1] + 0.55, "slower than MTP", ha="left", va="center", fontsize=8.5, color=MUTED)
    ax.text(24, ys[-1] + 0.55, "faster", ha="right", va="center", fontsize=8.5, color=MUTED)
    ax.set_xlabel("output tokens/s at concurrency 8, relative to the MTP head", color=MUTED)
    header(fig, "Throughput at concurrency 8, relative to the MTP head",
           "Qwen3.8-27B-FP8, vLLM 0.34, one H100; 25 prompts per language in static waves of 8")
    legend(fig, [marker("z-lab DFlash2", ACCENT, "o"),
                 marker("z-lab DFlash2, multilingual fine-tune", DEEP, "D", ms=6)])
    save(fig, out)


def fig3(d, out):
    order = [("mtp", "MTP head (k=3)"), ("dflash-zlab", "z-lab DFlash2"), ("dflash-incoai", "incoai DFlash2"),
             ("dflash-redhat", "RedHat DFlash2"), ("dspark-redhat", "RedHat DSpark"),
             ("dflash-cis", "z-lab DFlash2, fine-tune")]
    fig, ax = plt.subplots(figsize=(7.2, 3.9))
    fig.subplots_adjust(left=0.25, right=0.96, top=_y(fig, 1.05), bottom=0.15)
    for i, (m, _) in enumerate(order):
        s = d["summary"][m]
        en, ne = s["al_en"], s["al_non_en"]
        ax.plot([ne, en], [i, i], color=STONE, lw=2.2, zorder=1, solid_capstyle="round")
        ax.plot(en, i, ls="none", marker="o", ms=7.5, mfc=DEEP, mec=PAPER, mew=0.8, zorder=3)
        ax.plot(ne, i, ls="none", marker="o", ms=7.5, mfc=PAPER, mec=ACCENT, mew=1.6, zorder=3)
        ax.text(en + 0.05, i, f"{en:.2f}", ha="left", va="center", fontsize=8.5)
        ax.text(ne - 0.05, i, f"{ne:.2f}", ha="right", va="center", fontsize=8.5)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([n for _, n in order])
    ax.set_ylim(len(order) - 0.5, -0.5)
    ax.set_xlim(1.7, 4.3)
    ax.tick_params(axis="y", length=0, pad=6)
    ax.tick_params(axis="x", length=0)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.grid(axis="x", color=STONE, lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    ax.set_xlabel("mean accepted length", color=MUTED)
    header(fig, "English and the other 19 languages",
           "mean accepted length; non-English is the unweighted mean over 19 languages")
    legend(fig, [marker("English", DEEP, "o", ms=7.5), marker("non-English mean", ACCENT, "o", filled=False, ms=7.5)])
    save(fig, out)


def save(fig, stem):
    fig.savefig(os.path.join(HERE, stem + ".png"), dpi=200)
    fig.savefig(os.path.join(HERE, stem + ".svg"), metadata={"Date": None})
    plt.close(fig)
    print(f"[figures] {stem}.png, {stem}.svg")


if __name__ == "__main__":
    data, d_rows = load()
    fig1(data, "fig1_accepted_length")
    fig2(data, "fig2_c8_vs_mtp")
    fig3(data, "fig3_en_vs_non_en")
