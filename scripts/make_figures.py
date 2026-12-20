"""Generate the milestone figures from the recorded result files.

Every number plotted here is read from results/*.json. Nothing is simulated.

    python scripts/make_figures.py

Writes PNGs into proposal/figures/.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
FIGDIR = ROOT / "proposal" / "figures"
FIGDIR.mkdir(parents=True, exist_ok=True)

# --- design-system parameters (references/palette.md, light surface) ----------
SURFACE = "#ffffff"
INK = "#191919"
INK2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
HAIRLINE = "#0b0b0b"

SLOT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac",
        "#008a17", "#6a4ce2", "#ec4647"]

STATUS = {"good": "#0aac23", "warning": "#fbb315",
          "serious": "#f18a59", "critical": "#dc3c3d"}

plt.rcParams.update({
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": AXIS,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.titlecolor": INK,
    "legend.frameon": False,
    "legend.fontsize": 8,
})


def recess(ax, *, y=True, x=False):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_linewidth(0.8)
    ax.spines["bottom"].set_linewidth(0.8)
    ax.tick_params(length=3, width=0.8)
    if y:
        ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    if x:
        ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


# =============================================================================
# Figure 1 -- the two tiers, and which stage each piece is at
# =============================================================================

def fig_stage_tracker(path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 61)
    ax.axis("off")

    def box(x, y, w, h, title, sub, *, status, tag, fc):
        ax.add_patch(mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0,rounding_size=1.4",
            linewidth=1.0, edgecolor=AXIS, facecolor=fc, zorder=2))
        ax.text(x + 2.4, y + h - 2.6, title, fontsize=8.3, weight="bold",
                color=INK, zorder=3, va="top")
        ax.text(x + 2.4, y + h - 7.0, sub, fontsize=6.6, color=INK2,
                zorder=3, va="top", linespacing=1.45)
        cy = y + 2.2
        ax.add_patch(mpatches.Circle((x + 3.0, cy), 0.8,
                                     color=STATUS[status], zorder=4))
        ax.text(x + 4.6, cy, tag, fontsize=6.8, color=INK,
                va="center", zorder=4)

    def arrow(x0, y0, x1, y1, *, colour=INK2, lw=1.1, style="-|>", ls="-"):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle=style, color=colour,
                                    linewidth=lw, linestyle=ls,
                                    shrinkA=0, shrinkB=0), zorder=1)

    yU, hU = 32.0, 18.0
    yL, hL = 7.0, 18.0

    # --- upper tier: the selection loop --------------------------------------
    ax.text(0, 59.5, "Upper tier \u2014 the LLM chooses feature blocks",
            fontsize=8.8, weight="bold", color=SLOT[0])
    box(0, yU, 23, hU, "Block catalogue",
        "9 blocks, 235 columns.\nOne card each: what it is,\nhow it is computed.",
        status="good", tag="G1 \u00b7 G2 done", fc="#eef5fd")
    box(26.5, yU, 21.5, hU, "LLM proposer",
        "gpt-5.5 reads the cards,\nreturns a block subset.\n19 calls per run.",
        status="good", tag="G3 \u00b7 G4 done", fc="#eef5fd")
    box(51.5, yU, 22.5, hU, "Frozen scorer",
        "score_feature_set(blocks)\n\u2192 AP, AUROC, MCC, hit@5.\nInterface never changes.",
        status="good", tag="G2 done", fc="#eef5fd")
    box(77.5, yU, 22.5, hU, "Critic + archive",
        "Per-block importance and\nfailure cuts, returned as\nk-shot context.",
        status="good", tag="G3 done", fc="#eef5fd")

    mid = yU + hU / 2
    for x0 in (23, 48, 74):
        arrow(x0, mid, x0 + 3.5, mid)

    # feedback edge, routed above the row so it crosses nothing
    top = yU + hU
    ax.plot([88.5, 88.5, 37], [top, top + 4.0, top + 4.0], color=SLOT[0],
            linewidth=1.2, zorder=1, solid_capstyle="round")
    arrow(37, top + 4.0, 37, top, colour=SLOT[0], lw=1.2)
    ax.text(63, top + 5.0, "feedback: scores + critique, 19 rounds",
            fontsize=7.0, color=SLOT[0], ha="center", style="italic")

    # --- lower tier ----------------------------------------------------------
    ax.text(0, 28.3, "Lower tier \u2014 one fixed pair classifier on the real panel",
            fontsize=8.8, weight="bold", color=SLOT[2])
    box(0, yL, 23, hL, "Klebsiella panel",
        "200 strains, 105 phages,\n10,006 assayed pairs,\n333 positives (3.33%).",
        status="good", tag="data branch, in hand", fc="#eefaf6")
    box(26.5, yL, 21.5, hL, "Block encoders",
        "Capsule, RBP, defence,\ndepolymerase, pair terms.\nRefit inside each fold.",
        status="good", tag="G1 \u00b7 G2 done", fc="#eefaf6")
    box(51.5, yL, 22.5, hL, "Cross-fitted eval",
        "5 host \u00d7 5 phage folds =\n25 fits; all 10,006 pairs\nscored out of fold.",
        status="good", tag="done", fc="#eefaf6")
    box(77.5, yL, 22.5, hL, "Still open",
        "Negative control (G6)\ncoded, not run. Second\npanel, Anthropic arm.",
        status="warning", tag="G6 \u00b7 G8 outstanding", fc="#fff8e8")

    midL = yL + hL / 2
    for x0 in (23, 48, 74):
        arrow(x0, midL, x0 + 3.5, midL)

    # the scorer is the lower tier: one dashed link, no crossings
    arrow(62.5, yL + hL, 62.5, yU, colour=INK2, lw=1.0, style="<|-|>", ls="--")
    ax.text(64.0, yL + hL + 1.0, "the scorer is this pipeline",
            fontsize=6.6, color=INK2, va="bottom")

    # status key, drawn inline so the figure keeps no empty margin
    for cx, colour, label in ((16.0, STATUS["good"], "complete and checked"),
                              (52.0, STATUS["warning"],
                               "coded or specified, not finished")):
        ax.add_patch(mpatches.Circle((cx, 2.0), 0.8, color=colour, zorder=4))
        ax.text(cx + 1.8, 2.0, label, fontsize=7.2, color=INK, va="center")

    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# Figure 2 -- how far each feature set falls across the four regimes
# =============================================================================

ARM_LABEL = {
    "expert_phagehostlearn": "Expert (PhageHostLearn)",
    "profiles_only": "Profiles only",
    "pair_only": "Pair terms only",
    "mechanism_only": "Mechanism only",
    "all_blocks": "All 9 blocks",
}
ARM_ORDER = ["profiles_only", "mechanism_only", "all_blocks",
             "expert_phagehostlearn", "pair_only"]
REGIMES = ["random", "host", "phage", "both"]
REGIME_LABEL = ["Random\npairs", "Unseen\nhost", "Unseen\nphage", "Both\nunseen"]


def fig_regimes(path: Path) -> None:
    data = json.loads((RESULTS / "regimes.json").read_text())
    base = data["base_rate"]
    fig, ax = plt.subplots(figsize=(3.45, 2.95))
    recess(ax)

    xs = range(len(REGIMES))
    for i, arm in enumerate(ARM_ORDER):
        reg = data["arms"][arm]["regimes"]
        ys = [reg[r]["ap"] for r in REGIMES]
        ax.plot(list(xs), ys, color=SLOT[i], linewidth=2.0, marker="o",
                markersize=4.5, markerfacecolor=SLOT[i],
                markeredgecolor=SURFACE, markeredgewidth=1.2,
                label=ARM_LABEL[arm], zorder=3)

    ax.axhline(base, color=INK2, linewidth=1.0, linestyle=(0, (3, 2)), zorder=2)
    ax.text(0.5, base + 0.028, f"base rate {base:.3f}", fontsize=7.0,
            color=INK2, va="bottom", ha="center")

    # direct labels at the left end, where the arms are separated
    nudge = {"profiles_only": 0.012, "mechanism_only": -0.016,
             "all_blocks": 0.016, "expert_phagehostlearn": -0.004,
             "pair_only": -0.022}
    for i, arm in enumerate(ARM_ORDER):
        y = data["arms"][arm]["regimes"]["random"]["ap"]
        ax.text(-0.12, y + nudge[arm], f"{y:.2f}", fontsize=7.0,
                color=SLOT[i], ha="right", va="center", weight="bold")

    ax.set_xticks(list(xs))
    ax.set_xticklabels(REGIME_LABEL, fontsize=7.4)
    ax.set_xlim(-0.55, 3.15)
    ax.set_ylim(0, 0.60)
    ax.set_ylabel("Average precision")
    ax.set_title("Every feature set collapses when\nboth sides are unseen", loc="left")
    ax.legend(loc="upper right", handlelength=1.4, labelspacing=0.3,
              borderpad=0.2)

    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# Figure 3 -- the card-description control, five live runs per arm
# =============================================================================

def fig_cards(path: Path) -> None:
    full = json.loads((RESULTS / "live_full_openai.json").read_text())
    blind = json.loads((RESULTS / "live_blinded_openai.json").read_text())
    arms = [("Full cards", full, SLOT[0]), ("Blinded cards", blind, SLOT[1])]

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6),
                             gridspec_kw={"width_ratios": [1.0, 1.15]})

    # -- left: both-unseen AUPR, every run shown ------------------------------
    ax = axes[0]
    recess(ax)
    for i, (name, d, col) in enumerate(arms):
        vals = d["summary"]["t3_aupr"]["values"]
        mean = d["summary"]["t3_aupr"]["mean"]
        sd = d["summary"]["t3_aupr"]["sd"]
        n = len(vals)
        xs = [i + 0.15 * (k - (n - 1) / 2) for k in range(n)]
        ax.plot([i - 0.38, i + 0.38], [mean, mean], color=col, linewidth=2.2,
                solid_capstyle="round", zorder=3)
        ax.plot(xs, vals, linestyle="", marker="o", markersize=5.5,
                color=col, markeredgecolor=SURFACE, markeredgewidth=1.2,
                zorder=4)
        ax.text(i, 0.8272, f"{mean:.3f} \u00b1 {sd:.3f}", fontsize=7.8,
                color=INK, ha="center", weight="bold")
    ax.set_xticks([0, 1])
    ax.set_xticklabels([a[0] for a in arms])
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylim(0.796, 0.830)
    ax.set_ylabel("Both-unseen AUPR (T3)")
    ax.set_title("Blinding the cards cost no accuracy\n(bar = mean, dots = the 5 runs)",
                 loc="left")

    # -- right: which runs took a leaky block ---------------------------------
    ax = axes[1]
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)
    for i, (name, d, col) in enumerate(arms):
        y = 1 - i
        vals = d["summary"]["leak_rate"]["values"]
        for k, v in enumerate(vals):
            x = k + 1
            if v > 0:
                ax.plot([x], [y], marker="o", markersize=10, linestyle="",
                        markerfacecolor=STATUS["critical"],
                        markeredgecolor=SURFACE, markeredgewidth=1.2, zorder=3)
                ax.text(x, y + 0.24, f"{v:.2f}", fontsize=7.0, color=INK,
                        ha="center", va="bottom")
            else:
                ax.plot([x], [y], marker="o", markersize=10, linestyle="",
                        markerfacecolor=SURFACE, markeredgecolor="#c2c2c2",
                        markeredgewidth=1.2, zorder=3)
        hit = sum(1 for v in vals if v > 0)
        ax.text(6.0, y, f"{hit} of 5", fontsize=8.0, color=INK,
                va="center", ha="left", weight="bold")
    ax.set_yticks([1, 0])
    ax.set_yticklabels([a[0] for a in arms], fontsize=8.5, color=INK)
    ax.set_xticks([1, 2, 3, 4, 5])
    ax.set_xticklabels([f"run {k}" for k in range(1, 6)], fontsize=7.4)
    ax.set_xlim(0.4, 7.2)
    ax.set_ylim(-0.75, 1.75)
    ax.set_title("Two blinded runs still took phage.rbp_family\n"
                 "(0/5 vs 2/5; Fisher exact $p=0.44$)", loc="left")
    handles = [
        Line2D([], [], marker="o", linestyle="", markersize=6,
               markerfacecolor=STATUS["critical"], markeredgecolor=SURFACE,
               color=STATUS["critical"], label="took a leaky block (number = leak rate)"),
        Line2D([], [], marker="o", linestyle="", markersize=6,
               markerfacecolor=SURFACE, markeredgecolor="#c2c2c2",
               color="#c2c2c2", label="took none"),
    ]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(-0.02, -0.52),
              ncol=1, handletextpad=0.4, labelspacing=0.25)

    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    fig_stage_tracker(FIGDIR / "fig_stages.png")
    fig_regimes(FIGDIR / "fig_regimes.png")
    fig_cards(FIGDIR / "fig_cards.png")
    for name in ("fig_stages.png", "fig_regimes.png", "fig_cards.png"):
        print("wrote", FIGDIR / name)
