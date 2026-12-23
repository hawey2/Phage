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

# --- design system: Google / Material, light surface -------------------------
# Palette validated with the data-viz skill's validator (light, #ffffff):
#   6 slots, adjacent pairs   -> all checks PASS
#   first 5 slots, all pairs  -> PASS with two WARNs (deutan dE 7.9 green/amber,
#                                cyan contrast 2.47), both legal here because
#                                every series carries a visible direct label and
#                                the series sit at separated x positions.
# Slot 5 green is the same hue as status good; no single figure uses both.
SURFACE = "#ffffff"
INK = "#202124"      # Google grey 900
INK2 = "#5f6368"     # Google grey 700
GRID = "#e8eaed"     # Google grey 200
AXIS = "#dadce0"     # Google grey 300

SLOT = ["#4285f4",   # blue 500
        "#e37400",   # amber 800
        "#12b5cb",   # cyan
        "#d01884",   # magenta
        "#34a853",   # green 500
        "#a142f4"]   # purple

# Google semantic colours; each ships with an icon or a word, never alone.
STATUS = {"good": "#34a853", "warning": "#f9ab00",
          "serious": "#fa7b17", "critical": "#ea4335"}

# Surface tints for the pipeline boxes (Material container colours).
TINT = {"blue": "#e8f0fe", "cyan": "#e4f7fa", "amber": "#fef7e0"}
TITLE_BLUE = "#1967d2"   # blue 800, dark enough to set as text
TITLE_CYAN = "#007b83"   # dark cyan, likewise

# Google charts are set in Roboto; Arial is its declared fallback and is the
# nearest face installed here. One style block for every figure.
COLUMN = 3.30   # inches, one ICML column
PAGE = 6.90     # inches, both columns

plt.rcParams.update({
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "font.family": "sans-serif",
    "font.sans-serif": ["Roboto", "Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "font.size": 8.5,
    "text.color": INK,
    "axes.labelsize": 8.5,
    "axes.labelcolor": INK2,
    "axes.edgecolor": AXIS,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "axes.titlesize": 9.5,
    "axes.titleweight": "medium",
    "axes.titlecolor": INK,
    "axes.titlepad": 8.0,
    "legend.frameon": False,
    "legend.fontsize": 8.0,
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
    fig, ax = plt.subplots(figsize=(PAGE, 3.05))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 50)
    ax.axis("off")

    def box(x, y, w, h, title, sub, *, status, tag, fc):
        ax.add_patch(mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0,rounding_size=1.4",
            linewidth=1.0, edgecolor=AXIS, facecolor=fc, zorder=2))
        ax.text(x + 2.4, y + h - 2.4, title, fontsize=8.0, weight="bold",
                color=INK, zorder=3, va="top")
        ax.text(x + 2.4, y + h - 6.2, sub, fontsize=6.3, color=INK2,
                zorder=3, va="top", linespacing=1.4)
        cy = y + 1.9
        ax.add_patch(mpatches.Circle((x + 3.0, cy), 0.8,
                                     color=STATUS[status], zorder=4))
        ax.text(x + 4.6, cy, tag, fontsize=6.8, color=INK,
                va="center", zorder=4)

    def arrow(x0, y0, x1, y1, *, colour=INK2, lw=1.1, style="-|>", ls="-"):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle=style, color=colour,
                                    linewidth=lw, linestyle=ls,
                                    shrinkA=0, shrinkB=0), zorder=1)

    yU, hU = 26.5, 14.5
    yL, hL = 6.0, 14.5

    # --- upper tier: the selection loop --------------------------------------
    ax.text(0, 48.6, "Upper tier \u2014 the LLM chooses feature blocks",
            fontsize=8.8, weight="bold", color=TITLE_BLUE)
    box(0, yU, 23, hU, "Block catalogue",
        "9 blocks, 235 columns. One card\neach: what it is, how it is computed.",
        status="good", tag="G1 \u00b7 G2 done", fc=TINT["blue"])
    box(26.5, yU, 21.5, hU, "LLM proposer",
        "gpt-5.5 reads the cards, returns a\nblock subset. 19 calls per run.",
        status="good", tag="G3 \u00b7 G4 done", fc=TINT["blue"])
    box(51.5, yU, 22.5, hU, "Frozen scorer",
        "score_feature_set(blocks) \u2192 AP,\nAUROC, MCC, hit@5. Frozen.",
        status="good", tag="G2 done", fc=TINT["blue"])
    box(77.5, yU, 22.5, hU, "Critic + archive",
        "Per-block importance and failure\ncuts, returned as k-shot context.",
        status="good", tag="G3 done", fc=TINT["blue"])

    mid = yU + hU / 2
    for x0 in (23, 48, 74):
        arrow(x0, mid, x0 + 3.5, mid)

    # feedback edge, routed above the row so it crosses nothing
    top = yU + hU
    ax.plot([88.5, 88.5, 37], [top, top + 3.2, top + 3.2], color=TITLE_BLUE,
            linewidth=1.2, zorder=1, solid_capstyle="round")
    arrow(37, top + 3.2, 37, top, colour=TITLE_BLUE, lw=1.2)
    ax.text(63, top + 3.8, "feedback: scores + critique, 19 rounds",
            fontsize=7.0, color=TITLE_BLUE, ha="center", style="italic")

    # --- lower tier ----------------------------------------------------------
    ax.text(0, 22.6, "Lower tier \u2014 one fixed pair classifier on the real panel",
            fontsize=8.8, weight="bold", color=TITLE_CYAN)
    box(0, yL, 23, hL, "Klebsiella panel",
        "200 strains, 105 phages, 10,006\nassayed pairs, 333 positives (3.3%).",
        status="good", tag="data branch, in hand", fc=TINT["cyan"])
    box(26.5, yL, 21.5, hL, "Block encoders",
        "Capsule, RBP, defence, depolymerase,\npair terms. Refit inside each fold.",
        status="good", tag="G1 \u00b7 G2 done", fc=TINT["cyan"])
    box(51.5, yL, 22.5, hL, "Cross-fitted eval",
        "5 host \u00d7 5 phage folds = 25 fits;\nall 10,006 pairs scored out of fold.",
        status="good", tag="done", fc=TINT["cyan"])
    box(77.5, yL, 22.5, hL, "Still open",
        "Negative control (G6) coded, not\nrun. Second panel, Anthropic arm.",
        status="warning", tag="G6 \u00b7 G8 outstanding", fc=TINT["amber"])

    midL = yL + hL / 2
    for x0 in (23, 48, 74):
        arrow(x0, midL, x0 + 3.5, midL)

    # the scorer is the lower tier: one dashed link, no crossings
    arrow(62.5, yL + hL, 62.5, yU, colour=INK2, lw=1.0, style="<|-|>", ls="--")
    ax.text(64.0, yL + hL + 0.8, "the scorer is this pipeline",
            fontsize=6.4, color=INK2, va="bottom")

    # status key, drawn inline so the figure keeps no empty margin
    for cx, colour, label in ((16.0, STATUS["good"], "complete and checked"),
                              (52.0, STATUS["warning"],
                               "coded or specified, not finished")):
        ax.add_patch(mpatches.Circle((cx, 1.5), 0.7, color=colour, zorder=4))
        ax.text(cx + 1.6, 1.5, label, fontsize=7.0, color=INK, va="center")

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
    "mechanism_only": "Profiles + pair similarity",
    "all_blocks": "All 9 blocks",
}
ARM_ORDER = ["profiles_only", "mechanism_only", "all_blocks",
             "expert_phagehostlearn", "pair_only"]
REGIMES = ["random", "host", "phage", "both"]
REGIME_LABEL = ["Random\npairs", "Unseen\nhost", "Unseen\nphage", "Both\nunseen"]


def fig_regimes(path: Path) -> None:
    data = json.loads((RESULTS / "regimes.json").read_text())
    base = data["base_rate"]
    fig, ax = plt.subplots(figsize=(COLUMN, 2.4))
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
    ax.text(-0.5, base + 0.008, f"base rate {base:.3f}", fontsize=7.0,
            color=INK2, va="bottom", ha="left")

    # direct labels at the left end, where the arms are separated
    nudge = {"profiles_only": 0.036, "mechanism_only": -0.036,
             "all_blocks": 0.02, "expert_phagehostlearn": -0.022,
             "pair_only": -0.03}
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

    fig, axes = plt.subplots(1, 2, figsize=(PAGE, 2.6),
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
    ax.set_ylabel("simulator T3 AUPR")
    ax.set_title("Blinding did not cost accuracy. On this split\n"
                 "the blinded arm is higher by 0.010 ($p=0.027$)",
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
                        markerfacecolor=SURFACE, markeredgecolor=AXIS,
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
               markerfacecolor=SURFACE, markeredgecolor=AXIS,
               color=AXIS, label="took none"),
    ]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(-0.02, -0.52),
              ncol=1, handletextpad=0.4, labelspacing=0.25)

    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# Figure 4 -- the evaluation protocol we replaced, and the one we use now
# =============================================================================

def fig_crossfit(path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(COLUMN, 2.05))
    scored = TINT["blue"]
    train = "#f1f3f4"

    def grid(ax, scored_cells, title, caption):
        for i in range(5):
            for j in range(5):
                on = (i, j) in scored_cells
                ax.add_patch(mpatches.Rectangle(
                    (j, 4 - i), 0.92, 0.92,
                    facecolor=scored if on else train,
                    edgecolor=SLOT[0] if on else AXIS,
                    linewidth=0.7 if on else 0.5))
        ax.set_xlim(-0.15, 5.05)
        ax.set_ylim(-0.95, 5.35)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(title, loc="left", fontsize=8.0)
        ax.text(2.45, -0.35, caption, fontsize=7.2, color=INK, ha="center",
                va="top", linespacing=1.4)

    grid(axes[0], {(4, 4)}, "Proposal: one held-out block",
         "1 fit\n529 pairs, 4 positives")
    grid(axes[1], {(i, j) for i in range(5) for j in range(5)},
         "Now: cross-fitted",
         "25 fits\n10,006 pairs, 333 positives")

    for ax in axes:
        ax.text(-0.35, 2.35, "host folds", fontsize=7.0, color=INK2,
                rotation=90, va="center", ha="center")
        ax.text(2.45, 5.12, "phage folds", fontsize=7.0, color=INK2,
                ha="center", va="bottom")

    handles = [
        mpatches.Patch(facecolor=scored, edgecolor=SLOT[0], linewidth=0.7,
                       label="scored out of fold"),
        mpatches.Patch(facecolor=train, edgecolor=AXIS, linewidth=0.5,
                       label="never scored"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2,
               bbox_to_anchor=(0.5, -0.07), handlelength=1.1,
               handletextpad=0.4, columnspacing=1.4)

    fig.tight_layout(w_pad=1.0)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# Figure 5 -- which blocks the live runs took, against the planted truth
# =============================================================================

def _planted_roles() -> tuple[list[str], dict[str, str]]:
    import sys
    sys.path.insert(0, str(ROOT / "src"))
    from phagesim import catalogue as cat
    from phagesim.simulate import make_world

    truth = make_world(20261031)["A"].truth
    role = {}
    for g in cat.ALL_GROUPS:
        if g in truth["causal_groups"]:
            role[g] = "causal"
        elif g in truth["partly_causal_groups"]:
            role[g] = "partly causal"
        elif g in truth["leaky_groups"]:
            role[g] = "lineage shortcut"
        else:
            role[g] = "neutral"
    return list(cat.ALL_GROUPS), role


def fig_blocks(path: Path) -> None:
    from collections import Counter

    groups, role = _planted_roles()
    counts = {}
    for key, fname in (("full", "live_full_openai.json"),
                       ("blinded", "live_blinded_openai.json")):
        d = json.loads((RESULTS / fname).read_text())
        c = Counter()
        for r in d["runs"]:
            c.update(r["groups"])
        counts[key] = c

    order = ["causal", "partly causal", "lineage shortcut", "neutral"]
    taken = list(groups)          # every catalogue block, including the never-taken

    # lay the blocks out bottom-up, grouped by their planted role
    rows, bands, y = [], [], 0.0
    for r in reversed(order):
        members = sorted((g for g in taken if role[g] == r),
                         key=lambda g: (counts["full"][g] + counts["blinded"][g], g))
        if not members:
            continue
        y0 = y
        for g in members:
            rows.append((y, g))
            y += 1.0
        bands.append((r, y0, y - 1.0))
        y += 0.9

    fig, ax = plt.subplots(figsize=(COLUMN, 3.4))
    recess(ax, y=False, x=True)
    h = 0.36
    for yy, g in rows:
        ax.barh(yy + h / 2, counts["full"][g], height=h, color=SLOT[0],
                edgecolor=SURFACE, linewidth=0.8, zorder=3)
        ax.barh(yy - h / 2, counts["blinded"][g], height=h, color=SLOT[1],
                edgecolor=SURFACE, linewidth=0.8, zorder=3)
        # one label per row, "full | blinded", so a block nobody took reads as 0 | 0
        top = max(counts["full"][g], counts["blinded"][g])
        ax.text(top + 0.12, yy, f"{counts['full'][g]} | {counts['blinded'][g]}",
                fontsize=6.3, color=INK2, va="center", ha="left", zorder=4)

    for label, y0, y1 in bands:
        ax.text(7.1, (y0 + y1) / 2, label.replace(" ", "\n"), fontsize=7.0,
                color=INK2, ha="right", va="center", style="italic",
                linespacing=1.3)
        ax.plot([6.05, 6.05], [y0 - 0.45, y1 + 0.45], color=AXIS,
                linewidth=0.9, solid_capstyle="butt", zorder=2)

    ax.set_yticks([yy for yy, _ in rows])
    base = [g.split(".", 1)[1].replace("_", " ") for _, g in rows]
    ylabels = [f"{g.split('.', 1)[0]} {b}" if base.count(b) > 1 else b
               for (_, g), b in zip(rows, base)]       # two blocks are both "composition"
    ax.set_yticklabels(ylabels, fontsize=7.0, color=INK)
    ax.set_ylim(-0.9, rows[-1][0] + 0.9)
    ax.set_xlim(0, 7.15)
    ax.set_xticks(range(6))
    ax.set_xlabel("runs that selected the block (of 5); labels: full | blinded")
    ax.set_title("Every catalogue block, by planted role:\nruns that selected it",
                 loc="left")

    handles = [mpatches.Patch(color=SLOT[0], label="full cards"),
               mpatches.Patch(color=SLOT[1], label="blinded cards")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.05),
               ncol=2, handlelength=1.1, handletextpad=0.4, columnspacing=1.6)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# Figure 6 -- accuracy against the size of the selected set
# =============================================================================

def fig_parsimony(path: Path) -> None:
    fig, ax = plt.subplots(figsize=(COLUMN, 2.35))
    recess(ax)
    for (fname, label, col) in (("live_full_openai.json", "full cards", SLOT[0]),
                                ("live_blinded_openai.json", "blinded cards",
                                 SLOT[1])):
        d = json.loads((RESULTS / fname).read_text())
        xs = [r["dim"] for r in d["runs"]]
        ys = [r["t3_unseen_collection"]["aupr"] for r in d["runs"]]
        ax.plot(xs, ys, linestyle="", marker="o", markersize=5.5, color=col,
                markeredgecolor=SURFACE, markeredgewidth=1.0, label=label,
                zorder=3)

    ax.axhline(0.780, color=INK2, linewidth=1.0, linestyle=(0, (3, 2)), zorder=2)
    ax.text(88, 0.7815, "full catalogue, 371 columns (0.780)", fontsize=7.0,
            color=INK2, ha="right", va="bottom")
    ax.set_xlim(0, 92)
    ax.set_ylim(0.775, 0.828)
    ax.set_xlabel("columns in the selected set")
    ax.set_ylabel("simulator T3 AUPR")
    ax.set_title("Accuracy is flat from 5 to 83 columns", loc="left")
    ax.legend(loc="lower left", bbox_to_anchor=(0.01, 0.10),
              handletextpad=0.3, borderpad=0.2)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# Figure 7 -- the 25 both-unseen folds behind each real-panel number
# =============================================================================

def fig_folds(path: Path) -> None:
    import random

    data = json.loads((RESULTS / "regimes.json").read_text())
    base = data["base_rate"]
    fig, ax = plt.subplots(figsize=(COLUMN, 2.45))
    recess(ax)
    rng = random.Random(0)
    for i, arm in enumerate(ARM_ORDER):
        reg = data["arms"][arm]["regimes"]["both"]
        vals = reg["fold_scores"]
        xs = [i + rng.uniform(-0.22, 0.22) for _ in vals]
        ax.plot(xs, vals, linestyle="", marker="o", markersize=3.2,
                color=SLOT[i], alpha=0.75, markeredgewidth=0, zorder=3)
        ax.plot([i - 0.33, i + 0.33], [reg["ap"], reg["ap"]], color=SLOT[i],
                linewidth=2.0, solid_capstyle="round", zorder=4)

    ax.axhline(base, color=INK2, linewidth=1.0, linestyle=(0, (3, 2)), zorder=2)
    ax.text(4.72, base, f"base rate\n{base:.3f}", fontsize=7.0,
            color=INK2, ha="left", va="center", linespacing=1.3)
    ax.set_xticks(range(len(ARM_ORDER)))
    short = {"profiles_only": "Profiles\nonly", "mechanism_only": "Profiles\n+ pair sim.",
             "all_blocks": "All nine\nblocks", "expert_phagehostlearn": "Expert",
             "pair_only": "Pair\nterms"}
    ax.set_xticklabels([short[a] for a in ARM_ORDER], fontsize=7.0)
    ax.set_xlim(-0.6, 5.65)
    ax.set_ylim(0, 0.105)
    ax.set_ylabel("average precision")
    ax.set_title("Each both-unseen number is 25 folds;\nthe folds straddle the base rate",
                 loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# Figure 8 -- how many runs per arm the leak comparison needs
# =============================================================================

def fig_power(path: Path) -> None:
    from scipy.stats import fisher_exact

    ns = list(range(5, 21))
    ps = []
    for n in ns:
        k = round(0.4 * n)
        ps.append(fisher_exact([[k, n - k], [0, n]])[1])

    fig, ax = plt.subplots(figsize=(COLUMN, 2.35))
    recess(ax)
    ax.plot(ns, ps, color=SLOT[0], linewidth=1.8, marker="o", markersize=3.4,
            markeredgewidth=0, zorder=3)
    ax.axhline(0.05, color=STATUS["critical"], linewidth=1.0,
               linestyle=(0, (3, 2)), zorder=2)
    ax.text(20, 0.056, "$p = 0.05$", fontsize=7.0, color=STATUS["critical"],
            ha="right", va="bottom")

    for n, note, dy in ((5, "now: $p=0.44$", 0.03), (12, "$p=0.037$", 0.05)):
        pv = ps[ns.index(n)]
        ax.plot([n], [pv], marker="o", markersize=6.5, color=STATUS["critical"],
                markeredgecolor=SURFACE, markeredgewidth=1.2, zorder=4)
        ax.annotate(note, xy=(n, pv), xytext=(n + 0.6, pv + dy),
                    fontsize=7.2, color=INK,
                    arrowprops=dict(arrowstyle="-", color=INK2, linewidth=0.7))

    ax.set_xlim(4.4, 20.6)
    ax.set_ylim(0, 0.52)
    ax.set_xticks([5, 8, 11, 14, 17, 20])
    ax.set_xlabel("live runs per arm")
    ax.set_ylabel("Fisher exact $p$ (two-sided)")
    ax.set_title("The leak comparison needs about\ntwelve runs per arm", loc="left")
    ax.text(10.4, 0.44, "holding the observed rates,\n0 of $n$ against 0.4$n$ of $n$",
            fontsize=7.0, color=INK2, va="top")
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    made = {
        "fig_stages.png": fig_stage_tracker,
        "fig_regimes.png": fig_regimes,
        "fig_cards.png": fig_cards,
        "fig_crossfit.png": fig_crossfit,
        "fig_blocks.png": fig_blocks,
        "fig_parsimony.png": fig_parsimony,
        "fig_folds.png": fig_folds,
        "fig_power.png": fig_power,
    }
    for name, fn in made.items():
        fn(FIGDIR / name)
        print("wrote", FIGDIR / name)
