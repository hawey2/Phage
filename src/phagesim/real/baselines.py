"""Baselines for the real panel.

Three of these are not feature sets and do not go through the evaluator, which
is the point: if a model that reads no genome at all scores well, a genomic
model has to beat that before it has said anything.

    popularity              rank phages by how many hosts they lysed in training.
                            Top 10 phages carry 37.6% of all positives, so this
                            is a strong hit@5 baseline and a weak AP one.
    microbiologist          the published hand procedure: find training strains
                            with a similar capsule, suggest what lysed them,
                            narrow phages first.
    random                  shuffled scores, the floor.

    expert_identity         K-locus identity + RBP family: identity-only, expected leaky.
    phagehostlearn_like     ESM-2 profiles both sides: what the published method uses.
    all_blocks              the whole catalogue.
    classical selection     random subset / greedy forward at a matched budget.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

from . import catalogue_real as cat
from .evaluate_real import evaluate, score_set

# Names matter here: they end up in the report, and calling an identity-only
# set "PhageHostLearn" misdescribes what that method does.  Boeckaerts et al.
# embed K-locus proteins and RBPs with ESM-2; they do not one-hot the capsule
# type.  The arm that corresponds to their method is `phagehostlearn_like`.
EXPERT_SETS = {
    "expert_identity": ["host.k_locus_cluster", "phage.rbp_family"],
    "phagehostlearn_like": ["host.k_locus_profile", "phage.rbp_profile"],
    "expert_adsorption": [
        "host.k_locus_profile",
        "phage.rbp_profile",
        "pair.rbp_locus_similarity",
    ],
}


# --------------------------------------------------------------------------
# label-only baselines
# --------------------------------------------------------------------------

def popularity_scores(bench, ps) -> np.ndarray:
    """Phage breadth measured on training pairs only."""
    breadth = np.zeros(bench.panel.n_phages, float)
    for idx in range(len(bench.train)):
        if bench.train.y[idx] == 1:
            breadth[bench.train.pj[idx]] += 1
    return breadth[ps.pj]


def microbiologist_scores(bench, ps, ctx, top_n: int = 10) -> np.ndarray:
    """The published hand procedure, scored as a ranking.

    For each host, look at the training strains whose capsule locus is most
    similar, collect the phages that lysed them, and prefer the narrow ones --
    exactly the 'informed microbiologist' comparison in the original notebook.
    """
    nb = ctx.get("capsule_neighbours", {})
    pos = ctx.get("train_positive_phages_by_host", {})
    breadth = np.zeros(bench.panel.n_phages, float)
    for idx in range(len(bench.train)):
        if bench.train.y[idx] == 1:
            breadth[bench.train.pj[idx]] += 1

    out = np.zeros(len(ps), float)
    for r, (i, j) in enumerate(zip(ps.hi, ps.pj)):
        weight = 0.0
        for t, w in nb.get(int(i), [])[:top_n]:
            if int(j) in pos.get(int(t), []):
                weight += w
        # Suggested at all beats not suggested; among suggestions, narrow first.
        out[r] = weight * 10.0 - 0.001 * breadth[j]
    return out


def random_scores(bench, ps, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).random(len(ps))


def run_label_baselines(bench, ctx, tiers: tuple[str, ...] = ("val_gen", "test_t3_both_unseen")) -> dict:
    """Score the three genome-free baselines on the named tiers."""
    sets = {
        "val_in": bench.val_in,
        "val_gen": bench.val_gen,
        "test_t1_unseen_strain": bench.test_t1,
        "test_t2_unseen_phage": bench.test_t2,
        "test_t3_both_unseen": bench.test_t3,
    }
    fns: dict[str, Callable] = {
        "popularity": lambda ps: popularity_scores(bench, ps),
        "microbiologist": lambda ps: microbiologist_scores(bench, ps, ctx),
        "random": lambda ps: random_scores(bench, ps),
    }
    out: dict[str, Any] = {}
    for name, fn in fns.items():
        out[name] = {}
        for tier in tiers:
            ps = sets[tier]
            out[name][tier] = score_set(ps.y, fn(ps), ps.hi) if len(ps) else {"ap": float("nan")}
    return out


# --------------------------------------------------------------------------
# feature-set baselines
# --------------------------------------------------------------------------

def random_search(catalogue, scorer, budget: int = 19, seed: int = 0,
                  size_range: tuple[int, int] = (2, 6)) -> dict:
    rng = np.random.default_rng(seed)
    names = list(catalogue)
    best = None
    for _ in range(budget):
        k = int(rng.integers(size_range[0], min(size_range[1], len(names)) + 1))
        groups = sorted(rng.choice(names, size=k, replace=False).tolist())
        res = scorer(groups)
        if res["error"] or np.isnan(res["ap"]):
            continue
        if best is None or res["ap"] > best["ap"]:
            best = {"groups": groups, **res}
    return best or {"groups": [], "ap": float("nan")}


def greedy_forward(catalogue, scorer, budget: int = 19) -> dict:
    """Add the block that helps most, until the budget runs out or nothing helps."""
    names = list(catalogue)
    chosen: list[str] = []
    best_ap, spent = -np.inf, 0
    while spent < budget:
        cand, cand_ap = None, best_ap
        for n in names:
            if n in chosen or spent >= budget:
                continue
            res = scorer(sorted(chosen + [n]))
            spent += 1
            if res["error"] or np.isnan(res["ap"]):
                continue
            if res["ap"] > cand_ap:
                cand, cand_ap = n, res["ap"]
        if cand is None:
            break
        chosen.append(cand)
        best_ap = cand_ap
    return {"groups": sorted(chosen), "ap": round(float(best_ap), 4) if chosen else float("nan"),
            "calls_used": spent}


def run_feature_baselines(bench, catalogue, ctx, budget: int = 19,
                          objective: str = "val_gen", include_test: bool = True) -> dict:
    """Expert sets, the whole catalogue, and the two classical selectors."""
    from .evaluate_real import make_scorer

    out: dict[str, Any] = {}
    for name, groups in EXPERT_SETS.items():
        groups = [g for g in groups if g in catalogue]
        if groups:
            out[name] = evaluate(bench, groups, catalogue, ctx, objective, include_test)
    out["all_blocks"] = evaluate(bench, list(catalogue), catalogue, ctx, objective, include_test)

    scorer = make_scorer(bench, catalogue, ctx, objective)
    for name, picked in (
        ("random_search", random_search(catalogue, scorer, budget)),
        ("greedy_forward", greedy_forward(catalogue, scorer, budget)),
    ):
        if picked["groups"]:
            out[name] = evaluate(bench, picked["groups"], catalogue, ctx, objective, include_test)
            out[name]["selection"] = {k: v for k, v in picked.items() if k != "groups"}
    return out
