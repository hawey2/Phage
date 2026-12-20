"""The critic, on the real panel.

Same contract as `phagesim.critic`: turn one scalar into something a proposer
can act on, using only training and validation data.  Two things differ from
the simulator's critic, and both follow from the real result.

  * There is no planted mechanism, so nothing here can say a block is causal.
    It reports what the block *carries* on the lineage-held-out tier, which is
    all a real study has.

  * The four-regime table says the phage axis is the weak one, so the failure
    breakdown is cut by phage as well as by host capsule cluster.  A proposer
    told only "recall is poor on KL24" will keep proposing host blocks.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from . import catalogue_real as cat
from .evaluate_real import _fit, _predict, score_set


def _group_slices(groups: list[str], catalogue: dict[str, cat.FeatureGroup]) -> dict[str, slice]:
    out, start = {}, 0
    for g in sorted(set(groups)):
        d = catalogue[g].dim
        out[g] = slice(start, start + d)
        start += d
    return out


def block_importance(
    bench,
    groups: list[str],
    catalogue: dict[str, cat.FeatureGroup],
    ctx: dict[str, Any],
    objective: str = "val_gen",
    n_repeats: int = 3,
) -> dict[str, float]:
    """Permutation importance at block granularity: shuffle a whole block
    across pairs and measure the average precision it costs."""
    groups = sorted(set(groups))
    clf = _fit(bench, catalogue, groups, ctx)
    ps = bench.val_gen if objective == "val_gen" else bench.val_in
    X = cat.encode(groups, catalogue, bench.panel, ps.hi, ps.pj, ctx)
    base = score_set(ps.y, clf.predict_proba(X)[:, 1], ps.hi)["ap"]

    rng = np.random.default_rng(0)
    out: dict[str, float] = {}
    for g, sl in _group_slices(groups, catalogue).items():
        drops = []
        for _ in range(n_repeats):
            Xp = X.copy()
            Xp[:, sl] = Xp[rng.permutation(Xp.shape[0]), sl]
            drops.append(base - score_set(ps.y, clf.predict_proba(Xp)[:, 1], ps.hi)["ap"])
        out[g] = round(float(np.mean(drops)), 4)
    return out


def _recall_rows(key: np.ndarray, y: np.ndarray, pred: np.ndarray, label: str,
                 min_positives: int = 3) -> list[dict[str, Any]]:
    rows = []
    for k in np.unique(key[y == 1]):
        sel = (key == k) & (y == 1)
        if int(sel.sum()) < min_positives:
            continue
        rows.append({
            label: int(k),
            "positives": int(sel.sum()),
            "recalled": int(pred[sel].sum()),
            "recall": round(float(pred[sel].mean()), 3),
        })
    rows.sort(key=lambda r: (r["recall"], -r["positives"]))
    return rows


def failure_breakdown(
    bench,
    groups: list[str],
    catalogue: dict[str, cat.FeatureGroup],
    ctx: dict[str, Any],
    objective: str = "val_gen",
    top: int = 4,
) -> dict[str, Any]:
    """Where the model loses positives, cut by host capsule cluster and by
    phage, plus how much of its ranking is explained by phage breadth alone."""
    clf = _fit(bench, catalogue, groups, ctx)
    ps = bench.val_gen if objective == "val_gen" else bench.val_in
    score = _predict(clf, bench, catalogue, groups, ps, ctx)
    thr = score_set(ps.y, score, ps.hi)["threshold"]
    pred = (score >= thr).astype(int)

    host_cluster = np.asarray(bench.host_groups)[ps.hi]
    phage_cluster = np.asarray(bench.phage_groups)[ps.pj]

    # Breadth of each phage in TRAINING only: the popularity baseline the
    # genomic features have to beat before they have said anything.
    breadth = np.zeros(bench.panel.n_phages)
    tr = bench.train
    np.add.at(breadth, tr.pj, tr.y)
    pair_breadth = breadth[ps.pj]
    corr = float("nan")
    if np.std(pair_breadth) > 0 and np.std(score) > 0:
        corr = float(np.corrcoef(pair_breadth, score)[0, 1])

    by_host = _recall_rows(host_cluster, ps.y, pred, "host_cluster")
    by_phage = _recall_rows(phage_cluster, ps.y, pred, "phage_cluster")
    # "Worst" means something was missed; a fully recalled group in that list
    # would read as a failure it is not.
    missed_host = [r for r in by_host if r["recall"] < 1.0]
    missed_phage = [r for r in by_phage if r["recall"] < 1.0]
    unseen_breadth_pos = int(((ps.y == 1) & (pair_breadth == 0)).sum())
    unseen_breadth_rec = int(((ps.y == 1) & (pair_breadth == 0) & (pred == 1)).sum())

    return {
        "worst_host_clusters": missed_host[:top],
        "worst_phage_clusters": missed_phage[:top],
        "best_phage_clusters": by_phage[-top:][::-1],
        "score_correlation_with_training_breadth": round(corr, 3),
        "positives_on_phages_with_no_training_positive": unseen_breadth_pos,
        "of_those_recalled": unseen_breadth_rec,
        "total_false_positives": int(((pred == 1) & (ps.y == 0)).sum()),
        "total_false_negatives": int(((pred == 0) & (ps.y == 1)).sum()),
    }


def critique(
    bench,
    result: dict[str, Any],
    catalogue: dict[str, cat.FeatureGroup],
    ctx: dict[str, Any],
    objective: str = "val_gen",
) -> dict[str, Any]:
    groups = result["groups"]
    imp = block_importance(bench, groups, catalogue, ctx, objective)
    ranked = sorted(imp.items(), key=lambda kv: -kv[1])
    return {
        "feature_set": groups,
        "objective": objective,
        "objective_value": result["objective_value"],
        "scores": result["scores"],
        "dimension": result["dim"],
        "block_importance": dict(ranked),
        "carrying_the_model": [g for g, _ in ranked[:3]],
        "dead_weight": [g for g, v in ranked if v <= 0.002],
        "failures": failure_breakdown(bench, groups, catalogue, ctx, objective),
    }


def render(c: dict[str, Any]) -> str:
    """Compact text form, which is what goes into the proposer prompt."""
    lines = [
        f"feature set ({len(c['feature_set'])} blocks, {c['dimension']} columns): "
        + ", ".join(c["feature_set"]),
        f"objective ({c['objective']} AP) = {c['objective_value']}",
    ]
    for tier in ("val_in", "val_gen"):
        s = c["scores"].get(tier)
        if s:
            lines.append(
                f"  {tier:<8}AP {s['ap']}  AUROC {s['auroc']}  MCC {s['mcc']}  hit@5 {s['hit@5']}"
            )
    lines.append(
        "block importance (AP lost when the block is permuted): "
        + ", ".join(f"{g} {v:+.3f}" for g, v in c["block_importance"].items())
    )
    if c["dead_weight"]:
        lines.append("contributing nothing: " + ", ".join(c["dead_weight"]))
    f = c["failures"]
    if f["worst_phage_clusters"]:
        lines.append(
            "worst recall by phage cluster: "
            + "; ".join(
                f"P{r['phage_cluster']} {r['recalled']}/{r['positives']}"
                for r in f["worst_phage_clusters"]
            )
        )
    if f["worst_host_clusters"]:
        lines.append(
            "worst recall by host capsule cluster: "
            + "; ".join(
                f"K{r['host_cluster']} {r['recalled']}/{r['positives']}"
                for r in f["worst_host_clusters"]
            )
        )
    lines.append(
        "correlation between the score and how many training hosts the phage lysed: "
        f"{f['score_correlation_with_training_breadth']}"
    )
    lines.append(
        f"positives carried by phages with no training positive: "
        f"{f['of_those_recalled']}/{f['positives_on_phages_with_no_training_positive']} recalled"
    )
    lines.append(
        f"false positives {f['total_false_positives']}, "
        f"false negatives {f['total_false_negatives']}"
    )
    return "\n".join(lines)
