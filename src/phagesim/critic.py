"""The critic: turns a scalar score into something a proposer can act on.

OPRO (arXiv:2309.03409) feeds the optimiser a trajectory of solutions and their
values.  A scalar is enough to hill-climb but not enough to revise a hypothesis.
The LLM-in-the-loop RL work (arXiv:2610.05600) adds a reviewer role that scores
each choice for relevance, complementarity and redundancy.  This module is that
reviewer: it reports which groups carried the model, which were dead weight, and
which hosts the model failed on, in the vocabulary of the catalogue.

Nothing here reads the planted ground truth.  The critic sees only the home
collection's training and validation data, exactly what a real study would have.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .catalogue import CATALOGUE
from .evaluate import Benchmark, PairSet, _fit, _predict, score_set


def _group_slices(groups: list[str]) -> dict[str, slice]:
    out, start = {}, 0
    for g in sorted(set(groups)):
        d = CATALOGUE[g].dim
        out[g] = slice(start, start + d)
        start += d
    return out


def group_importance(
    bench: Benchmark, groups: list[str], objective: str = "val_gen", n_repeats: int = 3
) -> dict[str, float]:
    """Permutation importance at group granularity: shuffle a whole annotation
    block across pairs and measure the AUPR it costs."""
    from .catalogue import encode

    groups = sorted(set(groups))
    clf = _fit(bench, groups)
    ps: PairSet = bench.val_gen if objective == "val_gen" else bench.val_in
    X = encode(groups, bench.home.hosts, bench.home.phages, ps.hi, ps.pj, bench.ctx)
    base = score_set(ps.y, clf.predict_proba(X)[:, 1], ps.hi)["aupr"]

    rng = np.random.default_rng(0)
    slices = _group_slices(groups)
    out = {}
    for g, sl in slices.items():
        drops = []
        for _ in range(n_repeats):
            Xp = X.copy()
            Xp[:, sl] = Xp[rng.permutation(Xp.shape[0]), sl]
            drops.append(base - score_set(ps.y, clf.predict_proba(Xp)[:, 1], ps.hi)["aupr"])
        out[g] = round(float(np.mean(drops)), 4)
    return out


def failure_breakdown(
    bench: Benchmark, groups: list[str], objective: str = "val_gen", top: int = 4
) -> dict[str, Any]:
    """Where the model loses positives, described by host annotation."""
    clf = _fit(bench, groups)
    ps = bench.val_gen if objective == "val_gen" else bench.val_in
    score = _predict(clf, bench, groups, ps)
    thr = score_set(ps.y, score, ps.hi)["threshold"]
    pred = (score >= thr).astype(int)

    by_k: dict[int, list[int]] = {}
    for idx in range(len(ps)):
        if ps.y[idx] == 1:
            k = bench.home.hosts[ps.hi[idx]]["k_type"]
            by_k.setdefault(k, []).append(int(pred[idx]))

    rows = [
        {
            "k_type": f"KL{k + 1}",
            "positives": len(v),
            "recalled": int(sum(v)),
            "recall": round(sum(v) / len(v), 3),
        }
        for k, v in by_k.items()
        if len(v) >= 3
    ]
    rows.sort(key=lambda r: (r["recall"], -r["positives"]))

    n_defended = sum(
        1
        for idx in range(len(ps))
        if ps.y[idx] == 0
        and pred[idx] == 1
        and bench.home.hosts[ps.hi[idx]]["defence"].sum() >= 4
    )
    return {
        "worst_capsule_types": rows[:top],
        "best_capsule_types": rows[-top:][::-1],
        "false_positives_on_heavily_defended_hosts": n_defended,
        "total_false_positives": int(((pred == 1) & (ps.y == 0)).sum()),
        "total_false_negatives": int(((pred == 0) & (ps.y == 1)).sum()),
    }


def critique(bench: Benchmark, result: dict[str, Any], objective: str = "val_gen") -> dict[str, Any]:
    groups = result["groups"]
    imp = group_importance(bench, groups, objective)
    ranked = sorted(imp.items(), key=lambda kv: -kv[1])
    dead = [g for g, v in ranked if v <= 0.002]
    return {
        "feature_set": groups,
        "objective": objective,
        "objective_value": result["objective_value"],
        "scores": result["scores"],
        "dimension": result["dim"],
        "group_importance": dict(ranked),
        "carrying_the_model": [g for g, _ in ranked[:3]],
        "dead_weight": dead,
        "failures": failure_breakdown(bench, groups, objective),
    }


def render(critique_dict: dict[str, Any]) -> str:
    """Compact text form, which is what goes into the proposer prompt."""
    c = critique_dict
    lines = [
        f"feature set ({len(c['feature_set'])} groups, {c['dimension']} columns): "
        + ", ".join(c["feature_set"]),
        f"objective ({c['objective']} AUPR) = {c['objective_value']}",
        "  val_in  AUPR {aupr}  MCC {mcc}  hit@5 {h}".format(
            aupr=c["scores"]["val_in"]["aupr"],
            mcc=c["scores"]["val_in"]["mcc"],
            h=c["scores"]["val_in"]["hit@5"],
        ),
        "  val_gen AUPR {aupr}  MCC {mcc}  hit@5 {h}".format(
            aupr=c["scores"]["val_gen"]["aupr"],
            mcc=c["scores"]["val_gen"]["mcc"],
            h=c["scores"]["val_gen"]["hit@5"],
        ),
        "group importance (AUPR lost when the block is permuted): "
        + ", ".join(f"{g} {v:+.3f}" for g, v in c["group_importance"].items()),
    ]
    if c["dead_weight"]:
        lines.append("contributing nothing: " + ", ".join(c["dead_weight"]))
    f = c["failures"]
    if f["worst_capsule_types"]:
        lines.append(
            "worst recall by host capsule type: "
            + "; ".join(
                f"{r['k_type']} {r['recalled']}/{r['positives']}" for r in f["worst_capsule_types"]
            )
        )
    lines.append(
        f"false positives {f['total_false_positives']} "
        f"(of which {f['false_positives_on_heavily_defended_hosts']} on hosts carrying >=4 "
        f"defence systems), false negatives {f['total_false_negatives']}"
    )
    return "\n".join(lines)
