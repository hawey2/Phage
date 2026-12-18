"""The frozen evaluator for the real panel, and the scoring interface.

Same contract as the simulator's evaluator and the same EVALUATOR_SPEC: one
estimator, one set of hyperparameters, one seed, fixed before any search runs.
A proposal changes which columns go in; nothing else moves.

`score_feature_set` is the interface the search loop is written against:

    score_feature_set(block_ids) -> {"ap", "auroc", "mcc", "hit@5",
                                     "fold_scores", "dim", "error"}

`mock_scorer` returns the same shape from a deterministic hash, so the loop can
be built and debugged before the data pipeline is finished.
"""

from __future__ import annotations

import hashlib
from typing import Any, Callable

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, matthews_corrcoef, roc_auc_score

from . import catalogue_real as cat

EVALUATOR_SPEC = {
    "estimator": "sklearn.ensemble.HistGradientBoostingClassifier",
    "max_iter": 200,
    "learning_rate": 0.08,
    "max_leaf_nodes": 31,
    "l2_regularization": 1.0,
    "early_stopping": False,
    "class_weight": "balanced",
    "random_state": 0,
}


def _make_clf() -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        max_iter=EVALUATOR_SPEC["max_iter"],
        learning_rate=EVALUATOR_SPEC["learning_rate"],
        max_leaf_nodes=EVALUATOR_SPEC["max_leaf_nodes"],
        l2_regularization=EVALUATOR_SPEC["l2_regularization"],
        early_stopping=False,
        class_weight="balanced",
        random_state=EVALUATOR_SPEC["random_state"],
    )


# --------------------------------------------------------------------------
# metrics
# --------------------------------------------------------------------------

def hit_ratio_at_k(y: np.ndarray, score: np.ndarray, hi: np.ndarray, k: int = 5) -> float:
    """Share of hosts with a true infector in their top-k phages.

    Hosts with no positive are skipped: they cannot be hit, and counting them
    would make a tier look worse the more unhittable hosts it contains.
    """
    hits = hosts = 0
    for h in np.unique(hi):
        m = hi == h
        if y[m].sum() == 0:
            continue
        hosts += 1
        order = np.argsort(-score[m])[:k]
        hits += int(y[m][order].sum() > 0)
    return hits / hosts if hosts else float("nan")


def best_mcc(y: np.ndarray, score: np.ndarray) -> tuple[float, float]:
    grid = np.quantile(score, np.linspace(0.50, 0.999, 60))
    best, thr = -1.0, 0.5
    for t in np.unique(grid):
        m = matthews_corrcoef(y, (score >= t).astype(int))
        if m > best:
            best, thr = float(m), float(t)
    return best, thr


def score_set(y: np.ndarray, score: np.ndarray, hi: np.ndarray, thr: float | None = None) -> dict:
    if y.size == 0 or y.sum() == 0 or y.sum() == y.size:
        return {"ap": float("nan"), "auroc": float("nan"), "mcc": float("nan"),
                "hit@5": float("nan"), "n": int(y.size), "positives": int(y.sum())}
    if thr is None:
        mcc, thr = best_mcc(y, score)
    else:
        mcc = float(matthews_corrcoef(y, (score >= thr).astype(int)))
    return {
        "ap": round(float(average_precision_score(y, score)), 4),
        "auroc": round(float(roc_auc_score(y, score)), 4),
        "mcc": round(float(mcc), 4),
        "hit@5": round(hit_ratio_at_k(y, score, hi, 5), 4),
        "n": int(y.size),
        "positives": int(y.sum()),
        "threshold": round(float(thr), 4),
    }


# --------------------------------------------------------------------------
# fit / predict
# --------------------------------------------------------------------------

def _fit(bench, catalogue, groups, ctx):
    X = cat.encode(groups, catalogue, bench.panel, bench.train.hi, bench.train.pj, ctx)
    clf = _make_clf()
    clf.fit(X, bench.train.y)
    return clf


def _predict(clf, bench, catalogue, groups, ps, ctx) -> np.ndarray:
    X = cat.encode(groups, catalogue, bench.panel, ps.hi, ps.pj, ctx)
    return clf.predict_proba(X)[:, 1]


def evaluate(
    bench,
    groups: list[str],
    catalogue: dict[str, cat.FeatureGroup],
    ctx: dict[str, Any],
    objective: str = "val_gen",
    include_test: bool = False,
) -> dict[str, Any]:
    """Score one feature set.  Test tiers only when explicitly asked for."""
    groups = sorted(set(groups))
    if not groups:
        raise ValueError("empty feature set")
    clf = _fit(bench, catalogue, groups, ctx)

    out: dict[str, Any] = {
        "groups": groups,
        "n_groups": len(groups),
        "dim": cat.total_dim(groups, catalogue),
        "annotation_cost": cat.total_cost(groups, catalogue),
        "leak_rate": round(cat.leak_rate(groups), 4),
        "objective": objective,
        "scores": {},
    }
    for ps in (bench.val_in, bench.val_gen):
        out["scores"][ps.name] = score_set(ps.y, _predict(clf, bench, catalogue, groups, ps, ctx), ps.hi)

    out["objective_value"] = out["scores"][objective]["ap"]
    thr = out["scores"][objective].get("threshold")

    if include_test:
        for ps in (bench.test_t1, bench.test_t2, bench.test_t3):
            out["scores"][ps.name] = score_set(
                ps.y, _predict(clf, bench, catalogue, groups, ps, ctx), ps.hi, thr=thr
            )
        vi = out["scores"]["val_in"]["ap"]
        t3 = out["scores"]["test_t3_both_unseen"]["ap"]
        if not (np.isnan(vi) or np.isnan(t3)):
            out["generalisation_gap"] = round(vi - t3, 4)
    return out


# --------------------------------------------------------------------------
# cross-fitted both-unseen evaluation
# --------------------------------------------------------------------------

def crossfit(
    bench,
    groups: list[str],
    catalogue: dict[str, cat.FeatureGroup],
    mode: str = "both",
    n_host_folds: int = 5,
    n_phage_folds: int = 5,
    seed: int = 0,
    profile_dim: int = cat.PROFILE_DIM,
) -> dict[str, Any]:
    """Score every assayed pair out of fold, in one of four regimes.

        random   pairs held out at random; both entities seen. The ceiling.
        host     capsule clusters held out, every phage seen. This is the
                 published LOGOCV setting, so it is the one that can be checked
                 against a number somebody else reported.
        phage    phage clusters held out, every host seen.
        both     both held out. The regime the project is about.

    Running all four localises a failure: an arm at chance in `both` but strong
    in `host` says the phage axis is what breaks, which is a finding. The same
    arm at chance in `host` as well says the pipeline is broken, which is a bug.
    """
    if mode == "both":
        return _crossfit_grid(bench, groups, catalogue, n_host_folds, n_phage_folds, seed, profile_dim)
    return _crossfit_axis(bench, groups, catalogue, mode, max(n_host_folds, n_phage_folds), seed, profile_dim)


def _crossfit_axis(bench, groups, catalogue, mode, n_folds, seed, profile_dim) -> dict[str, Any]:
    from .splits import PairSet

    rng = np.random.default_rng(seed)
    hi_all, pj_all, y_all = bench.panel.pairs()

    if mode == "random":
        key = rng.permutation(len(y_all)) % n_folds
    elif mode == "host":
        uniq = np.unique(bench.host_groups)
        rng.shuffle(uniq)
        assign = {g: i % n_folds for i, g in enumerate(uniq)}
        key = np.array([assign[g] for g in bench.host_groups[hi_all]])
    elif mode == "phage":
        uniq = np.unique(bench.phage_groups)
        rng.shuffle(uniq)
        assign = {g: i % n_folds for i, g in enumerate(uniq)}
        key = np.array([assign[g] for g in bench.phage_groups[pj_all]])
    else:
        raise ValueError(f"unknown mode {mode!r}")

    pred = np.full(y_all.shape, np.nan)
    fold_scores: list[float] = []
    for f in range(n_folds):
        test = key == f
        train = ~test
        if test.sum() == 0 or train.sum() == 0:
            continue
        tr = PairSet("fold_train", hi_all[train], pj_all[train], y_all[train])
        if tr.y.sum() == 0:
            continue
        ctx = cat.prepare_context(bench, profile_dim=profile_dim, train=tr)
        clf = _make_clf()
        clf.fit(cat.encode(groups, catalogue, bench.panel, tr.hi, tr.pj, ctx), tr.y)
        p = clf.predict_proba(
            cat.encode(groups, catalogue, bench.panel, hi_all[test], pj_all[test], ctx))[:, 1]
        pred[test] = p
        if 0 < y_all[test].sum() < test.sum():
            fold_scores.append(round(float(average_precision_score(y_all[test], p)), 4))

    done = ~np.isnan(pred)
    out = score_set(y_all[done], pred[done], hi_all[done])
    out.update({"mode": mode, "fold_scores": fold_scores, "n_folds": len(fold_scores),
                "coverage": round(float(done.mean()), 4), "_pred": pred, "_mask": done})
    return out


def _crossfit_grid(
    bench,
    groups: list[str],
    catalogue: dict[str, cat.FeatureGroup],
    n_host_folds: int = 5,
    n_phage_folds: int = 5,
    seed: int = 0,
    profile_dim: int = cat.PROFILE_DIM,
) -> dict[str, Any]:
    """Score every assayed pair in the both-unseen regime, out of fold.

    A single both-unseen holdout keeps only the hosts in one block crossed with
    the phages in another -- on this panel about 4% of pairs, which is roughly
    a dozen positives.  Average precision on a dozen positives is not an
    estimate anybody should compare arms with.

    Crossing a host-cluster partition with a phage-cluster partition and
    predicting each cell from a model that saw neither its hosts nor its phages
    scores all 10,006 pairs instead, each one by a model for which both of its
    entities were unseen.  Costs n_host_folds x n_phage_folds fits.

    The context is refit inside every fold.  The affinity tables and the
    capsule neighbourhood are built from training positives, so reusing a
    context fitted on the whole panel would leak the held-out cell's own label
    back into its features.
    """
    from .splits import PairSet

    rng = np.random.default_rng(seed)
    hg, pg = bench.host_groups, bench.phage_groups
    hu, pu = np.unique(hg), np.unique(pg)
    rng.shuffle(hu)
    rng.shuffle(pu)
    h_folds = np.array_split(hu, min(n_host_folds, len(hu)))
    p_folds = np.array_split(pu, min(n_phage_folds, len(pu)))

    hi_all, pj_all, y_all = bench.panel.pairs()
    pred = np.full(y_all.shape, np.nan)
    fold_scores: list[float] = []

    for hf in h_folds:
        h_out = np.isin(hg[hi_all], hf)
        for pf in p_folds:
            p_out = np.isin(pg[pj_all], pf)
            test = h_out & p_out
            train = (~h_out) & (~p_out)
            if test.sum() == 0 or train.sum() == 0:
                continue
            tr = PairSet("fold_train", hi_all[train], pj_all[train], y_all[train])
            if tr.y.sum() == 0:
                continue
            ctx = cat.prepare_context(bench, profile_dim=profile_dim, train=tr)
            X = cat.encode(groups, catalogue, bench.panel, tr.hi, tr.pj, ctx)
            clf = _make_clf()
            clf.fit(X, tr.y)
            Xt = cat.encode(groups, catalogue, bench.panel, hi_all[test], pj_all[test], ctx)
            p = clf.predict_proba(Xt)[:, 1]
            pred[test] = p
            yt = y_all[test]
            if 0 < yt.sum() < yt.size:
                fold_scores.append(round(float(average_precision_score(yt, p)), 4))

    done = ~np.isnan(pred)
    out = score_set(y_all[done], pred[done], hi_all[done])
    out["mode"] = "both"
    out["fold_scores"] = fold_scores
    out["n_folds"] = len(fold_scores)
    out["coverage"] = round(float(done.mean()), 4)
    out["_pred"] = pred
    out["_mask"] = done
    return out


def crossfit_both_unseen(bench, groups, catalogue, **kw) -> dict[str, Any]:
    """Kept for callers written before the other regimes existed."""
    return crossfit(bench, groups, catalogue, mode="both", **kw)


# --------------------------------------------------------------------------
# the interface the search loop is written against
# --------------------------------------------------------------------------

def make_scorer(bench, catalogue, ctx, objective: str = "val_gen") -> Callable[[list[str]], dict]:
    """Return `score_feature_set` bound to this benchmark."""

    def score_feature_set(block_ids: list[str]) -> dict:
        try:
            res = evaluate(bench, list(block_ids), catalogue, ctx, objective=objective)
        except Exception as exc:  # a malformed proposal must not kill the loop
            return {"ap": float("nan"), "auroc": float("nan"), "mcc": float("nan"),
                    "hit@5": float("nan"), "fold_scores": [], "dim": 0, "error": f"{type(exc).__name__}: {exc}"}
        s = res["scores"][objective]
        return {
            "ap": s["ap"],
            "auroc": s["auroc"],
            "mcc": s["mcc"],
            "hit@5": s["hit@5"],
            "fold_scores": [res["scores"]["val_in"]["ap"], res["scores"]["val_gen"]["ap"]],
            "dim": res["dim"],
            "error": None,
        }

    return score_feature_set


def mock_scorer(catalogue_names: list[str], seed: int = 0) -> Callable[[list[str]], dict]:
    """Deterministic stand-in so the loop can be built before the data is ready.

    Scores are a hash of the block set, so the same set always scores the same
    and the loop's bookkeeping can be checked without a pipeline behind it.
    """

    def score_feature_set(block_ids: list[str]) -> dict:
        ids = sorted(set(block_ids))
        bad = [b for b in ids if b not in catalogue_names]
        if bad or not ids:
            return {"ap": float("nan"), "auroc": float("nan"), "mcc": float("nan"),
                    "hit@5": float("nan"), "fold_scores": [], "dim": 0,
                    "error": f"unknown blocks: {bad}" if bad else "empty feature set"}
        h = hashlib.sha256((str(seed) + "|".join(ids)).encode()).digest()
        ap = 0.15 + 0.70 * (int.from_bytes(h[:4], "big") / 2**32)
        return {
            "ap": round(ap, 4),
            "auroc": round(0.5 + 0.45 * ap, 4),
            "mcc": round(0.8 * ap, 4),
            "hit@5": round(min(1.0, 1.2 * ap), 4),
            "fold_scores": [round(ap + 0.05, 4), round(ap, 4)],
            "dim": 7 * len(ids),
            "error": None,
        }

    return score_feature_set
