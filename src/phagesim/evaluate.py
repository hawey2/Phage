"""Splits, the frozen evaluator, and the metrics.

The evaluator is fixed before any search runs.  Same estimator, same
hyperparameters, same splits, same seed, every proposal.  If the evaluator
moves during the search, the search is optimising evaluator noise.

Four tiers, scored separately, as the strain-level benchmarking critiques ask
for (Brief Bioinform 27(1):bbag085; 26(6):bbaf626):

  VAL_IN    random strains held out, their lineages still in training.
            The optimistic validation most published work selects on.
  VAL_GEN   whole lineages held out.  Cluster-aware, conservative.
  TEST_T1   unseen strains from unseen lineages.
  TEST_T2   unseen phages.
  TEST_T3   a different collection entirely.  Locked until the final run.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, matthews_corrcoef

from .catalogue import encode, total_cost, total_dim
from .simulate import Collection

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


@dataclass
class PairSet:
    name: str
    hi: np.ndarray
    pj: np.ndarray
    y: np.ndarray

    def __len__(self) -> int:
        return int(self.hi.shape[0])

    @property
    def positive_rate(self) -> float:
        return float(self.y.mean())


@dataclass
class Benchmark:
    home: Collection
    away: Collection
    train: PairSet
    val_in: PairSet
    val_gen: PairSet
    test_t1: PairSet
    test_t2: PairSet
    test_t3: PairSet
    ctx: dict[str, Any] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)


def _pairs(coll: Collection, host_idx: np.ndarray, phage_idx: np.ndarray, name: str) -> PairSet:
    hi, pj = np.meshgrid(host_idx, phage_idx, indexing="ij")
    hi, pj = hi.ravel(), pj.ravel()
    return PairSet(name=name, hi=hi, pj=pj, y=coll.labels[hi, pj].astype(int))


def build_benchmark(world: dict[str, Collection], seed: int = 7) -> Benchmark:
    rng = np.random.default_rng(seed)
    home, away = world["A"], world["B"]

    lineages = np.array(sorted({h["lineage"] for h in home.hosts}))
    rng.shuffle(lineages)
    n = len(lineages)
    g_train = set(lineages[: int(0.60 * n)].tolist())
    g_valgen = set(lineages[int(0.60 * n) : int(0.80 * n)].tolist())
    g_test = set(lineages[int(0.80 * n) :].tolist())

    host_lin = np.array([h["lineage"] for h in home.hosts])
    idx_train_pool = np.where(np.isin(host_lin, list(g_train)))[0]
    idx_valgen = np.where(np.isin(host_lin, list(g_valgen)))[0]
    idx_test_hosts = np.where(np.isin(host_lin, list(g_test)))[0]

    # Optimistic validation: random strains whose lineages remain in training.
    perm = rng.permutation(idx_train_pool)
    cut = max(1, int(0.20 * perm.size))
    idx_val_in, idx_train = perm[:cut], perm[cut:]

    pperm = rng.permutation(home.n_phages)
    pcut = max(1, int(0.20 * home.n_phages))
    idx_test_phages, idx_train_phages = pperm[:pcut], pperm[pcut:]

    bench = Benchmark(
        home=home,
        away=away,
        train=_pairs(home, idx_train, idx_train_phages, "train"),
        val_in=_pairs(home, idx_val_in, idx_train_phages, "val_in"),
        val_gen=_pairs(home, idx_valgen, idx_train_phages, "val_gen"),
        test_t1=_pairs(home, idx_test_hosts, idx_train_phages, "test_t1_unseen_strain"),
        test_t2=_pairs(home, idx_train, idx_test_phages, "test_t2_unseen_phage"),
        test_t3=_pairs(away, np.arange(away.n_hosts), np.arange(away.n_phages), "test_t3_unseen_collection"),
    )
    bench.ctx = build_context(bench)
    bench.meta = {
        "seed": seed,
        "evaluator": EVALUATOR_SPEC,
        "sizes": {
            s.name: {"pairs": len(s), "positive_rate": round(s.positive_rate, 4)}
            for s in [bench.train, bench.val_in, bench.val_gen, bench.test_t1, bench.test_t2, bench.test_t3]
        },
    }
    return bench


def build_context(bench: Benchmark, smoothing: float = 5.0) -> dict[str, Any]:
    """Statistics any encoder may use, estimated on the TRAINING pairs only.

    Target-encoded affinity tables live here. They are fitted once, before the
    search begins, and never refitted, so every proposal sees the same tables.
    """
    tr = bench.train
    prior = float(tr.y.mean())
    tables: dict[str, dict[tuple[int, int], tuple[float, float]]] = {
        "rbp_lineage": {},
        "rbp_capsule": {},
    }
    acc: dict[str, dict[tuple[int, int], list[int]]] = {k: {} for k in tables}
    for idx in range(len(tr)):
        h, p = bench.home.hosts[tr.hi[idx]], bench.home.phages[tr.pj[idx]]
        acc["rbp_lineage"].setdefault((p["rbp_family"], h["lineage"]), []).append(int(tr.y[idx]))
        acc["rbp_capsule"].setdefault((p["rbp_family"], h["k_type"]), []).append(int(tr.y[idx]))
    for key, cells in acc.items():
        for cell, ys in cells.items():
            n = len(ys)
            tables[key][cell] = ((sum(ys) + prior * smoothing) / (n + smoothing), float(n))
    return {"prior": prior, **tables}


# --------------------------------------------------------------------------
# metrics
# --------------------------------------------------------------------------

def hit_ratio_at_k(y: np.ndarray, score: np.ndarray, hi: np.ndarray, k: int = 5) -> float:
    """Fraction of hosts with at least one true infector in their top-k ranked
    phages.  Counts only hosts that have at least one positive, because a host
    with no infecting phage cannot be hit."""
    hits, hosts = 0, 0
    for h in np.unique(hi):
        m = hi == h
        if y[m].sum() == 0:
            continue
        hosts += 1
        order = np.argsort(-score[m])[:k]
        hits += int(y[m][order].sum() > 0)
    return hits / hosts if hosts else float("nan")


def best_mcc(y: np.ndarray, score: np.ndarray) -> tuple[float, float]:
    """MCC at the best threshold, searched on a coarse grid."""
    grid = np.quantile(score, np.linspace(0.50, 0.999, 60))
    best, thr = -1.0, 0.5
    for t in np.unique(grid):
        m = matthews_corrcoef(y, (score >= t).astype(int))
        if m > best:
            best, thr = float(m), float(t)
    return best, thr


def score_set(y: np.ndarray, score: np.ndarray, hi: np.ndarray, thr: float | None = None) -> dict:
    if y.sum() == 0 or y.sum() == y.size:
        return {"aupr": float("nan"), "mcc": float("nan"), "hit@5": float("nan"), "n": int(y.size)}
    aupr = float(average_precision_score(y, score))
    if thr is None:
        mcc, thr = best_mcc(y, score)
    else:
        mcc = float(matthews_corrcoef(y, (score >= thr).astype(int)))
    return {
        "aupr": round(aupr, 4),
        "mcc": round(float(mcc), 4),
        "hit@5": round(hit_ratio_at_k(y, score, hi, 5), 4),
        "n": int(y.size),
        "positives": int(y.sum()),
        "threshold": round(float(thr), 4),
    }


# --------------------------------------------------------------------------
# the frozen evaluator
# --------------------------------------------------------------------------

def _fit(bench: Benchmark, groups: list[str]):
    X = encode(groups, bench.home.hosts, bench.home.phages, bench.train.hi, bench.train.pj, bench.ctx)
    clf = HistGradientBoostingClassifier(
        max_iter=EVALUATOR_SPEC["max_iter"],
        learning_rate=EVALUATOR_SPEC["learning_rate"],
        max_leaf_nodes=EVALUATOR_SPEC["max_leaf_nodes"],
        l2_regularization=EVALUATOR_SPEC["l2_regularization"],
        early_stopping=False,
        class_weight="balanced",
        random_state=EVALUATOR_SPEC["random_state"],
    )
    clf.fit(X, bench.train.y)
    return clf


def _predict(clf, bench: Benchmark, groups: list[str], ps: PairSet) -> np.ndarray:
    coll = bench.away if ps.name.startswith("test_t3") else bench.home
    X = encode(groups, coll.hosts, coll.phages, ps.hi, ps.pj, bench.ctx)
    return clf.predict_proba(X)[:, 1]


def evaluate(
    bench: Benchmark,
    groups: list[str],
    objective: str = "val_gen",
    include_test: bool = False,
) -> dict[str, Any]:
    """Score one feature set.

    `objective` picks which validation set the search optimises.  Test tiers are
    only computed when `include_test` is set, which the search loop never does.
    """
    groups = sorted(set(groups))
    if not groups:
        raise ValueError("empty feature set")
    clf = _fit(bench, groups)

    out: dict[str, Any] = {
        "groups": groups,
        "n_groups": len(groups),
        "dim": total_dim(groups),
        "annotation_cost": total_cost(groups),
        "objective": objective,
        "scores": {},
    }
    for ps in (bench.val_in, bench.val_gen):
        out["scores"][ps.name] = score_set(ps.y, _predict(clf, bench, groups, ps), ps.hi)

    thr = out["scores"][objective]["threshold"]
    out["objective_value"] = out["scores"][objective]["aupr"]

    if include_test:
        for ps in (bench.test_t1, bench.test_t2, bench.test_t3):
            out["scores"][ps.name] = score_set(ps.y, _predict(clf, bench, groups, ps), ps.hi, thr=thr)
        out["generalisation_gap"] = round(
            out["scores"]["val_in"]["aupr"] - out["scores"]["test_t3_unseen_collection"]["aupr"], 4
        )
    return out
