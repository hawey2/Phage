"""Cluster-aware splits for the real panel.

The published evaluation holds out K-locus clusters: `all_loci_score_matrix` is
thresholded at 0.995, giving ~131-133 groups, and LeaveOneGroupOut runs over
them.  `groups_phage` is returned by the original feature builder and then never
used, so the published cold-start is **host-side only** -- every test phage is
also a training phage.

This module adds the phage side and lays the four settings of the pairwise
taxonomy (Pahikkala et al.) side by side:

    VAL_IN   held-out strains whose K-locus cluster is still in training
    VAL_GEN  held-out K-locus clusters
    T1       unseen strain, unseen cluster, seen phages
    T2       unseen phage cluster, seen hosts
    T3       both unseen -- the setting the project is actually about

T3 is the honest analogue of the second collection in the simulator.  It is the
smallest tier and the one that decides the project, so its size is reported
rather than assumed.

Host similarity is 1 - score, average-linkage.  Phage similarity is cosine over
mean-pooled RBP embeddings when ESM-2 tables are present; pass a precomputed
MMseqs2 clustering through `phage_groups=` to use sequence identity instead,
which is what the final run should do.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

from .loaders import Panel

HOST_THRESHOLD = 0.995  # the published grouping threshold
PHAGE_QUANTILE = 0.05  # merge the closest 5% of phage pairs; MMseqs2 preferred


@dataclass
class PairSet:
    """Mirrors `phagesim.evaluate.PairSet` so the critic and search can reuse it."""

    name: str
    hi: np.ndarray
    pj: np.ndarray
    y: np.ndarray

    def __len__(self) -> int:
        return int(self.hi.shape[0])

    @property
    def positive_rate(self) -> float:
        return float(self.y.mean()) if self.y.size else float("nan")


@dataclass
class RealBenchmark:
    panel: Panel
    train: PairSet
    val_in: PairSet
    val_gen: PairSet
    test_t1: PairSet
    test_t2: PairSet
    test_t3: PairSet
    host_groups: np.ndarray
    phage_groups: np.ndarray
    ctx: dict[str, Any] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)

    # The simulator's evaluator reads `bench.home`/`bench.away`; on real data
    # there is one panel, so both point at it and T3 is a held-out slice.
    @property
    def home(self) -> Panel:
        return self.panel

    @property
    def away(self) -> Panel:
        return self.panel


# --------------------------------------------------------------------------
# clustering
# --------------------------------------------------------------------------

def cluster_hosts(panel: Panel, threshold: float = HOST_THRESHOLD) -> np.ndarray:
    """Group hosts by K-locus similarity, average linkage, 1 - score distance."""
    if panel.loci_similarity is None:
        raise ValueError("all_loci_score_matrix.txt is required to group hosts")
    sim = panel.loci_similarity
    if not np.allclose(sim, sim.T, atol=1e-6):
        sim = (sim + sim.T) / 2.0
    dist = 1.0 - sim
    np.fill_diagonal(dist, 0.0)
    dist = np.clip(dist, 0.0, None)
    z = linkage(squareform(dist, checks=False), method="average")
    return fcluster(z, t=1.0 - threshold, criterion="distance")


def phage_distance(panel: Panel) -> np.ndarray:
    """Pairwise distance between phages from their RBP profiles, centred first.

    Mean-pooled ESM-2 vectors are strongly anisotropic: they share a large
    common component, so raw cosine between any two of them sits near 1 and
    every phage looks like every other.  On this panel that collapses all 105
    phages into a single cluster, which then empties the training side.
    Subtracting the mean vector removes the shared direction and leaves the
    variation that actually separates phages.
    """
    prof = np.vstack([p["rbp_profile"] for p in panel.phages])
    if prof.shape[1] <= 1:
        raise ValueError(
            "no RBP embeddings available, so phages cannot be clustered by profile; "
            "supply an MMseqs2 clustering through phage_groups="
        )
    centred = prof - prof.mean(axis=0, keepdims=True)
    unit = centred / np.clip(np.linalg.norm(centred, axis=1, keepdims=True), 1e-9, None)
    dist = 1.0 - np.clip(unit @ unit.T, -1.0, 1.0)
    np.fill_diagonal(dist, 0.0)
    return np.clip(dist, 0.0, None)


def phage_similarity_report(panel: Panel) -> dict[str, Any]:
    """What the centred distances look like, and how many clusters each cut gives."""
    d = phage_distance(panel)
    off = d[np.triu_indices_from(d, k=1)]
    z = linkage(squareform(d, checks=False), method="average")
    counts = {}
    for q in (0.01, 0.02, 0.05, 0.10, 0.20):
        counts[q] = int(len(np.unique(fcluster(z, t=float(np.quantile(off, q)), criterion="distance"))))
    return {
        "distance_quantiles": {str(q): round(float(np.quantile(off, q)), 4)
                               for q in (0.01, 0.05, 0.25, 0.5, 0.75, 0.95)},
        "clusters_by_quantile_cut": counts,
    }


def cluster_phages(
    panel: Panel,
    threshold: float | None = None,
    quantile: float = PHAGE_QUANTILE,
    precomputed: np.ndarray | None = None,
) -> np.ndarray:
    """Group phages by RBP similarity.

    `precomputed` takes an MMseqs2 clustering (one integer per phage, in
    `panel.phage_ids` order) and is what the reported run should use: sequence
    identity is the field's convention and needs no calibration.

    The fallback exists so the pipeline runs before MMseqs2 is installed.  It
    cuts the dendrogram at a *quantile of the observed distance distribution*
    rather than at a fixed similarity, because a fixed cosine threshold means
    nothing on anisotropic embeddings -- 0.90 merges everything here.  The
    default merges the closest 5% of phage pairs, mirroring what the host-side
    0.995 cut does on a 0.41-1.0 similarity range: group near-duplicates, leave
    everything else apart.
    """
    if precomputed is not None:
        g = np.asarray(precomputed)
        if g.shape[0] != panel.n_phages:
            raise ValueError(f"precomputed phage groups has {g.shape[0]} entries, expected {panel.n_phages}")
        return g

    dist = phage_distance(panel)
    z = linkage(squareform(dist, checks=False), method="average")
    if threshold is None:
        off = dist[np.triu_indices_from(dist, k=1)]
        t = float(np.quantile(off, quantile))
    else:
        t = 1.0 - threshold
    return fcluster(z, t=t, criterion="distance")


# --------------------------------------------------------------------------
# the benchmark
# --------------------------------------------------------------------------

def _select(panel: Panel, hosts: np.ndarray, phages: np.ndarray, name: str) -> PairSet:
    """Assayed pairs whose host is in `hosts` and phage in `phages`."""
    hmask = np.zeros(panel.n_hosts, bool)
    hmask[hosts] = True
    pmask = np.zeros(panel.n_phages, bool)
    pmask[phages] = True
    keep = panel.assayed & hmask[:, None] & pmask[None, :]
    hi, pj = np.where(keep)
    return PairSet(name=name, hi=hi, pj=pj, y=panel.labels[hi, pj].astype(int))


def _split_groups(groups: np.ndarray, fracs: tuple[float, ...], rng, what: str) -> list[np.ndarray]:
    """Partition entity indices by whole group, never by entity.

    Every requested part gets at least one group.  Rounding a fraction down to
    zero is how a split silently produces an empty training side, which then
    fails much later and somewhere else.
    """
    uniq = np.unique(groups)
    rng.shuffle(uniq)
    n, k = len(uniq), len(fracs) + 1
    if n < k:
        raise ValueError(
            f"{what}: only {n} group(s) available but the split needs {k}. "
            f"Cluster more finely (a larger `quantile`, or a `threshold`), or pass an "
            f"MMseqs2 clustering through `phage_groups=`."
        )
    cuts = []
    prev = 0
    for i, f in enumerate(fracs):
        c = int(round(f * n))
        c = max(prev + 1, min(c, n - (k - 1 - i)))  # leave room for the parts after
        cuts.append(c)
        prev = c
    bounds = [0, *cuts, n]
    return [np.where(np.isin(groups, uniq[bounds[i]: bounds[i + 1]].tolist()))[0]
            for i in range(k)]


def build_benchmark(
    panel: Panel,
    seed: int = 7,
    host_threshold: float = HOST_THRESHOLD,
    phage_quantile: float = PHAGE_QUANTILE,
    phage_threshold: float | None = None,
    phage_groups: np.ndarray | None = None,
) -> RealBenchmark:
    rng = np.random.default_rng(seed)

    hg = cluster_hosts(panel, host_threshold)
    pg = cluster_phages(panel, phage_threshold, phage_quantile, precomputed=phage_groups)

    h_train_pool, h_valgen, h_test = _split_groups(hg, (0.60, 0.80), rng, "host clusters")
    p_train, p_test = _split_groups(pg, (0.80,), rng, "phage clusters")

    # Optimistic validation: random strains whose cluster stays in training.
    perm = rng.permutation(h_train_pool)
    cut = max(1, min(perm.size - 1, int(0.20 * perm.size)))
    h_val_in, h_train = perm[:cut], perm[cut:]

    bench = RealBenchmark(
        panel=panel,
        train=_select(panel, h_train, p_train, "train"),
        val_in=_select(panel, h_val_in, p_train, "val_in"),
        val_gen=_select(panel, h_valgen, p_train, "val_gen"),
        test_t1=_select(panel, h_test, p_train, "test_t1_unseen_strain"),
        test_t2=_select(panel, h_train, p_test, "test_t2_unseen_phage"),
        test_t3=_select(panel, h_test, p_test, "test_t3_both_unseen"),
        host_groups=hg,
        phage_groups=pg,
    )
    for s in (bench.train, bench.val_in, bench.val_gen):
        if len(s) == 0 or s.y.sum() == 0:
            raise ValueError(
                f"the '{s.name}' split holds {len(s)} pairs and {int(s.y.sum())} positives. "
                "A split with no positives cannot train or score anything; change the seed or "
                "the clustering granularity."
            )

    bench.ctx = build_context(bench)
    bench.meta = {
        "seed": seed,
        "host_threshold": host_threshold,
        "phage_quantile": None if phage_groups is not None else phage_quantile,
        "phage_threshold": phage_threshold,
        "phage_clustering": (
            "precomputed" if phage_groups is not None
            else "centred_cosine_on_rbp_profile"
        ),
        "n_host_groups": int(len(np.unique(hg))),
        "n_phage_groups": int(len(np.unique(pg))),
        "tiers": {
            s.name: {
                "pairs": len(s),
                "positives": int(s.y.sum()),
                "positive_rate": round(s.positive_rate, 4) if len(s) else None,
                "hosts": int(len(np.unique(s.hi))) if len(s) else 0,
                "phages": int(len(np.unique(s.pj))) if len(s) else 0,
            }
            for s in (bench.train, bench.val_in, bench.val_gen, bench.test_t1, bench.test_t2, bench.test_t3)
        },
    }
    return bench


def build_context(bench: RealBenchmark, smoothing: float = 5.0) -> dict[str, Any]:
    """Target-encoded affinity tables, fitted on TRAINING pairs only.

    Same contract as the simulator's: fitted once, before any search, so every
    proposal sees the same tables and no proposal can leak validation labels
    through them.
    """
    tr = bench.train
    prior = float(tr.y.mean()) if len(tr) else 0.0
    acc: dict[str, dict[tuple[int, int], list[int]]] = {"rbp_kcluster": {}}
    for idx in range(len(tr)):
        key = (int(bench.phage_groups[tr.pj[idx]]), int(bench.host_groups[tr.hi[idx]]))
        acc["rbp_kcluster"].setdefault(key, []).append(int(tr.y[idx]))

    tables: dict[str, dict[tuple[int, int], tuple[float, float]]] = {}
    for name, cells in acc.items():
        tables[name] = {
            cell: ((sum(ys) + prior * smoothing) / (len(ys) + smoothing), float(len(ys)))
            for cell, ys in cells.items()
        }

    # Which phages lysed a host in each K-locus cluster, from training only.
    infectors: dict[int, list[int]] = {}
    for idx in range(len(tr)):
        if tr.y[idx] == 1:
            infectors.setdefault(int(bench.host_groups[tr.hi[idx]]), []).append(int(tr.pj[idx]))

    return {
        "prior": prior,
        "host_groups": bench.host_groups,
        "phage_groups": bench.phage_groups,
        "train_infectors_by_host_cluster": {k: sorted(set(v)) for k, v in infectors.items()},
        **tables,
    }


def describe(bench: RealBenchmark) -> str:
    m = bench.meta
    cut = (f"quantile {m['phage_quantile']}" if m["phage_quantile"] is not None
           else f"threshold {m['phage_threshold']}")
    lines = [
        f"host clusters @{m['host_threshold']}: {m['n_host_groups']}",
        f"phage clusters @{cut} ({m['phage_clustering']}): {m['n_phage_groups']}",
        "",
        f"{'tier':<28}{'pairs':>8}{'pos':>7}{'rate':>8}{'hosts':>7}{'phages':>8}",
    ]
    for name, t in m["tiers"].items():
        rate = "-" if t["positive_rate"] is None else f"{t['positive_rate']:.4f}"
        lines.append(
            f"{name:<28}{t['pairs']:>8}{t['positives']:>7}{rate:>8}{t['hosts']:>7}{t['phages']:>8}"
        )
    return "\n".join(lines)
