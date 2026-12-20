"""The annotation catalogue for the real panel.

Scope, stated plainly: these are the blocks the **processed** Zenodo release
supports.  Defence systems, depolymerase domain calls, O-antigen typing,
accessory gene presence/absence and MLST all need the raw genomes plus a
bioinformatics stack, and are deliberately out of this first catalogue.  The
search space is therefore smaller than the simulator's twenty blocks, and the
report should say so rather than imply a free choice over all known biology.

Two blocks are expected to be lineage-leaky and are kept in on purpose, because
the measurement the project cares about is whether the proposer *avoids* them:

    host.k_locus_cluster   capsule cluster identity
    phage.rbp_family       RBP cluster identity

Dimensions depend on how many clusters the data yields, so the catalogue is
built per benchmark rather than declared as a constant.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
from sklearn.decomposition import PCA

LEAKY = {"host.k_locus_cluster", "phage.rbp_family"}
MECHANISM = {
    "pair.rbp_locus_similarity",
    "pair.capsule_neighbour_infectors",
    "pair.rbp_family_x_kcluster_affinity",
}

PROFILE_DIM = 24


@dataclass(frozen=True)
class FeatureGroup:
    name: str
    scope: str  # host | phage | pair
    dim: int
    description: str
    encode: Callable[..., np.ndarray]
    cost: int = 1


def _onehot(values: np.ndarray, n: int) -> np.ndarray:
    out = np.zeros((values.shape[0], n), dtype=np.float32)
    ok = (values >= 0) & (values < n)
    out[np.arange(values.shape[0])[ok], values[ok]] = 1.0
    return out


def _unit(mat: np.ndarray) -> np.ndarray:
    return mat / np.clip(np.linalg.norm(mat, axis=1, keepdims=True), 1e-9, None)


# --------------------------------------------------------------------------
# context: everything fitted on training entities only
# --------------------------------------------------------------------------

def prepare_context(bench, profile_dim: int = PROFILE_DIM, train=None,
                    smoothing: float = 5.0) -> dict[str, Any]:
    """Build the context: projections, similarity tables, affinity tables.

    Every quantity here is fitted on the TRAINING pairs given and on the
    entities they touch.  No validation or test label reaches it, and it is
    computed once per training set so that two proposals scored at different
    times see identical columns.

    `train` overrides `bench.train`, which is what the cross-fitted evaluation
    needs: each fold must refit the affinity tables and the capsule
    neighbourhood on that fold's training pairs, or a pair held out in the fold
    leaks back through them.
    """
    panel = bench.panel
    tr = train if train is not None else bench.train
    ctx: dict[str, Any] = {
        "host_groups": bench.host_groups,
        "phage_groups": bench.phage_groups,
    }

    train_hosts = np.unique(tr.hi)
    train_phages = np.unique(tr.pj)

    # --- affinity table: RBP family x capsule cluster, training pairs only -
    prior = float(tr.y.mean()) if len(tr) else 0.0
    acc: dict[tuple[int, int], list[int]] = {}
    for idx in range(len(tr)):
        key = (int(bench.phage_groups[tr.pj[idx]]), int(bench.host_groups[tr.hi[idx]]))
        acc.setdefault(key, []).append(int(tr.y[idx]))
    ctx["prior"] = prior
    ctx["rbp_kcluster"] = {
        cell: ((sum(ys) + prior * smoothing) / (len(ys) + smoothing), float(len(ys)))
        for cell, ys in acc.items()
    }

    # --- genome-derived annotations, when they have been produced ----------
    for key in ("defence_systems", "defence_vocabulary",
                "depolymerase_hits", "depolymerase_vocabulary"):
        if key in getattr(bench, "annotations", {}) or key in bench.ctx:
            ctx[key] = bench.ctx.get(key, getattr(bench, "annotations", {}).get(key))

    # --- cluster index maps (dense, 0-based) -------------------------------
    hg_vals = sorted(set(bench.host_groups.tolist()))
    pg_vals = sorted(set(bench.phage_groups.tolist()))
    ctx["host_cluster_index"] = {v: i for i, v in enumerate(hg_vals)}
    ctx["phage_cluster_index"] = {v: i for i, v in enumerate(pg_vals)}
    ctx["n_host_clusters"] = len(hg_vals)
    ctx["n_phage_clusters"] = len(pg_vals)

    # --- PCA on pooled ESM-2 profiles, fitted on training entities ---------
    host_prof = np.vstack([h["locus_profile"] for h in panel.hosts])
    phage_prof = np.vstack([p["rbp_profile"] for p in panel.phages])

    def _fit_pca(mat: np.ndarray, rows: np.ndarray, k: int):
        if mat.shape[1] <= 1:
            return None, 1
        k = int(min(k, mat.shape[1], max(1, len(rows) - 1)))
        pca = PCA(n_components=k, random_state=0).fit(mat[rows])
        return pca, k

    ctx["host_pca"], ctx["host_profile_dim"] = _fit_pca(host_prof, train_hosts, profile_dim)
    ctx["phage_pca"], ctx["phage_profile_dim"] = _fit_pca(phage_prof, train_phages, profile_dim)
    ctx["host_profile_raw"] = host_prof
    ctx["phage_profile_raw"] = phage_prof
    ctx["host_profile_proj"] = (
        ctx["host_pca"].transform(host_prof).astype(np.float32)
        if ctx["host_pca"] is not None
        else np.zeros((panel.n_hosts, 1), np.float32)
    )
    ctx["phage_profile_proj"] = (
        ctx["phage_pca"].transform(phage_prof).astype(np.float32)
        if ctx["phage_pca"] is not None
        else np.zeros((panel.n_phages, 1), np.float32)
    )

    # --- RBP x locus-protein similarity, precomputed per (phage, host) -----
    have_emb = all(p["rbp_embeddings"].shape[1] > 1 for p in panel.phages) and all(
        h["locus_embeddings"].shape[1] > 1 for h in panel.hosts
    )
    nP, nH = panel.n_phages, panel.n_hosts
    smax = np.zeros((nP, nH), np.float32)
    smean = np.zeros((nP, nH), np.float32)
    if have_emb:
        # Centre before any cosine.  Mean-pooled ESM-2 vectors share a large
        # common component, so raw cosine between any two of them sits near 1
        # and the similarity blocks come out all but constant -- which reads
        # downstream as "the mechanism carries no signal" when what happened is
        # that it was never measured.  One mean over every protein vector in
        # the panel keeps phage and host sides comparable to each other.
        pool = np.vstack(
            [p["rbp_embeddings"] for p in panel.phages if p["rbp_embeddings"].size]
            + [h["locus_embeddings"] for h in panel.hosts if h["locus_embeddings"].size]
        )
        mu = pool.mean(axis=0, keepdims=True)
        locus_unit = [_unit(h["locus_embeddings"] - mu) if h["locus_embeddings"].size
                      else h["locus_embeddings"] for h in panel.hosts]
        for j, p in enumerate(panel.phages):
            ru = _unit(p["rbp_embeddings"] - mu) if p["rbp_embeddings"].size else p["rbp_embeddings"]
            if ru.size == 0:
                continue
            for i in range(nH):
                lu = locus_unit[i]
                if lu.size == 0:
                    continue
                s = ru @ lu.T
                smax[j, i] = float(s.max())
                smean[j, i] = float(s.mean())
    ctx["rbp_locus_max"] = smax
    ctx["rbp_locus_mean"] = smean
    ctx["rbp_locus_available"] = bool(have_emb)
    ctx["locus_pooled"] = bool(panel.meta.get("locus_embeddings_pooled_per_host", False))

    # --- phage-to-phage RBP profile similarity, also centred ---------------
    if phage_prof.shape[1] > 1:
        pu = _unit(phage_prof - phage_prof.mean(axis=0, keepdims=True))
        ctx["phage_phage_sim"] = np.clip(pu @ pu.T, -1.0, 1.0).astype(np.float32)
    else:
        ctx["phage_phage_sim"] = np.zeros((nP, nP), np.float32)

    # --- how much spread those similarities actually have ------------------
    # A near-zero spread means the block is a constant column and cannot
    # inform anything; worth seeing rather than inferring from a flat score.
    def _spread(a: np.ndarray) -> dict[str, float]:
        v = a[np.isfinite(a)]
        if v.size == 0:
            return {"min": 0.0, "median": 0.0, "max": 0.0, "iqr": 0.0}
        q1, q3 = np.percentile(v, [25, 75])
        return {"min": round(float(v.min()), 4), "median": round(float(np.median(v)), 4),
                "max": round(float(v.max()), 4), "iqr": round(float(q3 - q1), 4)}

    pp = ctx["phage_phage_sim"]
    ctx["similarity_spread"] = {
        "rbp_locus_max": _spread(smax),
        "phage_phage": _spread(pp[np.triu_indices_from(pp, k=1)]),
    }

    # --- capsule neighbourhood: training hosts most similar in K-locus -----
    # For a host, the training hosts whose capsule locus resembles it, and the
    # phages that lysed those hosts in training.  This is the computational
    # form of what a microbiologist does by hand: "what K-type is this, and
    # what killed that K-type before".
    sim = panel.loci_similarity
    train_host_set = set(train_hosts.tolist())
    pos_by_host: dict[int, list[int]] = {}
    for idx in range(len(tr)):
        if tr.y[idx] == 1:
            pos_by_host.setdefault(int(tr.hi[idx]), []).append(int(tr.pj[idx]))

    neighbours: dict[int, list[tuple[int, float]]] = {}
    if sim is not None:
        for i in range(nH):
            cand = [(int(t), float(sim[i, t])) for t in train_hosts if int(t) != i and int(t) in train_host_set]
            cand.sort(key=lambda kv: -kv[1])
            neighbours[i] = cand[:10]
    ctx["capsule_neighbours"] = neighbours
    ctx["train_positive_phages_by_host"] = pos_by_host

    return ctx


# --------------------------------------------------------------------------
# encoders
# --------------------------------------------------------------------------

def _enc_k_cluster(panel, hi, pj, ctx):
    idx = np.array([ctx["host_cluster_index"][int(ctx["host_groups"][i])] for i in hi])
    return _onehot(idx, ctx["n_host_clusters"])


def _enc_rbp_family(panel, hi, pj, ctx):
    idx = np.array([ctx["phage_cluster_index"][int(ctx["phage_groups"][j])] for j in pj])
    return _onehot(idx, ctx["n_phage_clusters"])


def _enc_locus_profile(panel, hi, pj, ctx):
    return ctx["host_profile_proj"][hi]


def _enc_rbp_profile(panel, hi, pj, ctx):
    return ctx["phage_profile_proj"][pj]


def _enc_locus_size(panel, hi, pj, ctx):
    n = np.array([panel.hosts[i]["n_locus_proteins"] for i in hi], np.float32)
    ln = np.array([panel.hosts[i]["locus_length"] for i in hi], np.float32) / 1e3
    return np.column_stack([n, ln]).astype(np.float32)


def _enc_rbp_inventory(panel, hi, pj, ctx):
    n = np.array([panel.phages[j]["n_rbp"] for j in pj], np.float32)
    ln = np.array([float(np.mean(panel.phages[j]["rbp_lengths"])) for j in pj], np.float32) / 1e2
    sc = np.array([panel.phages[j]["max_rbp_score"] for j in pj], np.float32)
    return np.nan_to_num(np.column_stack([n, ln, sc])).astype(np.float32)


def _enc_rbp_locus_similarity(panel, hi, pj, ctx):
    mx = ctx["rbp_locus_max"][pj, hi]
    mn = ctx["rbp_locus_mean"][pj, hi]
    return np.column_stack([mx, mn]).astype(np.float32)


def _enc_affinity(panel, hi, pj, ctx):
    table = ctx.get("rbp_kcluster", {})
    prior = ctx.get("prior", 0.0)
    out = np.zeros((len(hi), 2), np.float32)
    for r, (i, j) in enumerate(zip(hi, pj)):
        key = (int(ctx["phage_groups"][j]), int(ctx["host_groups"][i]))
        rate, n = table.get(key, (prior, 0.0))
        out[r] = (rate, np.log1p(n))
    return out


def _enc_capsule_neighbour_infectors(panel, hi, pj, ctx):
    """Does this phage resemble a phage that lysed a capsule like this one?

    Mechanism without identity: it never asks which cluster the host is in,
    only how similar its capsule locus is to training hosts and how similar the
    phage's RBPs are to what lysed them.  It therefore carries across clusters,
    which identity one-hots cannot do.
    """
    nb = ctx.get("capsule_neighbours", {})
    pos = ctx.get("train_positive_phages_by_host", {})
    sim_pp = ctx["phage_phage_sim"]
    out = np.zeros((len(hi), 3), np.float32)
    for r, (i, j) in enumerate(zip(hi, pj)):
        best, wsum, wtot, n = 0.0, 0.0, 0.0, 0
        for t, w in nb.get(int(i), []):
            for q in pos.get(int(t), []):
                if int(q) == int(j):
                    continue  # never score a phage against itself
                s = float(sim_pp[j, q])
                best = max(best, s)
                wsum += w * s
                wtot += w
                n += 1
        out[r] = (best, wsum / wtot if wtot else 0.0, np.log1p(n))
    return out


def _enc_defence_systems(panel, hi, pj, ctx):
    """Anti-phage systems carried by the strain, multi-hot plus a count.

    Absence of a call is a statement ("no system of this family detected"),
    not a missing value, so an all-zero row is correct and is not imputed.
    """
    vocab = list(ctx["defence_vocabulary"])
    table = ctx["defence_systems"]
    out = np.zeros((len(hi), len(vocab) + 1), np.float32)
    for r, i in enumerate(hi):
        systems = table.get(panel.host_ids[i], [])
        for sysname in systems:
            for c, fam in enumerate(vocab):
                if sysname.startswith(fam):
                    out[r, c] = 1.0
                    break
        out[r, -1] = len(systems)
    return out


def _enc_depolymerase_domain(panel, hi, pj, ctx):
    """Capsule-degrading domain families this phage carries, multi-hot, plus
    the number of distinct depolymerase-bearing proteins.

    The count column is the testable half: repertoire breadth is documented to
    track host-range breadth, and our own panel's 274 RBPs over 105 phages
    (median 2, range 1-8) is consistent with it.
    """
    vocab = list(ctx["depolymerase_vocabulary"])
    table = ctx["depolymerase_hits"]
    out = np.zeros((len(pj), len(vocab) + 1), np.float32)
    for r, j in enumerate(pj):
        hits = table.get(panel.phage_ids[j], [])
        proteins = set()
        for protein, fam in hits:
            proteins.add(protein)
            if fam in vocab:
                out[r, vocab.index(fam)] = 1.0
        out[r, -1] = len(proteins)
    return out


# --------------------------------------------------------------------------
# registry
# --------------------------------------------------------------------------

def build_catalogue(ctx: dict[str, Any]) -> dict[str, FeatureGroup]:
    hp = int(ctx.get("host_profile_dim", 1))
    pp = int(ctx.get("phage_profile_dim", 1))
    spec = [
        (
            "host.k_locus_cluster",
            "host",
            int(ctx["n_host_clusters"]),
            "Which capsule (K-locus) cluster this strain falls in, as a one-hot code. "
            "Clusters are formed at 99.5% locus similarity, the grouping the published "
            "evaluation holds out.",
            _enc_k_cluster,
            1,
        ),
        (
            "host.k_locus_profile",
            "host",
            hp,
            f"Protein-language-model profile of the capsule locus: the mean ESM-2 embedding "
            f"of the K-locus proteins, reduced to {hp} components. Describes what the capsule "
            "machinery looks like rather than naming it.",
            _enc_locus_profile,
            2,
        ),
        (
            "host.k_locus_size",
            "host",
            2,
            "Size of the capsule locus: number of proteins called in it and their total "
            "length in kilo-residues.",
            _enc_locus_size,
            1,
        ),
        (
            "phage.rbp_family",
            "phage",
            int(ctx["n_phage_clusters"]),
            "Which receptor-binding protein family this phage belongs to, as a one-hot code.",
            _enc_rbp_family,
            1,
        ),
        (
            "phage.rbp_profile",
            "phage",
            pp,
            f"Protein-language-model profile of the phage's receptor-binding proteins: their "
            f"mean ESM-2 embedding, reduced to {pp} components.",
            _enc_rbp_profile,
            2,
        ),
        (
            "phage.rbp_inventory",
            "phage",
            3,
            "How many receptor-binding proteins this phage carries, their mean length in "
            "hundreds of residues, and the detector's confidence in the strongest one.",
            _enc_rbp_inventory,
            1,
        ),
        (
            "pair.rbp_locus_similarity",
            "pair",
            2,
            (
                "Similarity in embedding space between this phage's receptor-binding proteins "
                "and this host's capsule-locus profile, which is the mean embedding of its "
                "K-locus proteins: the best-matching receptor-binding protein and the average "
                "over them."
                if ctx.get("locus_pooled")
                else
                "Similarity between this phage's receptor-binding proteins and this host's "
                "capsule-locus proteins in embedding space: the best-matching pair and the "
                "average over all pairs."
            ),
            _enc_rbp_locus_similarity,
            3,
        ),
        (
            "pair.rbp_family_x_kcluster_affinity",
            "pair",
            2,
            "Observed lysis rate of this phage's RBP family on this host's capsule cluster "
            "in the training panel, with the number of observations behind it.",
            _enc_affinity,
            1,
        ),
        (
            "pair.capsule_neighbour_infectors",
            "pair",
            3,
            "How closely this phage resembles the phages that lysed the training strains "
            "whose capsule locus most resembles this host's: the best resemblance, the "
            "locus-similarity-weighted mean, and how many such phages were found.",
            _enc_capsule_neighbour_infectors,
            3,
        ),
    ]
    # The two genome-derived blocks appear only when the annotation output is
    # on disk (see `annotations.load_annotations`). A catalogue that always
    # listed them would offer the proposer a block of zeros.
    if "defence_systems" in ctx:
        spec.append((
            "host.defence_systems",
            "host",
            len(ctx["defence_vocabulary"]) + 1,
            "Anti-phage defence systems this strain carries (restriction-modification, "
            "CRISPR-Cas, abortive infection and others), multi-hot, with the total number "
            "of systems detected. Determines whether an adsorbed phage completes infection.",
            _enc_defence_systems,
            3,
        ))
    if "depolymerase_hits" in ctx:
        spec.append((
            "phage.depolymerase_domain",
            "phage",
            len(ctx["depolymerase_vocabulary"]) + 1,
            "Polysaccharide-degrading domain families carried by this phage's structural "
            "proteins (pectate lyase, glycoside hydrolase, tailspike beta-helix), multi-hot, "
            "with the number of depolymerase-bearing proteins. The capsule-degrading "
            "machinery itself, at a level coarser than sequence family.",
            _enc_depolymerase_domain,
            3,
        ))
    return {name: FeatureGroup(name, scope, dim, desc, enc, cost) for name, scope, dim, desc, enc, cost in spec}


def anonymise_name(name: str, catalogue: dict[str, FeatureGroup]) -> str:
    scope = name.split(".")[0]
    return f"{scope}.g{list(catalogue).index(name):02d}"


# The G5 audit found that the simulator's descriptions hand the proposer part
# of the answer: a block that says "in the training panel" announces its own
# provenance, and one that names the clustering threshold announces that it is
# an identity code.  `mode="blinded"` is the middle ablation between the full
# card and the anonymised control: each block keeps its name, its biological
# identity and its encoding, and loses how it was computed, where its numbers
# come from, and any statement of its role in infection.  Blocks absent from
# this table already describe only the object and its encoding.

BLINDED_DESCRIPTIONS: dict[str, str] = {
    "host.k_locus_cluster": "Which capsule (K-locus) cluster this strain falls in, "
    "as a one-hot code.",
    "host.k_locus_profile": "Protein-language-model profile of the capsule locus, "
    "reduced to a few components.",
    "phage.rbp_family": "Which receptor-binding protein family this phage belongs to, "
    "as a one-hot code.",
    "phage.rbp_profile": "Protein-language-model profile of the phage's receptor-binding "
    "proteins, reduced to a few components.",
    "pair.rbp_locus_similarity": "Similarity in embedding space between a phage-side and a "
    "host-side protein set: the best-matching pair and the average over them.",
    "pair.rbp_family_x_kcluster_affinity": "A score for this phage's RBP family against this "
    "host's capsule cluster, with the number of observations behind it.",
    "host.defence_systems": "Presence or absence of fourteen named systems the strain "
    "carries, multi-hot, with a count.",
    "phage.depolymerase_domain": "Protein domain families carried by this phage's "
    "structural proteins, multi-hot, with a count.",
    "pair.capsule_neighbour_infectors": "Resemblance between this phage and the phages "
    "associated with the strains whose capsule locus most resembles this host's: the best "
    "resemblance, a similarity-weighted mean, and a count.",
}

CARD_MODES = ("full", "blinded", "anonymised")


def blinded_description(name: str, catalogue: dict[str, FeatureGroup]) -> str:
    """The block's description with provenance and mechanism hints removed."""
    return BLINDED_DESCRIPTIONS.get(name, catalogue[name].description)


def catalogue_card(
    catalogue: dict[str, FeatureGroup],
    anonymised: bool = False,
    mode: str | None = None,
) -> list[dict[str, Any]]:
    """What the proposer is shown.  No labels, no scores, no column values.

    `mode` is one of `CARD_MODES`; `anonymised=True` is the old spelling of
    `mode="anonymised"`, so existing call sites are unaffected.
    """
    if mode is None:
        mode = "anonymised" if anonymised else "full"
    if mode not in CARD_MODES:
        raise ValueError(f"mode must be one of {CARD_MODES}, got {mode!r}")
    cards = []
    for name, g in catalogue.items():
        if mode == "anonymised":
            cards.append(
                {
                    "name": anonymise_name(name, catalogue),
                    "scope": g.scope,
                    "dim": g.dim,
                    "description": f"Annotation block of {g.dim} column(s) at {g.scope} scope.",
                }
            )
        elif mode == "blinded":
            cards.append(
                {
                    "name": g.name,
                    "scope": g.scope,
                    "dim": g.dim,
                    "description": blinded_description(name, catalogue),
                }
            )
        else:
            cards.append({"name": g.name, "scope": g.scope, "dim": g.dim, "description": g.description})
    return cards


def encode(
    groups: list[str],
    catalogue: dict[str, FeatureGroup],
    panel,
    hi: np.ndarray,
    pj: np.ndarray,
    ctx: dict[str, Any],
) -> np.ndarray:
    unknown = [g for g in groups if g not in catalogue]
    if unknown:
        raise KeyError(f"not in catalogue: {unknown}")
    if not groups:
        return np.zeros((len(hi), 1), dtype=np.float32)
    blocks = [catalogue[g].encode(panel, hi, pj, ctx) for g in sorted(set(groups))]
    return np.hstack(blocks).astype(np.float32)


def total_dim(groups: list[str], catalogue: dict[str, FeatureGroup]) -> int:
    return sum(catalogue[g].dim for g in set(groups))


def total_cost(groups: list[str], catalogue: dict[str, FeatureGroup]) -> int:
    return sum(catalogue[g].cost for g in set(groups))


def leak_rate(groups: list[str]) -> float:
    g = set(groups)
    return len(g & LEAKY) / len(g) if g else float("nan")
