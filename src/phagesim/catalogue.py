"""The feature catalogue: named, described biological objects.

LLM-FE (arXiv:2503.14434) reports that what an LLM actually exploits in tabular
feature engineering is the *semantics of column names and descriptions*, not the
numbers.  So the catalogue is the interface between the annotation stack and the
proposer, and every group carries a one-line description written the way an
annotation tool would report it.

A group is a named block of columns plus an encoder.  Pair-scoped groups are the
interesting ones: receptor compatibility is inherently a property of a pair, not
of either genome alone, and a procedure that can only take unions of per-entity
columns cannot express it.

`anonymised=True` strips the biology from names and descriptions.  That arm
separates "the LLM is reasoning about mechanism" from "the LLM memorised the
Klebsiella literature".
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from .simulate import (
    N_ACCESSORY,
    N_DEFENCE,
    N_K_TYPES,
    N_LINEAGES,
    N_LPS_CORE,
    N_O_TYPES,
    N_OMP,
    N_TAIL_FIBER_CLASSES,
    RBP_FAMILIES_PER_COLLECTION,
)

N_RBP_FAMILIES = 2 * RBP_FAMILIES_PER_COLLECTION

Encoder = Callable[..., np.ndarray]


@dataclass(frozen=True)
class FeatureGroup:
    name: str
    scope: str  # host | phage | pair
    dim: int
    description: str
    encode: Encoder
    cost: int = 1  # notional annotation cost, reported but not optimised


def _onehot(values: np.ndarray, n: int) -> np.ndarray:
    out = np.zeros((values.shape[0], n), dtype=np.float32)
    out[np.arange(values.shape[0]), values] = 1.0
    return out


def _host_attr(hosts, hi, key):
    return np.array([hosts[i][key] for i in hi])


def _phage_attr(phages, pj, key):
    return np.array([phages[j][key] for j in pj])


def _stack(rows: list[np.ndarray]) -> np.ndarray:
    return np.asarray(rows, dtype=np.float32)


# --------------------------------------------------------------------------
# encoders
# --------------------------------------------------------------------------

def _enc_k_type(hosts, phages, hi, pj, ctx):
    return _onehot(_host_attr(hosts, hi, "k_type").astype(int), N_K_TYPES)


def _enc_o_type(hosts, phages, hi, pj, ctx):
    return _onehot(_host_attr(hosts, hi, "o_type").astype(int), N_O_TYPES)


def _enc_lps(hosts, phages, hi, pj, ctx):
    return _onehot(_host_attr(hosts, hi, "lps_core").astype(int), N_LPS_CORE)


def _enc_lineage(hosts, phages, hi, pj, ctx):
    return _onehot(_host_attr(hosts, hi, "lineage").astype(int), N_LINEAGES)


def _enc_omp(hosts, phages, hi, pj, ctx):
    return _stack([hosts[i]["omp_alleles"] for i in hi])


def _enc_host_defence(hosts, phages, hi, pj, ctx):
    return _stack([hosts[i]["defence"] for i in hi])


def _enc_accessory(hosts, phages, hi, pj, ctx):
    return _stack([hosts[i]["accessory"] for i in hi])


def _enc_host_nuisance(hosts, phages, hi, pj, ctx):
    gc = _host_attr(hosts, hi, "gc").astype(np.float32)
    gl = _host_attr(hosts, hi, "genome_length").astype(np.float32) / 1e6
    return np.column_stack([gc, gl]).astype(np.float32)


def _enc_dpo_spec(hosts, phages, hi, pj, ctx):
    out = np.zeros((len(pj), N_K_TYPES), dtype=np.float32)
    for r, j in enumerate(pj):
        for k in phages[j]["dpo_spec"]:
            out[r, k] = 1.0
    return out


def _enc_rbp_family(hosts, phages, hi, pj, ctx):
    return _onehot(_phage_attr(phages, pj, "rbp_family").astype(int), N_RBP_FAMILIES)


def _enc_tail_fiber(hosts, phages, hi, pj, ctx):
    return _onehot(_phage_attr(phages, pj, "tail_fiber_class").astype(int), N_TAIL_FIBER_CLASSES)


def _enc_anti_defence(hosts, phages, hi, pj, ctx):
    return _stack([phages[j]["anti_defence"] for j in pj])


def _enc_o_targets(hosts, phages, hi, pj, ctx):
    out = np.zeros((len(pj), N_O_TYPES), dtype=np.float32)
    for r, j in enumerate(pj):
        for o in phages[j]["o_targets"]:
            out[r, o] = 1.0
    return out


def _enc_phage_nuisance(hosts, phages, hi, pj, ctx):
    gc = _phage_attr(phages, pj, "gc").astype(np.float32)
    gl = _phage_attr(phages, pj, "genome_length").astype(np.float32) / 1e5
    return np.column_stack([gc, gl]).astype(np.float32)


def _enc_capsule_match(hosts, phages, hi, pj, ctx):
    out = np.zeros((len(hi), 1), dtype=np.float32)
    for r, (i, j) in enumerate(zip(hi, pj)):
        out[r, 0] = float(hosts[i]["k_type"] in phages[j]["dpo_spec"])
    return out


def _enc_o_match(hosts, phages, hi, pj, ctx):
    out = np.zeros((len(hi), 1), dtype=np.float32)
    for r, (i, j) in enumerate(zip(hi, pj)):
        out[r, 0] = float(hosts[i]["o_type"] in phages[j]["o_targets"])
    return out


def _enc_defence_escape(hosts, phages, hi, pj, ctx):
    out = np.zeros((len(hi), 2), dtype=np.float32)
    for r, (i, j) in enumerate(zip(hi, pj)):
        unmatched = hosts[i]["defence"] & (1 - phages[j]["anti_defence"])
        out[r, 0] = float(unmatched.sum())
        out[r, 1] = float(unmatched.sum() == 0)
    return out


def _affinity_lookup(ctx, table_key, keys):
    """Empirical lysis rate for a (phage attribute, host attribute) cell,
    estimated on the training pairs only and smoothed towards the prior.

    This is what an embedding-based model learns implicitly when a phage family
    recurs in the training panel: a lookup from identity to outcome. It is the
    strongest signal available in-collection and it is worth nothing on a panel
    whose phage families were never seen, which is the behaviour the NIAMRRE
    benchmark measured (AP 0.99 in-collection, 0.22 off-the-shelf).
    """
    table = (ctx or {}).get(table_key, {})
    prior = (ctx or {}).get("prior", 0.05)
    aff = np.full(len(keys), prior, dtype=np.float32)
    cnt = np.zeros(len(keys), dtype=np.float32)
    for r, k in enumerate(keys):
        cell = table.get(k)
        if cell is not None:
            aff[r], cnt[r] = cell
    return np.column_stack([aff, np.log1p(cnt)]).astype(np.float32)


def _enc_rbp_lineage_affinity(hosts, phages, hi, pj, ctx):
    keys = [(phages[j]["rbp_family"], hosts[i]["lineage"]) for i, j in zip(hi, pj)]
    return _affinity_lookup(ctx, "rbp_lineage", keys)


def _enc_rbp_capsule_affinity(hosts, phages, hi, pj, ctx):
    keys = [(phages[j]["rbp_family"], hosts[i]["k_type"]) for i, j in zip(hi, pj)]
    return _affinity_lookup(ctx, "rbp_capsule", keys)


def _enc_gc_difference(hosts, phages, hi, pj, ctx):
    d = _host_attr(hosts, hi, "gc").astype(np.float32) - _phage_attr(phages, pj, "gc").astype(
        np.float32
    )
    return d.reshape(-1, 1)


# --------------------------------------------------------------------------
# the catalogue
# --------------------------------------------------------------------------

_SPEC: list[tuple[str, str, int, str, Encoder, int]] = [
    (
        "host.k_locus_type",
        "host",
        N_K_TYPES,
        "Capsular polysaccharide locus type called by Kaptive (KL1-KL40), one-hot. "
        "The K antigen is the outermost structure a phage meets on this host.",
        _enc_k_type,
        2,
    ),
    (
        "host.o_antigen_type",
        "host",
        N_O_TYPES,
        "O-antigen serotype of the lipopolysaccharide, one-hot. A secondary adsorption "
        "receptor, used by phages that lack capsule-degrading activity.",
        _enc_o_type,
        2,
    ),
    (
        "host.lps_core",
        "host",
        N_LPS_CORE,
        "Lipopolysaccharide outer-core biosynthesis type, one-hot.",
        _enc_lps,
        2,
    ),
    (
        "host.lineage_st",
        "host",
        N_LINEAGES,
        "Multilocus sequence type of the strain, one-hot. Describes which clonal "
        "lineage the isolate belongs to.",
        _enc_lineage,
        1,
    ),
    (
        "host.omp_alleles",
        "host",
        N_OMP,
        "Presence/absence of six outer-membrane protein allele variants (OmpA, OmpC, "
        "OmpK36 and relatives).",
        _enc_omp,
        2,
    ),
    (
        "host.defence_systems",
        "host",
        N_DEFENCE,
        "Presence/absence of ten anti-phage defence systems called by DefenseFinder "
        "(restriction-modification, CRISPR-Cas, abortive infection and others).",
        _enc_host_defence,
        3,
    ),
    (
        "host.accessory_gene_pa",
        "host",
        N_ACCESSORY,
        "Presence/absence matrix over 150 accessory genes from the pangenome.",
        _enc_accessory,
        1,
    ),
    (
        "host.composition",
        "host",
        2,
        "Whole-genome GC content and assembly length of the host.",
        _enc_host_nuisance,
        1,
    ),
    (
        "phage.depolymerase_k_specificity",
        "phage",
        N_K_TYPES,
        "Capsule types this phage's depolymerase is predicted to degrade, as a "
        "multi-hot vector over KL1-KL40 (DepoScope-style domain call).",
        _enc_dpo_spec,
        4,
    ),
    (
        "phage.rbp_family",
        "phage",
        N_RBP_FAMILIES,
        "Receptor-binding protein sequence family assigned by clustering RBPs at 80% "
        "identity, one-hot.",
        _enc_rbp_family,
        2,
    ),
    (
        "phage.tail_fiber_class",
        "phage",
        N_TAIL_FIBER_CLASSES,
        "Structural class of the tail fiber (eight classes), assigned from fold-level "
        "features rather than sequence identity.",
        _enc_tail_fiber,
        3,
    ),
    (
        "phage.anti_defence_systems",
        "phage",
        N_DEFENCE,
        "Presence/absence of ten anti-defence counter-systems encoded by the phage, "
        "indexed to match the host defence system list.",
        _enc_anti_defence,
        3,
    ),
    (
        "phage.o_binding_targets",
        "phage",
        N_O_TYPES,
        "O-antigen serotypes this phage's tailspike is predicted to bind, multi-hot.",
        _enc_o_targets,
        3,
    ),
    (
        "phage.composition",
        "phage",
        2,
        "Whole-genome GC content and genome length of the phage.",
        _enc_phage_nuisance,
        1,
    ),
    (
        "pair.capsule_depolymerase_match",
        "pair",
        1,
        "Does this phage's depolymerase target this host's capsule type? One binary "
        "column per pair.",
        _enc_capsule_match,
        4,
    ),
    (
        "pair.o_antigen_match",
        "pair",
        1,
        "Does this phage's tailspike bind this host's O-antigen serotype? One binary "
        "column per pair.",
        _enc_o_match,
        4,
    ),
    (
        "pair.defence_escape",
        "pair",
        2,
        "Number of host defence systems this phage encodes no counter for, and a flag "
        "for complete escape.",
        _enc_defence_escape,
        4,
    ),
    (
        "pair.rbp_family_x_lineage_affinity",
        "pair",
        2,
        "Observed lysis rate of this phage's RBP family on this host's sequence type in "
        "the training panel, with the number of observations behind it.",
        _enc_rbp_lineage_affinity,
        1,
    ),
    (
        "pair.rbp_family_x_capsule_affinity",
        "pair",
        2,
        "Observed lysis rate of this phage's RBP family on this host's capsule type in "
        "the training panel, with the number of observations behind it.",
        _enc_rbp_capsule_affinity,
        1,
    ),
    (
        "pair.gc_difference",
        "pair",
        1,
        "Difference in GC content between host and phage genome.",
        _enc_gc_difference,
        1,
    ),
]

CATALOGUE: dict[str, FeatureGroup] = {
    name: FeatureGroup(name, scope, dim, desc, enc, cost)
    for name, scope, dim, desc, enc, cost in _SPEC
}

ALL_GROUPS: list[str] = list(CATALOGUE)


# --------------------------------------------------------------------------
# provenance-blinded descriptions
# --------------------------------------------------------------------------
#
# The G5 literature-overlap audit found that three of the loop's most-cited
# decisions restate a description rather than infer from it: the O-antigen
# "secondary receptor" hint, the 80%-identity clustering threshold on
# `phage.rbp_family`, and the words "in the training panel" on both affinity
# blocks.  The leak-rate headline is therefore partly handed to the proposer,
# since the two shortcut blocks announce their own provenance.
#
# `mode="blinded"` is the middle ablation between full descriptions and the
# anonymised control.  Each block keeps its name, its biological identity and
# its encoding, and loses (i) how it was computed, (ii) where its numbers come
# from, and (iii) any statement of its role in infection.  A proposer under
# this mode must supply the transferability judgement itself.
#
# Blocks absent from this table keep their description: it already names only
# the object and its encoding.

BLINDED_DESCRIPTIONS: dict[str, str] = {
    "host.k_locus_type": "Capsular polysaccharide locus type of the host (KL1-KL40), one-hot.",
    "host.o_antigen_type": "O-antigen serotype of the lipopolysaccharide, one-hot.",
    "host.lineage_st": "Multilocus sequence type of the strain, one-hot.",
    "host.defence_systems": "Presence/absence of ten anti-phage defence systems "
    "(restriction-modification, CRISPR-Cas, abortive infection and others).",
    "phage.depolymerase_k_specificity": "Capsule types this phage's depolymerase is predicted "
    "to degrade, as a multi-hot vector over KL1-KL40.",
    "phage.rbp_family": "Receptor-binding protein sequence family of this phage, one-hot.",
    "phage.tail_fiber_class": "Structural class of the tail fiber (eight classes), one-hot.",
    "pair.rbp_family_x_lineage_affinity": "Compatibility score between this phage's RBP family "
    "and this host's sequence type, with the number of observations behind it.",
    "pair.rbp_family_x_capsule_affinity": "Compatibility score between this phage's RBP family "
    "and this host's capsule type, with the number of observations behind it.",
}

CARD_MODES = ("full", "blinded", "anonymised")


def anonymise_name(name: str) -> str:
    scope = name.split(".")[0]
    return f"{scope}.g{ALL_GROUPS.index(name):02d}"


def blinded_description(name: str) -> str:
    """The block's description with provenance and mechanism hints removed."""
    return BLINDED_DESCRIPTIONS.get(name, CATALOGUE[name].description)


def catalogue_card(
    anonymised: bool = False, mode: str | None = None
) -> list[dict[str, Any]]:
    """What the proposer is shown.  No labels, no scores, no column values.

    `mode` is one of `CARD_MODES`; `anonymised=True` is kept as the old spelling
    of `mode="anonymised"`, so existing arms are unaffected.
    """
    if mode is None:
        mode = "anonymised" if anonymised else "full"
    if mode not in CARD_MODES:
        raise ValueError(f"mode must be one of {CARD_MODES}, got {mode!r}")

    cards = []
    for name in ALL_GROUPS:
        g = CATALOGUE[name]
        if mode == "anonymised":
            cards.append(
                {
                    "name": anonymise_name(name),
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
                    "description": blinded_description(name),
                }
            )
        else:
            cards.append(
                {"name": g.name, "scope": g.scope, "dim": g.dim, "description": g.description}
            )
    return cards


def encode(
    groups: list[str],
    hosts: list[dict[str, Any]],
    phages: list[dict[str, Any]],
    hi: np.ndarray,
    pj: np.ndarray,
    ctx: dict[str, Any] | None = None,
) -> np.ndarray:
    """Build the design matrix for a list of (host index, phage index) pairs."""
    unknown = [g for g in groups if g not in CATALOGUE]
    if unknown:
        raise KeyError(f"not in catalogue: {unknown}")
    if not groups:
        return np.zeros((len(hi), 1), dtype=np.float32)
    ctx = ctx or {}
    blocks = [CATALOGUE[g].encode(hosts, phages, hi, pj, ctx) for g in sorted(set(groups))]
    return np.hstack(blocks).astype(np.float32)


def total_dim(groups: list[str]) -> int:
    return sum(CATALOGUE[g].dim for g in set(groups))


def total_cost(groups: list[str]) -> int:
    return sum(CATALOGUE[g].cost for g in set(groups))
