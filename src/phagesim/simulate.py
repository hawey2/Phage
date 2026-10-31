"""Generative model of strain-level phage-host interaction collections.

The simulator exists for one reason: on real data you cannot tell whether a
feature-selection procedure found biology or found a lineage signature, because
the causal feature set is unknown. Here it is planted, so recovery is
measurable.

Design targets, each taken from a published observation:

1. Adsorption dominates.  Lysis requires receptor compatibility; defence
   systems modulate it but rarely create host range on their own
   (Gaborieau et al. 2024, Nat Microbiol 9:2847).
2. Capsule type is the main host determinant in Klebsiella, and depolymerase
   specificity the main phage determinant (Boeckaerts et al. 2024,
   Nat Commun 15:4355).
3. Host lineage is strongly correlated with capsule type, so lineage-derived
   features are predictive in-collection and worthless across collections.
   This is the "clade signature" that GenoPHI filters out explicitly
   (Nat Microbiol 2026, s41564-026-02482-5).
4. Two independently assembled phage collections share almost no protein
   space: mean AAI 25.3%, median 0.0% between PhageHostLearn and KlebPhaCol
   (NIAMRRE benchmark, this project).  Collection B therefore draws its RBP
   families from a disjoint pool.
5. Positive rate is low, 3-8% in most published matrices.

Nothing here is fitted to real data.  The simulator is a testbed for the
search procedure, not a model of Klebsiella.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

N_K_TYPES = 40
N_O_TYPES = 12
N_LPS_CORE = 5
N_LINEAGES = 25
N_OMP = 6
N_DEFENCE = 10
N_ACCESSORY = 150
N_TAIL_FIBER_CLASSES = 8
RBP_FAMILIES_PER_COLLECTION = 20


@dataclass
class Collection:
    """One lab's phage panel crossed with one strain panel."""

    name: str
    hosts: list[dict[str, Any]]
    phages: list[dict[str, Any]]
    labels: np.ndarray  # (n_hosts, n_phages) of 0/1
    truth: dict[str, Any] = field(default_factory=dict)

    @property
    def n_hosts(self) -> int:
        return len(self.hosts)

    @property
    def n_phages(self) -> int:
        return len(self.phages)

    @property
    def positive_rate(self) -> float:
        return float(self.labels.mean())


def _zipf_choice(rng: np.random.Generator, n_options: int, size: int, a: float = 1.3) -> np.ndarray:
    """Skewed categorical draw.  Real K-type distributions are dominated by a
    handful of types (KL13 dominates the PhageHostLearn panel)."""
    w = 1.0 / np.power(np.arange(1, n_options + 1), a)
    return rng.choice(n_options, size=size, p=w / w.sum())


def _make_hosts(rng: np.random.Generator, n: int, prefix: str) -> list[dict[str, Any]]:
    # Lineage first; capsule type is then mostly determined by lineage.  This is
    # the leakage channel: anything lineage-shaped predicts K-type in-collection.
    lineage_dominant_k = _zipf_choice(rng, N_K_TYPES, N_LINEAGES, a=0.6)
    lineage_accessory = rng.random((N_LINEAGES, N_ACCESSORY)) < 0.35

    hosts = []
    for i in range(n):
        lineage = int(_zipf_choice(rng, N_LINEAGES, 1, a=0.9)[0])
        if rng.random() < 0.80:
            k_type = int(lineage_dominant_k[lineage])
        else:
            k_type = int(rng.integers(N_K_TYPES))
        # Accessory genome tracks lineage with per-gene noise.
        acc = lineage_accessory[lineage] ^ (rng.random(N_ACCESSORY) < 0.08)
        hosts.append(
            {
                "id": f"{prefix}_host_{i:04d}",
                "lineage": lineage,
                "k_type": k_type,
                "o_type": int(_zipf_choice(rng, N_O_TYPES, 1, a=0.8)[0]),
                "lps_core": int(rng.integers(N_LPS_CORE)),
                "omp_alleles": (rng.random(N_OMP) < 0.5).astype(np.int8),
                "defence": (rng.random(N_DEFENCE) < 0.16).astype(np.int8),
                "accessory": acc.astype(np.int8),
                "gc": float(rng.normal(57.0, 0.6)),
                "genome_length": float(rng.normal(5.3e6, 2.2e5)),
            }
        )
    return hosts


def _make_phages(
    rng: np.random.Generator, n: int, prefix: str, rbp_family_offset: int
) -> list[dict[str, Any]]:
    # Receptor-binding protein families are what determine specificity: phages
    # in one family carry near-identical tailspikes and digest the same
    # capsules.  Family identity is therefore an excellent within-collection
    # proxy for specificity and worthless on a panel of unseen families, which
    # is the structure that makes in-collection scores optimistic.
    family_spec: dict[int, set[int]] = {}
    for f in range(RBP_FAMILIES_PER_COLLECTION):
        n_spec = int(rng.integers(1, 3))
        family_spec[f] = set(int(x) for x in _zipf_choice(rng, N_K_TYPES, n_spec, a=0.6))

    phages = []
    for i in range(n):
        fam = int(rng.integers(RBP_FAMILIES_PER_COLLECTION))
        dpo_spec = set(family_spec[fam])
        if rng.random() < 0.10:  # within-family drift
            dpo_spec.add(int(_zipf_choice(rng, N_K_TYPES, 1, a=0.6)[0]))
        rbp_family = rbp_family_offset + fam
        # Tail fiber class is coarser but shared across collections, so it is
        # the weak signal that *can* transfer.
        tail_fiber_class = int(min(dpo_spec) % N_TAIL_FIBER_CLASSES)
        has_o_route = bool(rng.random() < 0.25)
        o_targets = (
            set(int(x) for x in rng.choice(N_O_TYPES, size=2, replace=False))
            if has_o_route
            else set()
        )
        phages.append(
            {
                "id": f"{prefix}_phage_{i:04d}",
                "dpo_spec": dpo_spec,
                "rbp_family": rbp_family,
                "tail_fiber_class": tail_fiber_class,
                "has_o_route": has_o_route,
                "o_targets": o_targets,
                "anti_defence": (rng.random(N_DEFENCE) < 0.72).astype(np.int8),
                "gc": float(rng.normal(49.0, 2.5)),
                "genome_length": float(rng.normal(1.6e5, 3.0e4)),
            }
        )
    return phages


def _label_matrix(
    rng: np.random.Generator,
    hosts: list[dict[str, Any]],
    phages: list[dict[str, Any]],
    p_lysis: float = 0.90,
    p_noise: float = 0.010,
) -> np.ndarray:
    """Ground-truth infection rule.

    adsorb   = capsule match (depolymerase) OR O-antigen match (secondary route)
    blocked  = host carries a defence system the phage cannot counter
    P(lysis) = p_lysis if adsorb and not blocked, else p_noise
    """
    labels = np.zeros((len(hosts), len(phages)), dtype=np.int8)
    for i, h in enumerate(hosts):
        for j, p in enumerate(phages):
            adsorb = h["k_type"] in p["dpo_spec"] or (
                p["has_o_route"] and h["o_type"] in p["o_targets"]
            )
            blocked = bool(np.any(h["defence"] & (1 - p["anti_defence"])))
            prob = p_lysis if (adsorb and not blocked) else p_noise
            labels[i, j] = int(rng.random() < prob)
    return labels


def make_collection(
    name: str,
    n_hosts: int,
    n_phages: int,
    seed: int,
    rbp_family_offset: int,
) -> Collection:
    rng = np.random.default_rng(seed)
    hosts = _make_hosts(rng, n_hosts, name)
    phages = _make_phages(rng, n_phages, name, rbp_family_offset)
    labels = _label_matrix(rng, hosts, phages)
    truth = {
        "causal_groups": [
            "host.k_locus_type",
            "host.defence_systems",
            "phage.depolymerase_k_specificity",
            "phage.anti_defence_systems",
            "pair.capsule_depolymerase_match",
            "pair.defence_escape",
        ],
        "partly_causal_groups": [
            "host.o_antigen_type",
            "phage.o_binding_targets",
            "pair.o_antigen_match",
            "phage.tail_fiber_class",
        ],
        "leaky_groups": [
            "host.lineage_st",
            "host.accessory_gene_pa",
            "phage.rbp_family",
            "pair.rbp_family_x_lineage_affinity",
            "pair.rbp_family_x_capsule_affinity",
        ],
    }
    return Collection(name=name, hosts=hosts, phages=phages, labels=labels, truth=truth)


def make_world(seed: int = 20261031) -> dict[str, Collection]:
    """Collection A is the home panel; B is an independently assembled panel
    with a disjoint RBP family pool, standing in for KlebPhaCol."""
    return {
        "A": make_collection("A", n_hosts=180, n_phages=90, seed=seed, rbp_family_offset=0),
        "B": make_collection(
            "B",
            n_hosts=120,
            n_phages=70,
            seed=seed + 7919,
            rbp_family_offset=RBP_FAMILIES_PER_COLLECTION,
        ),
    }
