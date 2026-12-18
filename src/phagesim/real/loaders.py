"""Load the processed Klebsiella panel and assemble entity records.

Why this module exists at all: the Zenodo release is WIDER than the panel the
paper reports.  `phage_host_interactions.csv` is 215 hosts x 132 phages with
12,970 assayed pairs and 465 positives.  Restricting to entities that carry
features -- a phage needs at least one RBP in RBPbase.csv, a host needs a
K-locus in Locibase.json -- recovers the published panel exactly:

    200 hosts x 105 phages, 10,006 assayed pairs, 333 positives (3.33%)

`load_panel` performs that restriction and refuses to continue silently if the
counts drift, because every downstream number depends on which panel is in use.

Untested pairs are NaN in the source and stay NaN here.  They are never
materialised as negatives; `Panel.assayed` is the mask of pairs that exist.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# The published panel.  Used as a check, not as a filter.
EXPECTED = {"hosts": 200, "phages": 105, "assayed": 10006, "positives": 333}

FILES = {
    "interactions": "phage_host_interactions.csv",
    "rbp": "RBPbase.csv",
    "loci": "Locibase.json",
    "loci_scores": "all_loci_score_matrix.txt",
    "esm_rbp": "esm2_embeddings_rbp.csv",
    "esm_loci": "esm2_embeddings_loci.csv",
}


@dataclass
class Panel:
    """One phage-host collection, with everything the encoders need."""

    hosts: list[dict[str, Any]]
    phages: list[dict[str, Any]]
    labels: np.ndarray  # (n_hosts, n_phages) float, NaN where untested
    assayed: np.ndarray  # (n_hosts, n_phages) bool
    host_ids: list[str]
    phage_ids: list[str]
    loci_similarity: np.ndarray | None = None  # (n_hosts, n_hosts), aligned to host_ids
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def n_hosts(self) -> int:
        return len(self.hosts)

    @property
    def n_phages(self) -> int:
        return len(self.phages)

    def pairs(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Every assayed pair as (host index, phage index, label)."""
        hi, pj = np.where(self.assayed)
        return hi, pj, self.labels[hi, pj].astype(int)

    def summary(self) -> dict[str, Any]:
        hi, _, y = self.pairs()
        per_host = np.nansum(self.labels, axis=1)
        per_phage = np.nansum(self.labels, axis=0)
        order = np.argsort(-per_phage)
        top10 = float(per_phage[order[:10]].sum() / max(per_phage.sum(), 1))
        return {
            "hosts": self.n_hosts,
            "phages": self.n_phages,
            "assayed_pairs": int(self.assayed.sum()),
            "positives": int(y.sum()),
            "positive_rate": round(float(y.mean()), 4),
            "untested_cells": int((~self.assayed).sum()),
            "hosts_with_no_positive": int((per_host == 0).sum()),
            "phages_with_no_positive": int((per_phage == 0).sum()),
            "positives_in_top10_phages": round(top10, 4),
            "rbp_per_phage_median": float(np.median([len(p["rbp_ids"]) for p in self.phages])),
            "rbp_per_phage_range": [
                int(min(len(p["rbp_ids"]) for p in self.phages)),
                int(max(len(p["rbp_ids"]) for p in self.phages)),
            ],
            "loci_proteins_per_host_median": float(
                np.median([h["n_locus_proteins"] for h in self.hosts])
            ),
        }


# --------------------------------------------------------------------------
# readers
# --------------------------------------------------------------------------

def _read_interactions(path: Path) -> pd.DataFrame:
    """The matrix as published: hosts down the rows, phages across the columns.

    The first column holds host ids and is unnamed, so pandas calls it
    'Unnamed: 0'.  Tolerate either that or an already-indexed file.
    """
    df = pd.read_csv(path)
    first = df.columns[0]
    if first.startswith("Unnamed") or first.lower() in {"", "host", "index", "accession"}:
        df = df.set_index(first)
    df.index = df.index.astype(str)
    df.columns = [str(c) for c in df.columns]
    return df


def _read_embeddings(path: Path, prefer: tuple[str, ...]) -> tuple[list[str], np.ndarray]:
    """An ESM-2 table: identifier columns, then 1280 numeric ones.

    The RBP table carries TWO identifier columns, `phage_ID` and `protein_ID`,
    and taking whichever comes first joins the table to the wrong key: every
    lookup then misses and the profiles come back empty, which surfaces far
    downstream as 'no RBP embeddings available'.  So the key is named, not
    guessed, and an unexpected schema is an error rather than a silent miss.
    """
    df = pd.read_csv(path)
    non_numeric = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
    if not non_numeric:
        raise ValueError(f"{path.name}: no identifier column found; columns are {list(df.columns)[:5]}...")
    id_col = next((c for c in prefer if c in df.columns), None)
    if id_col is None:
        # Fall back to the last identifier column: when a table carries both a
        # group id and a row id, the row id comes second.
        id_col = non_numeric[-1]
    ids = df[id_col].astype(str).tolist()
    num = df.drop(columns=non_numeric)
    if num.shape[1] > 1 and str(num.columns[0]).lower().startswith("unnamed"):
        num = num.iloc[:, 1:]
    return ids, num.to_numpy(dtype=np.float32)


def _pool(mat: np.ndarray) -> np.ndarray:
    return mat.mean(axis=0) if mat.size else np.zeros(1, dtype=np.float32)


# --------------------------------------------------------------------------
# the loader
# --------------------------------------------------------------------------

def load_panel(data_dir: str | Path, strict: bool = True) -> Panel:
    """Build the published panel from the processed Zenodo release.

    `strict` makes a drift from EXPECTED an error rather than a note.  Keep it
    on: a silent change in panel size invalidates every comparison against the
    paper.
    """
    d = Path(data_dir)
    missing = [f for f in (FILES["interactions"], FILES["rbp"], FILES["loci"]) if not (d / f).exists()]
    if missing:
        raise FileNotFoundError(f"missing in {d}: {missing}")

    matrix = _read_interactions(d / FILES["interactions"])
    rbp = pd.read_csv(d / FILES["rbp"])
    with open(d / FILES["loci"]) as fh:
        loci = json.load(fh)

    rbp["phage_ID"] = rbp["phage_ID"].astype(str)
    if "protein_ID" in rbp.columns:
        rbp["protein_ID"] = rbp["protein_ID"].astype(str)
    else:  # some releases name it differently
        rbp["protein_ID"] = [f"{p}_rbp{i}" for i, p in enumerate(rbp["phage_ID"])]

    # The restriction that recovers the published panel.
    keep_p = sorted(set(matrix.columns) & set(rbp["phage_ID"].unique()))
    keep_h = sorted(set(matrix.index) & set(map(str, loci.keys())))
    if not keep_p or not keep_h:
        raise ValueError(
            "no overlap between the interaction matrix and the feature files; "
            "check that identifiers use the same spelling in all three files"
        )

    sub = matrix.loc[keep_h, keep_p]
    labels = sub.to_numpy(dtype=float)
    assayed = ~np.isnan(labels)

    found = {
        "hosts": len(keep_h),
        "phages": len(keep_p),
        "assayed": int(assayed.sum()),
        "positives": int(np.nansum(labels)),
    }
    drift = {k: (found[k], EXPECTED[k]) for k in EXPECTED if found[k] != EXPECTED[k]}
    if drift and strict:
        raise ValueError(
            "panel does not match the published one (found, expected): "
            f"{drift}. Pass strict=False to continue anyway."
        )

    # --- phage records -----------------------------------------------------
    esm_rbp_ids, esm_rbp_vec = (
        _read_embeddings(d / FILES["esm_rbp"], prefer=("protein_ID", "protein_id", "id"))
        if (d / FILES["esm_rbp"]).exists()
        else ([], np.zeros((0, 1), np.float32))
    )
    rbp_lookup = {pid: i for i, pid in enumerate(esm_rbp_ids)}

    phages: list[dict[str, Any]] = []
    by_phage = {k: v for k, v in rbp.groupby("phage_ID")}
    for pid in keep_p:
        rows = by_phage[pid]
        prot_ids = rows["protein_ID"].tolist()
        seqs = rows["protein_sequence"].astype(str).tolist() if "protein_sequence" in rows else []
        idx = [rbp_lookup[q] for q in prot_ids if q in rbp_lookup]
        emb = esm_rbp_vec[idx] if idx else np.zeros((0, esm_rbp_vec.shape[1] or 1), np.float32)
        phages.append(
            {
                "id": pid,
                "rbp_ids": prot_ids,
                "rbp_lengths": [len(s) for s in seqs] or [0],
                "rbp_embeddings": emb,  # (n_rbp, D) -- may be empty if no ESM table
                "rbp_profile": _pool(emb),
                "max_rbp_score": float(rows["xgb_score"].max()) if "xgb_score" in rows else float("nan"),
                "n_rbp": len(prot_ids),
            }
        )

    # --- host records ------------------------------------------------------
    esm_loci_ids, esm_loci_vec = (
        _read_embeddings(d / FILES["esm_loci"], prefer=("accession", "host_ID", "host_id", "id"))
        if (d / FILES["esm_loci"]).exists()
        else ([], np.zeros((0, 1), np.float32))
    )
    loci_lookup: dict[str, list[int]] = {}
    for i, lid in enumerate(esm_loci_ids):
        loci_lookup.setdefault(lid, []).append(i)

    # The published table holds ONE pooled vector per host, keyed by accession,
    # not one per locus protein.  Prefer an exact hit; only fall back to the
    # '<host>_<n>' convention when no exact key exists, because prefix matching
    # can silently gather a different host whose id starts the same way.
    loci_pooled = all(h in loci_lookup for h in keep_h)

    hosts: list[dict[str, Any]] = []
    for hid in keep_h:
        proteins = loci[hid] if hid in loci else loci[str(hid)]
        if loci_pooled:
            idx = list(loci_lookup.get(hid, []))
        else:
            idx = [i for key, rows_ in loci_lookup.items()
                   if key == hid or key.startswith(f"{hid}_") for i in rows_]
        emb = esm_loci_vec[idx] if idx else np.zeros((0, esm_loci_vec.shape[1] or 1), np.float32)
        hosts.append(
            {
                "id": hid,
                "locus_proteins": proteins,
                "n_locus_proteins": len(proteins),
                "locus_length": int(sum(len(s) for s in proteins)),
                "locus_embeddings": emb,
                "locus_profile": _pool(emb),
            }
        )

    # --- K-locus similarity, aligned to host order -------------------------
    sim = None
    sim_path = d / FILES["loci_scores"]
    if sim_path.exists():
        raw = np.loadtxt(sim_path, delimiter="\t")
        order = list(loci.keys())
        if raw.shape[0] != len(order):
            raise ValueError(
                f"{sim_path.name} is {raw.shape} but Locibase.json holds {len(order)} hosts; "
                "the two cannot be aligned by position"
            )
        pos = {str(h): i for i, h in enumerate(order)}
        sel = [pos[h] for h in keep_h]
        sim = raw[np.ix_(sel, sel)]

    panel = Panel(
        hosts=hosts,
        phages=phages,
        labels=labels,
        assayed=assayed,
        host_ids=keep_h,
        phage_ids=keep_p,
        loci_similarity=sim,
        meta={
            "source": str(d),
            "matrix_shape_on_disk": list(matrix.shape),
            "restricted_to_entities_with_features": True,
            "matches_published_panel": not drift,
            "drift": drift,
            "embeddings_present": {
                "rbp": bool(esm_rbp_ids),
                "loci": bool(esm_loci_ids),
            },
            "rbp_embeddings_matched": int(sum(1 for p in phages if p["rbp_embeddings"].shape[0])),
            "locus_embeddings_pooled_per_host": bool(loci_pooled),
        },
    )
    return panel
