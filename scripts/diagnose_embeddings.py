"""Find out how the ESM-2 tables identify their rows.

A5 failed because no RBP embedding joined to any phage.  The embedding tables
and RBPbase evidently do not name proteins the same way, and guessing which
key to use is how a pipeline ends up silently aligned to the wrong rows.  This
prints the schema and tests every plausible join, including positional
alignment, and says which one actually works.

    PYTHONPATH=src python scripts/diagnose_embeddings.py --data data
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def peek(path: Path, n_show: int = 6) -> pd.DataFrame | None:
    if not path.exists():
        print(f"  !! {path.name} not found")
        return None
    df = pd.read_csv(path, nrows=400)
    cols = list(df.columns)
    numeric = [c for c in cols if pd.api.types.is_numeric_dtype(df[c])]
    non_numeric = [c for c in cols if c not in numeric]
    print(f"  {path.name}")
    print(f"    columns: {len(cols)}  numeric: {len(numeric)}  non-numeric: {len(non_numeric)}")
    print(f"    first {n_show} column names: {cols[:n_show]}")
    print(f"    last 2 column names:        {cols[-2:]}")
    print(f"    non-numeric columns:        {non_numeric if non_numeric else '(none)'}")
    for c in non_numeric[:3]:
        vals = df[c].astype(str).head(4).tolist()
        print(f"      {c!r} head: {vals}")
    if not non_numeric:
        for c in cols[:2]:
            print(f"      {c!r} head: {df[c].head(4).tolist()}")
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    args = ap.parse_args()
    d = Path(args.data)

    print("\n=== RBPbase.csv ===")
    rbp = pd.read_csv(d / "RBPbase.csv")
    print(f"  rows: {len(rbp)}   columns: {list(rbp.columns)}")
    for c in ("phage_ID", "protein_ID"):
        if c in rbp.columns:
            print(f"    {c} head: {rbp[c].astype(str).head(4).tolist()}")
    print(f"    unique phage_ID: {rbp['phage_ID'].nunique()}")

    print("\n=== esm2_embeddings_rbp.csv ===")
    erbp_full = pd.read_csv(d / "esm2_embeddings_rbp.csv")
    print(f"  rows: {len(erbp_full)}")
    peek(d / "esm2_embeddings_rbp.csv")

    print("\n  join attempts (RBPbase -> embedding table):")
    rbp_prot = set(rbp["protein_ID"].astype(str)) if "protein_ID" in rbp else set()
    rbp_phage = set(rbp["phage_ID"].astype(str))
    for c in erbp_full.columns[:4]:
        vals = set(erbp_full[c].astype(str))
        print(f"    column {c!r}: overlap with protein_ID = {len(vals & rbp_prot)}, "
              f"with phage_ID = {len(vals & rbp_phage)}")
    same_len = len(erbp_full) == len(rbp)
    print(f"    positional alignment possible: {same_len} "
          f"({len(erbp_full)} embedding rows vs {len(rbp)} RBPbase rows)")

    print("\n=== Locibase.json ===")
    with open(d / "Locibase.json") as fh:
        loci = json.load(fh)
    keys = list(loci)
    print(f"  hosts: {len(keys)}   head: {keys[:4]}")
    print(f"  proteins per host head: {[len(loci[k]) for k in keys[:6]]}")
    total_prot = sum(len(v) for v in loci.values())
    print(f"  total locus proteins: {total_prot}")

    print("\n=== esm2_embeddings_loci.csv ===")
    eloci_full = pd.read_csv(d / "esm2_embeddings_loci.csv")
    print(f"  rows: {len(eloci_full)}")
    peek(d / "esm2_embeddings_loci.csv")
    print("\n  join attempts (Locibase -> embedding table):")
    host_set = set(map(str, keys))
    for c in eloci_full.columns[:4]:
        vals = set(eloci_full[c].astype(str))
        exact = len(vals & host_set)
        prefixed = sum(1 for v in vals if any(v.startswith(f"{h}_") for h in list(host_set)[:40]))
        print(f"    column {c!r}: exact host match = {exact}, "
              f"looks like '<host>_<n>' (sampled) = {prefixed}")
    print(f"    rows == number of hosts: {len(eloci_full) == len(keys)}")
    print(f"    rows == total locus proteins: {len(eloci_full) == total_prot}")

    print("\nWhat to send back: everything above.\n")


if __name__ == "__main__":
    main()
