"""Generate files shaped exactly like the processed Zenodo release.

Not a scientific artefact and never reported: a smoke test, so the real-data
code path can be exercised before anyone has the 13 MB of real files, and so a
regression in the loaders shows up as a failing check rather than as a wrong
number three weeks later.

It reproduces the properties the pipeline depends on:

  * a matrix wider than the published panel (215 x 132), carrying entities with
    no features, so the restriction in `load_panel` has something to remove
  * exactly 10,006 assayed pairs and 333 positives after restriction
  * untested cells as NaN
  * a planted capsule-depolymerase mechanism, so the collapse check has
    something to detect
  * two disjoint RBP family pools, so identity predicts in-collection and
    fails out of it

    PYTHONPATH=src python scripts/make_fixture.py --out data_fixture
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

N_HOSTS, N_PHAGES = 200, 105
N_EXTRA_HOSTS, N_EXTRA_PHAGES = 15, 27
N_ASSAYED, N_POSITIVES = 10006, 333
EXTRA_ASSAYED, EXTRA_POSITIVES = 2964, 132
N_KTYPES, EMB = 31, 64
AA = np.array(list("ACDEFGHIKLMNPQRSTVWY"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data_fixture")
    ap.add_argument("--seed", type=int, default=20261212)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    host_ids = [f"H{i:03d}" for i in range(N_HOSTS)]
    phage_ids = [f"P{j:03d}" for j in range(N_PHAGES)]
    extra_hosts = [f"XH{i:03d}" for i in range(N_EXTRA_HOSTS)]
    extra_phages = [f"XP{j:03d}" for j in range(N_EXTRA_PHAGES)]

    # --- latent biology ----------------------------------------------------
    k_type = rng.integers(0, N_KTYPES, N_HOSTS)
    k_anchor = rng.normal(size=(N_KTYPES, EMB)).astype(np.float32)

    # Two collections with disjoint RBP family pools.
    fam = np.where(np.arange(N_PHAGES) < 70,
                   rng.integers(0, 9, N_PHAGES),
                   rng.integers(9, 18, N_PHAGES))
    fam_anchor = rng.normal(size=(18, EMB)).astype(np.float32)

    # Each phage targets one to three capsule types.
    dpo = [set(rng.choice(N_KTYPES, size=int(rng.integers(1, 4)), replace=False).tolist())
           for _ in range(N_PHAGES)]

    # --- which cells were assayed -----------------------------------------
    flat = rng.permutation(N_HOSTS * N_PHAGES)[:N_ASSAYED]
    assayed = np.zeros((N_HOSTS, N_PHAGES), bool)
    assayed[np.unravel_index(flat, (N_HOSTS, N_PHAGES))] = True

    # --- labels: mechanism plus noise, truncated to exactly N_POSITIVES ----
    prob = np.full((N_HOSTS, N_PHAGES), 0.004)
    for j in range(N_PHAGES):
        for i in range(N_HOSTS):
            if int(k_type[i]) in dpo[j]:
                prob[i, j] = 0.55
    noisy = prob + rng.normal(0, 0.05, prob.shape)
    noisy[~assayed] = -np.inf
    cut = np.sort(noisy.ravel())[::-1][N_POSITIVES - 1]
    labels = np.where(assayed, (noisy >= cut).astype(float), np.nan)
    # Trim ties so the count is exact.
    pos_idx = np.argwhere(labels == 1.0)
    if len(pos_idx) > N_POSITIVES:
        for i, j in pos_idx[N_POSITIVES:]:
            labels[i, j] = 0.0

    # --- the wider matrix on disk -----------------------------------------
    all_h, all_p = host_ids + extra_hosts, phage_ids + extra_phages
    wide = np.full((len(all_h), len(all_p)), np.nan)
    wide[:N_HOSTS, :N_PHAGES] = labels
    free = [(i, j) for i in range(len(all_h)) for j in range(len(all_p))
            if not (i < N_HOSTS and j < N_PHAGES)]
    pick = rng.permutation(len(free))[:EXTRA_ASSAYED]
    chosen = [free[k] for k in pick]
    for n, (i, j) in enumerate(chosen):
        wide[i, j] = 1.0 if n < EXTRA_POSITIVES else 0.0
    pd.DataFrame(wide, index=all_h, columns=all_p).to_csv(out / "phage_host_interactions.csv")

    # --- RBPbase and RBP embeddings ---------------------------------------
    rows, rbp_emb_ids, rbp_emb = [], [], []
    for j, pid in enumerate(phage_ids):
        for r in range(int(rng.integers(1, 6))):
            prot = f"{pid}_rbp{r}"
            seq = "".join(rng.choice(AA, size=int(rng.integers(300, 900))))
            rows.append({"phage_ID": pid, "protein_ID": prot, "protein_sequence": seq,
                         "dna_sequence": "", "xgb_score": float(rng.uniform(0.5, 1.0))})
            # An RBP looks like the capsules it targets, plus its family's signature.
            v = fam_anchor[fam[j]] * 0.6
            for k in dpo[j]:
                v = v + k_anchor[k] * (1.0 / len(dpo[j]))
            rbp_emb_ids.append(prot)
            rbp_emb.append(v + rng.normal(0, 0.35, EMB).astype(np.float32))
    pd.DataFrame(rows).to_csv(out / "RBPbase.csv", index=False)
    # The published table carries TWO identifier columns, phage_ID then
    # protein_ID, and joining on the first one silently matches nothing.
    rbp_emb_df = pd.DataFrame(np.vstack(rbp_emb))
    rbp_emb_df.insert(0, "protein_ID", rbp_emb_ids)
    rbp_emb_df.insert(0, "phage_ID", [p.rsplit("_rbp", 1)[0] for p in rbp_emb_ids])
    rbp_emb_df.to_csv(out / "esm2_embeddings_rbp.csv", index=False)

    # --- Locibase and locus embeddings ------------------------------------
    # The published loci table holds ONE pooled vector per host, keyed by
    # accession -- not one vector per locus protein.
    loci, loci_emb = {}, []
    for i, hid in enumerate(host_ids):
        n_prot = int(rng.integers(8, 24))
        loci[hid] = ["".join(rng.choice(AA, size=int(rng.integers(200, 600)))) for _ in range(n_prot)]
        per_protein = k_anchor[k_type[i]] + rng.normal(0, 0.35, (n_prot, EMB)).astype(np.float32)
        loci_emb.append(per_protein.mean(axis=0))
    with open(out / "Locibase.json", "w") as fh:
        json.dump(loci, fh)
    loci_df = pd.DataFrame(np.vstack(loci_emb))
    loci_df.insert(0, "accession", host_ids)
    loci_df.to_csv(out / "esm2_embeddings_loci.csv", index=False)

    # --- K-locus similarity, in Locibase key order -------------------------
    same = k_type[:, None] == k_type[None, :]
    sim = np.where(same, rng.uniform(0.996, 1.0, same.shape), rng.uniform(0.41, 0.90, same.shape))
    sim = (sim + sim.T) / 2.0
    np.fill_diagonal(sim, 1.0)
    np.savetxt(out / "all_loci_score_matrix.txt", sim, delimiter="\t")

    n_pos = int(np.nansum(labels))
    print(f"fixture written to {out}")
    print(f"  wide matrix {wide.shape}, assayed {int((~np.isnan(wide)).sum())}, "
          f"positives {int(np.nansum(wide))}")
    print(f"  restricted  ({N_HOSTS}, {N_PHAGES}), assayed {int(assayed.sum())}, positives {n_pos}")
    print(f"  distinct capsule types {len(set(k_type.tolist()))}, RBP family pools 0-8 / 9-17")


if __name__ == "__main__":
    main()
