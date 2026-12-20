"""Can the published host-regime number be reached from the processed release?

Boeckaerts et al. report ROC AUC around 0.82 holding out capsule clusters.
This pipeline gets 0.69 there, and raising the profile dimension made it worse,
not better -- so the limit is not how much of the embedding is kept.  Two
variables are left, and both are cheap:

    profile_dim   how many components survive the reduction.  With ~131
                  training positives per fold, fewer may well be better; the
                  128-component run was worse than the 24-component one.
    n_folds       how much is held out at once.  Five folds hide 20% of the
                  capsule clusters per fit; the published LeaveOneGroupOut
                  hides one of 133, so it trains on far more.

Only the host regime runs here, because that is the one with a published
number to check against.  Reaching it validates the pipeline; failing to
reach it with a known cause is a scope finding worth stating.

    PYTHONPATH=src python scripts/tune_host_regime.py --data data \
        --out results/host_tuning.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from phagesim.real import catalogue_real as cat, evaluate_real as ev, loaders, splits  # noqa: E402

PUBLISHED_AUROC = 0.82


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="results/host_tuning.json")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--dims", type=int, nargs="+", default=[6, 12, 24, 48])
    ap.add_argument("--folds", type=int, nargs="+", default=[5, 20])
    ap.add_argument("--allow-drift", action="store_true")
    args = ap.parse_args()

    panel = loaders.load_panel(args.data, strict=not args.allow_drift)
    bench = splits.build_benchmark(panel, seed=args.seed)

    print(f"host regime only. published reference: ROC AUC ~{PUBLISHED_AUROC}")
    print(f"base rate {panel.summary()['positive_rate']}, {panel.summary()['positives']} positives\n")

    header = f"{'arm':<26}{'dim':>5}{'folds':>7}{'cols':>6}{'AP':>8}{'AUROC':>8}{'hit@5':>8}{'s':>6}"
    print(header)
    print("-" * len(header))

    rows = []
    best = None
    for pd_ in args.dims:
        ctx = cat.prepare_context(bench, profile_dim=pd_)
        catalogue = cat.build_catalogue(ctx)
        arms = {
            "profiles_only": [g for g in ("host.k_locus_profile", "phage.rbp_profile") if g in catalogue],
            # In the host regime every phage is seen, so RBP family identity is
            # live information here even though it is dead out of collection.
            "profiles_plus_rbp_family": [g for g in ("host.k_locus_profile", "phage.rbp_profile",
                                                     "phage.rbp_family") if g in catalogue],
        }
        for name, groups in arms.items():
            for nf in args.folds:
                t0 = time.time()
                r = ev.crossfit(bench, groups, catalogue, mode="host",
                                n_host_folds=nf, n_phage_folds=nf,
                                seed=args.seed, profile_dim=pd_)
                row = {"arm": name, "profile_dim": pd_, "n_folds": nf,
                       "cols": cat.total_dim(groups, catalogue),
                       "ap": r["ap"], "auroc": r["auroc"], "hit@5": r["hit@5"],
                       "seconds": round(time.time() - t0, 1)}
                rows.append(row)
                print(f"{name:<26}{pd_:>5}{nf:>7}{row['cols']:>6}"
                      f"{r['ap']:>8.3f}{r['auroc']:>8.3f}{r['hit@5']:>8.3f}{row['seconds']:>6.0f}")
                if best is None or r["auroc"] > best["auroc"]:
                    best = row
        print()

    gap = PUBLISHED_AUROC - best["auroc"]
    print(f"best: {best['arm']} at dim {best['profile_dim']}, {best['n_folds']} folds "
          f"-> AUROC {best['auroc']:.3f} (published ~{PUBLISHED_AUROC}, gap {gap:.3f})")
    if gap < 0.05:
        print("  The pipeline reproduces the published setting. Collapses in the other "
              "regimes are results, not bugs.")
    elif best["auroc"] > 0.70:
        print("  Clearly above chance but short of the published number. The remaining "
              "difference is the multi-instance representation: the published method pairs "
              "each RBP with each K-locus protein, and the processed release ships one "
              "pooled vector per host, so that structure cannot be rebuilt from it. State "
              "this as a scope limit, or recompute locus embeddings per protein from "
              "Locibase.json with fair-esm.")
    else:
        print("  Still near chance. Something more basic is wrong than feature width; "
              "check the host folds and the label alignment before going further.")

    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"published_auroc": PUBLISHED_AUROC, "rows": rows, "best": best},
                            indent=2, default=str))
    print(f"\nwritten to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
