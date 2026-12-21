"""Uncertainty for the four-regime table.

`regime_breakdown.py` reports one pooled average precision per arm and regime.
A reviewer asked, fairly, how much of the spread between those numbers is
noise. This re-runs the same cross-fits and attaches a confidence interval.

The resampling unit is the *strain*, not the pair. Pairs that share a strain
are not independent -- one strain contributes up to 105 of them -- so a
pair-level bootstrap would report an interval several times too narrow. We
resample the 200 strains with replacement, take every assayed pair of each
drawn strain, and recompute average precision on the already-fitted
out-of-fold predictions. The model is not refitted: the interval covers
sampling of strains, not the variance of the fit.

    PYTHONPATH=src python scripts/regime_uncertainty.py --data data \
        --out results/regimes_ci.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from phagesim.real import genome_annotations as ga  # noqa: E402
from phagesim.real import baselines, catalogue_real as cat, evaluate_real as ev, loaders, splits  # noqa: E402

MODES = ("random", "host", "phage", "both")


def strain_bootstrap(hi, y, pred, mask, n_strains, reps, rng):
    """Percentile CI for average precision, resampling strains."""
    by_strain: list[np.ndarray] = []
    idx = np.arange(len(y))
    for s in range(n_strains):
        by_strain.append(idx[mask & (hi == s)])
    draws = []
    for _ in range(reps):
        pick = rng.integers(0, n_strains, n_strains)
        rows = np.concatenate([by_strain[s] for s in pick if by_strain[s].size])
        yy = y[rows]
        if yy.sum() == 0 or yy.sum() == yy.size:
            continue
        draws.append(average_precision_score(yy, pred[rows]))
    if not draws:
        return None
    draws = np.sort(np.asarray(draws))
    return {
        "lo": round(float(np.percentile(draws, 2.5)), 4),
        "hi": round(float(np.percentile(draws, 97.5)), 4),
        "sd": round(float(draws.std(ddof=1)), 4),
        "reps": len(draws),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="results/regimes_ci.json")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--reps", type=int, default=600)
    ap.add_argument("--profile-dim", type=int, default=cat.PROFILE_DIM)
    ap.add_argument("--allow-drift", action="store_true")
    args = ap.parse_args()

    panel = loaders.load_panel(args.data, strict=not args.allow_drift)
    bench = splits.build_benchmark(panel, seed=args.seed)
    bench.ctx.update(ga.load_annotations(args.data))
    ctx = cat.prepare_context(bench, profile_dim=args.profile_dim)
    catalogue = cat.build_catalogue(ctx)

    hi_all, _pj_all, y_all = panel.pairs()
    n_strains = int(hi_all.max()) + 1
    rng = np.random.default_rng(args.seed)

    arms = {
        "expert_identity": baselines.EXPERT_SETS["expert_identity"],
        "profiles_only": [g for g in ("host.k_locus_profile", "phage.rbp_profile") if g in catalogue],
        "pair_only": [g for g in catalogue if g.startswith("pair.")],
        "mechanism_only": [g for g in ("host.k_locus_profile", "phage.rbp_profile",
                                       "pair.rbp_locus_similarity",
                                       "pair.capsule_neighbour_infectors") if g in catalogue],
        "all_blocks": list(catalogue),
    }

    out: dict = {"base_rate": panel.summary()["positive_rate"],
                 "resample": "strains, with replacement",
                 "reps": args.reps, "seed": args.seed, "arms": {}}
    hdr = f"{'arm':<20}{'regime':<9}{'AP':>8}{'95% CI':>18}{'sd':>8}"
    print(hdr)
    print("-" * len(hdr))
    for name, groups in arms.items():
        if not groups:
            continue
        out["arms"][name] = {"dim": cat.total_dim(groups, catalogue), "regimes": {}}
        for mode in MODES:
            t0 = time.time()
            r = ev.crossfit(bench, groups, catalogue, mode=mode,
                            seed=args.seed, profile_dim=args.profile_dim)
            ci = strain_bootstrap(hi_all, y_all, r["_pred"], r["_mask"],
                                  n_strains, args.reps, rng)
            out["arms"][name]["regimes"][mode] = {"ap": r["ap"], "ci": ci,
                                                  "seconds": round(time.time() - t0, 1)}
            span = "[{:.3f}, {:.3f}]".format(ci["lo"], ci["hi"])
            print(f"{name if mode == MODES[0] else '':<20}{mode:<9}{r['ap']:>8.3f}"
                  f"{span:>18}{ci['sd']:>8.3f}")
        print()

    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2, default=str))
    print(f"written to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
