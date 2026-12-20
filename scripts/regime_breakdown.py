"""Which axis is hard: unseen hosts, unseen phages, or both?

Every genomic feature set scores at chance under the both-unseen cross-fit,
while a baseline that reads no genome at all scores five times chance when the
phages are seen.  That is a strong hint, not a measurement.  This measures it.

Four regimes per feature set, same estimator, same folds:

    random  pairs held out at random -- the ceiling
    host    capsule clusters held out, every phage seen -- the PUBLISHED setting
    phage   phage clusters held out, every host seen
    both    both held out -- the regime the project is about

The `host` row is the one to read first.  Boeckaerts et al. report ROC AUC
around 0.82 in exactly that setting.  If this pipeline lands near it, the
pipeline works and a collapse in `phage` is a finding about biology.  If `host`
is at chance too, the pipeline is broken and nothing else here means anything.

    PYTHONPATH=src python scripts/regime_breakdown.py --data data \
        --out results/regimes.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from phagesim.real import genome_annotations as ga  # noqa: E402
from phagesim.real import baselines, catalogue_real as cat, evaluate_real as ev, loaders, splits  # noqa: E402

MODES = ("random", "host", "phage", "both")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="results/regimes.json")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--profile-dim", type=int, default=cat.PROFILE_DIM,
                    help="PCA components kept from the ESM-2 profiles; raise it to test "
                         "whether the reduction is what is discarding the signal")
    ap.add_argument("--allow-drift", action="store_true")
    args = ap.parse_args()

    panel = loaders.load_panel(args.data, strict=not args.allow_drift)
    bench = splits.build_benchmark(panel, seed=args.seed)
    ann = ga.load_annotations(args.data)
    bench.ctx.update(ann)
    print(ga.summarise(ann))
    ctx = cat.prepare_context(bench, profile_dim=args.profile_dim)
    catalogue = cat.build_catalogue(ctx)

    print(splits.describe(bench))
    print(f"\ncatalogue: {len(catalogue)} blocks, {sum(g.dim for g in catalogue.values())} columns"
          f"  (profile_dim={args.profile_dim})")
    print(f"base rate: {panel.summary()['positive_rate']}\n")

    arms = {
        "expert_identity": baselines.EXPERT_SETS["expert_identity"],
        "profiles_only": [g for g in ("host.k_locus_profile", "phage.rbp_profile") if g in catalogue],
        "pair_only": [g for g in catalogue if g.startswith("pair.")],
        "mechanism_only": [g for g in ("host.k_locus_profile", "phage.rbp_profile",
                                       "pair.rbp_locus_similarity",
                                       "pair.capsule_neighbour_infectors") if g in catalogue],
        "all_blocks": list(catalogue),
    }

    header = f"{'arm':<24}{'regime':<9}{'AP':>8}{'AUROC':>8}{'hit@5':>8}{'pos':>6}{'n':>7}"
    print(header)
    print("-" * len(header))

    out: dict = {"base_rate": panel.summary()["positive_rate"],
                 "profile_dim": args.profile_dim, "arms": {}}
    for name, groups in arms.items():
        if not groups:
            continue
        out["arms"][name] = {"groups": groups, "dim": cat.total_dim(groups, catalogue), "regimes": {}}
        for mode in MODES:
            t0 = time.time()
            r = ev.crossfit(bench, groups, catalogue, mode=mode,
                            seed=args.seed, profile_dim=args.profile_dim)
            clean = {k: v for k, v in r.items() if not k.startswith("_")}
            clean["seconds"] = round(time.time() - t0, 1)
            out["arms"][name]["regimes"][mode] = clean
            print(f"{name if mode == MODES[0] else '':<24}{mode:<9}"
                  f"{r['ap']:>8.3f}{r['auroc']:>8.3f}{r['hit@5']:>8.3f}"
                  f"{r['positives']:>6}{r['n']:>7}")
        print()

    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2, default=str))
    print(f"written to {args.out}")

    hostrow = out["arms"].get("all_blocks", {}).get("regimes", {}).get("host", {})
    if hostrow:
        auroc = hostrow.get("auroc", float("nan"))
        print(f"\nREAD THIS FIRST: all_blocks in the published 'host' regime scores "
              f"AUROC {auroc}. Boeckaerts et al. report about 0.82 there.")
        print("  near it   -> the pipeline reproduces the published setting; a collapse "
              "in 'phage' is a result about the phage axis, not a bug.")
        print("  at 0.5    -> the pipeline is broken and nothing else in this table means "
              "anything yet.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
