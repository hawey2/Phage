"""Run the baseline arms on the real panel and report them side by side.

Selection happens on validation only.  The reported number is the cross-fitted
both-unseen average precision, with a 95% interval from resampling host
clusters, so every arm is scored on identical pairs by identical folds.

    PYTHONPATH=src python scripts/run_real.py --data data/ --out results/real_baselines.json

An arm here is a feature set, not a model: the estimator, its hyperparameters,
the folds and the seed are the same everywhere.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from phagesim.real import genome_annotations as ga  # noqa: E402
from phagesim.real import baselines, catalogue_real as cat, evaluate_real as ev, loaders, splits  # noqa: E402

MECHANISM_ONLY = [
    "host.k_locus_profile",
    "phage.rbp_profile",
    "pair.rbp_locus_similarity",
    "pair.capsule_neighbour_infectors",
]


def bootstrap_ci(y, score, groups, n_boot=400, seed=0):
    from sklearn.metrics import average_precision_score

    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([np.where(groups == g)[0] for g in pick])
        yy = y[idx]
        if 0 < yy.sum() < yy.size:
            vals.append(average_precision_score(yy, score[idx]))
    if not vals:
        return float("nan"), float("nan")
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="results/real_baselines.json")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--budget", type=int, default=19, help="evaluator calls per search arm")
    ap.add_argument("--allow-drift", action="store_true")
    args = ap.parse_args()

    panel = loaders.load_panel(args.data, strict=not args.allow_drift)
    bench = splits.build_benchmark(panel, seed=args.seed)
    ann = ga.load_annotations(args.data)
    bench.ctx.update(ann)
    print(ga.summarise(ann))
    ctx = cat.prepare_context(bench)
    catalogue = cat.build_catalogue(ctx)
    scorer = ev.make_scorer(bench, catalogue, ctx, "val_gen")

    print(splits.describe(bench))
    print(f"\ncatalogue: {len(catalogue)} blocks, {sum(g.dim for g in catalogue.values())} columns\n")

    # --- feature-set arms, selected on validation only ---------------------
    arms: dict[str, list[str]] = {
        "expert_identity": baselines.EXPERT_SETS["expert_identity"],
        "phagehostlearn_like": baselines.EXPERT_SETS["phagehostlearn_like"],
        "expert_adsorption": baselines.EXPERT_SETS["expert_adsorption"],
        "mechanism_only": [g for g in MECHANISM_ONLY if g in catalogue],
        "all_blocks": list(catalogue),
    }
    print("selecting classical arms on val_gen ...")
    rs = baselines.random_search(catalogue, scorer, args.budget, seed=args.seed)
    gf = baselines.greedy_forward(catalogue, scorer, args.budget)
    if rs["groups"]:
        arms["random_search"] = rs["groups"]
    if gf["groups"]:
        arms["greedy_forward"] = gf["groups"]

    hi_all, _, y_all = panel.pairs()
    hg_pairs = bench.host_groups[hi_all]

    results: dict[str, dict] = {}
    for name, groups in arms.items():
        t0 = time.time()
        xf = ev.crossfit_both_unseen(bench, groups, catalogue, seed=args.seed)
        m = xf["_mask"]
        lo, hi = bootstrap_ci(y_all[m], xf["_pred"][m], hg_pairs[m])
        val = ev.evaluate(bench, groups, catalogue, ctx, "val_gen")
        results[name] = {
            "groups": groups,
            "n_groups": len(groups),
            "dim": cat.total_dim(groups, catalogue),
            "leak_rate": round(cat.leak_rate(groups), 4),
            "val_in_ap": val["scores"]["val_in"]["ap"],
            "val_gen_ap": val["scores"]["val_gen"]["ap"],
            "both_unseen": {k: v for k, v in xf.items() if not k.startswith("_")},
            "both_unseen_ci95": [round(lo, 4), round(hi, 4)],
            "generalisation_gap": round(val["scores"]["val_in"]["ap"] - xf["ap"], 4),
            "seconds": round(time.time() - t0, 1),
        }
        print(f"  {name:<24} AP {xf['ap']:.3f} [{lo:.3f}, {hi:.3f}]  "
              f"dim {results[name]['dim']:>4}  leak {results[name]['leak_rate']:.2f}  "
              f"({results[name]['seconds']}s)")

    # --- genome-free baselines --------------------------------------------
    print("\nlabel-only baselines (cross-fit does not apply; scored on val_gen):")
    label_only = baselines.run_label_baselines(bench, ctx, tiers=("val_gen",))
    for name, tiers in label_only.items():
        s = tiers["val_gen"]
        print(f"  {name:<24} AP {s.get('ap')}  hit@5 {s.get('hit@5')}")

    out = {
        "panel": panel.summary(),
        "splits": bench.meta,
        "catalogue": {n: {"scope": g.scope, "dim": g.dim} for n, g in catalogue.items()},
        "budget_per_search_arm": args.budget,
        "arms": results,
        "label_only_baselines": label_only,
    }
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2, default=str))
    print(f"\nwritten to {args.out}")

    best = max(results.items(), key=lambda kv: (kv[1]["both_unseen"]["ap"] if not np.isnan(kv[1]["both_unseen"]["ap"]) else -1))
    print(f"best feature-set arm: {best[0]} at AP {best[1]['both_unseen']['ap']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
