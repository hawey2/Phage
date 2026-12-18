"""Test the assumptions that could stop this project, before building on them.

Each check prints PASS, WARN or FAIL and the number behind it.  A FAIL means
something downstream is already invalid; a WARN means a design decision is
forced.  Nothing here reads a test tier's labels except A8, which is the one
check that must.

    PYTHONPATH=src python scripts/check_assumptions.py --data data/ \
        --out results/assumptions.json

Written to be run first, on the real files, by whoever owns the data branch.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from phagesim.real import baselines, catalogue_real as cat, evaluate_real as ev, loaders, splits  # noqa: E402

RESULTS: list[dict] = []


def record(code: str, name: str, status: str, detail: str, data=None) -> None:
    RESULTS.append({"code": code, "name": name, "status": status, "detail": detail, "data": data})
    mark = {"PASS": "PASS", "WARN": "WARN", "FAIL": "FAIL"}[status]
    print(f"  [{mark}] {code} {name}\n         {detail}")


def bootstrap_ap_ci(y, score, groups, n_boot=400, seed=0):
    """Resample whole clusters, not pairs: pairs inside a cluster are not independent."""
    from sklearn.metrics import average_precision_score

    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([np.where(groups == g)[0] for g in pick])
        yy = y[idx]
        if yy.sum() == 0 or yy.sum() == yy.size:
            continue
        vals.append(average_precision_score(yy, score[idx]))
    if not vals:
        return (float("nan"), float("nan"), float("nan"))
    return (float(np.mean(vals)), float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data", help="directory holding the Zenodo files")
    ap.add_argument("--out", default="results/assumptions.json")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--allow-drift", action="store_true",
                    help="continue when the panel does not match the published one")
    args = ap.parse_args()

    print(f"\nChecking assumptions against {args.data}\n" + "-" * 68)

    # --- A1 the panel ------------------------------------------------------
    print("\nA. Data")
    try:
        panel = loaders.load_panel(args.data, strict=not args.allow_drift)
    except Exception as exc:
        record("A1", "published panel recovered", "FAIL", f"{type(exc).__name__}: {exc}")
        _write(args.out)
        return 1
    s = panel.summary()
    ok = panel.meta["matches_published_panel"]
    record(
        "A1", "published panel recovered",
        "PASS" if ok else "WARN",
        f"{s['hosts']} hosts x {s['phages']} phages, {s['assayed_pairs']} assayed, "
        f"{s['positives']} positives ({s['positive_rate']:.4f}); "
        f"on disk the matrix is {panel.meta['matrix_shape_on_disk']}",
        s,
    )

    # --- A2 untested pairs -------------------------------------------------
    untested = int((~panel.assayed).sum())
    labelled = np.unique(panel.labels[panel.assayed])
    clean = set(labelled.tolist()) <= {0.0, 1.0}
    record(
        "A2", "untested pairs are not negatives",
        "PASS" if clean else "FAIL",
        f"{untested} cells left as NaN; assayed cells hold {sorted(labelled.tolist())}",
        {"untested_cells": untested},
    )

    # --- A3 similarity matrix alignment ------------------------------------
    if panel.loci_similarity is None:
        record("A3", "K-locus similarity aligns with Locibase", "FAIL",
               "all_loci_score_matrix.txt not found; host clustering cannot run")
        _write(args.out)
        return 1
    sim = panel.loci_similarity
    diag = float(np.min(np.diag(sim)))
    symm = bool(np.allclose(sim, sim.T, atol=1e-6))
    status = "PASS" if (diag > 0.99 and symm) else "FAIL"
    record(
        "A3", "K-locus similarity aligns with Locibase", status,
        f"shape {sim.shape}, symmetric={symm}, min diagonal={diag:.4f} "
        f"(a diagonal below 1 means row i is not host i)",
        {"shape": list(sim.shape), "min_diagonal": diag, "symmetric": symm},
    )
    if status == "FAIL":
        _write(args.out)
        return 1

    # --- A4 host clustering ------------------------------------------------
    print("\nB. Splits")
    counts = {t: int(len(np.unique(splits.cluster_hosts(panel, t)))) for t in (0.995, 0.99, 0.95, 0.90)}
    n995 = counts[0.995]
    status = "PASS" if 120 <= n995 <= 145 else "WARN"
    record(
        "A4", "host clustering reproduces the published grouping", status,
        f"clusters by threshold {counts}; the notebook reports 133 at 0.995 "
        f"(a greedy variant, so a few groups' difference is expected)",
        counts,
    )

    # --- A5 phage clustering -----------------------------------------------
    try:
        rep = splits.phage_similarity_report(panel)
        pg = splits.cluster_phages(panel)
        n_pg = int(len(np.unique(pg)))
        status = "PASS" if n_pg >= 25 else "WARN"
        record(
            "A5", "phage side splits into enough groups", status,
            f"{n_pg} phage clusters merging the closest {splits.PHAGE_QUANTILE:.0%} of pairs "
            f"on centred RBP profiles. Clusters at other cuts: {rep['clusters_by_quantile_cut']}. "
            + ("Enough for a both-unseen tier."
               if status == "PASS" else
               "Few groups: the both-unseen tier will be coarse. Prefer an MMseqs2 clustering "
               "through phage_groups=, or raise the quantile."),
            {"n_phage_clusters": n_pg, **rep},
        )
    except Exception as exc:
        record("A5", "phage side splits into enough groups", "FAIL", f"{type(exc).__name__}: {exc}")
        _write(args.out)
        return 1

    # --- A6 the tiers ------------------------------------------------------
    try:
        bench = splits.build_benchmark(panel, seed=args.seed)
    except Exception as exc:
        record("A6", "the five tiers can be built", "FAIL", f"{type(exc).__name__}: {exc}")
        _write(args.out)
        return 1
    print("\n" + splits.describe(bench) + "\n")
    t3 = bench.meta["tiers"]["test_t3_both_unseen"]
    thin = t3["positives"] < 20
    record(
        "A6", "a single both-unseen holdout is too thin to score",
        "WARN" if thin else "PASS",
        f"one T3 block holds {t3['pairs']} pairs with {t3['positives']} positives "
        f"({t3['hosts']} hosts x {t3['phages']} phages). "
        + ("Average precision on that many positives is not an estimate to compare arms with, "
           "so the reported both-unseen number comes from the cross-fitted evaluation below, "
           "not from this block." if thin else "Estimable as a single block."),
        t3,
    )

    # --- A7 embeddings join ------------------------------------------------
    print("\nC. Features")
    ctx = cat.prepare_context(bench)
    catalogue = cat.build_catalogue(ctx)
    emb_ok = ctx["rbp_locus_available"]
    record(
        "A7", "ESM-2 tables join to the entities", "PASS" if emb_ok else "WARN",
        (f"profiles reduced to {ctx['host_profile_dim']} (host) and {ctx['phage_profile_dim']} "
         f"(phage) components; {panel.meta.get('rbp_embeddings_matched', 0)} phages carry RBP "
         f"embeddings; locus table is "
         f"{'one pooled vector per host' if ctx.get('locus_pooled') else 'per locus protein'}"
         if emb_ok else
         "embedding tables missing or ids do not match, so profile and similarity blocks are "
         "constant; the catalogue falls back to identity and size blocks only"),
        {"embeddings": panel.meta["embeddings_present"], "rbp_locus_available": emb_ok},
    )

    sp = ctx["similarity_spread"]
    flat = min(sp["rbp_locus_max"]["iqr"], sp["phage_phage"]["iqr"])
    record(
        "A7b", "the similarity blocks are not constant columns",
        "PASS" if flat > 0.02 else "FAIL",
        f"RBP-to-locus similarity spans {sp['rbp_locus_max']['min']} to "
        f"{sp['rbp_locus_max']['max']} (IQR {sp['rbp_locus_max']['iqr']}); "
        f"phage-to-phage spans {sp['phage_phage']['min']} to {sp['phage_phage']['max']} "
        f"(IQR {sp['phage_phage']['iqr']}). "
        + ("Both vary enough to carry information."
           if flat > 0.02 else
           "A near-zero spread means the block is effectively a constant column: it cannot "
           "inform anything, and a flat score for the mechanism arms says nothing about "
           "biology. Check that embeddings are centred before the cosine."),
        sp,
    )

    dims = {n: g.dim for n, g in catalogue.items()}
    record(
        "A8", "catalogue builds", "PASS",
        f"{len(catalogue)} blocks, {sum(dims.values())} columns in total; "
        f"leaky blocks present: {sorted(cat.LEAKY)}",
        dims,
    )

    # --- A7b cross-fitted both-unseen --------------------------------------
    expert_groups = baselines.EXPERT_SETS["expert_identity"]
    xf_expert = ev.crossfit_both_unseen(bench, expert_groups, catalogue)
    status = "PASS" if xf_expert["coverage"] > 0.98 and xf_expert["positives"] >= 100 else "WARN"
    record(
        "A6b", "cross-fitted both-unseen covers the panel", status,
        f"{xf_expert['n_folds']} folds score {xf_expert['n']} pairs "
        f"({xf_expert['coverage']:.0%} of assayed) carrying {xf_expert['positives']} positives, "
        f"each pair predicted by a model that saw neither its host nor its phage",
        {k: v for k, v in xf_expert.items() if not k.startswith("_")},
    )

    # --- A9 the failure this project exists to study -----------------------
    print("\nD. The failure mode")
    expert = ev.evaluate(bench, expert_groups, catalogue, ctx, "val_gen", include_test=False)
    vi = expert["scores"]["val_in"]["ap"]
    t3ap = xf_expert["ap"]
    gap = round(vi - t3ap, 4) if not (np.isnan(vi) or np.isnan(t3ap)) else float("nan")
    status = "PASS" if (not np.isnan(gap) and gap > 0.05) else "WARN"
    record(
        "A9", "the hand-picked set collapses out of collection", status,
        f"expert K-locus + RBP scores AP {vi} in-collection and {t3ap} cross-fitted "
        f"both-unseen (gap {gap}); leak rate {expert['leak_rate']}. "
        + ("The collapse this project studies is present in this panel."
           if status == "PASS" else
           "No collapse measured: either the split is too easy or the identity blocks carry real "
           "mechanism here, and the premise needs re-examining before the loop is worth running."),
        {"val_in_ap": vi, "both_unseen_ap": t3ap, "gap": gap, "leak_rate": expert["leak_rate"]},
    )

    # --- A10 power ---------------------------------------------------------
    print("\nE. Power")
    xf_all = ev.crossfit_both_unseen(bench, list(catalogue), catalogue)
    hi_all, _, y_all = panel.pairs()
    m = xf_all["_mask"]
    mean, lo, hi = bootstrap_ap_ci(y_all[m], xf_all["_pred"][m], bench.host_groups[hi_all[m]])
    width = hi - lo
    status = "PASS" if width < 0.25 else "WARN"
    record(
        "A10", "cluster-level CI is narrow enough to compare arms", status,
        f"all-blocks cross-fitted AP {mean:.3f}, 95% CI resampling host clusters "
        f"[{lo:.3f}, {hi:.3f}], width {width:.3f}. "
        + ("Differences larger than this width are reportable."
           if status == "PASS" else
           "The interval is wider than a plausible effect, so report paired comparisons on "
           "identical folds and do not claim small AP differences."),
        {"mean": mean, "lo": lo, "hi": hi, "width": width},
    )

    all_blocks = {k: v for k, v in xf_all.items() if not k.startswith("_")}
    expert = {**expert, "crossfit_both_unseen": {k: v for k, v in xf_expert.items() if not k.startswith("_")}}

    # --- summary -----------------------------------------------------------
    n_fail = sum(1 for r in RESULTS if r["status"] == "FAIL")
    n_warn = sum(1 for r in RESULTS if r["status"] == "WARN")
    print("\n" + "-" * 68)
    print(f"{len(RESULTS)} checks: {len(RESULTS) - n_fail - n_warn} pass, {n_warn} warn, {n_fail} fail")
    _write(args.out, extra={
        "panel": panel.summary(),
        "splits": bench.meta,
        "expert_identity": expert,
        "all_blocks": all_blocks,
    })
    print(f"written to {args.out}")
    return 1 if n_fail else 0


def _write(out: str, extra: dict | None = None) -> None:
    p = Path(out)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {"checks": RESULTS}
    if extra:
        payload.update(extra)
    p.write_text(json.dumps(payload, indent=2, default=str))


if __name__ == "__main__":
    raise SystemExit(main())
