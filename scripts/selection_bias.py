"""Measure how much the search over-fits its selection tier.

The milestone used to argue that selection bias was "not visible" because the
test score exceeded the selection score. That does not follow: the two tiers
differ in difficulty (for the unselected full catalogue the independent
collection scores 0.048 *higher* than the selection tier in this world), so a
test score above the selection score is what an unbiased procedure would
produce too.

What does isolate the bias: take each set the search selected, and rescore it on
selection tiers the search never saw. `build_benchmark(seed)` reshuffles which
lineages go to train / selection / test, so every new seed is a fresh selection
tier drawn from the same world, with the same independent test collection.

    offset_fresh(set)  = mean over fresh seeds of  (val_gen - T3)
    offset_orig(set)   = (val_gen - T3)  under the seed the search used (7)
    bias(set)          = offset_orig - offset_fresh

A positive bias means the selection tier flattered the set by more than the
usual difference between the tiers. Run:

    PYTHONPATH=src .venv/bin/python scripts/selection_bias.py \\
        --out results/selection_bias.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from phagesim.evaluate import build_benchmark, evaluate  # noqa: E402
from phagesim.simulate import make_world  # noqa: E402

ORIG_SEED = 7


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--world-seed", type=int, default=20261031)
    ap.add_argument("--fresh-seeds", type=int, nargs="+",
                    default=[11, 12, 13, 14, 15, 16])
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "selection_bias.json")
    args = ap.parse_args()

    runs = []
    for arm, fname in (("full", "live_full_openai.json"),
                       ("blinded", "live_blinded_openai.json")):
        for r in json.loads((ROOT / "results" / fname).read_text())["runs"]:
            runs.append({"arm": arm, "run": r["run"], "groups": r["groups"],
                         "val_gen_orig": r["val_gen_aupr"],
                         "t3_orig": r["t3_unseen_collection"]["aupr"]})

    world = make_world(args.world_seed)
    seeds = [ORIG_SEED] + list(args.fresh_seeds)
    benches = {s: build_benchmark(world, seed=s) for s in seeds}

    t0 = time.time()
    for rec in runs:
        rec["by_seed"] = {}
        for s in seeds:
            res = evaluate(benches[s], rec["groups"], objective="val_gen",
                           include_test=True)
            rec["by_seed"][s] = {
                "val_gen": res["scores"]["val_gen"]["aupr"],
                "t3": res["scores"]["test_t3_unseen_collection"]["aupr"],
            }
        # the search ran under ORIG_SEED; the rescore must reproduce its log
        rec["reproduces_log"] = bool(
            abs(rec["by_seed"][ORIG_SEED]["val_gen"] - rec["val_gen_orig"]) < 1e-3
            and abs(rec["by_seed"][ORIG_SEED]["t3"] - rec["t3_orig"]) < 1e-3)
        off_orig = rec["val_gen_orig"] - rec["t3_orig"]
        off_fresh = float(np.mean([rec["by_seed"][s]["val_gen"] - rec["by_seed"][s]["t3"]
                                   for s in args.fresh_seeds]))
        rec["offset_orig"] = round(off_orig, 4)
        rec["offset_fresh"] = round(off_fresh, 4)
        rec["bias"] = round(off_orig - off_fresh, 4)
        # the same quantity on the selection tier alone, without the T3 anchor
        vg_fresh = float(np.mean([rec["by_seed"][s]["val_gen"] for s in args.fresh_seeds]))
        rec["val_gen_fresh_mean"] = round(vg_fresh, 4)
        rec["optimism_val_gen"] = round(rec["val_gen_orig"] - vg_fresh, 4)
        print(f"{rec['arm']:7s} run {rec['run']}: bias {rec['bias']:+.4f}  "
              f"optimism {rec['optimism_val_gen']:+.4f}  "
              f"reproduces={rec['reproduces_log']}  ({time.time() - t0:.0f}s)", flush=True)

    summary = {}
    for arm in ("full", "blinded"):
        rs = [r for r in runs if r["arm"] == arm]
        for k in ("bias", "optimism_val_gen"):
            v = np.array([r[k] for r in rs])
            summary.setdefault(arm, {})[k] = {
                "mean": round(float(v.mean()), 4),
                "sd": round(float(v.std(ddof=1)), 4),
                "values": [round(float(x), 4) for x in v],
            }
    args.out.write_text(json.dumps({"fresh_seeds": args.fresh_seeds,
                                    "summary": summary, "runs": runs}, indent=1))
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
