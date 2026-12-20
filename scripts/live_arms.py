"""Run the loop with a live model, n independent times, and report the spread.

Two experiments share this entry point.

  G4 — variance over LLM runs.  The headline 0.792 +/- 0.040 is a spread over
  four *worlds* with proposals replayed from one logged transcript, so the
  number has no error bar over the thing under test.  Five independent live
  runs on one world give that bar.

      python scripts/live_arms.py --mode full --runs 5

  Blinded descriptions — the middle ablation.  The G5 audit found that the
  loop's refusal of the two affinity blocks restates a description that says
  "in the training panel", and that its distrust of `phage.rbp_family` restates
  the clustering threshold we wrote into that block's description.  Under
  `--mode blinded` each block keeps its name, its biological identity and its
  encoding, and loses how it was computed, where its numbers come from, and any
  statement of its role in infection.  If leak rate stays at 0.00 here, the
  result is the model's; if it does not, it was partly ours.

      python scripts/live_arms.py --mode blinded --runs 5

Both need ANTHROPIC_API_KEY.  Each run spends BUDGET evaluator calls and about
BUDGET/3 model calls, so a five-run arm is ~30 model calls.  The test tier is
scored once per run, on that run's selected set, after the search has ended.

Usage:
    PYTHONPATH=src python scripts/live_arms.py --mode blinded --runs 5 \
        --out results/live_blinded.json
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from _env import key_problem, load_env  # noqa: E402
from phagesim.cli import BUDGET, final_score  # noqa: E402
from phagesim.evaluate import build_benchmark  # noqa: E402
from phagesim.search import AnthropicProposer, OpenAIProposer, run_search  # noqa: E402
from phagesim.simulate import make_world  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("full", "blinded"), default="full",
                    help="which catalogue card mode the proposer sees")
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--world-seed", type=int, default=20261031)
    ap.add_argument("--bench-seed", type=int, default=7)
    ap.add_argument("--objective", default="val_gen")
    ap.add_argument("--provider", choices=("anthropic", "openai"), default="anthropic",
                    help="which API answers the proposer. The OpenAI arm measures how far "
                         "the selection depends on the model; it is not an error bar on the "
                         "reported figure, whose transcript was written by Claude.")
    ap.add_argument("--model", default=None,
                    help="default: claude-opus-5-5 (anthropic) or gpt-5.5 (openai)")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--budget", type=int, default=BUDGET)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    load_env()
    problem = key_problem(args.provider)
    if problem:
        print(f"{problem} Nothing was run.", file=sys.stderr)
        return 2
    Proposer = AnthropicProposer if args.provider == "anthropic" else OpenAIProposer
    model = args.model or ("claude-opus-5-5" if args.provider == "anthropic" else "gpt-5.5")

    world = make_world(args.world_seed)
    bench = build_benchmark(world, seed=args.bench_seed)
    truth = world["A"].truth

    runs = []
    for i in range(args.runs):
        t0 = time.time()
        proposer = Proposer(
            model=model, temperature=args.temperature, card_mode=args.mode
        )
        out = run_search(
            bench,
            proposer,
            budget=args.budget,
            objective=args.objective,
            # A different RNG stream per run; the model's own sampling is the
            # rest of the variance, which is the point of the experiment.
            rng_seed=args.world_seed + i,
        )
        if "error" in out:
            print(f"  run {i}: FAILED {out['error']}", flush=True)
            runs.append({"run": i, "error": out["error"]})
            continue
        scored = final_score(bench, out["best_groups"], truth)
        runs.append(
            {
                "run": i,
                "seconds": round(time.time() - t0, 1),
                "spent": out["spent"],
                "rationales": [
                    {"groups": r["groups"], "rationale": r.get("rationale", "")}
                    for r in out["trajectory"]
                ],
                **scored,
            }
        )
        print(
            f"  run {i}: T3 {scored['t3_unseen_collection']['aupr']:.3f}"
            f"  leak {scored['recovery']['leak_rate']:.2f}"
            f"  dim {scored['dim']}  ({runs[-1]['seconds']}s)",
            flush=True,
        )

    ok = [r for r in runs if "error" not in r]
    summary = {
        "mode": args.mode,
        "provider": args.provider,
        "model": model,
        "runs": args.runs,
        "completed": len(ok),
        "world_seed": args.world_seed,
        "budget": args.budget,
    }
    if ok:
        t3 = [r["t3_unseen_collection"]["aupr"] for r in ok]
        leak = [r["recovery"]["leak_rate"] for r in ok]
        summary["t3_aupr"] = {
            "mean": round(statistics.fmean(t3), 4),
            "sd": round(statistics.stdev(t3), 4) if len(t3) > 1 else 0.0,
            "values": [round(v, 4) for v in t3],
        }
        summary["leak_rate"] = {
            "mean": round(statistics.fmean(leak), 4),
            "values": [round(v, 4) for v in leak],
        }
        print(
            f"\n{args.mode}: T3 {summary['t3_aupr']['mean']:.3f} "
            f"+/- {summary['t3_aupr']['sd']:.3f} over {len(ok)} live runs, "
            f"mean leak rate {summary['leak_rate']['mean']:.2f}"
        )

    payload = {"summary": summary, "runs": runs}
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, indent=2))
        print(f"wrote {args.out}")
    else:
        print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
