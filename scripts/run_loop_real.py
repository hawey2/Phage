"""G3 — run the feature-selection loop against the real evaluator.

The simulator loop in `phagesim.cli` and the real pipeline in `phagesim.real`
were built on opposite sides of a frozen interface.  This script is the join:
the same archive, the same budget accounting and the same proposers, scored by
`evaluate_real.evaluate` on the Klebsiella panel and critiqued by
`critic_real`, which cuts the failure report by phage as well as by host.

Three scorers, so the wiring can be exercised before any decision about the
catalogue is made:

    --scorer mock     deterministic hash scores, no data, no model.  Proves the
                      loop runs end to end; proves nothing about biology.
    --scorer fixture  the synthetic release from scripts/make_fixture.py.
                      Real code path, invented numbers.  Never reported.
    --scorer real     the processed Zenodo release in --data.

Arms:

    --proposer random | greedy | anthropic | transcript

Card modes for the live proposer: full, blinded (G5's middle ablation),
anonymised (the control that showed the prior, not the search, does the work).

    PYTHONPATH=src python scripts/run_loop_real.py --scorer fixture \\
        --data data_fixture --proposer greedy --budget 19 \\
        --out results/real_loop_fixture_greedy.json

The selected set is scored once at the end, after the search has stopped, by
the cross-fitted both-unseen protocol -- the regime the project is about.  Pass
--no-final to skip that (25 fits) while debugging the wiring.

That final number is NOT reportable as a loop result: the search selected on
pairs the cross-fit also scores, so it is optimistic (the simulator shows ~0.04
AP of selection bias).  A reportable real-panel result needs the nested design
described in the milestone: the search sees only entities outside an outer
cell's row and column, and the chosen set is scored once on that cell.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from _env import key_problem, load_env  # noqa: E402
from phagesim.real import catalogue_real as cat  # noqa: E402
from phagesim.real import critic_real, evaluate_real as ev, loaders, splits  # noqa: E402
from phagesim.real import genome_annotations as ga  # noqa: E402
from phagesim.search import (  # noqa: E402
    AnthropicProposer,
    OpenAIProposer,
    GreedyForwardProposer,
    RandomProposer,
    TranscriptProposer,
    run_search,
)

# The seed set is the published one: capsule identity on one side, RBP family
# on the other.  Starting anywhere else would hand the loop a head start.
SEED_GROUPS = ["host.k_locus_cluster", "phage.rbp_family"]

SCORING_NOTE = (
    "The model is scored by average precision on pairs whose bacterial capsule cluster\n"
    "was held out of training, at a 3.3% positive rate. A block that identifies the\n"
    "strain lineage or the phage family, rather than what makes a given phage able to\n"
    "infect a given strain, will score in-collection and transfer nothing."
)


def build_real(data_dir: str, profile_dim: int, seed: int):
    panel = loaders.load_panel(data_dir)
    bench = splits.build_benchmark(panel, seed=seed)
    # Two further blocks appear if `<data>/annot` holds DefenseFinder and
    # hmmscan output; otherwise the catalogue stays at nine.
    ann = ga.load_annotations(data_dir)
    bench.ctx.update(ann)
    print(ga.summarise(ann))
    ctx = cat.prepare_context(bench, profile_dim=profile_dim)
    catalogue = cat.build_catalogue(ctx)
    return bench, ctx, catalogue


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scorer", choices=("mock", "fixture", "real"), default="mock")
    ap.add_argument("--data", default="data", help="directory of the processed release")
    ap.add_argument("--proposer", choices=("random", "greedy", "anthropic", "transcript"),
                    default="greedy")
    ap.add_argument("--transcript", default="experiments/proposals/real_loop.jsonl")
    ap.add_argument("--card-mode", choices=cat.CARD_MODES, default="full")
    ap.add_argument("--provider", choices=("anthropic", "openai"), default="anthropic")
    ap.add_argument("--model", default=None,
                    help="default: claude-opus-5-5 (anthropic) or gpt-5.5 (openai)")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--budget", type=int, default=19)
    ap.add_argument("--batch", type=int, default=3)
    ap.add_argument("--objective", default="val_gen")
    ap.add_argument("--profile-dim", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--print-prompt", action="store_true",
                    help="build the first proposer prompt, print it, and stop. "
                         "No API call, no evaluator call beyond the seed set.")
    ap.add_argument("--no-final", action="store_true",
                    help="skip the cross-fitted scoring of the selected set")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    t0 = time.time()
    bench = ctx = catalogue = None

    if args.scorer == "mock":
        names = [
            "host.k_locus_cluster", "host.k_locus_profile", "host.k_locus_size",
            "phage.rbp_family", "phage.rbp_profile", "phage.rbp_inventory",
            "pair.rbp_locus_similarity", "pair.rbp_family_x_kcluster_affinity",
            "pair.capsule_neighbour_infectors",
        ]
        raw = ev.mock_scorer(names, seed=args.seed)

        def score_fn(groups):
            s = raw(sorted(set(groups)))
            return {
                "groups": sorted(set(groups)),
                "objective_value": s["ap"],
                "dim": s["dim"],
                "scores": {"val_gen": s, "val_in": s},
                "error": s["error"],
            }

        def critique_fn(res):
            return (f"feature set ({len(res['groups'])} blocks, {res['dim']} columns): "
                    + ", ".join(res["groups"])
                    + f"\nobjective (mock AP) = {res['objective_value']}")
    else:
        bench, ctx, catalogue = build_real(args.data, args.profile_dim, args.seed)
        names = list(catalogue)

        def score_fn(groups):
            return ev.evaluate(bench, sorted(set(groups)), catalogue, ctx,
                               objective=args.objective)

        def critique_fn(res):
            return critic_real.render(
                critic_real.critique(bench, res, catalogue, ctx, objective=args.objective)
            )

    if args.proposer == "random":
        proposer = RandomProposer(seed=args.seed, size_range=(2, 6), groups=names)
    elif args.proposer == "greedy":
        proposer = GreedyForwardProposer(seed=args.seed, groups=names)
    elif args.proposer == "transcript":
        proposer = TranscriptProposer(args.transcript)
    else:
        cards = (cat.catalogue_card(catalogue, mode=args.card_mode)
                 if catalogue is not None
                 else [{"name": n, "scope": n.split(".")[0], "dim": 0,
                        "description": "mock block"} for n in names])
        load_env()
        # --print-prompt sends nothing, so it must work without a credential.
        problem = None if args.print_prompt else key_problem(args.provider)
        if problem:
            print(problem, file=sys.stderr)
            return 2
        Proposer = AnthropicProposer if args.provider == "anthropic" else OpenAIProposer
        model = args.model or ("claude-opus-5-5" if args.provider == "anthropic"
                               else "gpt-5.5")
        proposer = Proposer(model=model, temperature=args.temperature,
                            cards=cards, scoring_note=SCORING_NOTE)

    if args.print_prompt:
        if not hasattr(proposer, "build_prompt"):
            print(f"{args.proposer} has no prompt to show.")
            return 0
        seed_res = score_fn(SEED_GROUPS)
        from phagesim.search import Record
        ctx_rec = Record(0, seed_res["groups"], seed_res["objective_value"],
                         critique_fn(seed_res), "seed")
        print(proposer.build_prompt([ctx_rec], args.batch))
        return 0

    out = run_search(
        None,
        proposer,
        budget=args.budget,
        batch=args.batch,
        objective=args.objective,
        seed_groups=SEED_GROUPS,
        rng_seed=args.seed,
        score_fn=score_fn,
        critique_fn=critique_fn,
        valid_groups=names,
    )
    out["scorer"] = args.scorer
    if args.scorer != "real":
        out["warning"] = (
            "Synthetic or mock scores. This file is a wiring check for the search loop, "
            "not a result about Klebsiella, and must not be reported as one."
        )
    out["card_mode"] = args.card_mode if args.proposer == "anthropic" else None
    out["catalogue"] = names
    out["seed_groups"] = SEED_GROUPS

    selected = out.get("best_groups", [])
    if selected and not args.no_final and args.scorer != "mock":
        final = ev.crossfit(bench, selected, catalogue, mode="both",
                            seed=args.seed, profile_dim=args.profile_dim)
        out["final_both_unseen"] = {
            k: v for k, v in final.items() if k not in ("per_fold", "scores_by_fold")
        }
        # The search optimised `objective` on pairs that this cross-fit also scores,
        # so every pair has shaped the selection and no pair is left unseen by it.
        # Measured on the simulator, that kind of selection score overstates the
        # chosen set by ~0.04 AP (scripts/selection_bias.py). Not reportable.
        out["final_both_unseen"]["reportable"] = False
        out["final_both_unseen"]["warning"] = (
            "OPTIMISTIC: the search selected on pairs this cross-fit also scores. "
            "Report only a nested design (outer cell unseen by the search)."
        )
    out["seconds"] = round(time.time() - t0, 1)

    def _plain(o):
        import numpy as np
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.generic,)):
            return o.item()
        return str(o)

    text = json.dumps(out, indent=2, default=_plain)
    if args.out:
        Path(args.out).write_text(text + "\n")
        print(f"wrote {args.out}")
    print(f"proposer {out['proposer']}  spent {out['spent']}/{args.budget}  "
          f"best {out['best_objective']}  blocks {selected}")
    if "final_both_unseen" in out:
        fb = out["final_both_unseen"]
        print(f"cross-fitted both-unseen: AP {fb.get('ap')}  AUROC {fb.get('auroc')}"
              f"   [{fb['warning']}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
