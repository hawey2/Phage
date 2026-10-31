"""Experiment 1 runner.

    python -m phagesim.cli run --out results/experiment1.json

Every arm spends the same evaluator budget.  Test tiers are scored once, at the
end, on each arm's single selected feature set.  Nothing in the search path ever
reads a test tier.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from .catalogue import ALL_GROUPS, CATALOGUE, total_dim
from .evaluate import build_benchmark, evaluate
from .recovery import recovery_scores
from .search import GreedyForwardProposer, RandomProposer, TranscriptProposer, run_search
from .simulate import make_world

BUDGET = 19
ROOT = Path(__file__).resolve().parents[2]
TRANSCRIPT = ROOT / "experiments" / "proposals" / "llm_loop_val_gen.jsonl"

FIXED_SETS: dict[str, list[str]] = {
    # K-locus proteins on the host, receptor-binding proteins on the phage.
    # The PhageHostLearn feature set (Nat Commun 15:4355).
    "expert_phagehostlearn": ["host.k_locus_type", "phage.rbp_family"],
    # Adsorption factors plus core phylogeny, per Gaborieau et al.
    # (Nat Microbiol 9:2847).
    "expert_gaborieau": [
        "host.k_locus_type",
        "host.o_antigen_type",
        "host.lps_core",
        "host.omp_alleles",
        "host.lineage_st",
    ],
    # Everything the annotation stack produces, per entity, no pair terms.
    # The mean-pooled whole-proteome approach (PBIP, Brief Bioinform bbaf656).
    "per_entity_all": [g for g in ALL_GROUPS if not g.startswith("pair.")],
    "all_groups": list(ALL_GROUPS),
    "single_best_oracle_hint": ["pair.capsule_depolymerase_match"],
}


class ScopeStratifiedProposer:
    """Anonymised-catalogue control.

    The contamination control asks what the loop achieves when the biology is
    stripped from the catalogue.  A language model cannot be blinded to a
    catalogue that the same session wrote, so this arm is not an LLM: it is the
    best a proposer can do from scope and width alone, sampling balanced
    host/phage/pair subsets.  It bounds, rather than measures, the
    anonymised-catalogue arm, and the report says so.
    """

    name = "anonymised_control"

    def __init__(self, seed: int = 0) -> None:
        self.rng = np.random.default_rng(seed)
        self.by_scope = {
            s: [g for g in ALL_GROUPS if CATALOGUE[g].scope == s] for s in ("host", "phage", "pair")
        }

    def propose(self, iteration: int, context, n: int) -> list[dict[str, Any]]:
        out = []
        for _ in range(n):
            groups: list[str] = []
            for scope, k in (("host", 2), ("phage", 2), ("pair", 2)):
                pool = self.by_scope[scope]
                groups += list(self.rng.choice(pool, size=min(k, len(pool)), replace=False))
            out.append({"groups": groups, "rationale": "scope-stratified subset, names withheld"})
        return out


def final_score(bench, groups: list[str], truth: dict[str, Any]) -> dict[str, Any]:
    res = evaluate(bench, groups, objective="val_gen", include_test=True)
    s = res["scores"]
    return {
        "groups": groups,
        "n_groups": len(groups),
        "dim": res["dim"],
        "val_in_aupr": s["val_in"]["aupr"],
        "val_gen_aupr": s["val_gen"]["aupr"],
        "t1_unseen_strain": s["test_t1_unseen_strain"],
        "t2_unseen_phage": s["test_t2_unseen_phage"],
        "t3_unseen_collection": s["test_t3_unseen_collection"],
        "generalisation_gap": res["generalisation_gap"],
        "recovery": recovery_scores(groups, truth),
    }


def run_arms(world_seed: int, bench_seed: int, verbose: bool = True) -> dict[str, Any]:
    world = make_world(world_seed)
    bench = build_benchmark(world, seed=bench_seed)
    truth = world["A"].truth
    arms: dict[str, Any] = {}

    for name, groups in FIXED_SETS.items():
        arms[name] = {"kind": "fixed", "budget": 1, **final_score(bench, groups, truth)}
        if verbose:
            print(f"  {name:28s} T3 {arms[name]['t3_unseen_collection']['aupr']:.3f}", flush=True)

    searches: list[tuple[str, Any, str, int]] = [
        # The two objectives share a proposer seed, so the only difference
        # between the pair is which validation set selects the winner.
        ("random_search_val_gen", RandomProposer(seed=world_seed), "val_gen", BUDGET),
        ("random_search_val_in", RandomProposer(seed=world_seed), "val_in", BUDGET),
        ("greedy_forward_val_gen", GreedyForwardProposer(seed=world_seed), "val_gen", BUDGET),
        ("greedy_forward_val_in", GreedyForwardProposer(seed=world_seed), "val_in", BUDGET),
        ("anonymised_control", ScopeStratifiedProposer(seed=world_seed), "val_gen", BUDGET),
        ("llm_loop_val_gen", TranscriptProposer(TRANSCRIPT), "val_gen", BUDGET),
        ("llm_loop_selected_by_val_in", TranscriptProposer(TRANSCRIPT), "val_in", BUDGET),
        ("llm_one_shot", TranscriptProposer(TRANSCRIPT, one_shot=True), "val_gen", 4),
    ]
    for name, proposer, objective, budget in searches:
        t0 = time.time()
        out = run_search(bench, proposer, budget=budget, objective=objective, rng_seed=world_seed)
        if "error" in out:
            arms[name] = {"kind": "search", "error": out["error"]}
            continue
        arms[name] = {
            "kind": "search",
            "objective": objective,
            "budget": budget,
            "spent": out["spent"],
            "seconds": round(time.time() - t0, 1),
            "trajectory": [
                {"iteration": r["iteration"], "objective_value": r["objective_value"], "groups": r["groups"]}
                for r in out["trajectory"]
            ],
            **final_score(bench, out["best_groups"], truth),
        }
        if verbose:
            print(
                f"  {name:28s} T3 {arms[name]['t3_unseen_collection']['aupr']:.3f}"
                f"  ({arms[name]['spent']} evals, {arms[name]['seconds']}s)",
                flush=True,
            )
    return {"world_seed": world_seed, "bench_seed": bench_seed, "arms": arms, "truth": truth}


def replicate(primary: dict[str, Any], seeds: list[int]) -> dict[str, Any]:
    """Re-score each arm's selected feature set on freshly sampled worlds.

    This tests the selected set, not the search: re-running an authored LLM
    transcript against a different world would not be a new LLM run.
    """
    out: dict[str, list[float]] = {}
    gaps: dict[str, list[float]] = {}
    for s in seeds:
        world = make_world(s)
        bench = build_benchmark(world, seed=7)
        for name, arm in primary["arms"].items():
            if "groups" not in arm:
                continue
            fs = final_score(bench, arm["groups"], world["A"].truth)
            out.setdefault(name, []).append(fs["t3_unseen_collection"]["aupr"])
            gaps.setdefault(name, []).append(fs["generalisation_gap"])
    return {
        "seeds": seeds,
        "t3_aupr": {
            k: {
                "mean": round(statistics.fmean(v), 4),
                "sd": round(statistics.pstdev(v), 4),
                "values": [round(x, 4) for x in v],
            }
            for k, v in out.items()
        },
        "generalisation_gap": {
            k: {"mean": round(statistics.fmean(v), 4), "sd": round(statistics.pstdev(v), 4)}
            for k, v in gaps.items()
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(prog="phagesim.cli")
    ap.add_argument("command", choices=["run"])
    ap.add_argument("--out", default="results/experiment1.json")
    ap.add_argument("--world-seed", type=int, default=20261031)
    ap.add_argument("--bench-seed", type=int, default=7)
    ap.add_argument("--replicates", type=int, default=4)
    args = ap.parse_args()

    print(f"primary run, world seed {args.world_seed}", flush=True)
    primary = run_arms(args.world_seed, args.bench_seed)
    rep_seeds = [args.world_seed + 100 * (i + 1) for i in range(args.replicates)]
    print(f"replicating selected feature sets on {len(rep_seeds)} further worlds", flush=True)
    rep = replicate(primary, rep_seeds)

    payload = {
        "experiment": "EXP1 - does LLM-guided feature search recover a transferable mechanism",
        "budget_per_search_arm": BUDGET,
        "catalogue_size": len(ALL_GROUPS),
        "catalogue_total_dim": total_dim(ALL_GROUPS),
        "primary": primary,
        "replication": rep,
    }
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2))
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
