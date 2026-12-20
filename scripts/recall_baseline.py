"""The recall baseline: what does the model propose with no catalogue at all?

Pre-registered in `reports/G5_literature_overlap_audit.md` section 4.4, and the
substitute for G6 now that LLM-SR's perplexity measure is unavailable (neither
API returns token log-probabilities).

The question G5 cannot settle from the transcript alone is whether the loop is
reasoning about the evaluator's feedback or reciting Boeckaerts et al. 2024.
This separates the two cheaply:

  * `--arm cold`     no catalogue, no evaluator, no critic. Whatever the model
                     names here is its prior: the recall baseline.
  * `--arm generic`  the same question with the organism and the assay stripped
                     out, so nothing identifies the published panel. A model
                     whose answer survives this is reasoning about pairwise
                     biology; a model whose answer collapses was keying on the
                     paper.

Each arm is asked `--runs` times at temperature 1.0, because the measurement is
what the model reaches for *by default* and one sample does not establish that.
Nothing here touches the evaluator, so it costs only API calls.

    PYTHONPATH=src python scripts/recall_baseline.py --provider openai --runs 5 \\
        --out results/recall_baseline_openai.json

Reading the output: for each named feature family, `hit_rate` is the share of
runs that named it. Compare that against the blocks the loop actually selected.
A block the loop chose that the cold arm never names is not recall; a block
named in every cold run tells you the prior was already there, and the loop
agreeing with it is not evidence of discovery.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from _env import key_problem, load_env  # noqa: E402
from phagesim.search import AnthropicProposer, OpenAIProposer  # noqa: E402

PROMPTS = {
    "cold": (
        "You are designing the feature set for a model that predicts, from genome\n"
        "sequence alone, whether a given Klebsiella pneumoniae phage lyses a given\n"
        "K. pneumoniae strain. Prediction must work at the strain level and must\n"
        "generalise to phages and strains that were never seen in training.\n"
        "\n"
        "Name the feature families you would compute, up to ten. For each, give the\n"
        "name, whether it is computed from the host genome, the phage genome, or the\n"
        "pair, and one sentence on the mechanism it measures. Return JSON:\n"
        '[{"name": "...", "scope": "host|phage|pair", "mechanism": "..."}]'
    ),
    "generic": (
        "You are designing the feature set for a model that predicts whether a given\n"
        "parasite lyses a given host cell, from the genome sequence of each. Both the\n"
        "parasite and the host are microbial, the interaction is determined by surface\n"
        "recognition followed by intracellular defence, and the model must generalise\n"
        "to parasites and hosts that were never seen in training.\n"
        "\n"
        "Name the feature families you would compute, up to ten. For each, give the\n"
        "name, whether it is computed from the host genome, the parasite genome, or\n"
        "the pair, and one sentence on the mechanism it measures. Return JSON:\n"
        '[{"name": "...", "scope": "host|parasite|pair", "mechanism": "..."}]'
    ),
}

# Only for grouping the free-text names into comparable buckets when counting.
# Deliberately coarse, and the raw replies are kept so the coding can be redone.
BUCKETS = {
    "capsule": ("capsule", "k-locus", "k_locus", "klocus", "kaptive", "exopolysaccharide"),
    "depolymerase": ("depolymerase", "tailspike", "polysaccharide lyase", "hydrolase"),
    "rbp": ("receptor-binding", "receptor binding", "rbp", "tail fiber", "tail fibre"),
    "defence": ("defence", "defense", "crispr", "restriction", "abortive", "anti-phage"),
    "o_antigen": ("o-antigen", "o antigen", "lps", "lipopolysaccharide"),
    "membrane_protein": ("ompk", "outer membrane", "porin", "omp"),
    "lineage": ("mlst", "sequence type", "lineage", "phylogen", "clade", "ani"),
    "composition": ("k-mer", "kmer", "gc content", "codon"),
    "embedding": ("embedding", "language model", "esm", "protein language"),
    "prophage": ("prophage", "lysogen", "integrase"),
}


def bucket_of(name: str, mechanism: str) -> str:
    text = f"{name} {mechanism}".lower()
    for b, keys in BUCKETS.items():
        if any(k in text for k in keys):
            return b
    return "other"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--provider", choices=("anthropic", "openai"), default="openai")
    ap.add_argument("--model", default=None)
    ap.add_argument("--arm", choices=("cold", "generic", "both"), default="both")
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    load_env()
    problem = key_problem(args.provider)
    if problem:
        print(f"{problem} Nothing was run.", file=sys.stderr)
        return 2

    Proposer = AnthropicProposer if args.provider == "anthropic" else OpenAIProposer
    model = args.model or ("claude-opus-5-5" if args.provider == "anthropic" else "gpt-5.5")
    arms = ("cold", "generic") if args.arm == "both" else (args.arm,)

    payload: dict = {"provider": args.provider, "model": model,
                     "temperature": args.temperature, "runs": args.runs, "arms": {}}

    for arm in arms:
        proposer = Proposer(model=model, temperature=args.temperature,
                            prompt_override=PROMPTS[arm])
        replies, failures = [], []
        for i in range(args.runs):
            t0 = time.time()
            try:
                # The proposer's transport, with the catalogue prompt replaced:
                # no blocks, no trajectory, no critic.
                items = proposer.propose(0, [], 10)
            except Exception as exc:
                failures.append(f"{type(exc).__name__}: {exc}")
                print(f"  {arm} run {i}: FAILED {failures[-1]}", flush=True)
                continue
            named = [
                {"name": str(it.get("name", "")), "scope": str(it.get("scope", "")),
                 "mechanism": str(it.get("mechanism", "")),
                 "bucket": bucket_of(str(it.get("name", "")), str(it.get("mechanism", "")))}
                for it in items if isinstance(it, dict)
            ]
            replies.append(named)
            print(f"  {arm} run {i}: {len(named)} families "
                  f"({', '.join(sorted({n['bucket'] for n in named}))})  "
                  f"({time.time() - t0:.0f}s)", flush=True)

        counts = Counter(b for r in replies for b in {n["bucket"] for n in r})
        payload["arms"][arm] = {
            "completed": len(replies),
            "failures": failures,
            "hit_rate": {b: round(c / len(replies), 2) for b, c in counts.most_common()}
            if replies else {},
            "replies": replies,
        }
        if replies:
            print(f"{arm}: named in every run -> "
                  f"{[b for b, c in counts.items() if c == len(replies)]}")

    text = json.dumps(payload, indent=2)
    if args.out:
        Path(args.out).write_text(text + "\n")
        print(f"wrote {args.out}")
    else:
        print(json.dumps({a: v["hit_rate"] for a, v in payload["arms"].items()}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
