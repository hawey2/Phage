# phagesim — LLM-guided feature search for strain-level phage–host prediction

A testbed for one question: **can a language model, given annotated genomic
objects described in natural language and feedback from a frozen evaluator,
discover feature sets that transfer across phage collections better than the
sets biologists pick by hand?**

> **All data here is simulated.** No real phage–host interaction dataset was
> used, downloaded, or loaded. Every number in `results/` comes from
> `src/phagesim/simulate.py`. See [Why a simulator](#why-a-simulator).

Strain-level phage–host models score well in-collection and collapse on an
independently assembled one. Our group's benchmark measured PhageHostLearn at
AP 0.99 on its own data and AP 0.22 off-the-shelf on KlebPhaCol, with median
phage amino-acid identity of 0.0% between the panels. The models are not the
bottleneck; the feature sets are, and they are still chosen one hypothesis at a
time.

## What is here

```
PROTOCOL.md                  frozen experiment design and metrics
src/phagesim/
  simulate.py                generative model of two collections, planted mechanism
  catalogue.py               20 named annotation blocks with descriptions
  evaluate.py                splits, frozen evaluator, AUPR / MCC / hit@5
  critic.py                  group-level permutation importance, failure breakdown
  search.py                  island archive, proposers, the loop
  recovery.py                mechanism-recovery and leak-rate metrics
  cli.py                     experiment runner
experiments/proposals/       the LLM search trajectory, with rationales
results/                     machine-readable results
reports/                     the written report
```

## Why a simulator

On real data you cannot tell whether a selection procedure found biology or
found a lineage signature, because the causal feature set is unknown. Here it is
planted, so mechanism recovery and leak rate are measurable. The simulator is
validated against a pre-registered check: a hand-picked K-locus + RBP set must
score well in-collection and collapse on the second collection. It does
(`results/world_check.json`).

This is a precondition for trusting the loop on real data, **not** a substitute.
Nothing here is evidence about *Klebsiella*.

## Running it

```bash
pip install -r requirements.txt
PYTHONPATH=src python -m phagesim.cli run --out results/experiment1.json
PYTHONPATH=src python scripts/inspect_world.py      # simulator validity check
PYTHONPATH=src python scripts/critique.py host.k_locus_type,phage.rbp_family
```

`scripts/critique.py` prints exactly what the proposer sees: scores on the
selection objective, group-level permutation importance, and where the model
loses positives. No test-tier scores, no ground truth.

## The proposer

`search.py` ships two LLM backends:

- `AnthropicProposer` — live API calls. Needs `ANTHROPIC_API_KEY`. The prompt is
  OPRO's meta-prompt (task, then scored trajectory) with LLM-FE's k-shot
  demonstrations drawn from an island archive by Boltzmann sampling.
- `TranscriptProposer` — replays proposals a language model produced against
  this catalogue and these critic reports, one iteration at a time.

**The results in this repository used the transcript**, because the container
had no API credentials. Every proposal carries its mechanistic rationale in
`experiments/proposals/llm_loop_val_gen.jsonl`. That is an audit trail, not a
replacement for n independent LLM runs, and the report says so.

## Method

```
catalogue ──► LLM proposer ──► feature-set program
                   ▲                    │
          scored history           frozen evaluator
                   │                    │
        critic + island archive ◄── held-out scores
```

The LLM never sees a test tier and never touches model weights. It chooses which
named blocks enter the feature set and states why for each. The evaluator —
fixed estimator, fixed hyperparameters, fixed splits, fixed seed — decides
everything.

## Prior work this builds on

| Source | What is taken |
| --- | --- |
| [OPRO](https://arxiv.org/abs/2309.03409) | optimisation state lives in the prompt as a scored trajectory |
| [LLM-SR](https://arxiv.org/abs/2404.18400) | LLM proposes structure, an optimiser fits parameters |
| [LLM-FE](https://arxiv.org/abs/2503.14434) | island archive, Boltzmann k-shot sampling, descriptions carry the signal |
| [LLM-in-the-loop RL](https://arxiv.org/html/2610.05600) | the reviewer role; the LLM is not an oracle |
| [PhageHostLearn](https://doi.org/10.1038/s41467-024-48675-6) | K-locus + RBP as the expert feature set |
| [Gaborieau et al.](https://doi.org/10.1038/s41564-024-01832-5) | adsorption factors dominate, defence systems are marginal |
| [GenoPHI](https://www.nature.com/articles/s41564-026-02482-5) | cluster-aware splits, clade-signature filtering |
| [bbag085](https://academic.oup.com/bib/article/27/1/bbag085/8499368) | lineage-aware splits, imbalance-aware metrics |

## Results

See [`reports/EXP1.md`](reports/EXP1.md). Headline: the LLM-guided search reaches
AUPR 0.792 ± 0.040 on a held-out collection against 0.082 ± 0.011 for the
hand-picked K-locus + RBP set and 0.405 ± 0.082 for random search at equal
budget, using 30 columns instead of 371. Two pre-registered hypotheses did not
survive; the report says which and why.

## Status

Experiment 1 only, on simulated data. Real-data loaders are not written. See
`PROTOCOL.md` for the caveats recorded before the run.
