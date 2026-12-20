# Branch plan — catalogue, loop and verification (G1–G8)

Written 2026-12-20, after merging `real-data-arm`, `claude/project-thread-b4n8ms`
and `claude/project-thread-c2yilb` into `main`. This is the plan for the second
branch of the split in the project overview: catalogue, search loop and the
checks that say whether the loop found biology or recalled a paper.

The data branch (N1–N8) is done enough that nothing here waits on it. What this
branch waited on was the join between the two, and that join now exists.

## Status

| Item | Was | Now | Where |
| --- | --- | --- | --- |
| G1 catalogue, real panel | done, unreviewed | done, reviewed; blinded descriptions added | `src/phagesim/real/catalogue_real.py` |
| G2 per-block code | done, unreviewed | done; exercised end to end on a fixture | same |
| G3 loop on the real interface | not started | **done** | `scripts/run_loop_real.py`, `src/phagesim/real/critic_real.py` |
| G4 five live proposer runs | not started | **blocked: no `ANTHROPIC_API_KEY`** | `scripts/live_arms.py` |
| G5 literature-overlap audit | not started | done | `reports/G5_literature_overlap_audit.md` |
| G6 perplexity, LLM-SR App. C | not started | **respecified** — see below | this file |
| G7 anonymised control in the table | not started | **done** | `proposal/final_proposal.tex` |
| G8 voice and stale claims | not started | **done** (one stale sentence; voice was already first person) | same |

## What G3 turned out to be

The two branches were built against a frozen signature,
`score_feature_set(block_ids) -> dict`, and `make_scorer` on the data side
already produced it. The loop could not consume it, for three reasons that only
showed up on contact:

1. `run_search` called the simulator's `evaluate`, `critique` and `ALL_GROUPS`
   directly. It now takes `score_fn`, `critique_fn` and `valid_groups`, and
   falls back to the simulator when they are absent. The refactor is
   behaviour-neutral: the greedy arm on world 20261031 returns the same
   trajectory and the same six blocks before and after.
2. `RandomProposer` and `GreedyForwardProposer` drew from the 20-block
   simulator catalogue by name. Both now take the catalogue they search.
3. There was no critic for the real panel. `critic_real.py` is the simulator's
   critic with one deliberate change: the failure report is cut **by phage
   cluster as well as by host capsule cluster**, and it reports the correlation
   between the model's score and how many training hosts each phage lysed. A
   proposer told only that recall is poor on KL24 will keep proposing host
   blocks, and the four-regime table says the phage axis is the one that breaks.

Run it:

```bash
# wiring only: deterministic hash scores, no data, no model
PYTHONPATH=src python scripts/run_loop_real.py --scorer mock --proposer greedy

# real code path on the synthetic release (scripts/make_fixture.py)
PYTHONPATH=src python scripts/run_loop_real.py --scorer fixture --data data_fixture \
    --proposer greedy --budget 19 --out results/wiring/loop_fixture_greedy.json

# the prompt the live proposer would send, without sending it
PYTHONPATH=src python scripts/run_loop_real.py --scorer fixture --data data_fixture \
    --proposer anthropic --card-mode blinded --print-prompt

# the real panel, once ANTHROPIC_API_KEY and data/ are both there
PYTHONPATH=src python scripts/run_loop_real.py --scorer real --data data \
    --proposer anthropic --card-mode full --budget 19 --out results/real_loop_full.json
```

`results/wiring/` holds two completed fixture runs (greedy and random, 19 calls
each, cross-fitted both-unseen scoring at the end). **They are not results.**
The fixture plants an easy mechanism, so both arms score around AP 0.45 where
the real panel sits at 0.03. They are there to show the loop spends its budget,
refits context inside every fold, and scores the selected set out of fold.

## G4 is the next thing to run, and it is blocked on one secret

`scripts/live_arms.py` is written and the model default is now
`claude-opus-5-5`. With a key:

```bash
export ANTHROPIC_API_KEY=...
PYTHONPATH=src python scripts/live_arms.py --mode full    --runs 5 --out results/live_full.json
PYTHONPATH=src python scripts/live_arms.py --mode blinded --runs 5 --out results/live_blinded.json
```

Two numbers come out, and both go straight into the milestone's weakest spot:

* **An error bar over LLM runs.** The headline 0.792 ± 0.040 is a spread over
  four worlds with proposals replayed from one transcript. Five live runs on one
  world give the spread over the thing actually under test. This is the caveat
  the limitations section currently has to state.
* **Whether leak rate 0.00 is the model's or ours.** The G5 audit found the
  block descriptions announce their own provenance — `pair.*_affinity` says "in
  the training panel", `phage.rbp_family` names its clustering threshold. The
  blinded arm removes that and keeps everything else. If leak stays at 0.00 the
  refusal is the model's judgement; if it does not, part of the headline was
  written into the catalogue by us.

Cost is about 30 model calls per arm. Nothing else on this branch depends on it,
so run it the day the key arrives.

## G6, respecified

The original item was LLM-SR Appendix C perplexity: score the proposed feature
set under the model and call low perplexity evidence of recall rather than
reasoning. **This cannot be done as written** — the Anthropic API returns no
token log-probabilities, so there is no perplexity to compute.

Three substitutes, in order of what they buy per hour spent:

1. **Prior-elicitation gap (recommended).** Ask the model, in a fresh context
   with no catalogue and no trajectory, to name the feature families it would
   use for *Klebsiella* phage–host prediction. Compare that list against the
   nine catalogue blocks and against what the loop selects. A model that names
   the same set unprompted is recalling Boeckaerts et al.; a model whose
   unprompted list differs from its in-loop selection is responding to the
   evaluator. Costs five API calls and reuses the G5 three-way taxonomy
   (established / related / unmatched).
2. **Date-shifted control.** Same prompt with the panel described generically —
   no *Klebsiella*, no K-locus, no RBP naming — and compare the selections. This
   is the blinded arm applied to the problem statement rather than the blocks.
3. **Drop it.** The G5 audit already answers "discovery or recall?"
   qualitatively, and the overview lists G6 as the first thing to cut. If the
   milestone is close, cut it and say in Limitations that perplexity is not
   available through this API.

## Order of work

1. **Now, no dependencies.** Review G1/G2 against the expansion spec — nine
   blocks, 235 columns, and each one needs a description, an encoding, a
   missing-data policy and a blinded description. The blinded descriptions are
   written for the existing nine; the five unbuilt blocks have them in
   `reports/CATALOGUE_EXPANSION_SPEC.md`.
2. **The day a key exists.** G4, both modes, five runs each. Then G6 option 1,
   which is five more calls.
3. **After the scope decision.** The decision is Option A (widen the catalogue:
   341 MB of genomes, DefenseFinder, HMMER, Kaptive) against Option B (make the
   diagnostic the contribution). G3 is deliberately agnostic: the loop reads
   whatever `build_catalogue` returns, so adding the five blocks adds them to
   the search with no change to the loop. Under either option the loop is only
   worth running on the real panel once something in the catalogue clears the
   0.0333 floor under both-unseen.

## Two things found along the way

**The committed EXP1 numbers are not bit-reproducible across library versions.**
Re-running on this machine (scikit-learn 1.6.1, numpy 2.0.2) reproduces every
arm except `all_groups` (0.7936 → 0.7899) and `greedy_forward_val_gen`
(0.589 → 0.567). `all_groups` is a fixed arm with a seeded estimator and no
search in it, so the drift is in the library, not in the loop; the greedy change
follows from it through one altered selection step. Pin the versions used for
the reported run, and say which ones in the paper.

**The proposal PDF is now stale relative to its source.** `final_proposal.tex`
has the two added rows and the corrected sentence; `final_proposal.pdf` does
not, and there is no LaTeX toolchain on this machine to rebuild it. Rebuild
before the file is sent anywhere, or treat the PDF as the submitted artefact and
the `.tex` as the working copy.
