# Branch plan — catalogue, loop and verification (G1–G8)

Written 2026-12-20, after merging `real-data-arm`, `claude/project-thread-b4n8ms`
and `claude/project-thread-c2yilb` into `main`. This is the plan for the second
branch of the split in the project overview: catalogue, search loop and the
checks that say whether the loop found biology or recalled a paper.

The data branch (N1–N8) is done enough that nothing here waits on it. What this
branch waited on was the join between the two, and that join now exists.

## Status

Updated 2026-12-20, after the live runs and the Deliverable 4 milestone write-up.

| Item | Was | Now | Where |
| --- | --- | --- | --- |
| G1 catalogue, real panel | done, unreviewed | **done, reviewed** — 9 blocks; 235 columns on the real panel (175 identity + 24 + 2 + 24 + 3 + 2 + 2 + 3) | `src/phagesim/real/catalogue_real.py` |
| G2 per-block code | done, unreviewed | **done, reviewed** — see the review findings below | same |
| G3 loop on the real interface | not started | **done, with one open design question** | `scripts/run_loop_real.py`, `src/phagesim/real/critic_real.py` |
| G4 five live proposer runs | not started | **done** — 5 full + 5 blinded runs on gpt-5.5 via an OpenAI proposer; the Anthropic arm is still blocked on a credential | `scripts/live_arms.py`, `results/live_*_openai.json` |
| G5 literature-overlap audit | not started | **done**, and its bibliography entries are now applied (12 verified entries) | `reports/G5_literature_overlap_audit.md`, `proposal/references.bib` |
| G6 perplexity, LLM-SR App. C | not started | **cannot be done as written**; the substitute is already pre-registered in G5 §4.4 | this file |
| G7 anonymised control in the table | not started | **done** | `proposal/final_proposal.tex` |
| G8 first-person voice | not started | **done** (one stale sentence; the voice was already first person) | same |
| G8 Acknowledgement | not started | **not done** — two placeholders remain, and neither is ours to fill | `proposal/final_proposal.tex` L284–288 |

### What was verified, and how

* **235 columns.** `results/regimes.json` records `all_blocks` at dim 235 with
  nine blocks, and the per-block dims add up to it at `profile_dim=24`. The
  fixture gives 103 because it has fewer clusters, not because the catalogue
  differs.
* **PCA is fitted on training entities only** (`_fit_pca(mat, rows=train_*)`),
  as the milestone claims.
* **The context is refit inside every fold** — `prepare_context(..., train=tr)`
  at `evaluate_real.py:221` and `:288`. The leak the milestone warns about is
  genuinely closed.
* **The neighbour block never scores a phage against itself**
  (`if int(q) == int(j): continue`).

### Review findings on G1/G2, none fatal

1. **The identity blocks' vocabulary is built from the whole panel**, not from
   training entities (`hg_vals = sorted(set(bench.host_groups))`). No label
   touches it, so it is not leakage, but the column count of a feature set then
   depends on the full panel. Worth one sentence in Methods before a reviewer
   asks.
2. **Inconsistent missing-value handling.** `_enc_rbp_inventory` wraps its
   columns in `nan_to_num`; `_enc_locus_size` does not. The estimator handles
   NaN natively so neither is wrong, but the spec asks each block to *state* a
   missing-data policy, and these two state different ones for no reason.
3. **The affinity block signals "unobserved" only through `log1p(n) = 0`.**
   That is recoverable by the model, but the expansion spec's own rule for the
   new blocks is an explicit indicator column. Apply the same rule here when
   the catalogue is next touched.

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
   blocks, and the four-regime table says the phage axis is the one that breaks
   under this catalogue.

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

### The open question G3 raises

The loop selects on `val_gen`, which holds out **host capsule clusters and
keeps every training phage** (`splits.build_benchmark`: `train`, `val_in` and
`val_gen` all draw from the same 88 training phage clusters). So the selection
signal lives entirely on the host axis — the axis the four-regime table says is
already the workable one — while the phage axis, the one this catalogue cannot
lift off the floor, is
only visible in `test_t2` and `test_t3`, which the loop must never touch.

As it stands, a loop run on the real panel would optimise the easy axis and be
scored on the hard one. Three ways out, and this is a team decision rather than
something to change quietly in frozen split code:

1. **Add a phage-held-out validation tier.** Split the training phage clusters
   into train and `val_phage`, and select on it or on the mean of the two. This
   is the honest fix and it changes `build_benchmark`, which is N3 and frozen.
2. **Select on `val_gen`, report the gap.** Keep the design and report the
   distance between the selected set's host-axis and phage-axis scores as the
   diagnostic. Cheapest, and consistent with Option B.
3. **Do not run the loop on the real panel yet.** Which is already the
   milestone's position, for a different reason — nothing clears the floor.

The simulator's pre-registered H2 ("the selection objective does not matter")
was tested only across host-axis variants, so it says nothing about this.

`results/wiring/` holds two completed fixture runs (greedy and random, 19 calls
each, cross-fitted both-unseen scoring at the end). **They are not results.**
The fixture plants an easy mechanism, so both arms score around AP 0.45 where
the real panel sits at 0.03. They are there to show the loop spends its budget,
refits context inside every fold, and scores the selected set out of fold.

## G4 is the next thing to run, and it is blocked on the wrong credential

`.env` is read automatically now (`scripts/_env.py`, and `.env` is in
`.gitignore`; keep it there). It holds `API_KEY`, which the loader maps to
`ANTHROPIC_API_KEY` — but the value is an **OpenAI** key: it begins `sk-proj-`,
where Anthropic keys begin `sk-ant-`, and `api.anthropic.com` answers 401.
`anthropic_key_problem()` now catches that shape before a run starts, so the
failure costs nothing instead of appearing three minutes in.

Two ways forward, and they are not equivalent:

* **An Anthropic key.** This is the one that produces the number G4 is for.
  The replayed transcript behind 0.792 ± 0.040 was written by Claude, so only
  Claude runs give an error bar *on that figure*.
* **An OpenAI proposer.** About thirty lines beside `AnthropicProposer`, since
  the prompt is already provider-neutral text and the loop no longer cares who
  answers. What it yields is a different and still publishable result — how far
  the selection depends on the model — but it is not the missing error bar, and
  it should be reported as its own arm rather than folded into the headline.

`scripts/live_arms.py` is otherwise ready and the model default is now
`claude-opus-5-5`. With a working key:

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

## G5 is done, but one of its outputs was never applied

Section 5 of the audit says seven references were "appended to
`deliverable3/references.bib` in the same commit". There is no `deliverable3/`
directory in this repo, and six of the seven keys are missing from
`proposal/references.bib`: `dunstan2023ompk36`, `dunstan2021depolymerase`,
`latka2019rbp`, `noreika2023rak2`, `lukianova2023k5`, `ferriol2024hunting`
(only `lam2022kaptive` is there). The audit cites them, so any document that
reuses its claims will not compile its citations. Half an hour of work, and it
has to happen before the audit is quoted anywhere.

Section 4 of the audit also **pre-registers the protocol for the real-data
run**, including blind coding, a fixed PubMed search protocol, and an
attribution experiment that refits the selected set with the `established`-
justified blocks removed. Item 4.4 — the negative control that asks the model
what it would use with no catalogue and no evaluator — is specified as
something to run *before* G3. It needs the API key, so it is blocked with G4.

## G6, respecified

The original item was LLM-SR Appendix C perplexity: score the proposed feature
set under the model and call low perplexity evidence of recall rather than
reasoning. **This cannot be done as written** — the Anthropic API returns no
token log-probabilities, so there is no perplexity to compute.

Three substitutes, in order of what they buy per hour spent:

1. **Prior-elicitation gap (recommended, and already pre-registered as G5 §4.4).** Ask the model, in a fresh context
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

## G8's second half needs two people, not a commit

The Acknowledgement still reads:

> Mentor: **[mentor name --- to be confirmed]**. ... **Nguyen Ngoc Han**:
> literature and baseline survey, annotation catalogue, split and metric
> protocol, Introduction and Related Work *(placeholder --- to be confirmed)*.

Neither placeholder can be resolved from the repository.

* **The mentor's name.** The milestone draft says "[TO CONFIRM — Nguyen Duy
  Minh, as named in the final proposal]". He is **not** named in the final
  proposal; it carries the same placeholder. So the milestone cites the
  proposal for a fact the proposal does not contain, and both need the same
  confirmation.
* **The contribution line.** This section is graded on a fair account of who
  did what, so it should be written by the person it describes, not inferred
  from commits.

## Status of the novelty-assessment recommendations

`reports/NOVELTY_ASSESSMENT.md` lists six, in priority order. Where they stand:

1. **Restate the claim as catalogue-limited.** Done, in `README_REAL.md` and
   in this file. The milestone text still needs the same edit.
2. **Build two blocks from the right-hand column.** Code done, data not.
   `src/phagesim/real/genome_annotations.py` reads DefenseFinder systems TSV
   and hmmscan `--domtblout`; `host.defence_systems` and
   `phage.depolymerase_domain` join the catalogue automatically when
   `<data>/annot/` holds that output, and are absent otherwise rather than
   appearing as columns of zeros. Verified end to end against fabricated tool
   output: the catalogue goes from 9 blocks to 11, both encoders produce the
   expected widths, and the evaluator runs on them. **What remains is not
   code:** download `klebsiella_genomes.zip` (341 MB), install HMMER and
   DefenseFinder, and run the two commands in that module's docstring.
3. **Reposition the paper.** Done in the proposal: the contributions list now
   leads with the cross-fitted protocol and the identity-block finding, and
   the LLM loop is the method under test rather than the headline.
4. **Two-panel axis comparison.** Not started, and blocked on data: the
   Gaborieau *Escherichia* matrix is not in `data/`. The harness is
   panel-agnostic, so this is a loader and a run, not a redesign.
5. **Update Related Work.** Done. Five 2026 references added, every arXiv id
   resolved through the API; the "no LLM feature-discovery loop has been
   applied to biological sequence data" claim is deleted and replaced with the
   narrower claim that survives.
6. **Live runs. Done, and the blinded arm revised a headline claim.**

   | Arm | T3 AUPR | Leak rate | Columns |
   | --- | ---: | --- | --- |
   | full descriptions | 0.807 ± 0.006 | 0.00 in all 5 runs | 16–44 |
   | blinded descriptions | 0.817 ± 0.005 | 0.00, 0.00, 0.00, 0.12, 0.11 | 5–83 |

   Two of five blinded runs select `phage.rbp_family` — exactly the block the
   G5 audit predicted, the one whose unblinded description names the 80%
   clustering threshold that makes it an identity code. The affinity blocks
   are refused in both arms.

   **This is underpowered and must not be written up as established.** Two of
   five against none of five is Fisher exact p = 0.44. At the same rates it
   takes about twelve runs per arm to reach p < 0.05 (12/arm: p = 0.037;
   15/arm: p = 0.017). What the run gives is a pre-registered direction
   confirmed, on the exact block named in advance — worth something, because
   the prediction preceded the data, but not a result yet. Run seven more per
   arm before any claim goes in a paper.

   Two further readings. Blinding did not cost accuracy (0.817 against 0.807),
   so the descriptions buy block *choice*, not score. And the two leaking runs
   scored 0.819 and 0.818, as high as any — in this world a leaky block
   alongside causal ones is not punished on T3, consistent with the whole
   catalogue reaching 0.780 at leak 0.25. Leak rate measures what a procedure
   selects, and it should not be sold as a predictor of transfer.

   Both arms used `gpt-5.5`, so neither is an error bar on the replayed 0.792.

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
