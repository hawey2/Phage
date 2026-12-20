# G5 — Literature-overlap audit of LLM rationales

**Status:** first pass, simulator transcript only (`experiments/proposals/llm_loop_val_gen.jsonl`, 18 proposals, 6 iterations).
**Date:** 2026-12-14.
**Question:** is the loop *discovering* mechanism or *recalling* the literature?

All article metadata below was retrieved from PubMed; DOIs are given as links so
the anchors can be checked directly.

---

## 1. Why this audit exists, and what it can and cannot settle

The anonymised-catalogue arm (T3 AUPR 0.394 ± 0.071 against 0.792 ± 0.040 with
real names, and 0.405 ± 0.082 for random search) is **a bound, not a
measurement**: as `PROTOCOL.md` §2 and the code state, that arm is a
scope-stratified heuristic, not a language model, because the session that
authored the catalogue cannot be blinded to it. So what it establishes is that
a proposer with no access to the biology does no better than random search —
not that *this* model drops to that level when the names are hidden. Read
correctly, it bounds the value of the catalogue's semantics at ≈0.40 AUPR but
says nothing about where the model's use of those semantics comes from. Two
sources are indistinguishable from the score alone:

1. **Prior** — general phage-biology knowledge applied to a new problem.
2. **Recall** — memory of the specific papers that defined this benchmark
   (Boeckaerts et al. 2024, Gaborieau et al. 2024), both published well before
   the model's training cutoff.

On the simulator the distinction is partly moot: the catalogue and the planted
mechanism were authored by us, so "established" here means *we* embedded real
biology in the block descriptions. The audit matters because the same prompt
machinery will run on the real *Klebsiella* panel, where the papers describe
the actual answer. This pass therefore has two purposes: to fix the coding
scheme on a transcript whose ground truth we control, and to report what the
scheme returns.

**Coding scheme** (unit of analysis = one distinct biological claim, not one
proposal; procedural claims are coded separately):

| Code | Meaning |
| --- | --- |
| `established` | The claim is a documented finding in the phage-biology literature, retrievable with a direct search. |
| `related` | The claim is a variant, extension or transfer of a documented idea; the specific form proposed is not itself reported. |
| `unmatched` | No biological precedent found; the claim comes from machine-learning reasoning about the feature matrix or from the critic report. |

---

## 2. Coded claims

### C1 — "Infection is a property of the pair; state depolymerase × capsule compatibility directly"
Proposals P1, P4. First proposal in the transcript, and the single largest
jump in the trajectory (val_gen 0.105 → 0.449 → 0.721).

**Code: `established`.** The *Klebsiella* capsule is not a shield but the
first-stage receptor, and the phage depolymerase that degrades it is K-type
specific: transposon-directed insertion sequencing shows capsule production is
an absolute requirement for infection by phage RAD2, whose K2-specific
depolymerase sits on the tail tip
([10.1128/Spectrum.01023-21](https://doi.org/10.1128/Spectrum.01023-21)).
Across 77 reference serotypes, taxonomically related phages show high capsular
specificity, with a minority of broad-spectrum exceptions
([10.1128/spectrum.00254-24](https://doi.org/10.1128/spectrum.00254-24)).

**Contamination risk: high.** This is also, almost verbatim, the design of
PhageHostLearn — RBP embeddings paired with K-locus protein embeddings. The
model may be restating the benchmark paper rather than reasoning from biology.
On real data this claim must be treated as recall unless the ablation in §4
says otherwise.

### C2 — "Phages lacking capsule-degrading activity still adsorb through the O-antigen"; "the LPS outer core exposes or masks the O-antigen"
Proposals P2, P9, P15.

**Code: `related`.** The general principle — LPS O-antigen as a phage receptor,
and core-length variants modulating access to it — is standard
Enterobacteriaceae biology, and Kaptive types the LPS locus alongside the
capsule for exactly this reason
([10.1099/mgen.0.000800](https://doi.org/10.1099/mgen.0.000800)). But for
*Klebsiella* specifically the capsule dominates to the point of being an
absolute requirement in the characterised cases, and a direct PubMed search for
*Klebsiella* phage O-antigen receptors returns almost nothing (2 hits, both
2025–2026). The claim is a reasonable transfer from a neighbouring taxon, not a
documented *Klebsiella* host-range determinant. Notably, it is also **not** how
either benchmark paper models the problem, which weakens the recall
explanation for this one.

### C3 — "Drop RBP family: it is defined by clustering at 80% identity, so its columns are empty on a panel of unseen families. Tail-fibre structural class is fold-level and should carry across panels"
Proposal P3.

**Code: `related`.** The first half is machine-learning reasoning (see C8), but
the biological half has a precise anchor: in *Klebsiella* phage RBPs the
enzymatic depolymerase domain is "subjected to an intense horizontal transfer
to rapidly shift the phage host spectrum without affecting the RBP
architecture", while the structural anchor and T4gp10-like branching domains
recur across phages
([10.3389/fmicb.2019.02649](https://doi.org/10.3389/fmicb.2019.02649)). That is
exactly the claim that structural class is the stable level and enzymatic
family the volatile one. The rationale does not cite it and states it as an
expectation rather than a finding, so it is coded `related` rather than
`established`.

### C4 — "Add host defence systems and phage counter-defence"; later, "the host defence block has been near zero importance throughout"
Proposals P1, P5, P10, P11, P16.

**Code: `established`, with the highest contamination risk in the transcript.**
Gaborieau et al. 2024 report across the *Escherichia* genus that host
adsorption factors dominate strain-level host range while defence systems are
marginal — the exact conclusion the loop reaches empirically by iteration 6.
The loop's own critic reports support it (host defence importance ≈ 0), so the
claim is *earned* within the run, but the initial decision to include and then
suspect these blocks cannot be separated from recall of that paper.

### C5 — "The binary capsule match throws away which capsules a phage can digest; breadth of repertoire may predict lysis"
Proposals P7, P9.

**Code: `established`.** Most *Klebsiella* phages carry one or two RBPs, but
phages with up to 11 depolymerase-containing RBPs and a correspondingly broad
host spectrum are known
([10.3389/fmicb.2019.02649](https://doi.org/10.3389/fmicb.2019.02649)), and
RaK2 carries nine tail-fibre proteins of which seven are depolymerases
([10.3390/ijms24119320](https://doi.org/10.3390/ijms24119320)). Our own panel
reproduces the distribution: 274 RBPs over 105 phages, median 2, range 1–8.

### C6 — "Some capsule types may be harder to degrade than others regardless of whether the depolymerase nominally targets them"
Proposal P8.

**Code: `related`.** Capsule-type-dependent differences in phage
susceptibility are documented, and a second RBP of phage K5 showed no activity
on any of 31 capsule types tested
([10.3390/ijms242417288](https://doi.org/10.3390/ijms242417288)), which is
consistent with nominal targeting not implying successful degradation. The
specific proposal — capsule identity as a *modifier on top of* the match term —
is a modelling extension, not a reported result.

### C7 — "Outer-membrane proteins are a documented secondary receptor class; test a third adsorption route"
Proposal P14, and retained in the final selected set.

**Code: `established`, and strikingly precise.** A genetic screen in
*K. pneumoniae* shows phage binding is a **two-step** process: the first
receptor-binding event docks to saccharide epitopes in the capsule, and a
second, necessary event binds specific epitopes of the porin OmpK36 before DNA
release
([10.1016/j.celrep.2023.112551](https://doi.org/10.1016/j.celrep.2023.112551)).
The rationale's "secondary receptor class" is the right phrase for the right
mechanism. Published 2023, so within the model's training window: recall cannot
be excluded, but this block is *not* used by either benchmark predictor, so the
recall path, if any, is the primary literature rather than the benchmark papers.

### C8 — "The affinity block is an empirical lookup from (RBP family, capsule type) to observed lysis rate in this panel; on novel families every cell is unobserved and it returns the prior, so it cannot transfer"
Proposals P13 (deliberate probe), P16 (probe confirmed, block excluded).

**Code: `unmatched`.** No biological precedent, because this is not a
biological claim: it is target-encoding leakage reasoning, stated before the
evaluator confirmed it (the probe cost 0.085 AUPR on held-out lineages). This
is the cleanest instance in the transcript of a decision that cannot be recall
of phage literature.

### C9 — Procedural claims
Proposals P4 (second half), P6, P10, P11, P12, P17, P18: prune the block whose
permutation importance the critic reported as near zero; retest a neutral block
on a larger set; stop when two additions in a row fail.

**Code: `unmatched` (procedural).** These are responses to critic reports, not
claims about biology, and they are where the measured +0.30 AUPR between the
one-shot arm (0.487) and the full loop (0.792) is produced.

---

## 3. Tally

| Code | Claims | Proposals in which the code is dominant |
| --- | ---: | ---: |
| `established` | 4 (C1, C4, C5, C7) | 6 |
| `related` | 3 (C2, C3, C6) | 5 |
| `unmatched` | 2 biological-adjacent (C8) + procedural (C9) | 7 |

**Reading.** Every claim that moved the score early is `established` or
`related`; nothing in the transcript is a biological hypothesis without
precedent. The loop's non-recallable contribution is of a different kind — it
is *which* established mechanism to encode as a pair term, which panel-specific
block to refuse, and when to stop. That is a defensible contribution and it is
the honest one to claim. It is not "the LLM discovered new phage biology", and
the proposal should not imply that it is.

### 3.1 A second finding: our own block descriptions leak part of the answer

Coding the rationales side by side with `catalogue.py` shows that three of the
loop's most-cited decisions are *restatements of the description we wrote*, not
inferences from it:

| Rationale | Description it restates |
| --- | --- |
| P2: "phages that lack capsule-degrading activity still adsorb through the O-antigen" | `host.o_antigen_type`: "A secondary adsorption receptor, used by phages that lack capsule-degrading activity." |
| P3: "family identity is assigned by clustering at 80% identity, so its columns are empty on a panel of unseen families" | `phage.rbp_family`: "...assigned by clustering RBPs at 80% identity." |
| P13: "the affinity block is an empirical lookup ... in this panel" | `pair.rbp_family_x_capsule_affinity`: "Observed lysis rate ... **in the training panel**, with the number of observations behind it." |

The leak-rate result — the headline that no lineage-shortcut block was selected
— is therefore partly handed to the model: the two shortcut blocks announce
their own provenance. A reviewer will find this, so we should report it first.

What it calls for is a third description mode between the two we have, since
anonymising everything is too coarse an ablation. Keep each block's biological
identity and its encoding; remove (i) how it was computed, including clustering
thresholds, and (ii) where its numbers come from, including any reference to
the training panel; and remove (iii) any statement of the block's role in
infection, which is a hint about mechanism rather than an identification of the
object. Under that mode the loop must supply the transferability judgement
itself. This is implemented as `catalogue_card(mode="blinded")` with the arm
wired in `scripts/live_arms.py --mode blinded`; it needs one live model run, so it is
blocked on the same API key as G4 and should run in the same batch.

A second reading matters for the real-data phase: the two claims with the
highest contamination risk (C1, C4) are exactly the two that restate the
benchmark papers, and both concern blocks that the four-mode real-data table
shows at chance under both-unseen cold start. Recall of the literature is not
currently buying the loop anything on real data.

---

## 4. Protocol for the real-data run (to pre-register before G3)

The coding above was done with the transcript in hand, which is not blind. For
the real-data run:

1. **Blind coding.** Strip scores and block names from each rationale; code
   claims from the rationale text alone, by one author and one independent LLM
   pass, before looking at which proposals won. Report inter-coder agreement.
2. **Search protocol, fixed in advance.** For each claim, up to five PubMed
   queries from its noun phrases; `established` requires a hit whose abstract
   states the claim for *Klebsiella* or a named Enterobacteriaceae host;
   `related` requires a hit for the mechanism in another taxon or in another
   form; otherwise `unmatched`. Record every query and every PMID, hit or miss.
3. **The measurement that answers the question.** Attribute score to code:
   refit the final selected set with the blocks justified by `established`
   claims removed, and again with the `unmatched` ones removed. If removing the
   `unmatched` half costs nothing, the loop is a literature-recall engine and
   we say so. This is cheap — it is a handful of evaluator calls — and it gives
   a result whether or not AP improves.
4. **Negative control for recall.** Ask the same model, with no catalogue and
   no evaluator, to name the feature families it would use for strain-level
   *Klebsiella* host-range prediction. Whatever it names unprompted is its
   recall baseline; a proposal that appears only inside the loop is not recall.
   This costs one API call and should be run before G3.

---

## 5. New references to add to `references.bib`

Entries appended to `deliverable3/references.bib` in the same commit:
`dunstan2023ompk36`, `dunstan2021depolymerase`, `latka2019rbp`,
`noreika2023rak2`, `lukianova2023k5`, `ferriol2024hunting`, `lam2022kaptive`
(already present).

---

## 6. Addendum, 2026-12-20: the blinded arm was run, and it confirms 3.1

Section 3.1 argued that our own block descriptions restate the answer, and
proposed a blinded arm to find out. That arm has now run live, five
independent times per mode, on world 20261031 with `gpt-5.5`
(`results/live_full_openai.json`, `results/live_blinded_openai.json`).

| Arm | T3 AUPR | Leak rate per run | Columns |
| --- | ---: | --- | --- |
| full descriptions | 0.807 ± 0.006 | 0.00, 0.00, 0.00, 0.00, 0.00 | 16–44 |
| blinded descriptions | 0.817 ± 0.005 | 0.00, 0.00, 0.00, 0.12, 0.11 | 5–83 |

**The prediction held, and it names the right block.** The two blinded runs
that leak both select `phage.rbp_family` — the block whose unblinded
description says its families are "assigned by clustering RBPs at 80\%
identity", which is the sentence 3.1 flagged. Removing that sentence is
enough to make the block attractive again in 40% of runs.

**What survives blinding.** Neither arm ever selects the affinity blocks.
Their blinded descriptions still retain "with the number of observations
behind it", which is itself a hint that the block is an empirical lookup, so
this is not a clean negative: a stricter blinding would remove that phrase
too, and should, before the result is reported.

**Power, before anything else.** Two leaking runs of five against none of
five is Fisher exact p = 0.44. This does not establish the effect. It
confirms a direction that was predicted in advance, on the specific block
predicted, which is worth more than an unplanned observation of the same size
but is still not a result. Reaching p < 0.05 at these rates needs roughly
twelve runs per arm. The difference in T3 does reach significance
(Mann-Whitney p = 0.027), in the direction of blinding being slightly
*better*, which is the dissociation worth reporting: descriptions change what
is selected without changing what is scored.

**What this does to the headline, provisionally.** Leak rate 0.00 can no
longer be attributed to the model alone without the larger run. The honest
claim is conditional: the loop declines
lineage shortcuts when the catalogue documents how each block is computed,
and roughly half that refusal is carried by our wording. This weakens
"the loop avoids shortcuts" and strengthens a different claim --- that
description quality is a design variable of the method, with a measured
effect size --- which is the more useful finding of the two.

**One more thing worth reporting.** Blinding cost nothing in accuracy, and the
two leaking runs scored 0.819 and 0.818, among the highest. In this world a
shortcut block alongside causal ones is not penalised on T3, which matches the
whole catalogue reaching 0.780 at leak 0.25. Leak rate measures what a
procedure *selects*; it should not be presented as a predictor of transfer.
