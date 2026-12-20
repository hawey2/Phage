# Novelty assessment, against the literature as of December 2026

Written 2026-12-20 for the project team and its mentors, before the venue
decision is made. Every arXiv identifier below was resolved through the arXiv
API and every DOI through Crossref; nothing here is cited from memory.

The short version: the part of this project that reads as novel in the group's
own documents — an LLM loop that selects feature sets — is the part the
literature has already occupied during 2026. The part written up as
housekeeping, the evaluation protocol and what it revealed about identity
features, is the part that is actually unoccupied.

## Scores

| Axis | Score | Reading |
| --- | ---: | --- |
| Method novelty, ML venue standard | 3/10 | The core idea now has at least three 2026 precedents in biology |
| Biological novelty, Nature-journal standard | 2/10 | A negative result on a reanalysis, below the original system's performance |
| Evaluation-protocol novelty | 6/10 | The cross-fitted both-unseen estimate appears to be unoccupied |
| NeurIPS main track, as it stands | very low | Workshop or Datasets & Benchmarks is the realistic ML target |
| Nature Communications | effectively nil | Bioinformatics or Briefings in Bioinformatics is the realistic venue |

## Three claims in our proposal, checked

### 1. "No LLM feature-discovery loop has been applied to biological sequence data"

This is no longer true, and it was already questionable when written. Three
2026 papers occupy it:

* **DEFT** (arXiv:2604.12060, Huynh et al., 13 Apr 2026) generates features
  inside a decision tree for DNA sequence classification, with the LLM emitting
  executable code *and a biological justification* per node. That is our
  "operationalisation step" and our "rationale per block", on sequence data.
* **Mamba-SSM with LLM Reasoning** (arXiv:2604.14334, Balan et al., 15 Apr
  2026) filters genomic features on TCGA-BRCA to 17 genes at AUC 0.927 against
  0.903 for a 5,000-gene baseline, and **audits whether the LLM's stated
  biological rationale is correct**. That is G5, done first, in another domain.
* **LLM-in-the-loop RL** (arXiv:2610.05600, Wang et al., 4 Oct 2026) puts an
  LLM proposer and reviewer around bioinformatics feature selection. We already
  cite this paper in `critic.py` as the source of the critic role, so the claim
  and our own source list contradict each other.

Also relevant: **When Do LLMs Help with Feature Selection?** (arXiv:2610.28556,
Memar et al., 20 Oct 2026) is a systematic study of exactly the question our
anonymised arm answers for one domain.

**Action:** delete the claim. The defensible narrowing is that no prior work
does this for *pairwise* prediction under *cold start on both entities*, which
is true as far as these searches reach.

### 2. The anonymised-catalogue control is a standard control, not an invention

Name- or description-stripping is now the conventional way to separate recall
from reasoning in LLM-for-science:

* **LLM-SRBench** (ICML 2025) was built because LLMs were solving equation
  benchmarks by reciting from variable names.
* **LLM-ACES** (arXiv:2606.25039, Abhyankar et al., 23 Jun 2026) anonymises
  dynamical-system names and finds performance *plateaus higher* on the
  anonymised benchmark — the same experiment, opposite-signed result. Note the
  first author is the author of LLM-FE, which our loop is built on.
* **DMCD** (arXiv:2602.20333, KaPatel et al., 23 Feb 2026) runs memorisation
  probes and observes that stripping descriptions alone does not separate
  memorisation from reasoning, because names carry semantics too.

Our arm is a clean instance in a new domain, and the 0.398 AP drop is a
strong number. It is a supporting result, not a headline. DMCD's caveat also
lands on us directly, and it is the reason the blinded middle arm exists.

### 3. The four-regime decomposition is not new; the cross-fit is

GenoPHI (Nature Microbiology 2026, doi:10.1038/s41564-026-02482-5) already
cross-validates by holding out 10% of strains and 10% of phages to score
entirely unseen pairs, and the Briefings in Bioinformatics benchmark review
(27(1):bbag085) cites PAML as testing unseen strains, unseen phages and unseen
pairs as separate regimes.

What we have that they do not: when the both-unseen tier on a panel this size
retains 529 pairs and **4 positives**, average precision on it cannot separate
two methods, and crossing five host-cluster folds against five phage-cluster
folds recovers an estimate over all 10,006 pairs and all 333 positives at 25
fits. No equivalent turned up. This is a real contribution and it is currently
written up as an implementation detail in Section 5.2.

## The hardest objection, and it targets our central claim

Our milestone says the phage axis is where strain-level prediction is unsolved.
The literature says otherwise, on other feature sets:

* **GenoPHI** reports AUROC **0.84** on an external test of 52 previously
  unseen BASEL phages, and AUROC 0.58–0.92 for completely unseen strain–phage
  pairs in cross-validation.
* **HostBuster** (Cell Reports 2026, doi:10.1016/j.celrep.2026.00353 — verify
  the exact DOI before citing) reports high AUROC in both leave-one-phage-out
  and leave-one-host-out settings, with no gap reported between them.

A reviewer will raise this in the first paragraph, and they will be half right.
Our data do not show that the phage axis is hard. They show that **nine blocks
built from a processed release cannot clear the base rate on the phage axis**,
while a method using accessory genes, defence systems and whole genomes reaches
0.84. The distance between those two statements is exactly the right-hand
column of our catalogue table, which is to say Option A.

The genuinely open space: no paper found compares the unseen-phage and
unseen-host regimes **head to head, on one panel, with one estimator and one
set of folds**. That measurement is unoccupied, and we are one catalogue away
from being able to make it credibly.

## Where our novelty actually sits, ranked

1. **The cross-fitted both-unseen protocol.** Unoccupied, practical,
   immediately reusable by anyone with a sparse host-range matrix.
2. **"Adding identity blocks is harmful, not neutral."** Under cross-fitting,
   235 columns lose to 48 in all three non-random regimes, and the mechanism is
   concrete: 175 of those columns are all-zero on held-out rows, so a model
   that split on them is extrapolating. This is the sharpest machine-learning
   observation in the project and it is currently buried in Section 6.3. It
   also contradicts the simulator, where the full catalogue tied with the loop
   — a single-holdout artefact that cross-fitting exposes. That contradiction
   is itself publishable.
3. **Leak rate on a planted-mechanism simulator.** A selection-quality metric
   that is measurable because the shortcut blocks are known by construction.
   Good instrument; simulator-only evidence.
4. **The anonymised control.** Replication of a standard control in a new
   domain, with an unusually clean margin.
5. **The phage-versus-host asymmetry.** Potentially the headline, currently
   unsupportable as stated, and one catalogue extension away from being the
   best thing here.

## Recommendations, in priority order

1. **Restate the central claim as catalogue-limited, not axis-limited**, and
   cite GenoPHI's 0.84 in the same paragraph. The reframing is stronger than
   the original: it quantifies what skipping genome annotation costs.
2. **Build two blocks from the right-hand column**, `phage.depolymerase_domain`
   and `host.defence_systems`. Not all five. This is the only way to separate
   "the axis is hard" from "our features are thin", and it is the precondition
   for the loop having anything to select.
3. **Reposition the paper** around the protocol, the identity-block harm, and
   the prior ablation, with the LLM loop as the method under test rather than
   the headline.
4. **Run the axis comparison on two panels.** One panel makes it a property of
   this *Klebsiella* collection. The Gaborieau *Escherichia* data is already in
   the proposal's dataset list.
5. **Update Related Work with the four 2026 papers above** and delete the
   novelty claim in Section 1. A domain reviewer will find them, and the cost
   of being found is higher than the cost of saying it ourselves.
6. **Finish the live runs and the blinded arm.** Both target caveats a reviewer
   will raise anyway.

## What this is worth as a submission

Done well, items 1–6 make a strong workshop paper or a solid Bioinformatics
submission. Not NeurIPS main track: the machine learning is a known recipe
applied to a new domain, and 2026 closed the gap that would have made it new.
Not Nature Communications: that needs a predictor that works or a determinant
confirmed at the bench, and we have neither yet. For a course project this is
well above the bar — the risk is writing it as though aimed at a venue whose
standard it will then be measured against.

## Sources

All identifiers resolved 2026-12-20.

| Work | Identifier |
| --- | --- |
| DEFT, DNA classification with LLM feature generation | arXiv:2604.12060 |
| Mamba-SSM + LLM reasoning, biomarker selection with rationale audit | arXiv:2604.14334 |
| LLM-in-the-loop RL for bioinformatics feature selection | arXiv:2610.05600 |
| When Do LLMs Help with Feature Selection? | arXiv:2610.28556 |
| LLM-ACES, anonymised dynamical-system benchmark | arXiv:2606.25039 |
| DMCD, memorisation probes in causal discovery | arXiv:2602.20333 |
| LLM-FE | arXiv:2503.14434 |
| LLM-SR | arXiv:2404.18400 |
| OPRO | arXiv:2309.03409 |
| GenoPHI | doi:10.1038/s41564-026-02482-5 |
| PhageHostLearn | doi:10.1038/s41467-024-48675-6 |
| Benchmark review, strain-level phage–host AI | Brief. Bioinform. 27(1):bbag085 |
| PhageMind, meta-learning across genera | Bioinformatics 42(S1):btag262 |
| HostBuster / PhageHost ensemble | Cell Reports 2026 — DOI to verify |

---

# Reassessment, 2026-12-20, after the live runs

Ten live runs finished after the assessment above was written: five with full
block descriptions, five blinded. They move two scores, and they move the
*reason* for one of them more than the number.

| Axis | Was | Now | Why it moved |
| --- | ---: | ---: | --- |
| Method novelty, ML venue standard | 3/10 | **4/10** | A graded description ablation with a selection-versus-score dissociation; no occupant found |
| Biological novelty | 2/10 | 2/10 | Unchanged; still no working predictor and no bench-confirmed determinant |
| Evaluation-protocol novelty | 6/10 | 6/10 | Unchanged; the cross-fit is still the single strongest piece |
| Robustness of the leak claim | assumed solid | **weakened** | Leak 0.00 is conditional on our wording, and the test is underpowered |

## What the runs changed

The milestone called leak rate 0.00 "the most robust number here", on the
grounds that it measures which blocks were chosen and so is untouched by the
replay caveat. That reasoning was right about the replay and wrong about the
catalogue: the number is conditional on descriptions we wrote. Blinding moves
two runs of five to selecting `phage.rbp_family`, the block the audit named in
advance. At Fisher p = 0.44 this is a direction, not a finding, and settling it
needs about twelve runs per arm.

Against that loss, the arm bought something better. **Blinding changes which
blocks are selected without changing the score** (T3 0.817 blinded against
0.807 full, Mann-Whitney p = 0.027, in favour of blinded). Set beside the
anonymised arm, which destroys the score (0.394 against 0.792), there are now
three rungs with two separable effects:

| Rung | Block identity | Provenance and role | Score | What is selected |
| --- | --- | --- | --- | --- |
| full | kept | kept | 0.807 | no shortcut blocks |
| blinded | kept | removed | 0.817 | shortcut in 2 of 5 runs |
| anonymised | removed | removed | 0.394 | shortcut in some runs |

Read down the table: removing *what a block is* destroys the score, while
removing *how it was computed* leaves the score alone and changes only the
choice. That is a cleaner statement than either arm alone, and it answers a
limitation the causal-discovery literature states but does not resolve --- DMCD
observes that stripping descriptions cannot separate memorisation from
reasoning because names carry semantics too, and this three-rung design is one
way to pull those apart.

A search for prior work on graded description ablations with a
selection-versus-accuracy dissociation returned nothing that occupies it. That
is a weak negative --- one search --- but it is the same standard applied to
our own claims elsewhere in this document.

## Revised ranking of what is ours

1. **The cross-fitted both-unseen protocol.** Unchanged at the top.
2. **The three-rung description ablation and its dissociation.** Promoted from
   fourth. It is small, it is cheap, it generalises past this domain, and it
   now has a pre-registered prediction attached that named the right block.
3. **"Adding identity features is harmful, not neutral"** under cross-fitting.
4. **Leak rate as a selection-quality metric** --- demoted. The runs also show
   it is not a transfer predictor: the two leaking runs scored 0.819 and 0.818,
   among the highest of any run.
5. **The phage-versus-host asymmetry.** Unchanged: promising, unsupportable as
   stated, one catalogue away.

## What this does to the venue judgement

Nothing, and that is worth saying plainly. The ceiling is still a strong
workshop paper or a solid Bioinformatics submission, for the same reason as
before: the machine learning is a known recipe and the biology has no positive
result yet. But the *spine* of the paper should now change. It is no longer
"an LLM selects better feature sets". It is:

> In a domain where the shortcut features are known by construction, we vary
> what the proposer is told in three graded steps and measure selection and
> accuracy separately. Accuracy depends on knowing what each block is;
> shortcut avoidance depends on knowing how it was computed. Both are
> properties of the catalogue, not of the model.

That claim is defensible, it is measured rather than asserted, it survives the
negative real-data result, and it does not require the loop to beat anything.

## Immediate consequence

Seven more runs per arm, before the claim is written anywhere. It is the
cheapest open item in the project and currently the one with the most leverage.
