# Catalogue expansion — spec for the five blocks that need genomes

**Status:** draft for review (G1 extension). Written 2026-12-14, before the
scope decision is made, because the spec is the same either way: if we expand,
this is what gets built; if we do not, this is what the paper lists as the
bounded scope.

The nine blocks already built come entirely from the preprocessed Zenodo
release. These five need `klebsiella_genomes.zip` (341 MB) and an annotation
stack. The real-data result says where to spend that effort: under both-unseen
cold start nothing clears the 0.0333 base rate, and the **phage** axis is the
weaker one in every arm. So the blocks are ordered by how much phage-side
mechanism they add, not by how easy they are.

Each block needs the three things every catalogue entry needs: a natural-language
description of what mechanism it measures, an encoding, and a policy for
missing data. A fourth is added here after the G5 audit: a **blinded**
description that keeps the object's identity but removes how it was computed and
what role it plays, for the provenance-blinded arm
(`catalogue_card(mode="blinded")`).

---

## Priority 1 — `phage.depolymerase_domain`

Phage-side, and the one block most likely to move the phage axis: it is the
mechanism that the pair term needs on the phage side, at a level coarser than
RBP family and so not defined by this panel.

| | |
| --- | --- |
| Tool | HMMER `hmmscan` against Pfam/CAZy families for pectate lyase, polysaccharide lyase, glycoside hydrolase and tailspike β-helix folds, over PHANOTATE-called ORFs. |
| Encoding | Multi-hot over the retained domain families (expect 15–30 after filtering), plus a count column for how many distinct depolymerase-bearing proteins the phage carries. |
| Dim | ~20–30 |
| Missing | A phage with no hit gets an all-zero vector and count 0, which is a real statement (no depolymerase called), not an absence. Do **not** impute. |
| Description | "Polysaccharide-degrading domain families carried by this phage's structural proteins (pectate lyase, glycoside hydrolase, tailspike β-helix), multi-hot, with the number of depolymerase-bearing proteins." |
| Blinded | "Protein domain families carried by this phage's structural proteins, multi-hot, with a count." |

The count column matters: the audit's claim C5 is that repertoire breadth
predicts host-range breadth, which is documented for *Klebsiella* phages
(1–2 RBPs typical, up to 11 in broad-spectrum phages). Our panel's own
distribution — 274 RBPs over 105 phages, median 2, range 1–8 — is consistent,
so this column is testable on data we already have.

## Priority 2 — `pair.depolymerase_capsule_match`

Not in the "needs genomes" list of the original plan, but it is the real-data
analogue of `pair.capsule_depolymerase_match`, the block the loop proposed
first on the simulator and the one whose absence makes the real catalogue
weaker than the simulated one. It is only buildable once Priority 1 exists.

| | |
| --- | --- |
| Tool | Join the domain call above to the host's Kaptive K-locus type, through a curated domain→K-type table (DepoScope-style predictions where available, literature-curated pairs otherwise). |
| Encoding | One binary column (does any domain of this phage target this host's K-type), plus one continuous column: similarity between this host's K-locus and the nearest K-locus this phage is predicted to target, from `all_loci_score_matrix.txt`. |
| Dim | 2 |
| Missing | Phage with no domain call, or K-type outside the table: binary 0 and similarity = the panel-wide median, with a third indicator column flagging that the row is imputed. Three columns, not two, so the model can separate "no match" from "unknown". |
| Description | "Does a depolymerase domain of this phage target this host's capsule type, and how close is this host's capsule to the nearest type it does target." |
| Blinded | "Agreement between a domain-level property of the phage and the capsule type of the host, with a distance to the nearest agreeing type." |

The continuous column is the one piece of design here that is not in either
benchmark paper. A binary match is nearly always 0 on a panel of unseen phages;
a graded distance to the nearest targeted capsule degrades rather than
vanishing, which is exactly the failure mode the four-mode table showed for
one-hot identity blocks.

## Priority 3 — `host.defence_systems` and `phage.anti_defence_systems`

| | |
| --- | --- |
| Tool | DefenseFinder (and PADLOC as a cross-check on a sample) on host assemblies; DefenseFinder's anti-defence models on phage genomes. |
| Encoding | Presence/absence by system *type* (RM, CRISPR-Cas, Abi, BREX, Gabija, …), ~20 columns host-side, ~10 phage-side. Count by type, not by locus, so a strain with three RM loci is not three times a strain with one. |
| Dim | ~20 (host) + ~10 (phage) |
| Missing | Absence from the DefenseFinder output is a genuine negative call, so all-zero is correct here. |
| Description | "Presence/absence of anti-phage defence systems called by DefenseFinder, by system type." |
| Blinded | "Presence/absence of twenty annotated gene-system types in the host genome." |

Expectation, stated in advance so it cannot be rationalised afterwards:
Gaborieau et al. found defence systems **marginal** relative to adsorption
factors across the *Escherichia* genus, and our simulator run reached the same
conclusion empirically by iteration 6. If these blocks do nothing on the real
panel, that is a replication, not a null result — but it also means they should
not be built before Priority 1 and 2.

## Priority 4 — `host.o_antigen_type`

| | |
| --- | --- |
| Tool | Kaptive, O-locus database (the same run that produces K-locus typing, so the marginal cost is near zero once genomes are downloaded). |
| Encoding | One-hot over O types (O1, O2v1, O2v2, O3, O4, O5, O12, …), ~12 columns. |
| Dim | ~12 |
| Missing | Untypeable loci get an explicit "unknown" level rather than a zero vector. |
| Description | "O-antigen serotype of the lipopolysaccharide, called by Kaptive, one-hot." |
| Blinded | "Lipopolysaccharide locus type of the host, one-hot." |

The G5 audit codes the O-antigen route as `related` rather than `established`
for *Klebsiella*: the capsule dominates to the point of being an absolute
requirement in the characterised cases, and a direct search for *Klebsiella*
phage O-antigen receptors returns almost nothing. So this block is a genuine
test of a transferred hypothesis, and worth building for that reason as much as
for its expected contribution. It is also one-hot host identity, which the
four-mode table shows is harmful under cross-fit — so it should enter as a
pair term (`pair.o_antigen_match`) as soon as phage-side O-binding predictions
exist, not as a host one-hot on its own.

## Priority 5 — `host.lineage_st` (MLST) and `host.accessory_gene_pa`

Build last, and label clearly. MLST is the canonical lineage-identity block:
its purpose in the catalogue is to be *available and refused*, so that leak rate
measures something. The accessory-gene presence/absence matrix (Panaroo or
Roary over the assemblies) is high-dimensional lineage identity by another
name.

| | |
| --- | --- |
| Tool | `mlst` on the 7-gene *K. pneumoniae* scheme; Panaroo for the pangenome. |
| Encoding | One-hot over STs present (~80–120 on this panel); binary matrix over accessory genes at 5–95% frequency (expect a few thousand columns, capped at the 500 most variable). |
| Missing | Novel ST gets its own level; a gene absent from an assembly is 0. |
| Description | "Multilocus sequence type of the strain, one-hot." / "Presence/absence over accessory genes from the pangenome." |
| Blinded | unchanged — both already name only the object and its encoding. |

---

## What this does and does not fix

Expanding the catalogue adds phage-side mechanism, which is where the four-mode
table says the problem is. It does not, on its own, make a both-unseen arm clear
the base rate: with ~131 training positives per fold, each new block also costs
dimension. The order above is designed so the first two blocks are the ones
whose mechanism is pair-shaped, since every result so far — simulator and real
— says per-entity identity columns are what fails under cold start.

Two questions for the RA, both narrowed by the audit:

1. Of the five blocks above, is any one of them obviously missing a determinant
   that someone in the field would name immediately? The ordering assumes
   depolymerase-domain repertoire is the highest-value phage-side annotation.
2. Is `pair.depolymerase_capsule_match` — a feature of the form f(phage, host)
   rather than f(genome) — biologically sound as a modelling choice? Infection
   is compatibility between an RBP and a receptor, so a pair term should be
   licensed; if he confirms it, that is the clearest difference between this
   work and PBIP or DeepPBI-KG, both of which concatenate per-entity vectors.
