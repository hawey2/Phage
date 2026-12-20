# The real-data arm

`src/phagesim/real/` runs the project's question on the actual *Klebsiella*
panel instead of the simulator.

## Data (not in this repo)

From Zenodo record `10.5281/zenodo.11061100`, into `data/`:

| File | Used for |
| --- | --- |
| `phage_host_interactions.csv` | labels |
| `RBPbase.csv` | phage receptor-binding proteins |
| `Locibase.json` | host K-locus proteins |
| `esm2_embeddings_rbp.csv` | RBP profiles |
| `esm2_embeddings_loci.csv` | K-locus profiles (one pooled vector per host) |
| `all_loci_score_matrix.txt` | host clustering |

About 13 MB. `klebsiella_genomes.zip` (341 MB) is not needed unless the
catalogue is extended past what the processed release supports.

## Running

```bash
pip install -r requirements.txt
PYTHONPATH=src python scripts/check_assumptions.py --data data/ --out results/assumptions.json
PYTHONPATH=src python scripts/run_real.py         --data data/ --out results/real_baselines.json
PYTHONPATH=src python scripts/regime_breakdown.py --data data/ --out results/regimes.json
PYTHONPATH=src python scripts/tune_host_regime.py --data data/ --out results/host_tuning.json
```

Run `check_assumptions.py` first. Twelve checks, each PASS / WARN / FAIL with
the number behind it. Three matter most:

- **A1** the published panel is recovered (200 x 105, 10,006 pairs, 333 positives)
- **A3** row *i* of `all_loci_score_matrix` really is host *i* — this cannot be
  caught downstream; a misaligned matrix produces plausible numbers that are all wrong
- **A9** the hand-picked set collapses out of collection, which is the premise
  the project rests on

`make_fixture.py` generates files shaped exactly like the Zenodo release, with
a planted mechanism, so a failing check can be told apart from a code defect.
Fixture numbers are a smoke test and are never reported.

## Evaluation

Selection happens on validation only. The reported number is **cross-fitted
both-unseen** average precision: five host-cluster folds crossed with five
phage-cluster folds, every assayed pair predicted by a model that saw neither
its host nor its phage.

This replaced a single both-unseen holdout, which on this panel keeps about 4%
of pairs — four positives. The cross-fit scores all 10,006 pairs at 25 fits per
feature set.

The context is refit inside every fold. Affinity tables and the capsule
neighbourhood are built from training positives, so a context fitted once on
the whole panel leaks a held-out cell's own label into its features.

## What the four-regime result does and does not say

Under cross-fitted both-unseen evaluation no feature set here beats the base
rate (AP 0.032-0.050 against 0.0333), while the same features reach AUROC
0.733 with phages seen. The honest statement of that is **catalogue-limited,
not axis-limited**:

> Nine blocks built from the processed release cannot clear the base rate when
> both entities are unseen, and the phage axis is the weaker one in every arm.

It is *not* "the phage axis is unsolved". GenoPHI
(doi:10.1038/s41564-026-02482-5) reports ROC AUC 0.84 on 52 previously unseen
BASEL phages, and 0.58-0.92 for entirely unseen strain-phage pairs, using
accessory genes, defence systems and whole genomes. The gap between their
number and ours is the gap between their feature space and ours, which is the
right-hand column of the table below. Any write-up that states the stronger
claim will meet that paper in review.

What does appear to be unoccupied: no published work compares the
unseen-phage and unseen-host regimes head to head on one panel, with one
estimator and one set of folds. That is the measurement this harness makes,
and it needs a catalogue that clears the floor before it means anything.

See `reports/NOVELTY_ASSESSMENT.md` for the literature check behind this.

## Catalogue scope

Nine blocks built from the processed release only. Two identity blocks
(`host.k_locus_cluster`, `phage.rbp_family`) are kept deliberately: the
measurement that matters is whether a proposer *avoids* them.

Out of scope here, because they need the raw genomes and a bioinformatics
stack: defence systems, depolymerase domain calls, O-antigen typing, accessory
gene presence/absence, MLST.

## Known limitations

- Phage clustering uses centred ESM-2 RBP profiles, not MMseqs2 sequence
  identity. The cluster count is threshold-sensitive (77 at a 1% cut, 44 at 5%,
  23 at 10%). The reported run should pass an MMseqs2 clustering through
  `build_benchmark(panel, phage_groups=...)`.
- Selection currently happens on `val_gen` (phages seen) while reporting is
  both-unseen, and those pairs overlap. Nested selection is not yet implemented.
- Host-regime performance reaches ROC AUC 0.733 against the ~0.82 reported by
  Boeckaerts et al. The residual is the multi-instance representation: the
  released loci table holds one pooled vector per host, so that structure
  cannot be rebuilt from it.

## Interface

```python
score_feature_set(block_ids: list[str]) -> dict
# {"ap", "auroc", "mcc", "hit@5", "fold_scores", "dim", "error"}
```

`evaluate_real.mock_scorer` returns the same shape from a deterministic hash,
so the search loop can be built before the data pipeline is ready.
