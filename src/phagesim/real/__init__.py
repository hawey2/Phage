"""Real-data arm: the Klebsiella panel behind PhageHostLearn.

The simulator package answers whether an LLM-guided search *can* recover a
transferable mechanism when the causal feature set is known.  This package
asks the same question where it cannot be known, on the 200 x 105 spot-test
panel from Boeckaerts et al. 2024 (Nat Commun 15:4355).

Everything here loads the *processed* release on Zenodo
(10.5281/zenodo.11061100): RBPbase.csv, Locibase.json, the two ESM-2 embedding
tables, all_loci_score_matrix.txt and phage_host_interactions.csv.  No gene
calling, no Kaptive, no bio_embeddings, no three-hour ESM-2 pass.  The cost of
that shortcut is stated in `catalogue_real`: the block catalogue is limited to
what those files support.
"""

from __future__ import annotations

__all__ = ["loaders", "splits", "catalogue_real", "evaluate_real", "baselines",
           "critic_real", "genome_annotations"]
