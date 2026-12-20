"""Readers for the two annotation blocks that need the raw genomes.

(Named `genome_annotations`, not `annotations`: the latter collides with
`from __future__ import annotations` in the package namespace.)

The nine blocks in `catalogue_real` come from the processed Zenodo release.
The four-regime result says they are not enough: under both-unseen cross
fitting nothing clears the 0.0333 base rate, while GenoPHI reaches ROC AUC
0.84 on unseen phages with a feature space that includes defence systems and
genome-wide gene content. The difference between those two statements is what
this module is for.

Only the two blocks the novelty assessment put first are here:

  phage.depolymerase_domain   polysaccharide-degrading domain families, the
                              phage-side mechanism at a level coarser than RBP
                              family and therefore not defined by this panel
  host.defence_systems        anti-phage systems carried by the strain, the
                              post-adsorption half of the outcome

Neither is computed here. Each is *read* from the output of the standard tool,
so the expensive step runs once, outside the loop, and is version-stamped:

    unzip klebsiella_genomes.zip -d data/genomes
    defense-finder run data/genomes/*.fna -o data/annot/defensefinder
    hmmscan --domtblout data/annot/depolymerase.domtbl \\
            pfam_depolymerase.hmm data/annot/phage_orfs.faa

`load_annotations(data_dir)` returns {} when the directory is absent, and
`build_catalogue` then omits both blocks rather than imputing them. A block
that silently becomes a column of zeros is worse than a block that is missing:
the first is a wrong number, the second is a visible gap.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path
from typing import Any

# Domain families counted as capsule-degrading. Kept explicit, and kept here
# rather than in the encoder, because which families belong is a biological
# judgement that a reviewer may want to change without touching code.
DEPOLYMERASE_FAMILIES = (
    "Pectate_lyase", "Pectate_lyase_3", "Pec_lyase_C",
    "Glyco_hydro_28", "Glycos_hydrolase", "Glyco_hydro_2",
    "Tailspike_N", "Phage_T7_tail", "Beta_helix", "Right_handed_beta_helix",
)

# Defence-system families, as DefenseFinder names them. The union across the
# panel is wider than this; these are the ones with enough prevalence in
# Klebsiella to be worth a column of their own, and the rest are pooled.
DEFENCE_FAMILIES = (
    "RM", "CRISPR-Cas", "Abi", "Cas", "Gabija", "Hachiman", "Lamassu",
    "Septu", "Thoeris", "Wadjet", "Zorya", "Dnd", "Retron", "BREX",
)


def _read_defensefinder(path: Path) -> dict[str, list[str]]:
    """{genome id: [system type, ...]} from DefenseFinder's systems TSV."""
    out: dict[str, list[str]] = defaultdict(list)
    for tsv in sorted(path.glob("*systems.tsv")) + sorted(path.glob("*/*systems.tsv")):
        with tsv.open() as fh:
            reader = csv.DictReader(fh, delimiter="\t")
            for row in reader:
                genome = (row.get("sys_id") or row.get("replicon") or tsv.stem).split("_")[0]
                system = row.get("type") or row.get("subtype")
                if system:
                    out[genome].append(system)
    return dict(out)


def _read_domtbl(path: Path) -> dict[str, list[tuple[str, str]]]:
    """{phage id: [(protein id, domain family), ...]} from hmmscan --domtblout.

    The format is whitespace-aligned with a variable-width description field,
    so the columns are taken positionally from the left, which is what the
    HMMER documentation specifies.
    """
    out: dict[str, list[tuple[str, str]]] = defaultdict(list)
    with path.open() as fh:
        for line in fh:
            if line.startswith("#") or not line.strip():
                continue
            f = line.split()
            if len(f) < 23:
                continue
            family, protein, evalue = f[0], f[3], float(f[6])
            if evalue > 1e-5:
                continue
            phage = protein.rsplit("_", 1)[0]
            out[phage].append((protein, family))
    return dict(out)


def load_annotations(data_dir: str | Path) -> dict[str, Any]:
    """Read whatever annotation output is present; return {} if none is.

    The returned dict is merged into the context by `prepare_context`, and the
    two extra blocks appear in the catalogue only if their key is in it. No
    imputation, and no silent all-zero block.
    """
    root = Path(data_dir) / "annot"
    if not root.is_dir():
        return {}

    ann: dict[str, Any] = {}

    df_dir = root / "defensefinder"
    if df_dir.is_dir():
        systems = _read_defensefinder(df_dir)
        if systems:
            ann["defence_systems"] = systems
            ann["defence_vocabulary"] = DEFENCE_FAMILIES

    domtbl = root / "depolymerase.domtbl"
    if domtbl.is_file():
        hits = _read_domtbl(domtbl)
        if hits:
            ann["depolymerase_hits"] = hits
            ann["depolymerase_vocabulary"] = DEPOLYMERASE_FAMILIES

    return ann


def summarise(ann: dict[str, Any]) -> str:
    """One line per block that was found, for the assumption-check report."""
    if not ann:
        return "no genome annotations found; the catalogue stays at nine blocks"
    lines = []
    if "defence_systems" in ann:
        n = len(ann["defence_systems"])
        total = sum(len(v) for v in ann["defence_systems"].values())
        lines.append(f"defence systems: {total} calls over {n} strains")
    if "depolymerase_hits" in ann:
        n = len(ann["depolymerase_hits"])
        total = sum(len(v) for v in ann["depolymerase_hits"].values())
        lines.append(f"depolymerase domains: {total} hits over {n} phages")
    return "; ".join(lines)
