"""Sanity checks on the simulator, run before any search.

Prints the properties the simulator is supposed to have, so that a reader can
see whether it reproduces the phenomenon under study rather than assuming it.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from phagesim.evaluate import build_benchmark, evaluate  # noqa: E402
from phagesim.simulate import make_world  # noqa: E402

world = make_world()
bench = build_benchmark(world)

report = {
    "collections": {
        name: {
            "hosts": c.n_hosts,
            "phages": c.n_phages,
            "pairs": c.n_hosts * c.n_phages,
            "positive_rate": round(c.positive_rate, 4),
            "distinct_k_types": len({h["k_type"] for h in c.hosts}),
            "distinct_rbp_families": len({p["rbp_family"] for p in c.phages}),
        }
        for name, c in world.items()
    },
    "rbp_family_overlap_between_collections": len(
        {p["rbp_family"] for p in world["A"].phages} & {p["rbp_family"] for p in world["B"].phages}
    ),
    "splits": bench.meta["sizes"],
}

# The phenomenon the whole project is about: a leaky feature set that looks
# excellent in-collection and collapses on another collection.
leaky = evaluate(bench, ["host.lineage_st", "phage.rbp_family"], include_test=True)
mech = evaluate(
    bench,
    ["pair.capsule_depolymerase_match", "pair.defence_escape"],
    include_test=True,
)
report["collapse_check"] = {
    "leaky_set": {
        "groups": leaky["groups"],
        "val_in_aupr": leaky["scores"]["val_in"]["aupr"],
        "test_t3_aupr": leaky["scores"]["test_t3_unseen_collection"]["aupr"],
        "gap": leaky["generalisation_gap"],
    },
    "mechanistic_set": {
        "groups": mech["groups"],
        "val_in_aupr": mech["scores"]["val_in"]["aupr"],
        "test_t3_aupr": mech["scores"]["test_t3_unseen_collection"]["aupr"],
        "gap": mech["generalisation_gap"],
    },
}

print(json.dumps(report, indent=2))
out = Path(__file__).resolve().parents[1] / "results" / "world_check.json"
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps(report, indent=2))
