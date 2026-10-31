"""Score one or more feature sets on the selection objective and print the
critic report.  This is the view the proposer gets: no test-tier scores, no
ground truth.

    python scripts/critique.py --objective val_gen host.k_locus_type,phage.rbp_family
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from phagesim.critic import critique, render  # noqa: E402
from phagesim.evaluate import build_benchmark, evaluate  # noqa: E402
from phagesim.simulate import make_world  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("sets", nargs="+", help="comma-separated group names, one argument per set")
ap.add_argument("--objective", default="val_gen", choices=["val_gen", "val_in"])
args = ap.parse_args()

bench = build_benchmark(make_world())
for spec in args.sets:
    groups = [g.strip() for g in spec.split(",") if g.strip()]
    res = evaluate(bench, groups, objective=args.objective)
    print(render(critique(bench, res, args.objective)))
    print("-" * 88)
