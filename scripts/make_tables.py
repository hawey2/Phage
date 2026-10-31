"""Render the result tables used in reports/EXP1.md straight from the results
JSON, so the report cannot drift from the run that produced it."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
d = json.loads((ROOT / "results" / "experiment1.json").read_text())
arms = d["primary"]["arms"]
rep = d["replication"]

ORDER = [
    "expert_phagehostlearn",
    "expert_gaborieau",
    "per_entity_all",
    "all_groups",
    "single_best_oracle_hint",
    "greedy_forward_val_gen",
    "greedy_forward_val_in",
    "random_search_val_gen",
    "random_search_val_in",
    "anonymised_control",
    "llm_one_shot",
    "llm_loop_selected_by_val_in",
    "llm_loop_val_gen",
]

print("### Main result\n")
print("| Arm | Blocks | Cols | val_in | val_gen | T1 | T2 | **T3** | T3 over 4 more worlds | Gap |")
print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |")
for k in ORDER:
    a = arms.get(k)
    if not a or "groups" not in a:
        continue
    r = rep["t3_aupr"][k]
    print(
        f"| `{k}` | {a['n_groups']} | {a['dim']} | {a['val_in_aupr']:.3f} | {a['val_gen_aupr']:.3f} | "
        f"{a['t1_unseen_strain']['aupr']:.3f} | {a['t2_unseen_phage']['aupr']:.3f} | "
        f"**{a['t3_unseen_collection']['aupr']:.3f}** | {r['mean']:.3f} ± {r['sd']:.3f} | "
        f"{a['generalisation_gap']:+.3f} |"
    )

print("\n### Mechanism recovery and ranking quality\n")
print("| Arm | Mechanism precision | Mechanism recall | Leak rate | T3 MCC | T3 hit@5 |")
print("| --- | ---: | ---: | ---: | ---: | ---: |")
for k in ORDER:
    a = arms.get(k)
    if not a or "groups" not in a:
        continue
    r, t3 = a["recovery"], a["t3_unseen_collection"]
    print(
        f"| `{k}` | {r['mechanism_precision']:.2f} | {r['mechanism_recall']:.2f} | "
        f"{r['leak_rate']:.2f} | {t3['mcc']:.3f} | {t3['hit@5']:.3f} |"
    )

print("\n### Selected feature sets\n")
for k in ORDER:
    a = arms.get(k)
    if not a or "groups" not in a:
        continue
    print(f"- `{k}` — " + ", ".join(f"`{g}`" for g in a["groups"]))

llm = arms["llm_loop_val_gen"]
print("\n### LLM search trajectory (best objective value so far)\n")
best = -1.0
print("| Call | Iteration | val_gen AUPR | Best so far | Blocks |")
print("| ---: | ---: | ---: | ---: | ---: |")
for i, t in enumerate(llm["trajectory"]):
    best = max(best, t["objective_value"])
    print(f"| {i + 1} | {t['iteration']} | {t['objective_value']:.4f} | {best:.4f} | {len(t['groups'])} |")
