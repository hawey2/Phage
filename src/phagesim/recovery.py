"""Mechanism-recovery metrics.

On real data you can only measure predictive performance.  Here the causal
feature set is planted, so a procedure can also be scored on whether it found
the mechanism and whether it took the shortcut.

leak_rate is the one that matters for the cross-collection claim: the leaky
blocks are strongly predictive within a collection and carry no signal outside
it, which is the simulator's version of a clade signature.
"""

from __future__ import annotations

from typing import Any


def recovery_scores(selected: list[str], truth: dict[str, Any]) -> dict[str, float]:
    sel = set(selected)
    causal = set(truth["causal_groups"])
    partly = set(truth["partly_causal_groups"])
    leaky = set(truth["leaky_groups"])
    n = max(len(sel), 1)
    return {
        "mechanism_precision": round(len(sel & causal) / n, 3),
        "mechanism_recall": round(len(sel & causal) / max(len(causal), 1), 3),
        "useful_precision": round(len(sel & (causal | partly)) / n, 3),
        "leak_rate": round(len(sel & leaky) / n, 3),
        "n_leaky_selected": len(sel & leaky),
        "n_selected": len(sel),
    }
