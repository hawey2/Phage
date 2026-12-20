"""The search loop and its proposers.

Structure follows LLM-FE (arXiv:2503.14434), which is itself LLM-SR
(arXiv:2404.18400) applied to feature engineering: an island-structured archive
of scored proposals, Boltzmann sampling within an island to build the k-shot
context, and a fixed evaluator that decides everything.

Every proposer below spends the same evaluator budget, so the comparison is
about the quality of proposals, not the number of them.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol

import numpy as np

from .catalogue import ALL_GROUPS, catalogue_card
from .critic import critique, render
from .evaluate import Benchmark, evaluate


@dataclass
class Record:
    iteration: int
    groups: list[str]
    objective_value: float
    critique_text: str
    source: str
    rationale: str = ""


@dataclass
class Archive:
    n_islands: int = 3
    tau: float = 0.08
    islands: list[list[Record]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.islands:
            self.islands = [[] for _ in range(self.n_islands)]

    def add(self, island: int, rec: Record) -> None:
        self.islands[island % self.n_islands].append(rec)

    def best(self) -> Record | None:
        all_recs = [r for isl in self.islands for r in isl]
        return max(all_recs, key=lambda r: r.objective_value) if all_recs else None

    def sample_context(self, island: int, k: int, rng: np.random.Generator) -> list[Record]:
        pool = self.islands[island % self.n_islands]
        if not pool:
            return []
        s = np.array([r.objective_value for r in pool])
        w = np.exp((s - s.max()) / self.tau)
        w = w / w.sum()
        idx = rng.choice(len(pool), size=min(k, len(pool)), replace=False, p=w)
        return [pool[int(i)] for i in sorted(idx, key=lambda i: pool[int(i)].objective_value)]


class Proposer(Protocol):
    name: str

    def propose(self, iteration: int, context: list[Record], n: int) -> list[dict[str, Any]]:
        """Return n proposals, each {"groups": [...], "rationale": str}."""


class RandomProposer:
    """Control: the LLM contributes nothing beyond picking a subset of that size."""

    name = "random"

    def __init__(self, seed: int = 0, size_range: tuple[int, int] = (3, 8),
                 groups: list[str] | None = None) -> None:
        self.rng = np.random.default_rng(seed)
        self.size_range = size_range
        # Which catalogue to draw from; the real panel has nine blocks, not 20.
        self.groups = list(groups) if groups else list(ALL_GROUPS)

    def propose(self, iteration: int, context: list[Record], n: int) -> list[dict[str, Any]]:
        out = []
        for _ in range(n):
            k = int(self.rng.integers(self.size_range[0],
                                      min(self.size_range[1], len(self.groups)) + 1))
            groups = list(self.rng.choice(self.groups, size=k, replace=False))
            out.append({"groups": groups, "rationale": "random subset"})
        return out


class GreedyForwardProposer:
    """Classical automated selection at matched budget: forward selection over
    whole annotation blocks, which is what RFE-style wrappers do (GenoPHI uses
    recursive feature elimination with CatBoost)."""

    name = "greedy_forward"

    def __init__(self, seed: int = 0, groups: list[str] | None = None) -> None:
        self.groups = list(groups) if groups else list(ALL_GROUPS)
        self.selected: list[str] = []
        self.best_value = -1.0
        self.rng = np.random.default_rng(seed)
        self._queue: list[str] = []
        self._refill()

    def _refill(self) -> None:
        """Candidates still to try at the current `selected` state, in a seeded
        random order so the arm does not depend on catalogue ordering."""
        remaining = [g for g in self.groups if g not in self.selected]
        self.rng.shuffle(remaining)
        self._queue = remaining

    def observe(self, groups: list[str], value: float) -> None:
        if value > self.best_value:
            self.best_value = value
            self.selected = list(groups)
            self._refill()  # a step was taken; start a fresh sweep

    def propose(self, iteration: int, context: list[Record], n: int) -> list[dict[str, Any]]:
        if not self._queue:
            self._refill()
        picks, self._queue = self._queue[:n], self._queue[n:]
        return [
            {"groups": sorted(set(self.selected + [g])), "rationale": f"forward step: add {g}"}
            for g in picks
        ]


class TranscriptProposer:
    """Replays proposals an LLM produced against this exact catalogue and these
    exact critic reports.  Used when the run has no API credentials: the
    reasoning is still an LLM's, and the transcript is the audit trail."""

    name = "llm_transcript"

    def __init__(self, path: str | Path, shuffle_feedback: bool = False, one_shot: bool = False):
        self.path = Path(path)
        self.one_shot = one_shot
        self.shuffle_feedback = shuffle_feedback
        self.entries: list[dict[str, Any]] = [
            json.loads(line) for line in self.path.read_text().splitlines() if line.strip()
        ]

    def propose(self, iteration: int, context: list[Record], n: int) -> list[dict[str, Any]]:
        first = min(e["iteration"] for e in self.entries)
        if self.one_shot:
            # Only the opening batch, written before any critic report existed.
            batch = [e for e in self.entries if e["iteration"] == first] if iteration == first else []
        else:
            batch = [e for e in self.entries if e["iteration"] == iteration]
        return [{"groups": e["groups"], "rationale": e.get("rationale", "")} for e in batch[:n]]


class CatalogueProposer:
    """Shared by the live proposers: the prompt, and nothing about transport.

    The prompt carries, in order: the task, the catalogue cards, the scoring
    rule, and the k highest-scoring prior proposals with their critic reports.
    That ordering is OPRO's meta-prompt with LLM-FE's k-shot demonstrations.
    It is plain text with no provider-specific structure, which is why the same
    prompt can be sent to either API and the two runs stay comparable.
    """

    name = "llm"

    def __init__(self, model: str, temperature: float = 0.8,
                 anonymised: bool = False, card_mode: str | None = None,
                 cards: list[dict[str, Any]] | None = None,
                 scoring_note: str | None = None,
                 prompt_override: str | None = None) -> None:
        self.model, self.temperature, self.anonymised = model, temperature, anonymised
        # `cards` overrides the simulator catalogue, so the same proposer runs
        # against the real panel's nine blocks.  The caller builds them (and
        # applies its own full/blinded/anonymised mode) before passing them in.
        self.cards = cards
        # Replaces the sentence stating what the objective holds out, which
        # differs between the simulator and the real panel.
        self.scoring_note = scoring_note
        # "full" | "blinded" | "anonymised"; None keeps the `anonymised` flag's
        # meaning, so existing call sites are unaffected.  "blinded" is the
        # middle ablation: block identities kept, provenance and mechanism
        # hints removed (see catalogue.BLINDED_DESCRIPTIONS).
        self.card_mode = card_mode
        # Sends this text instead of the catalogue prompt, for experiments that
        # use the transport but not the loop -- the recall baseline, which asks
        # the model what it would propose with no catalogue at all.
        self.prompt_override = prompt_override

    def build_prompt(self, context: list[Record], n: int) -> str:
        if self.prompt_override is not None:
            return self.prompt_override
        cards = self.cards if self.cards is not None else catalogue_card(
            self.anonymised, mode=self.card_mode
        )
        scoring = self.scoring_note or (
            "The model is scored by average precision on held-out bacterial LINEAGES, so a\n"
            "block that identifies the lineage rather than the interaction will not help."
        )
        lines = [
            "You are selecting features for a strain-level phage-host interaction model.",
            "Each pair is (bacterial strain genome, phage genome); the label is whether the",
            "phage lyses the strain. You choose which annotation blocks enter the model.",
            "",
            scoring,
            "",
            "Catalogue:",
        ]
        for c in cards:
            lines.append(f"  {c['name']}  [{c['scope']}, {c['dim']} cols]  {c['description']}")
        if context:
            lines += ["", "Previously scored feature sets, worst to best:"]
            for r in context:
                lines += ["", r.critique_text]
        lines += [
            "",
            f"Propose {n} new feature sets. For each, give a one-sentence mechanistic",
            "rationale for every block you include. Return JSON:",
            '[{"groups": ["..."], "rationale": "..."}]',
        ]
        return "\n".join(lines)

    @staticmethod
    def _parse(text: str, n: int) -> list[dict[str, Any]]:
        start, end = text.find("["), text.rfind("]")
        if start < 0 or end < 0:
            raise ValueError(f"no JSON array in the reply: {text[:200]!r}")
        return json.loads(text[start : end + 1])[:n]

    def propose(self, iteration: int, context: list[Record], n: int) -> list[dict[str, Any]]:
        raise NotImplementedError


class AnthropicProposer(CatalogueProposer):
    """Live proposer against api.anthropic.com.  Requires ANTHROPIC_API_KEY."""

    name = "llm_anthropic"

    def __init__(self, model: str = "claude-opus-5-5", **kw: Any) -> None:
        super().__init__(model=model, **kw)

    def propose(self, iteration: int, context: list[Record], n: int) -> list[dict[str, Any]]:
        import os
        import urllib.request

        key = os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            raise RuntimeError("ANTHROPIC_API_KEY not set; use --proposer llm_transcript")
        body = json.dumps(
            {
                "model": self.model,
                "max_tokens": 2000,
                "temperature": self.temperature,
                "messages": [{"role": "user", "content": self.build_prompt(context, n)}],
            }
        ).encode()
        req = urllib.request.Request(
            os.environ.get("ANTHROPIC_BASE_URL", "https://api.anthropic.com").rstrip("/")
            + "/v1/messages",
            data=body,
            headers={
                "content-type": "application/json",
                "anthropic-version": "2023-06-01",
                "x-api-key": key,
            },
        )
        text = json.loads(urllib.request.urlopen(req, timeout=120).read())["content"][0]["text"]
        return self._parse(text, n)


class OpenAIProposer(CatalogueProposer):
    """Live proposer against api.openai.com.  Requires OPENAI_API_KEY.

    Same prompt as the Anthropic arm, so a difference between the two is a
    difference between the models and not between two prompts.  Note what this
    arm can and cannot be: it measures how far the selection depends on which
    model proposes, which is its own result.  It is NOT an error bar on the
    reported 0.792 +/- 0.040, because the transcript behind that figure was
    written by Claude.

    The gpt-5 and later models reject `max_tokens` and some reject
    `temperature`; both are dropped on the retry rather than hard-coded, so one
    model name does not silently become unusable.
    """

    name = "llm_openai"

    def __init__(self, model: str = "gpt-5.5", **kw: Any) -> None:
        super().__init__(model=model, **kw)

    def _request(self, body: dict[str, Any], key: str) -> str:
        import os
        import urllib.request

        req = urllib.request.Request(
            os.environ.get("OPENAI_BASE_URL", "https://api.openai.com").rstrip("/")
            + "/v1/chat/completions",
            data=json.dumps(body).encode(),
            headers={"content-type": "application/json", "Authorization": f"Bearer {key}"},
        )
        reply = json.loads(urllib.request.urlopen(req, timeout=300).read())
        return reply["choices"][0]["message"]["content"]

    def propose(self, iteration: int, context: list[Record], n: int) -> list[dict[str, Any]]:
        import os
        import urllib.error

        key = os.environ.get("OPENAI_API_KEY")
        if not key:
            raise RuntimeError("OPENAI_API_KEY not set; use --proposer llm_transcript")
        messages = [{"role": "user", "content": self.build_prompt(context, n)}]
        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_completion_tokens": 4000,
            "temperature": self.temperature,
        }
        for _ in range(3):
            try:
                return self._parse(self._request(body, key), n)
            except urllib.error.HTTPError as exc:
                if exc.code != 400:
                    raise
                detail = exc.read().decode()
                dropped = False
                for param in ("temperature", "max_completion_tokens"):
                    if f"'{param}'" in detail and param in body:
                        body.pop(param)
                        dropped = True
                        break
                if not dropped:
                    raise RuntimeError(f"OpenAI rejected the request: {detail[:300]}") from exc
        raise RuntimeError("OpenAI kept rejecting the request after dropping parameters")


def run_search(
    bench: Benchmark | None,
    proposer: Proposer,
    budget: int = 30,
    batch: int = 3,
    objective: str = "val_gen",
    seed_groups: list[str] | None = None,
    n_islands: int = 3,
    k_shot: int = 2,
    rng_seed: int = 0,
    on_record: Callable[[Record], None] | None = None,
    score_fn: Callable[[list[str]], dict[str, Any]] | None = None,
    critique_fn: Callable[[dict[str, Any]], str] | None = None,
    valid_groups: list[str] | None = None,
) -> dict[str, Any]:
    """Spend `budget` evaluator calls.  Test tiers are never touched here.

    By default the loop scores against the simulator benchmark.  Passing
    `score_fn`, `critique_fn` and `valid_groups` swaps in another evaluator --
    the real Klebsiella panel, or a deterministic mock -- without changing the
    archive, the budget accounting or the proposers.  `score_fn` returns a
    result dict carrying at least "groups" and "objective_value"; `critique_fn`
    turns that into the text the proposer sees.
    """
    rng = np.random.default_rng(rng_seed)
    if score_fn is None and bench is None:
        raise ValueError("run_search needs either a benchmark or a score_fn")
    known = list(valid_groups) if valid_groups else list(ALL_GROUPS)

    def _score(groups: list[str]) -> dict[str, Any]:
        if score_fn is not None:
            return score_fn(groups)
        return evaluate(bench, groups, objective=objective)

    def _critique(res: dict[str, Any]) -> str:
        if critique_fn is not None:
            return critique_fn(res)
        return render(critique(bench, res, objective))
    archive = Archive(n_islands=n_islands)
    trajectory: list[Record] = []
    spent = 0

    seed_groups = seed_groups or ["host.k_locus_type", "phage.rbp_family"]
    res = _score(seed_groups)
    rec = Record(0, res["groups"], res["objective_value"], _critique(res), "seed")
    spent += 1
    for i in range(n_islands):
        archive.add(i, rec)
    trajectory.append(rec)
    if on_record:
        on_record(rec)

    iteration = 0
    while spent < budget:
        iteration += 1
        island = iteration % n_islands
        context = archive.sample_context(island, k_shot, rng)
        try:
            proposals = proposer.propose(iteration, context, min(batch, budget - spent))
        except Exception as exc:  # a proposer failure ends the run, loudly
            return {"error": f"{type(exc).__name__}: {exc}", "trajectory": trajectory, "spent": spent}
        if not proposals:
            break
        for p in proposals:
            if spent >= budget:
                break
            groups = sorted({g for g in p["groups"] if g in known})
            if not groups:
                continue
            res = _score(groups)
            spent += 1
            rec = Record(
                iteration,
                res["groups"],
                res["objective_value"],
                _critique(res),
                proposer.name,
                p.get("rationale", ""),
            )
            archive.add(island, rec)
            trajectory.append(rec)
            if hasattr(proposer, "observe"):
                proposer.observe(groups, res["objective_value"])  # type: ignore[attr-defined]
            if on_record:
                on_record(rec)
        if iteration > budget * 2:
            break

    best = archive.best()
    return {
        "proposer": proposer.name,
        "objective": objective,
        "budget": budget,
        "spent": spent,
        "best_groups": best.groups if best else [],
        "best_objective": best.objective_value if best else float("nan"),
        "trajectory": [
            {
                "iteration": r.iteration,
                "groups": r.groups,
                "objective_value": r.objective_value,
                "source": r.source,
                "rationale": r.rationale,
            }
            for r in trajectory
        ],
    }
