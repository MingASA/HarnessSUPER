"""The editable research layer. No fields can alter evaluation, grants or accounting."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import asdict, dataclass
from functools import cached_property

from .policy_code import compile_score
from .working import digest

_BASE = """def score(f, x):
    return 0.7 * f["support"] + 0.3 * f["sample"] - f["complexity"]
"""
_FEATURES = {
    "support",
    "sample",
    "complexity",
    "failures",
    "stall",
    "noise",
    "budget_fraction",
    "uncertainty",
    "is_point",
    "is_knowledge",
}


@dataclass(frozen=True)
class ResearchPolicy:
    """A versioned research protocol distinct from a working policy and its observations."""

    schema: int = 1
    panel: str = "council"
    stall: int = 2
    coverage: bool = True
    cooldown: int = 2
    price_weight: float = 0.24
    horizon_limit: int = 3
    rank: str = _BASE

    def __post_init__(self):
        for key, lo, hi in (
            ("schema", 1, 1),
            ("stall", 2, 12),
            ("cooldown", 1, 12),
            ("horizon_limit", 2, 3),
        ):
            value = getattr(self, key)
            if type(value) is not int or not lo <= value <= hi:
                raise ValueError(f"invalid research {key}")
        if self.panel not in ("solo", "council", "auto") or type(self.coverage) is not bool:
            raise ValueError("invalid research organization or trigger")
        if type(self.price_weight) not in (float, int) or not 0 <= self.price_weight <= 1:
            raise ValueError("invalid price weight")
        # Hard bounds and totality checks are shared with the working language.
        self.scorer

    @cached_property
    def scorer(self):
        return compile_score(self.rank, _FEATURES, {})

    @property
    def version(self):
        return digest(asdict(self))

    @classmethod
    def load(cls, payload, fallback="council"):
        if payload is None:
            return cls(panel=fallback)
        if not isinstance(payload, dict) or "schema" not in payload:
            raise ValueError("a research policy needs an explicit schema")
        try:
            return cls(**payload)
        except TypeError as exc:
            raise ValueError("unsupported research policy field") from exc

    def should_review(self, request):
        # Invalid results and explicit worker requests cannot be suppressed by the stall rule.
        issue = request["problem"]
        if issue == "plateau":
            return request["stall"] >= self.stall
        if issue == "coverage":
            return self.coverage
        return issue in ("invalid", "worker")

    def utility(self, a, b, sample, patch, request, action, nodes, fraction):
        features = dict(
            support=a / (a + b),
            sample=sample,
            complexity=0.012 * (nodes - 1),
            failures=b / (a + b),
            stall=request["stall"],
            noise=request["noise"],
            budget_fraction=fraction,
            uncertainty=1 / math.sqrt(a + b),
            is_point=int(patch["mode"] == "point"),
            is_knowledge=int(action == "knowledge"),
        )
        return self.scorer(features, {}), features


def boundary_edit(parent, decisions, blocked):
    """Invert a real screening decision by changing one cost coefficient.

    Holding the observed bids fixed is a proposal generator. The counterfactual
    reward still has to be measured with fresh task calls.
    """
    candidates = []
    for review in decisions:
        f = review["fraction"]
        if not 0 < f <= 1:
            continue
        gap = review["bid"] - review["keep"]
        if (gap > 0) != (review["decision"] == "challenge"):
            continue
        boundary = parent.price_weight + gap / f
        # Target a one percentage point change in price weight beyond the crossing.
        weight = round(min(1.0, max(0.0, boundary + (0.01 if gap > 0 else -0.01))), 6)
        new_keep = review["keep"] + (weight - parent.price_weight) * f
        if (review["bid"] > new_keep) == (gap > 0):
            continue
        payload = dict(asdict(parent), price_weight=weight)
        if digest(payload) in blocked:
            continue
        audit = dict(review, threshold=boundary, predicted_keep=new_keep, weight=weight)
        candidates.append((abs(weight - parent.price_weight), payload, audit))
    return min(candidates, key=lambda entry: entry[0], default=None)


def invent(parent: ResearchPolicy, records: list[dict], *, decisions=(), failures=()):
    """Generate a small, auditable population from prior research outcomes.

    The first challenger revises *when* to intervene. The second synthesizes a
    competing ranking rule and changes the allocation of research effort.
    """
    data = asdict(parent)
    outcomes = Counter(r["result"] for r in records if r["result"] != "censored")
    n = sum(outcomes.values())
    missed = outcomes["reject"] + outcomes["rollback"]
    caution = (missed + 1) / (n + 2)
    gap = outcomes["graft"] / (n + 1)
    vetoes = Counter(ref for attempt in failures for ref in attempt["failed_against"])
    # The caller resets failed gates whenever a new version is adopted.
    pressure = vetoes["fixed"] / (2 + len(failures))
    caution += (1 - caution) * pressure
    wait = dict(
        data,
        stall=min(12, max(2, round(2 + 5 * caution))),
        coverage=caution < 0.5,
        cooldown=max(1, round(1 + 5 * caution)),
        price_weight=round(0.15 + 0.7 * caution, 4),
    )
    if wait == data:
        wait["coverage"] = not parent.coverage
    reason = {
        "outcomes": dict(outcomes),
        "failed_gates": dict(vetoes),
        "hypothesis": "Adjust the review interval and price of intervention to match past outcomes.",
    }
    pivot = boundary_edit(parent, decisions, {a["version"] for a in failures})
    if pivot:
        _, wait, audit = pivot
        reason.update(
            hypothesis="Test a single change in intervention cost that reverses a recorded decision.",
            replay=audit,
        )
    yield "timing", ResearchPolicy.load(wait), reason
    # Use a bounded program, so that the successor can be edited and audited independently.
    strength = round(0.12 + 0.40 * caution, 4)
    preference = round(0.04 + 0.16 * gap + 0.08 * vetoes["incumbent"] / (2 + len(failures)), 4)
    code = f"""def score(f, x):
    scarcity = f["budget_fraction"] * {strength}
    evidence = 0.85 * f["support"] + 0.15 * f["sample"]
    if f["noise"] > 0.04:
        evidence = evidence - 0.1 * f["uncertainty"]
    return evidence - f["complexity"] - scarcity * f["failures"] + {preference} * f["is_point"]
"""
    allocate = dict(
        data,
        panel="auto" if parent.panel != "auto" else "council",
        rank=code,
        horizon_limit=2 if caution >= 0.5 else 3,
    )
    yield (
        "allocation",
        ResearchPolicy.load(allocate),
        {
            "outcomes": dict(outcomes),
            "failed_gates": dict(vetoes),
            "hypothesis": "Rank cheaper, more localized proposals higher when evidence or budget is scarce.",
        },
    )
