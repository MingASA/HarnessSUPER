"""Evaluation of working policy changes. No policy can override these guards."""

from __future__ import annotations

from random import Random
from statistics import mean, median

from .meta import effect
from .working import best, subseed


def run_pair(step, history, old, new, plan, seed):
    """Run old, new and optionally first-action transfer with matched seed streams.

    First action of new is shared physically with transfer. Worker decisions are
    pure functions of policy, accepted task observations and a per-step seed.
    No trial can look up outcomes from a different fork.
    """
    histories = {"old": history.copy(), "new": history.copy()}
    if plan["bridge"]:
        histories["transfer"] = history.copy()
    base = best(history)["us"]
    curves = {k: [] for k in histories}
    errors = dict.fromkeys(histories, 0)
    order = []
    for t in range(plan["horizon"]):
        arms = list(histories)
        if not t and "transfer" in arms:
            arms.remove("transfer")
        Random(subseed(seed, "order", t)).shuffle(arms)
        order.append(arms)
        for arm in arms:
            h = step(histories[arm], new if arm == "new" else old, subseed(seed, t), arm, t)
            histories[arm].append(h)
        if not t and "transfer" in histories:
            histories["transfer"].append(histories["new"][-1])
        for arm, path in histories.items():
            curves[arm].append(best(path)["us"])
            errors[arm] += int(not path[-1]["valid"])
    scores = {k: effect(base, v, plan["metric"]) for k, v in curves.items()}
    data = dict(
        seed=seed,
        order=order,
        curves=curves,
        invalid=errors,
        paths={k: [h["config"] for h in v[len(history) :]] for k, v in histories.items()},
        scores=scores,
        total=scores["new"] - scores["old"],
        ids={k: [h["event"] for h in v[len(history) :]] for k, v in histories.items()},
    )
    if "transfer" in scores:
        data.update(
            first=scores["transfer"] - scores["old"], residual=scores["new"] - scores["transfer"]
        )
    return data, histories


def decide(rows, plan):
    """A conservative deployment heuristic, deliberately not a significance test."""

    def passes(arm, comparator):
        if all(r["paths"][arm] == r["paths"][comparator] for r in rows):
            return False
        gaps = [r["scores"][arm] - r["scores"][comparator] for r in rows]
        endpoint = [r["curves"][comparator][-1] / r["curves"][arm][-1] for r in rows]
        return (
            mean(gaps) > plan["margin"]
            and median(gaps) > plan["margin"]
            and sum(g > 0 for g in gaps) > len(gaps) / 2
            and min(endpoint) >= 1 / (1 + plan["margin"])
            and not any(r["invalid"][arm] for r in rows)
        )

    if passes("new", "old") and (not plan["bridge"] or passes("new", "transfer")):
        return "new"
    if plan["bridge"] and passes("transfer", "old"):
        return "transfer"
    return "old"
