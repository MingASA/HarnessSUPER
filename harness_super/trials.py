"""Evaluation of working policy changes. No policy can override these guards."""

from __future__ import annotations

from random import Random
from statistics import mean, median

from .meta import effect
from .working import best, subseed


def _cross(plan):
    enabled = plan.get("cross") is True
    if enabled and not plan.get("bridge"):
        raise ValueError("cross requires a first-action bridge")
    return enabled


def run_pair(step, history, old, new, plan, seed):
    """Run old and new with optional transfer and reverse first-action controls.

    Transfer shares new's first observation, reverse shares old's. Thereafter
    each branch sees only its own observations and the common step seed.
    """
    cross = _cross(plan)
    histories = {"old": history.copy(), "new": history.copy()}
    if plan["bridge"]:
        histories["transfer"] = history.copy()
    if cross:
        histories["reverse"] = history.copy()
    base = best(history)["us"]
    curves = {k: [] for k in histories}
    errors = dict.fromkeys(histories, 0)
    order = []
    step_seeds = [subseed(seed, t) for t in range(plan["horizon"])]
    for t, step_seed in enumerate(step_seeds):
        arms = ["old", "new"] if t == 0 else list(histories)
        Random(subseed(seed, "order", t)).shuffle(arms)
        order.append(arms)
        for arm in arms:
            policy = new if arm in ("new", "reverse") else old
            h = step(histories[arm], policy, step_seed, arm, t)
            histories[arm].append(h)
        if not t and "transfer" in histories:
            histories["transfer"].append(histories["new"][-1])
            if cross:
                histories["reverse"].append(histories["old"][-1])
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
    if cross:
        after_old = scores["reverse"] - scores["old"]
        data.update(
            calls=sum(map(len, order)),
            step_seeds=step_seeds,
            after_old=after_old,
            after_new=data["residual"],
            interaction=data["residual"] - after_old,
            first_if_new=scores["new"] - scores["reverse"],
        )
    return data, histories


def decide(rows, plan):
    """A conservative deployment heuristic, deliberately not a significance test."""
    cross = _cross(plan)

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

    if (
        passes("new", "old")
        and (not plan["bridge"] or passes("new", "transfer"))
        and (not cross or passes("reverse", "old"))
    ):
        return "new"
    if plan["bridge"] and passes("transfer", "old"):
        return "transfer"
    return "old"
