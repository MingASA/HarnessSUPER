"""Research team. All proposed policies, including model outputs, go through the same review."""

from __future__ import annotations

import json
from copy import deepcopy
from importlib.util import find_spec
from math import log
from pathlib import Path
from random import Random
from statistics import mean

from .council import audit, designer, diagnose, domain
from .working import FEATURES, OPS, best, digest, node, preset, synthesize, validate

ASSETS = Path(__file__).with_name("assets")
STUDIES = {s["id"]: s for s in json.loads((ASSETS / "studies.json").read_text())}
DEFAULT = json.loads((ASSETS / "recipes.json").read_text())


def build(change, current, history, space):
    p = deepcopy(current)
    if "preset" in change:
        p = preset(change["preset"])
    elif "program" in change:
        p = deepcopy(change["program"])
    elif "window" in change:
        if current["score"] == 0 and not any(n["op"] in ("tpe", "model") for n in p["nodes"]):
            return
        p["window"] = change["window"]
    elif change.get("learn"):
        # Keep working operators where possible. A single draft needs a pool to rank.
        if sum(n["count"] for n in p["nodes"]) == 1:
            p["nodes"].append(node("random", count=8))
        recent = history[-p["window"] :]
        if best(history) not in recent:
            recent = [best(history), *recent]
        p["score"] = synthesize(recent, space)
    elif change.get("rewire"):
        for i, w in enumerate(p["nodes"]):
            if i and w["op"] in ("mutate", "cross", "model"):
                w["parent"] = i - 1 if w["parent"] < 0 else -1
                break
    elif change.get("guard"):
        p["nodes"] = [node("mutate", count=6), node("random", count=6)]
        p["score"] = ["-", "fit", ["*", 3, "risk"]]
    else:
        raise ValueError("unrecognized mechanism change")
    return validate(p, space) if p != current else None


def sources(ids):
    return [
        {"id": i, "finding": STUDIES[i]["finding"], "caveat": STUDIES[i]["caveat"]} for i in ids
    ]


def choose_plan(report, experience, bridge, remaining):
    """The reviewer precommits to a score, resolution and cost before any arm executes."""
    noisy = report["noise"] > 0.04
    # More independent draws after frequent reversals. Same total accounting.
    reversals = sum(e["result"] == "rollback" for e in experience[-6:])
    repeats = 3 if noisy or reversals >= 2 else 2
    horizon = 3 if not noisy and remaining >= 30 else 2
    calls = repeats * (2 * horizon + (horizon - 1 if bridge else 0))
    return dict(
        repeats=repeats,
        horizon=horizon,
        bridge=bridge,
        calls=calls,
        metric="endpoint" if noisy else "area",
        margin=max(0.01, 2 * report["noise"]),
        follow=3,
        evidence=["simple", "chill"],
    )


class Board:
    """Independent domain, workflow, empirical-design and cost decisions with shared evidence."""

    def __init__(self, recipes=None, allow_tpe=False):
        self.recipes = DEFAULT + (recipes or [])
        ids = [r["id"] for r in self.recipes]
        if len(set(ids)) != len(ids) or set(ids) & {"model", "reuse", "probe"}:
            raise ValueError("recipe ids must be unique and non-reserved")
        for recipe in self.recipes:
            if not 0 < recipe["prior"] < 1 or not recipe["sources"]:
                raise ValueError("expected a prior probability and sources")
            sources(recipe["sources"])
        self.allow_tpe = allow_tpe

    def investigate(self, task, state, request, remaining, seed, bridge, ask=None, inspect=None):
        history, current = state["history"], state["program"]
        credit = state["credit"]
        # The diagnostic agent sees evidence IDs, then pulls a failure only if needed.
        problem = request["problem"]
        diagnosis = diagnose(task, history, request, inspect)
        plan = choose_plan(request, credit, bridge, remaining)
        # Reserve a delayed comparison and at least one ordinary step, even if it might lose.
        price = plan["calls"] + 2 * plan["follow"]
        review = dict(
            diagnosis=diagnosis,
            plan=plan,
            bids=[],
            meta=digest(credit),
            sources=["meta2", "hyperagents"],
            decision="continue",
        )
        if price + 1 > remaining:
            review["reason"] = "insufficient budget for both comparisons"
            return review
        rng = Random(seed)
        candidates = self.recipes.copy()
        advice = domain(task, history, diagnosis)
        invented = designer(task, history, diagnosis, advice, credit)
        if invented:
            candidates.append(invented)
        review["advice"] = advice
        # A previously confirmed program competes as a complete individual, not an automatic edit.
        for e in reversed(credit):
            if e["result"] == "retain" and e["program"] != current:
                candidates.append(
                    dict(
                        id="reuse",
                        owner="archivist",
                        sources=["gepa", "cig"],
                        prior=0.62,
                        hypothesis="Transfer a confirmed earlier policy",
                        change={"program": e["program"]},
                    )
                )
                break

        if ask:
            ctx = dict(
                task=task.name,
                space=task.space,
                report=request,
                diagnosis=diagnosis,
                advice=advice,
                current=current,
                features=sorted(FEATURES),
                ops=sorted(OPS - {"tpe"}),
                studies=sources(["gepa", "mass", "simple"]),
                recent=history[-4:],
                outcomes=[(e["id"], e["result"]) for e in credit[-6:]],
            )
            proposal = ask(
                "designer",
                "Design a new search team. Return JSON {hypothesis,program}. "
                "Match current program schema. parent=-1 or earlier node index. count 1-16 "
                "(model=1). window 2-512. score is a feature name, number, [op,a,b] with "
                "op +,-,*,max,min or [is,knob,value]. Use prompt to direct a model worker.",
                ctx,
                seed,
            )
            if proposal and isinstance(proposal.get("program"), dict):
                candidates.append(
                    dict(
                        id="model",
                        owner="local designer",
                        sources=["gepa", "mass"],
                        hypothesis=str(proposal.get("hypothesis", ""))[:300],
                        prior=0.68,
                        change={"program": proposal["program"]},
                    )
                )

        # Contextual beta bandit. Wins and failures update both the identity and the cost
        # of intervening. Near contexts (different symptom) receive reduced weight.
        candidates, review["audit"] = audit(history, diagnosis, credit, candidates, remaining)
        for r in candidates:
            action = r["id"]
            if action == "density" and (not self.allow_tpe or len(history) < 6):
                continue
            try:
                program = build(r["change"], current, history, task.space)
            except (ValueError, TypeError, RecursionError, OverflowError) as exc:
                if action != "model":
                    raise
                review["veto"] = str(exc)[:120]
                continue
            if not program:
                continue
            ops = {n["op"] for n in program["nodes"]}
            if ("model" in ops and not ask) or (
                "tpe" in ops and (not self.allow_tpe or not find_spec("optuna"))
            ):
                continue
            prior = r["prior"]
            if action == "knowledge" and "untried" in advice:
                untried = advice["untried"]
                prior = 0.91 if untried else 0.21
            if action == "guard":
                prior = 0.95
            a, b = prior * 5, (1 - prior) * 5
            for e in credit[-100:]:
                if e["id"] != action:
                    continue
                weight = 1 if e["problem"] == problem else 0.4
                reward = {"retain": 1, "graft": 0.35, "reject": 0, "rollback": 0}[e["result"]]
                a += weight * reward
                b += weight * (1 - reward)
            cost = 0.012 * (len(program["nodes"]) - 1)
            utility = 0.7 * a / (a + b) + 0.3 * rng.betavariate(a, b) - cost
            review["bids"].append(
                dict(
                    id=action,
                    owner=r["owner"],
                    hypothesis=r["hypothesis"],
                    program=program,
                    version=digest(program),
                    sources=r["sources"],
                    posterior=[a, b],
                    utility=utility,
                )
            )

        # Continue competes with interventions. Use recent realized ordinary gains,
        # past negative outcomes and remaining resources, not a fixed iteration interval.
        trend = mean(state["gains"][-3:] or [0])
        losses = sum(e["result"] in ("reject", "rollback") for e in credit[-4:])
        keep = 0.24 + 0.24 * price / remaining + 0.05 * losses + min(0.18, trend)
        review["roster"] = sorted({bid["owner"] for bid in review["bids"]})
        review["keep"] = keep
        if review["bids"]:
            top = max(review["bids"], key=lambda q: q["utility"])
            if top["utility"] > keep:
                review.update(decision="challenge", selected=top, research=sources(top["sources"]))
                return review
        review["reason"] = "continue has higher estimated utility"
        return review


def effect(base, curve, metric):
    values = [log(base / v) for v in curve]
    return values[-1] if metric == "endpoint" else mean(values)
