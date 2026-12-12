"""Research team. All proposed policies, including model outputs, go through the same review."""

from __future__ import annotations

import json
from copy import deepcopy
from importlib.util import find_spec
from math import log
from pathlib import Path
from random import Random
from statistics import mean

from . import plugins
from .council import audit, designer, diagnose, domain, refine, route
from .edits import SCOPES, apply_edit, authorize
from .research_policy import ResearchPolicy
from .working import FEATURES, OPS, best, digest, node, preset, synthesize, validate

ASSETS = Path(__file__).with_name("assets")
STUDIES = {s["id"]: s for s in json.loads((ASSETS / "studies.json").read_text())}
DEFAULT = json.loads((ASSETS / "recipes.json").read_text())


def build(change, current, history, space):
    p = deepcopy(current)
    if "edit" in change:
        return apply_edit(current, change["edit"], space)[0]
    if "preset" in change:
        p = preset(change["preset"])
    elif "program" in change:
        p = deepcopy(change["program"])
    elif "window" in change:
        if current["score"] == 0 and all(
            n["op"] in ("random", "mutate", "expert") for n in p["nodes"]
        ):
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


def sources(ids, studies=STUDIES):
    return [
        {"id": i, "finding": studies[i]["finding"], "caveat": studies[i]["caveat"]} for i in ids
    ]


def choose_plan(report, experience, bridge, remaining, *, cross=False, horizon_limit=3):
    """The reviewer precommits to a score, resolution and cost before any arm executes."""
    noisy = report["noise"] > 0.04
    # More independent draws after frequent reversals. Same total accounting.
    reversals = sum(e["result"] == "rollback" for e in experience[-6:])
    repeats = 3 if noisy or reversals >= 2 else 2
    horizon = 3 if not noisy and remaining >= 30 else 2
    if cross and not bridge:
        raise ValueError("cross requires both transfers")
    horizon = min(horizon, horizon_limit)
    arms = 2 + int(bridge) + int(cross)

    def price(h):
        return repeats * (arms * h - (arms - 2))

    if cross and horizon == 3 and price(horizon) + 7 > remaining:
        horizon = 2
    calls = price(horizon)
    return dict(
        repeats=repeats,
        horizon=horizon,
        bridge=bridge,
        cross=cross,
        calls=calls,
        metric="endpoint" if noisy else "area",
        margin=max(0.01, 2 * report["noise"]),
        follow=3,
        evidence=["simple", "chill"],
    )


class Board:
    """Independent domain, workflow, empirical-design and cost decisions with shared evidence."""

    def __init__(
        self,
        recipes=None,
        allow_tpe=False,
        grants=SCOPES,
        panel="council",
        edits="both",
        policy=None,
        cross=False,
    ):
        self.policy = ResearchPolicy.load(policy, panel)
        self.cross = cross
        self.grants, self.panel = grants, self.policy.panel
        self.edits = edits
        self.studies = STUDIES.copy()
        self.recipes = DEFAULT + (recipes or [])
        for r in recipes or []:
            for card in r.get("evidence", []):
                if card["id"] in self.studies or not all(
                    isinstance(card.get(k), str) and card[k]
                    for k in ("id", "title", "finding", "caveat", "url")
                ):
                    raise ValueError("duplicate or incomplete study")
                self.studies[card["id"]] = card
        ids = [r["id"] for r in self.recipes]
        if len(set(ids)) != len(ids) or set(ids) & {
            "model",
            "reuse",
            "probe",
            "change-line",
            "noise",
            "repair",
            "reflect",
            "widen",
            "swap-mcts",
            "swap-greedy",
            "swap-anneal",
        }:
            raise ValueError("recipe ids must be unique and non-reserved")
        for recipe in self.recipes:
            if not 0 < recipe["prior"] < 1 or not recipe["sources"]:
                raise ValueError("expected a prior probability and sources")
            sources(recipe["sources"], self.studies)
            if set(recipe.get("when", {})) - {"problems", "tasks", "min_history"}:
                raise ValueError("unknown recipe precondition")
        self.allow_tpe = allow_tpe

    def investigate(
        self,
        task,
        state,
        request,
        remaining,
        seed,
        bridge,
        ask=None,
        inspect=None,
        instruction=None,
        critique=None,
    ):
        history, current = state["history"], state["program"]
        credit = state["credit"]
        # The diagnostic agent sees evidence IDs, then pulls a failure only if needed.
        problem = request["problem"]
        diagnosis = diagnose(task, history, request, inspect)
        panel, teams = route(self.panel, credit, remaining, seed)
        plan = choose_plan(
            request,
            credit,
            bridge,
            remaining,
            cross=self.cross,
            horizon_limit=self.policy.horizon_limit,
        )
        # Reserve a delayed comparison and at least one ordinary step, even if it might lose.
        price = plan["calls"] + 2 * plan["follow"]
        review = dict(
            diagnosis=diagnosis,
            panel=panel,
            teams=teams,
            plan=plan,
            bids=[],
            meta=digest(credit),
            policy_version=self.policy.version,
            sources=["meta2", "hyperagents"],
            decision="continue",
        )
        if price + 1 > remaining:
            review["reason"] = "insufficient budget for both comparisons"
            return review
        rng = Random(seed)
        if instruction is not None:
            edit = dict(instruction["edit"])
            edit.setdefault("base", digest(current))
            try:
                program, patch = apply_edit(current, edit, task.space, self.grants)
                if self.edits not in ("both", patch["mode"]):
                    raise ValueError("mode outside grants")
            except (ValueError, TypeError, KeyError) as exc:
                review.update(
                    reason="edit rejected", veto={"agenda": str(exc)[:200]}, instruction=instruction
                )
                return review
            selected = dict(
                id="agenda-" + digest(instruction),
                owner="experiment",
                hypothesis=instruction["hypothesis"],
                sources=instruction.get("sources", ["chill"]),
                program=program,
                version=digest(program),
                patch=patch,
            )
            review.update(
                decision="challenge",
                panel="agenda",
                selected=selected,
                research=sources(selected["sources"], self.studies),
            )
            return review
        if panel == "solo":
            # Single proposer. Without inference, use the cheap domain intervention.
            candidates = [] if ask else [r for r in self.recipes if r["id"] == "knowledge"]
            advice = {}
        else:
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

            candidates.extend(refine(current, request, history))
            for op in ("mcts", "greedy", "anneal"):
                candidates.append(
                    dict(
                        id="swap-" + op,
                        owner="search",
                        prior=0.5,
                        sources=["simple"],
                        hypothesis=f"Replace the lead operator with {op}, preserving the rest of the graph.",
                        change={"edit": dict(mode="swap", base=digest(current), node=0, search=op)},
                    )
                )
        if ask:
            ctx = dict(
                task=task.name,
                space=task.space,
                report=request,
                diagnosis=diagnosis,
                advice=advice,
                current=current,
                features=sorted(FEATURES),
                ops=sorted((OPS - {"tpe"}) | plugins.names()),
                grants=sorted(self.grants),
                base=digest(current),
                studies=sources(
                    ["gepa", "mass", "simple"] + [k for k in self.studies if k not in STUDIES][:3],
                    self.studies,
                ),
                recent=history[-4:],
                outcomes=[(e["id"], e["result"]) for e in credit[-6:]],
            )
            proposal = ask(
                "designer",
                "Design a new search team. Return JSON {hypothesis,program}. "
                "Or return {hypothesis,edit} with mode point, base, line (1-based), before and after for Python score functions. Match current program schema. parent=-1 or earlier node index. count 1-16 "
                "(model=1). window 2-512. score is a feature name, number, [op,a,b] with "
                "op +,-,*,max,min or [is,knob,value]. Use prompt to direct a model worker.",
                ctx,
                seed,
            )
            if proposal and (
                isinstance(proposal.get("program"), dict) or isinstance(proposal.get("edit"), dict)
            ):
                candidates.append(
                    dict(
                        id="model",
                        owner="local designer",
                        sources=["gepa", "mass"],
                        hypothesis=str(proposal.get("hypothesis", ""))[:300],
                        prior=0.68,
                        change={"edit": proposal["edit"]}
                        if "edit" in proposal
                        else {"program": proposal["program"]},
                    )
                )

        # Contextual beta bandit. Wins and failures update both the identity and the cost
        # of intervening. Near contexts (different symptom) receive reduced weight.
        if panel == "council":
            candidates, review["audit"] = audit(history, diagnosis, credit, candidates, remaining)
        for r in candidates:
            action = r["id"]
            when = r.get("when", {})
            if (
                len(history) < when.get("min_history", 1)
                or problem not in when.get("problems", [problem])
                or task.name not in when.get("tasks", [task.name])
            ):
                continue
            if action == "density" and (not self.allow_tpe or len(history) < 6):
                continue
            try:
                program = build(r["change"], current, history, task.space)
                if program:
                    patch = authorize(
                        current, program, task.space, self.grants, r["change"].get("edit")
                    )
                    if self.edits not in ("both", patch["mode"]):
                        raise ValueError("mode outside grants")
            except (ValueError, TypeError, KeyError, RecursionError, OverflowError) as exc:
                review.setdefault("veto", {})[action] = str(exc)[:120]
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
            utility, features = self.policy.utility(
                a,
                b,
                rng.betavariate(a, b),
                patch,
                request,
                action,
                len(program["nodes"]),
                price / remaining,
            )
            review["bids"].append(
                dict(
                    id=action,
                    owner=r["owner"],
                    hypothesis=r["hypothesis"],
                    program=program,
                    version=digest(program),
                    patch=patch,
                    sources=r["sources"],
                    posterior=[a, b],
                    utility=utility,
                    features=features,
                )
            )

        # Continue competes with interventions. Use recent realized ordinary gains,
        # past negative outcomes and remaining resources, not a fixed iteration interval.
        trend = mean(state["gains"][-3:] or [0])
        losses = sum(e["result"] in ("reject", "rollback") for e in credit[-4:])
        keep = (
            0.24 + self.policy.price_weight * price / remaining + 0.05 * losses + min(0.18, trend)
        )
        review["roster"] = sorted({bid["owner"] for bid in review["bids"]})
        review["keep"] = keep
        # An independent reviewer can veto, but cannot invent new executable actions.
        if critique and panel == "council" and review["bids"]:
            choices = sorted(review["bids"], key=lambda b: -b["utility"])[:3]
            judgement = critique(
                "critic",
                "Independently test the causal explanation against the evidence. "
                "Return JSON with veto (list of proposal ids) and reason. Never propose code.",
                dict(
                    diagnosis=diagnosis,
                    plan=plan,
                    alternatives=choices,
                    price=price,
                    failures=[
                        e["id"] for e in credit[-6:] if e["result"] in ("reject", "rollback")
                    ],
                ),
                seed,
            )
            if judgement and isinstance(judgement.get("veto"), list):
                veto = [b["id"] for b in choices if b["id"] in judgement["veto"]]
                review["critique"] = dict(veto=veto, reason=str(judgement.get("reason", ""))[:500])
                review["bids"] = [b for b in review["bids"] if b["id"] not in veto]
        if review["bids"]:
            top = max(review["bids"], key=lambda q: q["utility"])
            if top["utility"] > keep:
                review.update(
                    decision="challenge",
                    selected=top,
                    research=sources(top["sources"], self.studies),
                )
                return review
        review["reason"] = "continue has higher estimated utility"
        return review


def effect(base, curve, metric):
    values = [log(base / v) for v in curve]
    return values[-1] if metric == "endpoint" else mean(values)
