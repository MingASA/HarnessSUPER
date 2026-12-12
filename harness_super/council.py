"""Specialists exchange evidence through a case file. They cannot run the task or change its oracle."""

from __future__ import annotations

from collections import Counter
from statistics import mean

from .working import best, hint, node


def diagnose(task, history, request, inspect):
    recent = history[-8:]
    coverage = {k: len({h["config"][k] for h in recent}) / len(v) for k, v in task.space.items()}
    invalid = [r for r in recent if not r["valid"]]
    issue = request["problem"]
    hypotheses = {
        "invalid": ("infeasible region", "tool failure"),
        "worker": ("proposal exhaustion", "insufficient worker budget"),
        "plateau": ("local optimum", "noise or task saturation"),
        "coverage": ("blind search axis", "a profitable local refinement"),
        "progress": ("ordinary improvement", "transient noise"),
    }
    primary, rival = hypotheses[issue]
    result = dict(
        primary=issue,
        hypothesis=primary,
        alternative=rival,
        request=request["request"],
        evidence=request["evidence"],
        coverage=coverage,
        invalid=len(invalid),
        sources=["boxbox", "autosaddler", "cig"],
    )
    if invalid and inspect:
        failure = inspect(invalid[-1]["event"])["detail"][:360]
        result.update(failure=failure, failure_event=invalid[-1]["event"])
    return result


def domain(task, history, diagnosis):
    """Identify an untested implementation intervention before expanding the team."""
    prior = hint(task)
    anchor = best(history)
    if prior:
        untested = [
            k
            for k, v in prior.items()
            if not any(h["valid"] and h["config"][k] == v for h in history)
        ]
        return dict(
            agent="domain",
            axes=untested,
            reference=anchor["event"],
            proposal=prior,
            rationale="Check layout and tiling before changing topology.",
            untried=not any(h["config"] == prior for h in history),
        )
    # For the archive these are categorical source IDs, never an ordered tile size.
    return dict(
        agent="domain",
        axes=sorted(diagnosis["coverage"], key=diagnosis["coverage"].get),
        reference=anchor["event"],
        rationale="Test if separate categorical choices are needed.",
    )


def designer(task, history, diagnostic, advice, credit):
    """Generate a task-local graph from the auditor's blind spot and the domain specialist's reply."""
    support = diagnostic["coverage"]
    possible = [k for k in support if len(task.space[k]) > 1]
    if not possible:
        return
    axis = min(possible, key=lambda k: (support[k], k not in advice["axes"], k))
    anchor = best(history)["config"]
    previous = [e["result"] for e in credit if e["id"] == "probe"]
    # A failed direct test asks for a second worker and a broader marginal fit.
    linked = bool(previous and previous[-1] in ("reject", "rollback"))
    nodes = [node("mutate", count=8)]
    if linked:
        nodes.extend([node("random", count=6), node("cross", 1, 4)])
    score = [
        "-",
        ["+", "fit" if linked else "rarity", ["*", 0.25, "prior"]],
        ["is", axis, anchor[axis]],
    ]
    return dict(
        id="probe",
        owner="designer",
        sources=["mass", "teams", "gepa"],
        prior=0.53,
        hypothesis=f"Dislodge the incumbent on {axis} and measure marginal progress.",
        change={
            "program": dict(
                nodes=nodes, window=min(128, max(6, len(history))), score=score, prompt=""
            )
        },
    )


def audit(history, diagnostic, credit, candidates, remaining):
    """The critic can remove inapplicable mechanisms and request a different team next time."""
    active = []
    veto = {}
    feedback = Counter(e["id"] for e in credit[-4:] if e["result"] in ("reject", "rollback"))
    for r in candidates:
        key = r["id"]
        if key == "guard" and not diagnostic["invalid"]:
            veto[key] = "no validity evidence"
        elif key == "density" and sum(h["valid"] for h in history) < 6:
            veto[key] = "few successful observations"
        elif feedback[key] >= 2:
            veto[key] = "two recent negative outcomes"
        elif key == "combine" and diagnostic["primary"] == "invalid":
            veto[key] = "resolve correctness first"
        else:
            active.append(r)
    return active, dict(
        agent="critic",
        veto=veto,
        remaining=remaining,
        revisit=mean([float(e["result"] == "rollback") for e in credit[-8:]] or [0]),
    )


def route(mode, credit, remaining, seed):
    """Choose the research organization. Outcomes are descriptive bandit feedback."""
    from random import Random

    ledger = {}
    for team in ("solo", "council"):
        rows = [e for e in credit[-60:] if e.get("panel") == team]
        reward = sum({"graft": 0.35, "retain": 1}.get(r["result"], 0) for r in rows)
        a, b = 1 + reward, 1 + len(rows) - reward
        ledger[team] = dict(
            success=a,
            failure=b,
            score=Random(f"{seed}/{team}").betavariate(a, b)
            - (0.1 if team == "council" and remaining < 30 else 0),
        )
    if mode == "auto":
        mode = max(ledger, key=lambda t: ledger[t]["score"]) if credit else "council"
    return mode, ledger


def refine(current, request, history):
    """Emit point mutations requiring preimages. No access to arbitrary project text."""
    from .working import digest

    def point(action, owner, cause, prior, source, **kwargs):
        return dict(
            id=action,
            owner=owner,
            hypothesis=cause,
            prior=prior,
            sources=[source],
            change={"edit": dict(mode="point", base=digest(current), **kwargs)},
        )

    score = current["score"]
    if isinstance(score, dict):
        lines = score["python"].splitlines()
        if len(lines) == 2 and lines[1].startswith("    return "):
            alpha = round(min(1.8, 0.1 + request["stall"] * 0.12), 3)
            penalty = sum(not h["valid"] for h in history[-10:])
            yield point(
                "change-line",
                "scientist",
                "Change exploration pressure after a stall.",
                0.72,
                "gepa",
                line=2,
                before=lines[1],
                after=f'    return f["fit"] + {alpha} * f["rarity"] - {penalty} * f["risk"]',
            )
    if request["noise"] > 0.04:
        yield point(
            "noise",
            "critic",
            "Prefer stable incumbents during exploration.",
            0.79,
            "simple",
            path="estimate",
            before=current.get("estimate", "median"),
            after="conservative",
        )
    if request["problem"] == "invalid":
        yield point(
            "repair",
            "critic",
            "Back out a single coordinate from a failed draft.",
            0.66,
            "autosaddler",
            path="feedback",
            before=current.get("feedback", "restart"),
            after="repair",
        )
    for i, w in enumerate(current["nodes"]):
        if w["op"] == "model" and request["problem"] == "worker":
            yield point(
                "reflect",
                "domain",
                "Turn a worker request into a concrete instruction.",
                0.67,
                "gepa",
                path="prompt",
                before=current["prompt"],
                after=f"Check legality and vary one of these underexplored axes: {request['fixed_axes']}"[
                    :500
                ],
            )
        if w["count"] < 8 and w["op"] not in ("tpe", "model") and score != 0:
            yield point(
                "widen",
                "designer",
                "Compare more drafts at unchanged oracle budget.",
                0.47,
                "mass",
                path=f"nodes.{i}.count",
                before=w["count"],
                after=w["count"] * 2,
            )
            break
