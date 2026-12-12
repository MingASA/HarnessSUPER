"""A small dataflow language for mixed search teams.

Programs are JSON data. There is no code evaluation, import, file or tool
authority inside the language. Each edge conveys one concrete draft.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
from collections import Counter
from collections.abc import Callable
from random import Random
from statistics import mean, median

from . import plugins
from .contracts import Task
from .policy_code import DEFAULT_SOURCE, compile_score
from .search import SEARCH_OPS, choose

Program = dict
Ask = Callable[[str, str, dict, int], dict | None]


def encode(x):
    return json.dumps(x, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def digest(x):
    return hashlib.sha256(encode(x).encode()).hexdigest()[:20]


def subseed(*args):
    return int(digest(args)[:8], 16)


def valid_config(x, space):
    return (
        isinstance(x, dict)
        and x.keys() == space.keys()
        and all(type(v) is int and v in space[k] for k, v in x.items())
    )


def best(history):
    return min((h for h in history if h["valid"]), key=lambda h: h["us"])


def hint(task):
    if task.name == "sql":
        return {"rewrite": 0, "orders_index": 3, "customers_index": 1}
    if task.name == "cpu":
        return {"schedule": 1, "bm": 8, "bn": 128, "bk": 32}
    if task.name == "triton":
        return {"bm": 64, "bn": 64, "bk": 32, "warps": 4, "stages": 3}
    return {}


def node(op, parent=-1, count=1):
    return {"op": op, "parent": parent, "count": count}


def preset(name):
    if name == "lab":
        return {
            "nodes": [node("expert"), node("mutate", 0, 6), node("random", count=4)],
            "score": {"python": DEFAULT_SOURCE},
            "window": 32,
            "prompt": "",
            "feedback": "repair",
            "estimate": "conservative",
        }
    menus = {
        **{op: ([node(op)], 0) for op in SEARCH_OPS},
        "local": ([node("mutate")], 0),
        "random": ([node("random")], 0),
        "expert": ([node("expert")], 0),
        "tpe": ([node("tpe")], 0),
        "portfolio": (
            [node("mutate", count=4), node("random", count=4), node("cross", 1, 4)],
            ["+", "fit", ["*", 0.15, "rarity"]],
        ),
        "model": ([node("model")], 0),
    }
    if name not in menus:
        raise ValueError(f"unknown preset {name}")
    nodes, score = menus[name]
    return {"nodes": nodes, "score": score, "window": 64, "prompt": ""}


OPS = {"mutate", "random", "expert", "cross", "tpe", "model"} | SEARCH_OPS
FEATURES = {"fit", "distance", "rarity", "prior", "risk", "edge", "bias"}


def validate(program, space):
    if not isinstance(program, dict) or set(program) - {"feedback", "estimate"} != {
        "nodes",
        "score",
        "window",
        "prompt",
    }:
        raise ValueError("unknown program fields")
    if type(program["window"]) is not int or not 2 <= program["window"] <= 512:
        raise ValueError("memory window outside [2,512]")
    if program.get("feedback", "restart") not in ("restart", "repair", "recheck"):
        raise ValueError("unknown failure policy")
    if program.get("estimate", "median") not in ("median", "conservative"):
        raise ValueError("unknown search estimate")
    nodes = program["nodes"]
    if not isinstance(nodes, list) or not 1 <= len(nodes) <= 6:
        raise ValueError("expected 1-6 workers")
    for i, worker in enumerate(nodes):
        if (
            not isinstance(worker, dict)
            or set(worker) != {"op", "parent", "count"}
            or not isinstance(worker["op"], str)
            or worker["op"] not in OPS | plugins.names()
            or type(worker["parent"]) is not int
            or not -1 <= worker["parent"] < i
            or type(worker["count"]) is not int
            or not 1 <= worker["count"] <= 16
            or (worker["op"] in {"model", "tpe"} and worker["count"] != 1)
        ):
            raise ValueError("invalid worker or non-causal edge")
    if not isinstance(program["prompt"], str) or len(program["prompt"]) > 1000:
        raise ValueError("invalid worker instruction")

    def check(e, depth):
        if depth > 9:
            raise ValueError("ranker too deep")
        if type(e) in (int, float) and -100 <= e <= 100:
            return 1
        if isinstance(e, str) and e in FEATURES:
            return 1
        if isinstance(e, list) and len(e) == 3:
            op, a, b = e
            if op == "is" and isinstance(a, str) and type(b) is int and b in space.get(a, []):
                return 1
            if op in ("+", "-", "*", "max", "min"):
                return 1 + check(a, depth + 1) + check(b, depth + 1)
        raise ValueError("invalid rank expression")

    if isinstance(program["score"], dict) and set(program["score"]) == {"python"}:
        compile_score(program["score"]["python"], FEATURES, space)
    elif check(program["score"], 0) > 127:
        raise ValueError("ranker too large")
    return program


def rank(expr, features, x):
    if isinstance(expr, str):
        return features[expr]
    if not isinstance(expr, list):
        return expr
    op, a, b = expr
    if op == "is":
        return int(x[a] == b)
    left, right = rank(a, features, x), rank(b, features, x)
    value = {
        "+": left + right,
        "-": left - right,
        "*": left * right,
        "max": max(left, right),
        "min": min(left, right),
    }[op]
    return min(1e6, max(-1e6, value))


def synthesize(history, space):
    """Fit a nonlinear, serializable ranker from elite/poor contrasts.

    Emit conjunctions absent from the starting library. A learned policy can
    subsequently be edited, crossed with other teams, or executed without a fit.
    """
    valid = [h for h in history if h["valid"]]
    center = median(h["us"] for h in valid)
    atoms = {}
    for h in history:
        gain = max(-2, min(2, math.log(center / h["us"]))) if h["valid"] else -2
        for pair in itertools.combinations(sorted(h["config"].items()), 2):
            atoms.setdefault(pair, []).append(gain)
    terms = [(sum(g) / (len(g) + 2), p) for p, g in atoms.items()]
    expr = ["+", "fit", ["*", 0.18, "rarity"]]
    for weight, ((k, v), (j, w)) in sorted(terms, key=lambda t: -abs(t[0]))[:5]:
        expr = ["+", expr, ["*", round(weight, 5), ["*", ["is", k, v], ["is", j, w]]]]
    return expr


def tpe(history, space, seed):
    # Reconstruct an independent optimizer from just this branch's memory.
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=seed, n_startup_trials=4))
    dist = {k: optuna.distributions.CategoricalDistribution(v) for k, v in space.items()}
    for h in history:
        if h["valid"]:
            study.add_trial(
                optuna.trial.create_trial(params=h["config"], distributions=dist, value=h["us"])
            )
    return study.ask(fixed_distributions=dist).params


def propose(task: Task, history: list, program: Program, seed: int, ask: Ask | None = None):
    space = task.space
    validate(program, space)
    score_code = program["score"]
    scorer = (
        compile_score(score_code["python"], FEATURES, space)
        if isinstance(score_code, dict)
        else lambda f, x: rank(score_code, f, x)
    )
    # Change the internal search estimate only. Never modify a journal observation.
    if program.get("estimate") == "conservative":
        history = [dict(h, us=h["us"] * (1 + 2 * h["noise"])) if h["valid"] else h for h in history]
    anchor = best(history)
    recent = history[-program["window"] :]
    if anchor not in recent:
        recent = [anchor, *recent]
    elites = sorted((h for h in recent if h["valid"]), key=lambda h: h["us"])[:4]
    seen = {encode(h["config"]) for h in history}
    keys = sorted(space)
    knowledge = hint(task)
    center = median(h["us"] for h in recent if h["valid"])
    counts, gains, failures = Counter(), Counter(), Counter()
    for h in recent:
        for pair in h["config"].items():
            counts[pair] += 1
            if h["valid"]:
                gains[pair] += math.log(center / h["us"])
            else:
                failures[pair] += 1

    def features(x, linked):
        return {
            "fit": mean(gains[p] / (counts[p] + 1) for p in x.items()),
            "rarity": mean(1 / (counts[p] + 1) for p in x.items()),
            "risk": mean(failures[p] / (counts[p] + 1) for p in x.items()),
            "distance": mean(x[k] != anchor["config"][k] for k in keys),
            "prior": mean(knowledge.get(k) == x[k] for k in keys),
            "edge": float(linked),
            "bias": 1,
        }

    outputs, bids, log = [], [], []
    for i, worker in enumerate(program["nodes"]):
        op, parent = worker["op"], worker["parent"]
        rng = Random(subseed(seed, i))
        base = outputs[parent] if parent >= 0 else anchor["config"]
        offers = []
        note = ""
        failed = False
        for j in range(worker["count"]):
            x = dict(base)
            if op in plugins.names():
                try:
                    x = plugins.call(op, task, recent, base, subseed(seed, i, j, op))
                except Exception as exc:
                    note = f"{op} failed: {type(exc).__name__}"
                    failed = True
                    break
            elif op in SEARCH_OPS:
                x = choose(op, space, recent, base, subseed(seed, i, j, op))
            elif op == "random":
                x = {k: rng.choice(space[k]) for k in keys}
            elif op == "expert" and knowledge and encode(knowledge) not in seen:
                x = knowledge.copy()
            elif op == "expert" and task.name == "archive" and j == 0:
                # A full source for all shapes first. Subsequent proposals can split.
                a = rng.choice(space[keys[0]])
                x = dict.fromkeys(keys, a) if len(history) % 2 else dict(base)
                if x == base:
                    x[rng.choice(keys)] = a
            elif op == "cross":
                donor = rng.choice(elites)["config"]
                x = {k: rng.choice([base[k], donor[k]]) for k in keys}
            elif op == "tpe":
                x = tpe(recent, space, subseed(seed, i, "tpe"))
            elif op == "model":
                if ask is None:
                    raise ValueError("model worker needs a configured local model")
                result = ask(
                    "worker",
                    "Propose one faster valid configuration. Reply as a JSON "
                    "object with config and optional request to the research team. "
                    + program["prompt"],
                    {
                        "task": task.name,
                        "space": space,
                        "base": base,
                        "prior": knowledge,
                        "recent": [
                            {
                                k: h[k]
                                for k in ("config", "valid", "us", "noise", "artifact")
                                if k in h
                            }
                            for h in recent[-5:]
                        ],
                    },
                    seed,
                )
                if not result or not valid_config(result.get("config"), space):
                    note = "model returned no legal proposal"
                    failed = True
                    break
                x = result["config"]
                note = str(result.get("request", ""))[:300]
            else:
                movable = [k for k in keys if len(space[k]) > 1]
                if movable:
                    k = rng.choice(movable)
                    x[k] = rng.choice([v for v in space[k] if v != x[k]])
            if encode(x) not in seen:
                offers.append((scorer(features(x, parent >= 0), x), x))
        winner = max(offers, key=lambda t: t[0])[1] if offers else base
        outputs.append(winner)
        bids.extend((score, x, i) for score, x in offers)
        log.append(
            dict(op=op, parent=parent, draft=winner, fresh=len(offers), request=note, failed=failed)
        )

    feedback = program.get("feedback", "restart")
    if (
        feedback == "recheck"
        and not history[-1]["valid"]
        and (len(history) < 2 or history[-2]["valid"])
    ):
        x, winner, score = history[-1]["config"], -2, None
    elif feedback == "repair" and not history[-1]["valid"]:
        # Back out one change from a failing draft while keeping its other innovations.
        x = history[-1]["config"].copy()
        changed = [k for k in keys if x[k] != anchor["config"][k]]
        if changed:
            key = Random(seed).choice(changed)
            x[key] = anchor["config"][key]
        winner, score = -2, None
    elif bids:
        score, x, winner = max(bids, key=lambda t: t[0])
    else:
        # Exhausted or duplicate generators cannot block the session.
        rng = Random(subseed(seed, "repair"))
        x = anchor["config"]
        for _ in range(32):
            x = {k: rng.choice(space[k]) for k in keys}
            if encode(x) not in seen:
                break
        winner, score = -1, None
    return x, {"messages": log, "winner": winner, "score": score}


def report(task, history, last):
    """Inner layer sends a compact request; evidence IDs allow selective inspection."""
    recent = history[-5:]
    anchor = best(history)
    stall = len(history) - 1 - history.index(anchor)
    noise = median([h["noise"] for h in recent if h["valid"]] or [anchor["noise"]])
    missing = [
        k
        for k in sorted(task.space)
        if len({h["config"][k] for h in recent}) == 1 and len(task.space[k]) > 1
    ]
    requests = [m["request"] for m in last.get("messages", []) if m["request"]]
    problem = "progress"
    if not recent[-1]["valid"]:
        problem = "invalid"
    elif requests or last.get("winner") == -1:
        problem = "worker"
    elif stall >= 2:
        problem = "plateau"
    elif missing and len(history) >= 4:
        problem = "coverage"
    question = {
        "invalid": "isolate failure",
        "worker": "replace or repair generator",
        "coverage": "probe an untouched axis",
        "plateau": "challenge the search policy",
        "progress": "continue",
    }[problem]
    return dict(
        problem=problem,
        request=requests or [question],
        stall=stall,
        noise=noise,
        fixed_axes=missing,
        evidence=[h["event"] for h in recent],
        best_us=anchor["us"],
    )
