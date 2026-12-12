"""Cross-check a completed tournament against its read-only arm journals.

Verifies internal consistency. Local files cannot prove when a commitment was
made or authenticate the imported experience in design.json. No task is loaded.
"""

import argparse
import hashlib
import json
import math
import sqlite3
from collections import defaultdict
from contextlib import closing
from dataclasses import asdict
from pathlib import Path
from random import Random

from . import evolution as evo
from .journal import events, read, snapshot
from .research_policy import ResearchPolicy, invent
from .runtime import Options, engine_version
from .working import best, digest, encode, subseed


def _check(ok, location):
    if not ok:
        raise ValueError(f"audit mismatch in {location}")


def _match(path, expected):
    _check(encode(json.loads(path.read_text())) == encode(expected), path)


def _arm(folder, design, options, parent=None):
    with closing(read(folder)) as db:
        db.execute("BEGIN")
        rows = defaultdict(dict)
        for e in events(db):
            rows[e["type"]][e["id"]] = e["data"]
        (start,) = rows["start"].values()
        (finish,) = rows["finish"].values()
        state = snapshot(db)
        bids = list(evo._decisions(db))
        meter = json.loads(db.execute("SELECT body FROM meter WHERE id=1").fetchone()[0])
        artifacts = set()
        for key, source in db.execute("SELECT hash,source FROM artifacts"):
            _check(hashlib.sha256(source.encode()).hexdigest() == key, folder / "artifacts")
            artifacts.add(key)
    policy = ResearchPolicy.load(options.policy).version
    _check(
        start["fingerprint"] == finish["fingerprint"] == design["task"]
        and start["engine"] == design["engine"]
        and start["plugins"] == design["plugins"]
        and start["policy_version"] == finish["policy_version"] == policy
        and encode(start["options"]) == encode(asdict(options)),
        folder / "start",
    )
    if parent:
        ref = start["parent"]
        _check(
            ref["kind"] == "fork"
            and ref["state"] == digest(parent)
            and ref["checkpoint"] == parent["checkpoint"]
            and state["history"][: len(parent["history"])] == parent["history"]
            and list(rows["inherited"]) == [r["event"] for r in parent["history"]],
            folder / "prefix",
        )
    else:
        _check("parent" not in start and not rows["inherited"], folder / "prefix")
    usage = finish["usage"]
    tickets, measurements = rows["admit"], rows["measurement"]
    _check(
        finish["status"] == "complete"
        and not finish["overruns"]
        and not state["pending"]
        and not rows["censor"]
        and finish["checkpoint"] == state["checkpoint"]
        and options.calls == usage["calls"] == len(tickets) == len(measurements)
        and list(tickets) == [m["ticket"] for m in measurements.values()]
        and all(tickets[m["ticket"]]["config"] == m["config"] for m in measurements.values())
        and math.isclose(usage["gpu_s"], sum(m["gpu_s"] for m in measurements.values()))
        and 0 <= usage["wall_s"] <= meter["wall_s"]
        and all(usage[k] == meter[k] for k in usage if k != "wall_s")
        and usage["tokens"] == usage["models"] == usage["dollars"] == 0,
        folder / "accounting",
    )
    observations = rows["inherited"] | measurements
    _check(
        all(m["artifact"] in artifacts for m in observations.values())
        and all(
            all(observations[h["event"]][k] == v for k, v in h.items() if k != "event")
            for h in state["history"]
        ),
        folder / "history",
    )
    for i, pre in rows["precommit"].items():
        seeds = [r["seed"] for r in rows["pair"].values() if r["trial"] == i]
        _check(
            seeds == [subseed(pre["seed"], j) for j in range(pre["plan"]["repeats"])]
            and sum(t["phase"] == i for t in tickets.values()) == pre["plan"]["calls"],
            folder / f"precommit-{i}",
        )
    # Reconstruct the endpoint from the final measurements, including the
    # equal-artifact rule. The deployed fallback may be a different candidate.
    baseline, selected = state["history"][0], best(state["history"])
    checks = finish["comparison"]
    for name, candidate in (("baseline", baseline), ("selected", selected)):
        row = checks[name]
        measured = measurements[row["event"]]
        ticket = tickets[measured["ticket"]]
        _check(
            ticket["phase"] == "final"
            and ticket["arm"] == name
            and ticket["seed"] == subseed(options.seed, "external")
            and ticket["config"] == candidate["config"] == row["config"]
            and row["valid"]
            and row["artifact"] == candidate["artifact"]
            and all(measured[k] == v for k, v in row.items() if k != "event"),
            folder / name,
        )
    same = baseline["artifact"] == selected["artifact"]
    latency = checks["baseline" if same else "selected"]["us"]
    _check(latency > 0 and latency == finish["final_us"], folder / "endpoint")
    _match(folder / "result.json", finish)
    outcomes = [
        {"id": e["record"]["id"], "result": e["record"]["result"]} for e in rows["learn"].values()
    ]
    return dict(
        final_us=latency,
        artifact=selected["artifact"],
        usage=usage,
        checkpoint=state["checkpoint"],
        outcomes=outcomes,
        bids=bids,
        policy="fixed" if options.mode == "fixed" else policy,
    ), state


def _case(folder, spec, design, seed, entrants):
    prefix, parent = _arm(
        folder / "prefix",
        spec,
        Options(
            seed=subseed(seed, "prefix"), start=design.start, mode="fixed", calls=design.prefix
        ),
    )
    order = sorted(entrants)
    Random(subseed(seed, "order")).shuffle(order)
    arms = {}
    for name in order:
        policy = entrants[name]
        opts = Options(
            seed=seed,
            calls=design.calls,
            mode=design.mode if policy else "fixed",
            policy=asdict(policy) if policy else None,
            grants=design.grants,
            edits=design.edits,
        )
        arms[name], _ = _arm(folder / name, spec, opts, parent)
    return dict(seed=seed, order=order, prefix=prefix, arms=arms)


def audit(directory):
    """Recompute the selection sequence without calling evolve(), run() or an evaluator."""
    root = Path(directory)
    spec = json.loads((root / "design.json").read_text())
    design = evo.Design(**spec["design"])
    incumbent = ResearchPolicy.load(spec["initial"])
    seeds = evo._seeds(design)
    _check(
        spec["seeds"] == seeds
        and spec["required"] == design.required
        and spec["controller"] == digest(Path(evo.__file__).read_text())
        and spec["design"] == asdict(design)
        and spec["initial"] == asdict(incumbent),
        root / "design.json",
    )
    evidence, decisions, failures = spec["evidence"], [], []
    rounds, expenses = [], []
    for i, split in enumerate(seeds, 1):
        folder = root / f"round-{i}"
        entrants = {"incumbent": incumbent, "fixed": None}
        proposals = {}
        for name, p, reason in invent(incumbent, evidence, decisions=decisions, failures=failures):
            entrants[name] = p
            proposals[name] = dict(policy=asdict(p), version=p.version, reason=reason)
        _match(folder / "proposals.json", dict(incumbent=asdict(incumbent), proposals=proposals))
        screen = [_case(folder / f"screen-{s}", spec, design, s, entrants) for s in split["screen"]]
        scores = {n: evo.compare(screen, n, "incumbent", 0)["mean_log"] for n in proposals}
        winner = max(scores, key=scores.get)
        finalist = dict(winner=winner, scores=scores, version=entrants[winner].version)
        _match(folder / "finalist.json", finalist)
        finalists = {k: entrants[k] for k in ("fixed", "incumbent", winner)}
        held = [
            _case(folder / f"holdout-{s}", spec, design, s, finalists) for s in split["holdout"]
        ]
        verdict, tests = evo.select(held, winner, design.margin)
        before = incumbent.version
        survivor = winner if verdict == "adopt" else "incumbent"
        incumbent = entrants[survivor]
        if verdict == "adopt":
            failures.clear()
        else:
            failures.append(
                dict(
                    version=finalist["version"],
                    failed_against=[k for k, v in tests.items() if not v["passed"]],
                )
            )
        evidence = [e for c in screen for e in c["arms"][survivor]["outcomes"]]
        decisions = [
            dict(d, generation=i, seed=c["seed"], arm=survivor)
            for c in screen
            for d in c["arms"][survivor]["bids"]
        ]
        record = dict(
            generation=i,
            before=before,
            proposals=proposals,
            screen=screen,
            finalist=winner,
            holdout=held,
            tests=tests,
            verdict=verdict,
            after=incumbent.version,
        )
        _match(folder / "decision.json", record)
        rounds.append(record)
        expenses.extend(
            a["usage"] for c in screen + held for a in [c["prefix"], *c["arms"].values()]
        )
    usage = {k: sum(e[k] for e in expenses) for k in expenses[0]}
    _check(usage["calls"] == design.required, "total calls")
    _match(root / "policy.json", asdict(incumbent))
    _match(
        root / "result.json",
        dict(usage=usage, version=incumbent.version, policy=asdict(incumbent), generations=rounds),
    )
    return dict(
        status="consistent",
        journals=len(expenses),
        usage=usage,
        version=incumbent.version,
        engine_matches=spec["engine"] == engine_version(),
        rounds=[{k: g[k] for k in ("generation", "finalist", "verdict")} for g in rounds],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(audit(args.directory), indent=2))
    except (ValueError, KeyError, TypeError, IndexError, OSError, sqlite3.Error) as exc:
        parser.error(str(exc))
