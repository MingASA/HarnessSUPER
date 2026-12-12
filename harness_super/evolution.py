"""Evaluate the researcher's decisions against task progress, including the option to do nothing.

Each round uses settled, fixed-policy prefixes. The common prefix is paid for
once. Neither a trial's rejected artifacts nor its end checks enter a sibling
fork. The controller can propose research policies, never its own acceptance rule.
"""

from __future__ import annotations

import fcntl
import json
import math
import os
from contextlib import closing
from dataclasses import asdict, dataclass
from pathlib import Path
from random import Random
from statistics import mean, median

from . import plugins
from .journal import events, read, snapshot
from .research_policy import ResearchPolicy, invent
from .runtime import Options, engine_version, run
from .working import digest, preset, subseed


@dataclass(frozen=True)
class Design:
    seed: int = 17
    calls: int = 28
    prefix: int = 5
    screen: int = 2
    holdout: int = 2
    generations: int = 1
    budget: int = 420
    mode: str = "adaptive"
    start: str = "local"
    margin: float = 0.01
    grants: list[str] | None = None
    edits: str = "both"

    @property
    def required(self):
        # Incumbent, abstention and two inventions in discovery. One finalist in validation.
        return self.generations * (
            (self.prefix + 4 * self.calls) * self.screen
            + (self.prefix + 3 * self.calls) * self.holdout
        )

    def __post_init__(self):
        if any(
            type(v) is not int
            for v in (
                self.seed,
                self.calls,
                self.prefix,
                self.screen,
                self.holdout,
                self.generations,
                self.budget,
            )
        ):
            raise ValueError("expected integer seed and budgets")
        if self.generations < 1 or self.screen < 1 or self.holdout < 2 or self.prefix < 4:
            raise ValueError("need a prefix of >=4 calls, screening and >=2 held-out seeds")
        if self.mode not in ("pair", "adaptive", "cross") or self.calls < 24:
            raise ValueError("choose a comparison protocol and >=24 calls per fork")
        if type(self.start) is not str or self.start in ("model", "tpe"):
            raise ValueError("this offline tournament uses programmatic workers only")
        preset(self.start)
        Options(grants=self.grants, edits=self.edits)
        if type(self.margin) not in (float, int) or not 0 <= self.margin <= 0.5:
            raise ValueError("expected a relative margin in [0,0.5]")
        if self.required > self.budget:
            raise ValueError(f"design needs {self.required} calls; budget is {self.budget}")


def save(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    stage = path.with_suffix(".tmp")
    stage.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    os.replace(stage, path)


def commit(path, data):
    """Never silently change a saved protocol after looking at outcomes."""
    if path.exists():
        if json.loads(path.read_text()) != data:
            raise ValueError(f"precommitment mismatch in {path}")
    else:
        save(path, data)


def compare(cases, challenger, comparator, margin):
    """Use paired endpoint latencies, not ratios to independently re-timed initial baselines."""
    gaps = []
    for case in cases:
        candidate = case["arms"][challenger]
        reference = case["arms"][comparator]
        # Equal final artifacts cannot constitute evidence for a better optimizer.
        gap = (
            0.0
            if candidate["artifact"] == reference["artifact"]
            else math.log(reference["final_us"] / candidate["final_us"])
        )
        gaps.append(gap)
    threshold = math.log1p(margin)
    passed = (
        mean(gaps) > threshold
        and median(gaps) > threshold
        and sum(g > 0 for g in gaps) > len(gaps) / 2
        and min(gaps) >= -threshold
    )
    return dict(log_gaps=gaps, mean_log=mean(gaps), passed=passed)


def select(held_out, winner, margin):
    tests = {ref: compare(held_out, winner, ref, margin) for ref in ("incumbent", "fixed")}
    return ("adopt" if all(t["passed"] for t in tests.values()) else "rollback"), tests


def _decisions(db):
    """Extract only the prices needed to propose a one-parameter intervention."""
    for row in events(db, "review"):
        r = row["data"]
        if "keep" not in r or not r["bids"]:
            continue
        top = max(r["bids"], key=lambda b: b["utility"])
        yield dict(
            review=row["id"],
            bid=top["utility"],
            action=top["id"],
            fraction=top["features"]["budget_fraction"],
            keep=r["keep"],
            decision=r["decision"],
        )


def _arm(task, directory, options, fork=None):
    resume = False
    if (directory / "journal.sqlite").is_file():
        with closing(read(directory)) as db:
            resume = next(events(db, "start"), None) is not None
    result = run(task, directory, options, resume=resume, fork=fork)
    if (
        result["status"] != "complete"
        or result["usage"]["calls"] != options.calls
        or result["overruns"]
    ):
        raise RuntimeError(f"incomplete arm {directory}, no promotion")
    with closing(read(directory)) as db:
        # A killed process may have paid for an unknown outcome. Do not score it as a loss.
        if len(list(events(db, "measurement"))) != options.calls or next(
            events(db, "censor"), None
        ):
            raise RuntimeError(f"censored evidence in {directory}, no promotion")
        state = snapshot(db)
        if state["pending"]:
            raise RuntimeError("unsettled checkpoint")
        trace = [
            dict(id=r["data"]["record"]["id"], result=r["data"]["record"]["result"])
            for r in events(db, "learn")
        ]
        bids = list(_decisions(db))
        if fork:
            start = next(events(db, "start"))["data"]
            with closing(read(fork)) as parent:
                if start["parent"]["state"] != digest(snapshot(parent)):
                    raise ValueError("changed parent checkpoint")
    return dict(
        final_us=result["final_us"],
        artifact=result["comparison"]["selected"]["artifact"],
        usage=result["usage"],
        checkpoint=state["checkpoint"],
        outcomes=trace,
        bids=bids,
        policy="fixed" if options.mode == "fixed" else result["policy_version"],
    )


def _case(task, directory, design, seed, entrants):
    prefix = directory / "prefix"
    initial = _arm(
        task,
        prefix,
        Options(
            seed=subseed(seed, "prefix"), start=design.start, mode="fixed", calls=design.prefix
        ),
    )
    order = sorted(entrants)
    Random(subseed(seed, "order")).shuffle(order)
    case = dict(seed=seed, order=order, prefix=initial, arms={})
    for name in order:
        policy = entrants[name]
        config = Options(
            seed=seed,
            calls=design.calls,
            mode=design.mode if policy else "fixed",
            policy=asdict(policy) if policy else None,
            grants=design.grants,
            edits=design.edits,
        )
        case["arms"][name] = _arm(task, directory / name, config, fork=prefix)
    return case


def _seeds(design):
    seeds = [
        {
            stage: [subseed(design.seed, g, stage, i) for i in range(count)]
            for stage, count in (("screen", design.screen), ("holdout", design.holdout))
        }
        for g in range(design.generations)
    ]
    all_seeds = [s for generation in seeds for split in generation.values() for s in split]
    if len(set(all_seeds)) != len(all_seeds):
        raise ValueError("seed collision, use a different master seed")
    return seeds


def evolve(task, directory, design=Design(), policy=None, *, experience=None):
    """Autonomous bounded generations. 'experience' is a compatible working-run directory."""
    root = Path(directory)
    root.mkdir(exist_ok=True, parents=True, mode=0o700)
    with (root / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("tournament already active") from None
        if (root / "journal.sqlite").exists() or (
            not (root / "design.json").exists()
            and any(p.name not in {".lock", "design.tmp"} for p in root.iterdir())
        ):
            raise ValueError("use a separate tournament directory")
        return _evolve(task, root, design, policy, experience)


def _evolve(task, root, design, policy, experience):
    incumbent = ResearchPolicy.load(policy)
    evidence = []
    if experience:
        with closing(read(experience)) as db:
            info = next(events(db, "start"))["data"]
            if (
                info["fingerprint"] != task.fingerprint
                or info["engine"] != engine_version()
                or info["plugins"] != plugins.versions()
            ):
                raise ValueError("incompatible design evidence")
            evidence = [dict(id=r["id"], result=r["result"]) for r in snapshot(db)["credit"]]
    seeds = _seeds(design)
    manifest = dict(
        design=asdict(design),
        task=task.fingerprint,
        engine=engine_version(),
        controller=digest(Path(__file__).read_text()),
        plugins=plugins.versions(),
        initial=asdict(incumbent),
        seeds=seeds,
        required=design.required,
        evidence=evidence,
    )
    commit(root / "design.json", manifest)
    if (root / "result.json").exists():
        result = json.loads((root / "result.json").read_text())
        commit(root / "policy.json", result["policy"])
        return result
    generations, decisions, failures = [], [], []
    for i, split in enumerate(seeds):
        folder = root / f"round-{i + 1}"
        proposed = invent(incumbent, evidence, decisions=decisions, failures=failures)
        proposals = {name: (p, reason) for name, p, reason in proposed}
        entrants = {
            "incumbent": incumbent,
            "fixed": None,
            **{n: p for n, (p, _) in proposals.items()},
        }
        pre = dict(
            incumbent=asdict(incumbent),
            proposals={
                n: dict(policy=asdict(p), version=p.version, reason=reason)
                for n, (p, reason) in proposals.items()
            },
        )
        commit(folder / "proposals.json", pre)
        screening = [
            _case(task, folder / f"screen-{s}", design, s, entrants) for s in split["screen"]
        ]
        scores = {n: compare(screening, n, "incumbent", 0)["mean_log"] for n in proposals}
        # Freeze one finalist even on a screen tie. Only held-out comparisons may authorize it.
        winner = max(scores, key=scores.get)
        commit(
            folder / "finalist.json",
            dict(winner=winner, scores=scores, version=entrants[winner].version),
        )
        finalists = {n: entrants[n] for n in ("fixed", "incumbent", winner)}
        held = [
            _case(task, folder / f"holdout-{s}", design, s, finalists) for s in split["holdout"]
        ]
        outcome, tests = select(held, winner, design.margin)
        before = incumbent.version
        if outcome == "adopt":
            incumbent = entrants[winner]
            failures = []
        else:
            failures.append(
                dict(
                    version=entrants[winner].version,
                    failed_against=[ref for ref, test in tests.items() if not test["passed"]],
                )
            )
        # Only screening traces and coarse pass/fail labels reach the next generation.
        # Raw held-out results, task artifacts and terminal timings stay in the audit.
        survivor = winner if outcome == "adopt" else "incumbent"
        evidence = [r for c in screening for r in c["arms"][survivor]["outcomes"]]
        decisions = [
            dict(d, generation=i + 1, seed=c["seed"], arm=survivor)
            for c in screening
            for d in c["arms"][survivor]["bids"]
        ]
        record = dict(
            generation=i + 1,
            before=before,
            proposals=pre["proposals"],
            screen=screening,
            finalist=winner,
            holdout=held,
            tests=tests,
            verdict=outcome,
            after=incumbent.version,
        )
        commit(folder / "decision.json", record)
        generations.append(record)
    expenses = [
        arm["usage"]
        for g in generations
        for c in g["screen"] + g["holdout"]
        for arm in [c["prefix"], *c["arms"].values()]
    ]
    usage = {k: sum(u[k] for u in expenses) for k in expenses[0]}
    if usage["calls"] != design.required:
        raise RuntimeError("budget discrepancy")
    result = dict(
        usage=usage, version=incumbent.version, policy=asdict(incumbent), generations=generations
    )
    commit(root / "result.json", result)
    commit(root / "policy.json", result["policy"])
    return result
