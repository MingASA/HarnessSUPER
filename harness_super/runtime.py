"""Run controller. Checkpoints contain task state AND decisions about how to investigate it."""

from __future__ import annotations

import hashlib
import math
import platform
from contextlib import closing
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path
from statistics import median

from . import plugins
from .contracts import Observation, Task
from .edits import SCOPES, authorize
from .journal import Journal, events, manifest, read, snapshot
from .local_model import LocalModel, ModelConfig
from .meta import Board
from .research_policy import ResearchPolicy
from .trials import decide, run_pair
from .working import best, digest, preset, propose, report, subseed, valid_config, validate


@dataclass(frozen=True)
class Options:
    seed: int = 7
    calls: int = 36
    mode: str = "adaptive"  # fixed, pair (no transfer), adaptive, cross
    start: str = "local"
    wall_s: float | None = None
    gpu_s: float | None = None
    tokens: int = 0
    dollars: float | None = None
    allow_tpe: bool = False
    model: dict | None = None
    program: dict | None = None
    recipes: list | None = None
    grants: list[str] | None = None
    panel: str = "council"
    policy: dict | None = None
    edits: str = "both"
    agenda: list | None = None
    designer_model: dict | None = None
    critic_model: dict | None = None

    def __post_init__(self):
        if (
            type(self.seed) is not int
            or type(self.tokens) is not int
            or type(self.calls) is not int
        ):
            raise ValueError("seed, calls and tokens must be integers")
        if self.mode not in {"fixed", "pair", "adaptive", "cross"}:
            raise ValueError("unknown intervention mode")
        if (
            self.calls < 3
            or self.tokens < 0
            or any(
                x is not None and (not math.isfinite(x) or x < 0)
                for x in (self.wall_s, self.gpu_s, self.dollars)
            )
        ):
            raise ValueError("need at least 3 calls and finite nonnegative budgets")
        ResearchPolicy.load(self.policy, self.panel)
        if self.edits not in ("point", "swap", "both"):
            raise ValueError("unknown edit mode")
        if self.panel not in ("council", "solo", "auto"):
            raise ValueError("unknown research panel")
        if self.grants is not None and not set(self.grants) <= SCOPES:
            raise ValueError("invalid grant")
        if self.agenda is not None:
            if self.mode == "fixed":
                raise ValueError("fixed runs do not admit interventions")
            times = [e["at"] for e in self.agenda]
            if any(type(i) is not int or i < 0 for i in times) or times != sorted(set(times)):
                raise ValueError(
                    "agenda requires strictly increasing nonnegative ordinary-step indices"
                )
        if (self.critic_model or self.designer_model or self.model) and not self.tokens:
            raise ValueError("set a positive token budget for local inference")


class Limit(Exception):
    pass


def engine_version():
    here = Path(__file__).parent
    return digest(
        {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [
                *(
                    here / name
                    for name in (
                        "contracts.py",
                        "runtime.py",
                        "trials.py",
                        "working.py",
                        "meta.py",
                        "research_policy.py",
                        "local_model.py",
                        "journal.py",
                        "council.py",
                        "search.py",
                        "edits.py",
                        "policy_code.py",
                        "plugins.py",
                    )
                ),
                *here.glob("assets/*.json"),
            ]
        }
    )


def check(program, task, model, options):
    validate(program, task.space)
    for w in program["nodes"]:
        if w["op"] == "model" and not model:
            raise ValueError("model policy needs --model and --tokens")
        if w["op"] == "tpe":
            from importlib.util import find_spec

            if not options.allow_tpe or find_spec("optuna") is None:
                raise ValueError("TPE needs optuna installed and --allow-tpe")


class Session:
    def __init__(self, j: Journal, task: Task, options: Options):
        self.j, self.task, self.o = j, task, options
        if options.allow_tpe:
            from importlib.util import find_spec

            if find_spec("optuna") is None:
                raise ValueError("install the optional search dependency optuna for --allow-tpe")
        self.grants = SCOPES if options.grants is None else set(options.grants)
        self.board = Board(
            options.recipes,
            options.allow_tpe,
            self.grants,
            options.panel,
            options.edits,
            options.policy,
            options.mode == "cross",
        )
        self.model = LocalModel(ModelConfig(**options.model)) if options.model else None
        self.designer = (
            LocalModel(ModelConfig(**options.designer_model))
            if options.designer_model
            else self.model
        )
        self.critic = (
            LocalModel(ModelConfig(**options.critic_model)) if options.critic_model else None
        )
        self.ask = self.request if self.model else None
        self.missing_replies = 0
        self.info = dict(
            policy_version=self.board.policy.version,
            python=platform.python_version(),
            plugins=plugins.versions(),
            optuna=version("optuna") if options.allow_tpe else None,
            task=task.name,
            fingerprint=task.fingerprint,
            engine=engine_version(),
            options=asdict(options),
            assets=digest(self.board.studies),
        )

    def setup(self, resume, learn, fork, checkpoint):
        prior = next(events(self.j.db, "start"), None)
        if resume:
            if not prior or any(prior["data"][k] != v for k, v in self.info.items()):
                raise ValueError("resume needs the original task, engine and options")
            state = snapshot(self.j.db)
            check(state["program"], self.task, self.model, self.o)
            if state["pending"]:
                check(state["pending"]["old"], self.task, self.model, self.o)
            if not next(events(self.j.db, "finish"), None):
                self.j.record("resume", dict(checkpoint=state["checkpoint"], usage=self.j.usage()))
            return state
        if prior:
            raise ValueError("run directory already in use; choose --resume or a fresh directory")
        if fork and (self.o.program is not None or self.o.start != "local"):
            raise ValueError("fork inherits the current policy; use --agenda to challenge it")
        program = self.o.program if self.o.program is not None else preset(self.o.start)
        check(program, self.task, self.model, self.o)
        state = dict(
            history=[],
            credit=[],
            program=program,
            gains=[],
            step=0,
            cooldown=0,
            pending=None,
            last={},
            versions=[digest(program)],
        )
        if learn and fork:
            raise ValueError("choose a checkpoint fork or a cold start with experience")
        if learn or fork:
            with closing(read(fork or learn)) as db:
                info = manifest(db)
                if (
                    info["fingerprint"] != self.task.fingerprint
                    or info["engine"] != self.info["engine"]
                    or info.get("plugins") != self.info["plugins"]
                ):
                    raise ValueError("incompatible experience or checkpoint")
                prior_state = snapshot(db, checkpoint)
                if fork:
                    state = prior_state
                    check(state["program"], self.task, self.model, self.o)
                    if state["pending"]:
                        raise ValueError("fork a settled checkpoint before or after probation")
                    with self.j.db:
                        for h in state["history"]:
                            source = db.execute(
                                "SELECT source FROM artifacts WHERE hash=?", (h["artifact"],)
                            ).fetchone()[0]
                            payload = db.execute(
                                "SELECT payload FROM events WHERE id=?", (h["event"],)
                            ).fetchone()[0]
                            self.j.db.execute(
                                "INSERT OR IGNORE INTO artifacts VALUES(?,?)",
                                (h["artifact"], source),
                            )
                            self.j.db.execute(
                                "INSERT INTO events VALUES(?,?,?)",
                                (h["event"], "inherited", payload),
                            )
                else:
                    state["credit"] = prior_state["credit"]
                for e in state["credit"]:
                    e.setdefault("origin", str(fork or learn))
                self.info["parent"] = dict(
                    checkpoint=prior_state["checkpoint"],
                    kind="fork" if fork else "learn",
                    state=digest(prior_state),
                    run=str(fork or learn),
                )
        self.j.record("start", self.info, state)
        return state

    def limits(self):
        u = self.j.usage()
        for k in ("wall_s", "gpu_s"):
            lim = getattr(self.o, k)
            if lim is not None and u[k] >= lim:
                raise Limit(k)
        if u["calls"] >= self.o.calls:
            raise Limit("calls")

    def request(self, role, instruction, context, seed):
        self.limits()
        client = {"designer": self.designer, "worker": self.model, "critic": self.critic}[role]
        if role in ("worker", "designer") and context.get("recent"):
            # Trace summarization is cheap, but let a specialist see a concrete program as well.
            recent = context["recent"]
            chosen = min(
                (h for h in recent if h["valid"] and "artifact" in h),
                key=lambda h: h["us"],
                default=None,
            )
            if chosen:
                context = {**context, "source_excerpt": self.j.source(chosen["artifact"])[:2000]}
        tokens, cost = client.reserve(instruction, context)
        u = self.j.meter
        if u["tokens"] + tokens > self.o.tokens or (
            self.o.dollars is not None and u["dollars"] + cost > self.o.dollars
        ):
            self.missing_replies += 1
            self.j.record(
                "abstain", dict(role=role, reason="model budget", tokens=tokens, cost=cost)
            )
            return
        u["models"] += 1
        u["tokens"] += tokens
        u["dollars"] += cost
        ticket = self.j.record(
            "model_reserve",
            dict(
                role=role,
                model=client.config.model,
                seed=seed,
                tokens=tokens,
                cost=cost,
                prompt=digest([instruction, context]),
            ),
        )
        answer = client.ask(instruction, context, seed)
        u["tokens"] += answer.input_tokens + answer.output_tokens - tokens
        u["dollars"] = max(0.0, u["dollars"] - cost + answer.dollars)
        self.j.record("reply", dict(ticket=ticket, **asdict(answer)))
        if not answer.value:
            self.missing_replies += 1
        return answer.value

    def measure(self, config, seed, context):
        self.limits()
        if not valid_config(config, self.task.space):
            raise ValueError("attempted measurement outside task contract")
        self.j.meter["calls"] += 1
        ticket = self.j.record("admit", dict(config=config, seed=seed, **context))
        try:
            obs = self.task.evaluate(config.copy(), seed)
        except Exception as exc:
            obs = Observation(False, None, [], f"{type(exc).__name__}: {exc}"[:500], "")
        if not math.isfinite(obs.gpu_seconds) or obs.gpu_seconds < 0:
            raise ValueError("invalid GPU accounting")
        self.j.meter["gpu_s"] += obs.gpu_seconds
        samples = [x for x in obs.samples_us if math.isfinite(x) and x > 0]
        ok = bool(
            obs.valid
            and obs.latency_us
            and math.isfinite(obs.latency_us)
            and obs.latency_us > 0
            and samples
            and len(samples) == len(obs.samples_us)
        )
        noise = median(abs(v - median(samples)) for v in samples) / median(samples) if ok else 0.0
        key = hashlib.sha256(obs.source.encode()).hexdigest()
        row = dict(
            config=config, valid=ok, us=obs.latency_us if ok else None, noise=noise, artifact=key
        )
        event = self.j.record(
            "measurement",
            dict(
                **row,
                ticket=ticket,
                samples_us=samples,
                gpu_s=obs.gpu_seconds,
                detail=obs.detail[:1500],
                usage=self.j.usage(),
            ),
            artifact=(key, obs.source),
        )
        return dict(row, event=event)

    def take(self, history, program, seed, phase, arm, t):
        x, messages = propose(self.task, history, program, seed, self.ask)
        if any(m.get("failed") for m in messages["messages"]):
            self.missing_replies += 1
        obs = self.measure(
            x,
            subseed(seed, "input"),
            dict(
                phase=phase, arm=arm, t=t, search_seed=seed, version=digest(program), trace=messages
            ),
        )
        return obs, messages

    def trial(self, state, old, new, plan, seed, phase):
        pre = self.j.record(
            "precommit",
            dict(
                checkpoint=state["checkpoint"],
                phase=phase,
                old=old,
                new=new,
                plan=plan,
                seed=seed,
                inherit_repeat=0,
                usage=self.j.usage(),
            ),
        )

        def step(h, program, s, arm, t):
            return self.take(h, program, s, pre, arm, t)[0]

        unavailable = self.missing_replies
        results = []
        for i in range(plan["repeats"]):
            data, paths = run_pair(step, state["history"], old, new, plan, subseed(seed, i))
            if i == 0:
                primary = paths
            self.j.record("pair", dict(trial=pre, repeat=i, **data))
            results.append(data)
        if self.missing_replies != unavailable:
            self.j.record("censor", dict(trial=pre, reason="incomplete model or worker evidence"))
            return dict(trial=pre, winner="censored"), state["history"]
        winner = decide(results, plan)
        return dict(
            trial=pre,
            winner=winner,
            total=[r["total"] for r in results],
            residual=[r.get("residual") for r in results],
            **(
                {
                    "after_old": [r["after_old"] for r in results],
                    "interaction": [r["interaction"] for r in results],
                }
                if plan.get("cross")
                else {}
            ),
        ), primary[winner]

    def settle(self, state, record, result):
        record["result"] = result
        if result != "censored":
            state["credit"].append(record)
        state["cooldown"] = self.board.policy.cooldown + min(
            4, sum(e["result"] in ("reject", "rollback") for e in state["credit"][-4:])
        )
        state["pending"] = None
        self.j.record(
            "learn",
            dict(record=record, next_review_after=state["cooldown"], meta=digest(state["credit"])),
            state,
        )

    def challenge(self, state, review, review_id, seed):
        selected = review["selected"]
        old, new = state["program"], selected["program"]
        plan = review["plan"]
        check(new, self.task, self.model, self.o)
        patch = authorize(old, new, self.task.space, self.grants, selected["patch"].get("request"))
        if patch != selected["patch"] or self.o.edits not in ("both", patch["mode"]):
            raise ValueError("proposal no longer matches the reviewed change")
        summary, path = self.trial(state, old, new, plan, seed, "local")
        state["history"] = path
        state["last"] = {}
        record = dict(
            id=selected["id"],
            problem=review["diagnosis"]["primary"],
            review=review_id,
            from_version=digest(old),
            policy_version=self.board.policy.version,
            panel=review["panel"],
            patch=patch,
            program=new,
            local=summary,
            hypothesis=selected["hypothesis"],
            sources=selected["sources"],
        )
        if summary["winner"] == "censored":
            self.settle(state, record, "censored")
        elif summary["winner"] == "new":
            state["program"] = new
            state["versions"].append(digest(new))
            state["pending"] = dict(old=old, record=record, plan=plan)
            self.j.record("promote", record, state)
        else:
            self.settle(state, record, "graft" if summary["winner"] == "transfer" else "reject")

    def follow(self, state, seed):
        p = state["pending"]
        plan = p["plan"]
        n = plan["follow"]
        record = p["record"]
        retain = False
        censored = True
        if self.left >= 2 * n:
            confirm = dict(
                plan,
                horizon=n,
                repeats=1,
                bridge=False,
                cross=False,
                calls=2 * n,
                metric="endpoint",
            )
            summary, path = self.trial(state, p["old"], state["program"], confirm, seed, "delayed")
            state["history"] = path
            record["delayed"] = summary
            retain = summary["winner"] == "new"
            censored = summary["winner"] == "censored"
        if not retain:
            state["program"] = p["old"]
            state["versions"].append(digest(p["old"]))
        self.settle(state, record, "censored" if censored else ("retain" if retain else "rollback"))

    @property
    def left(self):
        return self.o.calls - self.j.meter["calls"] - 2

    def affordable(self):
        # Wall/GPU caps are soft between calls. Lower the reviewer budget using
        # observed amortized cost, keeping the final two measurements in reserve.
        u = self.j.usage()
        estimates = [self.left]
        for key in ("wall_s", "gpu_s"):
            cap = getattr(self.o, key)
            if cap is not None and u[key] > 0:
                estimates.append(int((cap - u[key]) * u["calls"] / u[key]) - 2)
        return max(0, min(estimates))

    def optimize(self, state):
        history = state["history"]
        if not history:
            if self.left < 1:
                raise Limit("no budget for initial candidate")
            row = self.measure(
                self.task.initial.copy(), subseed(self.o.seed, "baseline"), dict(phase="initial")
            )
            if not row["valid"]:
                raise RuntimeError(
                    "initial candidate failed: " + self.j.get(row["event"])["detail"]
                )
            history.append(row)
            self.j.record("checkpoint", dict(origin=row["event"]), state)
        while self.left > 0 or state["pending"]:
            self.limits()
            seed = subseed(self.o.seed, state["step"], "work")
            if state["pending"]:
                self.follow(state, subseed(seed, "delay"))
                continue
            history = state["history"]
            req = report(self.task, history, state["last"])
            queued = next((e for e in self.o.agenda or [] if e["at"] == state["step"]), None)
            due = queued and state.get("last_agenda") != state["step"]
            autonomous = (
                self.o.agenda is None
                and not state["cooldown"]
                and self.board.policy.should_review(req)
            )
            if self.o.mode != "fixed" and (due or autonomous):
                if due:
                    state["last_agenda"] = state["step"]
                review = self.board.investigate(
                    self.task,
                    state,
                    req,
                    self.affordable(),
                    subseed(seed, "board"),
                    self.o.mode in ("adaptive", "cross"),
                    self.request if self.designer else None,
                    self.j.get,
                    queued,
                    self.request if self.critic else None,
                )
                if review.get("selected"):
                    try:
                        check(review["selected"]["program"], self.task, self.model, self.o)
                    except ValueError as exc:
                        review.update(decision="continue", reason=str(exc))
                        review.pop("selected")
                review_id = self.j.record("review", dict(checkpoint=state["checkpoint"], **review))
                if review["decision"] == "challenge":
                    self.challenge(state, review, review_id, subseed(seed, "test"))
                    continue
                state["cooldown"] = self.board.policy.cooldown
            prev = best(history)["us"]
            row, messages = self.take(
                history, state["program"], seed, "ordinary", "active", state["step"]
            )
            history.append(row)
            state["last"] = messages
            state["step"] += 1
            state["gains"].append(math.log(prev / best(history)["us"]))
            state["cooldown"] = max(0, state["cooldown"] - 1)
            self.j.record(
                "checkpoint",
                dict(
                    request=report(self.task, history, messages), version=digest(state["program"])
                ),
                state,
            )

    def finish(self, state):
        # Blind to the proposed mechanisms. Never expose these rows to credit or search.
        baseline, chosen = state["history"][0], best(state["history"])
        seed = subseed(self.o.seed, "external")
        comparison = {}
        if self.left < 0:
            # Recover a completed final measurement without charging for it again.
            tickets = {
                r["id"]: r["data"]["arm"]
                for r in events(self.j.db, "admit")
                if r["data"]["phase"] == "final"
                and r["data"].get("checkpoint") == state["checkpoint"]
                and r["data"]["seed"] == seed
            }
            for r in events(self.j.db, "measurement"):
                data = r["data"]
                if data["ticket"] in tickets:
                    obs = {k: data[k] for k in ("config", "valid", "us", "noise", "artifact")}
                    comparison[tickets[data["ticket"]]] = dict(obs, event=r["id"])
            if self.left + len(comparison) < 0:
                raise Limit("interrupted during final check")
        for arm, row in (("baseline", baseline), ("selected", chosen)):
            obs = comparison.get(arm)
            if obs is None:
                obs = self.measure(
                    row["config"],
                    seed,
                    dict(phase="final", arm=arm, checkpoint=state["checkpoint"]),
                )
            if obs["artifact"] != row["artifact"] or not obs["valid"]:
                raise Limit("external verification failed")
            comparison[arm] = obs
        same = chosen["artifact"] == baseline["artifact"]
        selected_us = comparison["baseline" if same else "selected"]["us"]
        passed = selected_us < comparison["baseline"]["us"]
        final = comparison["selected" if passed else "baseline"]
        return dict(
            status="complete",
            baseline_us=comparison["baseline"]["us"],
            final_us=selected_us,
            deployed_us=final["us"],
            same_program=same,
            speedup=comparison["baseline"]["us"] / selected_us,
            comparison=comparison,
            chosen=final,
            version=digest(state["program"]),
            checkpoint=state["checkpoint"],
        )

    def export(self, summary):
        if "chosen" in summary:
            source = self.j.source(summary["chosen"]["artifact"])
            ext = {"cpu": "c", "triton": "py", "archive": "json", "sql": "sql"}.get(
                self.task.name, "txt"
            )
            (self.j.root / f"best.{ext}").write_text(source)
        import json

        (self.j.root / "result.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
        )
        return summary


def run(task, directory, options=None, *, resume=False, learn=None, fork=None, checkpoint=None):
    with Journal(directory) as j:
        if resume:
            if not next(events(j.db, "start"), None):
                raise ValueError("no existing run to resume")
            if options is None:
                options = Options(**manifest(j.db)["options"])
        s = Session(j, task, options or Options())
        state = s.setup(resume, learn, fork, checkpoint)
        done = next(events(j.db, "finish"), None)
        if done:
            return s.export(done["data"])
        try:
            s.optimize(state)
            summary = s.finish(state)
        except Limit as exc:
            summary = dict(
                status="incomplete", reason=str(exc), checkpoint=snapshot(j.db)["checkpoint"]
            )
        if s.o.agenda is not None:
            summary["unreached"] = [
                e["at"] for e in s.o.agenda if e["at"] > state.get("last_agenda", -1)
            ]
        usage = j.usage()
        overshoot = {
            k: usage[k] - getattr(s.o, k)
            for k in ("wall_s", "gpu_s", "tokens", "dollars")
            if getattr(s.o, k) is not None and usage[k] > getattr(s.o, k)
        }
        summary.update(
            task=task.name,
            fingerprint=task.fingerprint,
            usage=usage,
            overruns=overshoot,
            policy_version=s.board.policy.version,
        )
        j.record("finish", summary)
        return s.export(summary)
