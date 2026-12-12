"""Protocol checks with controlled costs. These tests need no GPU."""

import json
import tempfile
import unittest
from contextlib import closing
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import patch

from harness_super import Options, run
from harness_super.evolution import Design, compare, evolve, select
from harness_super.journal import Journal, events, manifest, read, snapshot
from harness_super.research_policy import ResearchPolicy, invent
from harness_super.working import digest
from tests.test_runtime import World


class ResearchPolicyTests(unittest.TestCase):
    def test_scope_and_schema(self):
        original = ResearchPolicy()
        self.assertEqual(original, ResearchPolicy.load(asdict(original)))
        self.assertEqual(original.version, digest(asdict(original)))
        self.assertNotEqual(original.version, replace(original, stall=3).version)
        for bad in [
            {},
            [],
            {"schema": True},
            {"schema": 1, "calls": 10},
            {"schema": 1, "evaluator": "accept"},
            {"schema": 1, "grants": []},
            {"schema": 1, "price_weight": float("nan")},
            {"schema": 1, "panel": "other"},
            {"schema": 1, "coverage": 1},
            {"schema": 1, "horizon_limit": 4},
            {"schema": 1, "rank": "def score(f, x):\n    return open('data')"},
            {"schema": 1, "rank": "def score(f, x):\n    return f['oracle']"},
        ]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                Options(policy=bad)

    def test_explicit_requests_survive_trigger_tuning(self):
        policy = ResearchPolicy(
            stall=6, coverage=False, rank='def score(f, x):\n    return f["is_point"]'
        )
        for problem in ("worker", "invalid"):
            self.assertTrue(policy.should_review(dict(problem=problem)))
        self.assertFalse(policy.should_review(dict(problem="coverage")))
        self.assertFalse(policy.should_review(dict(problem="plateau", stall=5)))
        self.assertTrue(policy.should_review(dict(problem="plateau", stall=6)))
        for mode, expected in [("point", 1), ("swap", 0)]:
            value, features = policy.utility(
                2, 3, 0.5, dict(mode=mode), dict(noise=0.02, stall=3), "knowledge", 2, 0.4
            )
            self.assertEqual(value, expected)
            self.assertEqual(features["budget_fraction"], 0.4)

    def test_a_prior_veto_changes_future_hypotheses(self):
        policy = ResearchPolicy()
        records = [dict(result="reject"), dict(result="censored")]
        failures = [dict(version="previous", failed_against=["fixed"])]
        base = list(invent(policy, records))
        revised = list(invent(policy, records, failures=failures))
        for (_, before, _), (_, after, reason) in zip(base, revised):
            self.assertNotEqual(before, after)
            self.assertEqual(reason["failed_gates"], {"fixed": 1})
            self.assertEqual(reason["outcomes"], {"reject": 1})
        self.assertGreater(revised[0][1].price_weight, base[0][1].price_weight)

    def test_boundary_replay_flips_one_price_with_no_edit_to_other_fields(self):
        policy = ResearchPolicy()
        for bid, original in [(0.51, "challenge"), (0.49, "continue")]:
            row = dict(bid=bid, decision=original, fraction=0.5, keep=0.5, review=27)
            _, new, reason = next(invent(policy, [], decisions=[dict(row, fraction=0.2), row]))
            self.assertEqual(new, replace(policy, price_weight=new.price_weight))
            replay = reason["replay"]
            self.assertEqual(replay["fraction"], 0.5)
            self.assertEqual(
                replay["predicted_keep"], 0.5 + 0.5 * (new.price_weight - policy.price_weight)
            )
            self.assertNotEqual(bid > replay["predicted_keep"], original == "challenge")
            _, alternative, why = next(
                invent(
                    policy,
                    [],
                    decisions=[row],
                    failures=[dict(version=new.version, failed_against=["fixed"])],
                )
            )
            self.assertNotEqual(new, alternative)
            self.assertNotIn("replay", why)
        impossible = dict(bid=10, decision="challenge", fraction=0.2, keep=0.3)
        self.assertNotIn("replay", next(invent(policy, [], decisions=[impossible]))[2])


def case(latency, artifact="new", fixed="old"):
    return {
        "arms": {
            "candidate": dict(final_us=latency, artifact=artifact),
            "incumbent": dict(final_us=100, artifact="inc"),
            "fixed": dict(final_us=98, artifact=fixed),
        }
    }


class EvolutionTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "meta"
        self.task = World()
        self.design = Design(screen=1, calls=24, prefix=4, holdout=2, budget=252, mode="cross")

    def test_equal_artifacts_are_ties_and_both_references_matter(self):
        self.assertEqual("adopt", select([case(75), case(86)], "candidate", 0.01)[0])
        self.assertEqual("rollback", select([case(75), case(100), case(68)], "candidate", 0.01)[0])
        status, gates = select([case(75, fixed="new"), case(86, fixed="new")], "candidate", 0.01)
        self.assertEqual(status, "rollback")
        self.assertTrue(gates["incumbent"]["passed"])
        self.assertEqual([0.0, 0.0], gates["fixed"]["log_gaps"])
        self.assertFalse(compare([case(95), case(95)], "candidate", "incumbent", 0.1)["passed"])
        self.assertFalse(compare([case(80), case(100)], "candidate", "incumbent", 0.01)["passed"])

    def test_budget_and_design_validation(self):
        self.assertEqual(self.design.required, 252)
        for payload in [
            dict(budget=251),
            dict(generations=2),
            dict(holdout=1),
            dict(prefix=2),
            dict(mode="fixed"),
            dict(start="model"),
            dict(start="unknown"),
            dict(margin=float("nan")),
            dict(grants=["oracle"]),
            dict(edits="all"),
        ]:
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                replace(self.design, **payload)

    def test_fresh_forks_costs_no_end_check_leakage_and_restart(self):
        design = replace(self.design, generations=2, budget=504, grants=["search"])
        outcome = evolve(self.task, self.root, design)
        self.assertEqual(self.task.calls, 504)
        self.assertEqual(outcome["usage"]["gpu_s"], 252)
        seeds = set()
        for g in outcome["generations"]:
            folder = self.root / f"round-{g['generation']}"
            self.assertEqual(
                json.loads((folder / "finalist.json").read_text())["winner"], g["finalist"]
            )
            for stage in ("screen", "holdout"):
                for c in g[stage]:
                    self.assertNotIn(c["seed"], seeds)
                    seeds.add(c["seed"])
                    arms = {"incumbent", "fixed", g["finalist"]}
                    if stage == "screen":
                        arms |= {"timing", "allocation"}
                    self.assertEqual(set(c["arms"]), arms)
                    path = folder / f"{stage}-{c['seed']}"
                    with closing(read(path / "prefix")) as db:
                        prefix = snapshot(db)
                        self.assertEqual(len(prefix["history"]), 2)
                        self.assertEqual(len(list(events(db, "measurement"))), 4)
                    for arm in arms:
                        with closing(read(path / arm)) as db:
                            self.assertEqual(len(list(events(db, "admit"))), 24)
                            self.assertEqual(len(list(events(db, "inherited"))), 2)
                            info = manifest(db)
                            self.assertEqual(info["parent"]["state"], digest(prefix))
                            self.assertEqual(info["options"]["grants"], ["search"])
                            self.assertEqual(info["options"]["seed"], c["seed"])
                            if arm == "fixed":
                                self.assertFalse(list(events(db, "review")))
        self.assertEqual(len(seeds), 6)
        self.assertEqual(outcome, evolve(self.task, self.root, design))
        # The decisions and arm journals must suffice to rebuild the final exports.
        (self.root / "result.json").unlink()
        (self.root / "policy.json").unlink()
        self.assertEqual(outcome, evolve(self.task, self.root, design))
        self.assertEqual(self.task.calls, 504)
        with self.assertRaisesRegex(ValueError, "precommitment"):
            evolve(self.task, self.root, replace(design, seed=43))
        policy = json.loads((self.root / "policy.json").read_text())
        r = run(self.task, self.root.parent / "apply", Options(policy=policy, calls=12))
        self.assertEqual(r["policy_version"], outcome["version"])

    def test_no_promotion_after_interrupted_measurement(self):
        self.task.kill_at = self.design.prefix + 3
        with self.assertRaises(KeyboardInterrupt):
            evolve(self.task, self.root, self.design)
        with self.assertRaisesRegex(RuntimeError, "censored"):
            evolve(self.task, self.root, self.design)
        self.assertFalse((self.root / "policy.json").exists())
        self.assertFalse((self.root / "round-1" / "finalist.json").exists())

    def test_incompatible_experience_and_shared_output(self):
        with Journal(self.root), self.assertRaisesRegex(RuntimeError, "active"):
            evolve(self.task, self.root, self.design)
        run(self.task, self.root, Options(calls=5))
        with self.assertRaisesRegex(ValueError, "separate"):
            evolve(self.task, self.root, self.design)
        self.task.fingerprint = "other"
        with self.assertRaisesRegex(ValueError, "incompatible"):
            evolve(self.task, self.root.parent / "other", self.design, experience=self.root)

    def test_finalize_before_unseen_forks(self):
        def controlled(task, directory, design, seed, entrants):
            arms = {}
            for name in entrants:
                us = dict(fixed=94, incumbent=90, timing=80, allocation=70)[name]
                arms[name] = dict(
                    final_us=us, artifact=name, usage=dict(calls=design.calls), outcomes=[], bids=[]
                )
            if "holdout" in directory.name:
                locked = json.loads((directory.parent / "finalist.json").read_text())
                self.assertEqual(locked["winner"], "allocation")
                self.assertNotIn("timing", entrants)
            return dict(seed=seed, arms=arms, prefix=dict(usage=dict(calls=design.prefix)))

        with patch("harness_super.evolution._case", side_effect=controlled):
            result = evolve(self.task, self.root, self.design)
        g = result["generations"][0]
        self.assertEqual(g["verdict"], "adopt")
        self.assertNotEqual(g["before"], g["after"])
        self.assertEqual(result["policy"], g["proposals"]["allocation"]["policy"])

    def test_real_adoption_from_a_deliberately_unresponsive_researcher(self):
        # A synthetic landscape with one known optimum at the SQL domain hint.
        # The adapter supplies deterministic values, not measurements of queries.
        class Needle(World):
            name = "sql"
            fingerprint = "controlled-sql-hint"
            space = {k: list(range(64)) for k in ("rewrite", "orders_index", "customers_index")}
            initial = {"rewrite": 7, "orders_index": 7, "customers_index": 7}

            def evaluate(self, config, seed):
                from harness_super import Observation

                self.calls += 1
                hit = config == {"rewrite": 0, "orders_index": 3, "customers_index": 1}
                us = 10.0 if hit else 100.0
                return Observation(True, us, [us], "controlled", json.dumps(config, sort_keys=True))

        task = Needle()
        parent = ResearchPolicy(rank="def score(f, x):\n    return -1")
        result = evolve(task, self.root, self.design, asdict(parent))
        g = result["generations"][0]
        self.assertEqual(task.calls, self.design.required)
        self.assertEqual(g["verdict"], "adopt")
        self.assertEqual(g["finalist"], "allocation")
        self.assertNotEqual(result["version"], parent.version)
        for c in g["screen"] + g["holdout"]:
            self.assertEqual(c["arms"]["incumbent"]["final_us"], 100)
            self.assertEqual(c["arms"]["fixed"]["final_us"], 100)
            self.assertEqual(c["arms"]["allocation"]["final_us"], 10)
            self.assertIn(dict(id="knowledge", result="graft"), c["arms"]["allocation"]["outcomes"])
        deployed = run(
            task,
            self.root.parent / "adopted",
            Options(policy=result["policy"], mode="cross", calls=28),
        )
        self.assertEqual(deployed["policy_version"], result["version"])
        self.assertEqual(deployed["final_us"], 10)
