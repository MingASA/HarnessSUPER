"""Controlled intervention worlds. Their gains do not estimate hardware speedups."""

import math
import unittest
from copy import deepcopy
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import Mock

from harness_super.meta import Board, build, choose_plan
from harness_super.trials import decide, run_pair
from harness_super.working import (
    node,
    preset,
    propose,
    rank,
    report,
    subseed,
    synthesize,
    valid_config,
    validate,
)


def observation(event, us, x=0, y=0):
    return {
        "event": event,
        "us": us,
        "valid": us is not None,
        "config": {"x": x, "y": y},
        "noise": 0.0,
    }


class InterventionTests(unittest.TestCase):
    def trial(self, bridge, new_times, old_times=(100, 100, 100), metric="area"):
        plan = {"bridge": bridge, "horizon": 3, "margin": 0.01, "metric": metric}
        history = [observation(0, 100)]
        calls = []

        def step(path, policy, seed, arm, t):
            # The old policy always receives the same opportunity schedule, even
            # when initialized with the challenger's first observation.
            self.assertEqual(len(path), t + 1)
            self.assertEqual(seed, subseed(42, t))
            self.assertEqual(policy, "challenger" if arm == "new" else "incumbent")
            calls.append((t, arm))
            times = new_times if policy == "challenger" else old_times
            return observation(len(calls), times[t], x=t + 1, y=int(policy == "challenger"))

        row, branches = run_pair(step, history, "incumbent", "challenger", plan, seed=42)
        self.assertEqual(history, [observation(0, 100)])
        self.assertEqual(len(calls), 8 if bridge else 6)
        self.assertEqual(calls, [(t, a) for t, order in enumerate(row["order"]) for a in order])
        for arm, path in branches.items():
            self.assertEqual([h["event"] for h in path[1:]], row["ids"][arm])
        ids = row["ids"]
        self.assertTrue(set(ids["old"]).isdisjoint(ids["new"]))
        if bridge:
            self.assertIs(branches["new"][1], branches["transfer"][1])
            self.assertEqual(set(ids["transfer"]) & set(ids["new"]), {ids["new"][0]})
            self.assertTrue(set(ids["transfer"]).isdisjoint(ids["old"]))
            self.assertAlmostEqual(row["total"], row["first"] + row["residual"])
        else:
            self.assertNotIn("transfer", branches)
            self.assertNotIn("residual", row)
        return row, decide([row], plan)

    def test_one_good_action_needs_no_policy_change(self):
        for bridge in (False, True):
            with self.subTest(bridge=bridge):
                row, choice = self.trial(bridge, (50, 100, 100))
                self.assertEqual(choice, "transfer" if bridge else "new")
                self.assertAlmostEqual(row["total"], math.log(2))
                if bridge:
                    self.assertEqual(row["curves"]["transfer"], [50, 50, 50])
                    self.assertAlmostEqual(row["first"], math.log(2))
                    self.assertAlmostEqual(row["residual"], 0)

    def test_durable_policy_survives_transfer_control(self):
        for bridge in (False, True):
            for metric in ("endpoint", "area"):
                with self.subTest(bridge=bridge, metric=metric):
                    row, choice = self.trial(bridge, (50, 25, 25), metric=metric)
                    self.assertEqual(choice, "new")
                    extra = math.log(2) * (1 if metric == "endpoint" else 2 / 3)
                    self.assertAlmostEqual(row["total"], math.log(2) + extra)
                    if bridge:
                        self.assertAlmostEqual(row["residual"], extra)
                        self.assertEqual(row["curves"]["transfer"], [50, 50, 50])

    def test_shared_invalid_first_action_blocks_both_promotions(self):
        row, choice = self.trial(True, (None, 10, 5))
        self.assertGreater(row["total"], 0)
        self.assertEqual(row["invalid"], {"old": 0, "new": 1, "transfer": 1})
        self.assertEqual(choice, "old")

    def test_late_regression_blocks_an_area_win(self):
        row, choice = self.trial(False, (11, 11, 11), old_times=(100, 100, 10))
        self.assertGreater(row["total"], 0)
        self.assertEqual(choice, "old")


class ProgramTests(unittest.TestCase):
    def setUp(self):
        self.task = SimpleNamespace(name="toy", space={"x": list(range(5)), "y": [0, 1, 2]})
        self.history = [observation(1, 100), observation(2, 10, 1), observation(3, None, 1, 1)]

    def test_induction_learns_interactions_and_keeps_the_original(self):
        task, history = self.task, self.history
        old = preset("local")
        learned = build({"learn": True}, old, history, task.space)
        self.assertEqual(old, preset("local"))
        self.assertEqual(learned["score"], synthesize(history, task.space))
        scores = [rank(learned["score"], {"fit": 0, "rarity": 0}, h["config"]) for h in history]
        self.assertGreater(scores[1], scores[0])
        self.assertGreater(scores[0], scores[2])
        config, _ = propose(task, history, learned, 11)
        self.assertTrue(valid_config(config, task.space))

    def test_invalid_window_does_not_break_research(self):
        history = self.history + [observation(4, None, 2)]
        result = build({"learn": True}, preset("local") | {"window": 2}, history, self.task.space)
        validate(result, self.task.space)
        self.assertEqual(result["score"], synthesize(history[1:], self.task.space))

    def test_rejects_unbounded_or_out_of_scope_changes(self):
        deep = wide = "fit"
        for _ in range(10):
            deep = ["+", deep, 1]
        for _ in range(7):
            wide = ["+", wide, wide]
        for patch in (
            {"nodes": [node("mutate", 0)]},
            {"nodes": [node("mutate", count=17)]},
            {"nodes": [node("random")] * 7},
            {"nodes": [node("shell")]},
            {"window": 0},
            {"window": 513},
            {"score": "latency_us"},
            {"score": math.nan},
            {"score": ["is", "x", 8]},
            {"score": ["is", "x", True]},
            {"score": deep},
            {"score": wide},
            {"evaluator": "skip"},
        ):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                validate(preset("local") | patch, self.task.space)

    def test_edge_changes_which_draft_reaches_second_worker(self):
        def worker(role, instruction, context, seed):
            self.assertEqual(role, "worker")
            base = context["base"]
            return {"config": base | {"x": base["x"] + 1}, "request": "check the search"}

        old = preset("model") | {"nodes": [node("model"), node("model")], "score": "edge"}
        history = self.history[:1]
        linked = build({"rewire": True}, old, history, self.task.space)
        self.assertEqual(build({"rewire": True}, linked, history, self.task.space), old)
        before, _ = propose(self.task, history, old, 1, worker)
        after, trace = propose(self.task, history, linked, 1, worker)
        self.assertEqual((before["x"], after["x"]), (1, 2))
        self.assertEqual(trace["winner"], 1)
        self.assertEqual(report(self.task, history, trace)["problem"], "worker")

    @unittest.skipUnless(find_spec("optuna"), "optional search extra")
    def test_tpe_replays_only_the_supplied_history(self):
        history = self.history + [observation(i, 40 - i, i - 3, 2) for i in range(4, 7)]
        saved = deepcopy(history)
        first = propose(self.task, history, preset("tpe"), 8)
        self.assertEqual(first, propose(self.task, history, preset("tpe"), 8))
        self.assertTrue(valid_config(first[0], self.task.space))
        self.assertEqual(history, saved)


class BoardTests(unittest.TestCase):
    def setUp(self):
        self.task = SimpleNamespace(name="toy", space={"x": list(range(5)), "y": [0, 1]})
        self.history = [observation(i, 50 + i, i) for i in range(4)]

    def review(self, credit=(), remaining=60, **kwargs):
        state = {"program": preset("local"), "history": self.history, "gains": [], "credit": credit}
        request = report(self.task, self.history, {})
        return Board().investigate(self.task, state, request, remaining, 7, True, **kwargs)

    def test_negative_credit_changes_bids_and_the_value_of_continuing(self):
        cold = self.review()
        loss = {"id": "knowledge", "result": "reject", "problem": "plateau"}
        warm = self.review([loss])
        across = self.review([loss | {"problem": "invalid"}])

        def prior(result):
            return next(q["posterior"] for q in result["bids"] if q["id"] == "knowledge")

        a, b = prior(cold)
        self.assertEqual(prior(warm), [a, b + 1])
        self.assertAlmostEqual(prior(across)[1], b + 0.4)
        self.assertGreater(warm["keep"], cold["keep"])
        self.assertNotEqual(warm["meta"], cold["meta"])

    def test_design_adapts_then_audit_temporarily_vetoes_the_failed_action(self):
        def team(review):
            return next(q["program"]["nodes"] for q in review["bids"] if q["id"] == "probe")

        failure = {"id": "probe", "result": "reject", "problem": "plateau"}
        self.assertEqual(len(team(self.review())), 1)
        redesigned = team(self.review([failure]))
        self.assertTrue(any(worker["parent"] >= 0 for worker in redesigned))
        history = [failure, failure | {"result": "rollback"}]
        vetoed = self.review(history)
        self.assertIn("probe", vetoed["audit"]["veto"])
        self.assertFalse(any(q["id"] == "probe" for q in vetoed["bids"]))
        later = history + [failure | {"id": "knowledge", "result": "graft"}] * 3
        self.assertEqual(team(self.review(later)), redesigned)

    def test_cost_plan_reacts_to_reversals_and_noise(self):
        for bridge in (False, True):
            base = choose_plan({"noise": 0}, [], bridge, 60)
            retry = choose_plan({"noise": 0}, [{"result": "rollback"}] * 2, bridge, 60)
            noisy = choose_plan({"noise": 0.1}, [], bridge, 60)
            self.assertGreater(retry["repeats"], base["repeats"])
            self.assertGreater(noisy["margin"], base["margin"])
            self.assertEqual(noisy["metric"], "endpoint")
            for p in (base, retry, noisy):
                horizon = p["horizon"]
                per_repeat = 2 * horizon + (horizon - 1 if bridge else 0)
                self.assertEqual(p["calls"], p["repeats"] * per_repeat)

    def test_no_model_call_when_comparisons_do_not_fit(self):
        ask = Mock()
        self.assertEqual(self.review(remaining=5, ask=ask)["decision"], "continue")
        ask.assert_not_called()

    def test_failure_inspection_is_selective_and_model_proposals_are_checked(self):
        inspect = Mock(return_value={"detail": "compiler rejected the candidate"})
        ask = Mock(return_value={"program": preset("local") | {"evaluator": "skip"}})
        self.review(inspect=inspect)
        inspect.assert_not_called()
        self.history.append(observation(9, None, 3, 1))
        review = self.review(inspect=inspect, ask=ask)
        inspect.assert_called_once_with(9)
        self.assertIn("compiler", review["diagnosis"]["failure"])
        self.assertIn("veto", review)
        self.assertNotIn("model", [bid["id"] for bid in review["bids"]])
