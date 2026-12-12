"""Four-arm controls using a deterministic outcome for each policy sequence."""

import math
import unittest
from contextlib import closing
from tempfile import TemporaryDirectory
from unittest.mock import patch

from harness_super import Options, plugins, run
from harness_super.journal import events, read, snapshot
from harness_super.trials import decide, run_pair
from harness_super.working import node, preset, subseed
from tests.test_edits import Ladder

PLAN = {"bridge": True, "cross": True, "horizon": 3, "metric": "endpoint", "margin": 0.01}


def observed(event, us, policy, t):
    return {"event": event, "us": us, "valid": us is not None, "config": {"op": policy, "t": t}}


class CrossTests(unittest.TestCase):
    def trial(self, after=((90, 60), (70, 35)), first=(100, 80), plan=PLAN, seed=7):
        # The outcome depends on the two policies actually executed. Arm names
        # are only logged and are never used to compute the measured value.
        history = [observed(0, 100, -1, -1)]
        calls = []

        def step(path, policy, step_seed, arm, t):
            self.assertEqual(step_seed, subseed(seed, t))
            self.assertEqual(len(path), 1 + t)
            calls.append((t, arm))
            us = first[policy] if not t else after[path[1]["config"]["op"]][policy]
            return observed(len(calls), us, policy, t)

        row, branches = run_pair(step, history, 0, 1, plan, seed)
        self.assertEqual(history, [observed(0, 100, -1, -1)])
        self.assertEqual(calls, [(t, a) for t, arms in enumerate(row["order"]) for a in arms])
        for arm, branch in branches.items():
            self.assertEqual(row["paths"][arm], [h["config"] for h in branch[1:]])
            self.assertEqual(row["ids"][arm], [h["event"] for h in branch[1:]])
        if plan.get("cross"):
            self.assertIs(branches["old"][1], branches["reverse"][1])
            self.assertIs(branches["new"][1], branches["transfer"][1])
            self.assertEqual(row["calls"], len(calls))
        return row

    def test_physical_calls_paths_and_matching(self):
        row = self.trial()
        self.assertEqual(row["calls"], 4 * PLAN["horizon"] - 2)
        self.assertEqual(row["step_seeds"], [subseed(7, t) for t in range(3)])
        self.assertCountEqual(row["order"][0], ["old", "new"])
        expected = {"old": [0, 0, 0], "new": [1, 1, 1], "transfer": [1, 0, 0], "reverse": [0, 1, 1]}
        for order in row["order"][1:]:
            self.assertCountEqual(order, expected)
        for arm, policies in expected.items():
            self.assertEqual([cfg["op"] for cfg in row["paths"][arm]], policies)
        self.assertEqual(len(set().union(*row["ids"].values())), row["calls"])
        self.assertEqual(self.trial(), row)
        self.assertNotEqual(self.trial(seed=13)["order"], row["order"])

    def test_effects_and_both_decompositions(self):
        for metric, weight in (("endpoint", 1), ("area", 2 / 3)):
            plan = PLAN | {"metric": metric}
            row = self.trial(plan=plan)
            self.assertEqual(decide([row], plan), "new")
            self.assertAlmostEqual(row["after_old"], weight * math.log(90 / 60))
            self.assertAlmostEqual(row["after_new"], weight * math.log(70 / 35))
            self.assertEqual(row["residual"], row["after_new"])
            self.assertAlmostEqual(row["interaction"], weight * math.log(2 / 1.5))
            self.assertAlmostEqual(row["interaction"], row["first_if_new"] - row["first"])
            self.assertAlmostEqual(row["total"], row["first"] + row["after_new"])
            self.assertAlmostEqual(row["total"], row["after_old"] + row["first_if_new"])

    def test_improvement_only_after_own_first_action_is_not_promoted(self):
        after = ((90, 90), (70, 35))
        row = self.trial(after)
        self.assertGreater(row["after_new"], 0)
        self.assertEqual(row["after_old"], 0)
        self.assertEqual(decide([row], PLAN), "transfer")
        plan = PLAN | {"cross": False}
        three = self.trial(after, plan=plan)
        self.assertNotIn("reverse", three["scores"])
        self.assertEqual(decide([three], plan), "new")

    def test_no_unsupported_first_action_or_full_policy_regression(self):
        # Only one initial action unlocks the good continuation. Transferring
        # that action to the incumbent does nothing.
        conditional = self.trial(((90, 90), (90, 35)), first=(100, 100))
        self.assertEqual(decide([conditional], PLAN), "old")
        # Both within-start continuation effects are positive. The entire
        # new trajectory still loses because the first action is too costly.
        dominated = self.trial(((25, 10), (80, 40)), first=(100, 100))
        self.assertGreater(min(dominated["after_new"], dominated["after_old"]), 0)
        self.assertLess(dominated["total"], 0)
        self.assertEqual(decide([dominated], PLAN), "old")

    def test_paired_evidence_and_validity_required_for_reverse(self):
        win = self.trial()
        tie = self.trial(((90, 90), (70, 35)))
        self.assertEqual(decide([win, tie, tie], PLAN), "transfer")
        self.assertEqual(decide([win, tie, win], PLAN), "new")
        invalid = self.trial(((90, None), (70, 35)))
        self.assertEqual(invalid["invalid"]["reverse"], 2)
        self.assertEqual(decide([win, win, invalid], PLAN), "transfer")
        # Even a favorable clock cannot distinguish identical policy actions.
        win["paths"]["reverse"] = win["paths"]["old"]
        self.assertEqual(decide([win], PLAN), "transfer")

    def test_shared_invalid_observation_and_two_arm_followup(self):
        row = self.trial(first=(None, 80))
        self.assertEqual(row["invalid"], {"old": 1, "new": 0, "transfer": 0, "reverse": 1})
        self.assertEqual(decide([row], PLAN), "transfer")
        delayed = PLAN | {"cross": False, "bridge": False}
        two = self.trial(plan=delayed)
        self.assertEqual(set(two["ids"]), {"old", "new"})
        self.assertEqual(sum(map(len, two["order"])), 2 * delayed["horizon"])
        self.assertNotIn("interaction", two)
        self.assertEqual(decide([two], delayed), "new")

    def test_cross_requires_transfer(self):
        bad = PLAN | {"bridge": False}
        with self.assertRaisesRegex(ValueError, "bridge"):
            self.trial(plan=bad)
        with self.assertRaisesRegex(ValueError, "bridge"):
            decide([], bad)


class CrossRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(plugins._REGISTRY, clear=True))
        plugins.register("flat", lambda task, h, b, s: {"x": len(h)}, "v1")
        plugins.register("step", lambda task, h, b, s: {"x": 40 + len(h)}, "v1")

    def ladder(self, calls):
        folder = self.enterContext(TemporaryDirectory())
        program = preset("local") | {"nodes": [node("plugin:flat")]}
        edit = {"mode": "swap", "node": 0, "search": "plugin:step"}
        agenda = [{"at": 1, "hypothesis": "The new worker can climb", "edit": edit}]
        options = Options(mode="cross", calls=calls, program=program, agenda=agenda)
        result = run(Ladder(20), folder, options)
        self.assertEqual(result["status"], "complete")
        self.assertEqual(result["usage"]["calls"], calls)
        return self.enterContext(closing(read(folder)))

    def test_cross_then_two_arm_confirmation_charges_and_inheritance(self):
        db = self.ladder(36)
        state = snapshot(db)
        (record,) = state["credit"]
        self.assertEqual(record["result"], "retain")
        local, delayed = list(events(db, "precommit"))
        self.assertEqual(local["data"]["phase"], "local")
        self.assertEqual(delayed["data"]["phase"], "delayed")
        self.assertGreater(local["data"]["plan"]["repeats"], 1)
        active = [h["event"] for h in state["history"]]
        initial = [h["event"] for h in snapshot(db, local["data"]["checkpoint"])["history"]]
        for entry in (local, delayed):
            pre, trial = entry["data"], entry["id"]
            phase, plan = pre["phase"], pre["plan"]
            is_local = phase == "local"
            self.assertEqual(pre["inherit_repeat"], 0)
            self.assertEqual(record[phase]["trial"], trial)
            self.assertEqual(record[phase]["winner"], "new")
            self.assertIs(plan["bridge"], is_local)
            self.assertIs(plan["cross"], is_local)
            arms = {"old", "new", "transfer", "reverse"} if is_local else {"old", "new"}
            cost = 4 * plan["horizon"] - 2 if is_local else 2 * plan["horizon"]
            self.assertEqual(plan["calls"], cost * plan["repeats"])
            if not is_local:
                self.assertEqual(plan["repeats"], 1)
                self.assertEqual(plan["metric"], "endpoint")
            rows = [e["data"] for e in events(db, "pair") if e["data"]["trial"] == trial]
            self.assertEqual([r["repeat"] for r in rows], list(range(plan["repeats"])))
            tickets = {e["id"] for e in events(db, "admit") if e["data"]["phase"] == trial}
            self.assertEqual(len(tickets), plan["calls"])
            measured = {
                e["id"] for e in events(db, "measurement") if e["data"]["ticket"] in tickets
            }
            all_ids = set()
            for row in rows:
                self.assertEqual(set(row["ids"]), arms)
                ids = set().union(*row["ids"].values())
                self.assertEqual(len(ids), cost)
                self.assertTrue(all_ids.isdisjoint(ids))
                all_ids.update(ids)
            self.assertEqual(all_ids, measured)
            # Shared first measurements can occur in two arm lists. Check
            # inheritance against physical IDs, including all later repeats.
            inherited = rows[0]["ids"]["new"]
            self.assertEqual([i for i in active if i in all_ids], inherited)
            self.assertEqual(
                [h["event"] for h in snapshot(db, pre["checkpoint"])["history"]], initial
            )
            initial.extend(inherited)
        self.assertEqual(active[: len(initial)], initial)

    def test_insufficient_budget_declines_before_any_cross_admission(self):
        # After baseline, one ordinary step and two reserved final checks,
        # 18 calls remain. The shortest cross plan and confirmation use all
        # 18, leaving no ordinary step to apply the decision.
        db = self.ladder(22)
        (review,) = [e["data"] for e in events(db, "review")]
        self.assertEqual(review["decision"], "continue")
        self.assertIn("budget", review["reason"])
        plan = review["plan"]
        self.assertTrue(plan["cross"])
        self.assertEqual(plan["calls"] + 2 * plan["follow"], 18)
        self.assertFalse(list(events(db, "precommit")))
        self.assertFalse(list(events(db, "pair")))
        self.assertFalse(any(isinstance(e["data"]["phase"], int) for e in events(db, "admit")))
        self.assertFalse(snapshot(db)["credit"])
