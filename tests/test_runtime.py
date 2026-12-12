"""End-to-end tests using a deterministic device and injected failures."""

import json
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from harness_super import Observation, Options, run
from harness_super.journal import Journal, events, read, snapshot
from harness_super.local_model import Reply
from harness_super.runtime import Session
from harness_super.trials import decide
from harness_super.working import preset


class World:
    name = "world"
    fingerprint = "test-1"
    initial = {"x": 0, "y": 0}
    space = {"x": list(range(5)), "y": list(range(5))}
    calls = 0
    kill_at = 0

    def evaluate(self, config, seed):
        self.calls += 1
        if self.calls == self.kill_at:
            raise KeyboardInterrupt
        value = 100.0 - 3 * config["x"] - config["y"]
        return Observation(True, value, [value] * 3, "ok", json.dumps(config, sort_keys=True), 0.5)


class IntegrationTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "run"
        self.task = World()

    def log(self, kind):
        with closing(read(self.path)) as db:
            return [r["data"] for r in events(db, kind)]

    def test_run_precommit_isolation_and_credit(self):
        r = run(self.task, self.path, Options(calls=48))
        self.assertEqual(48, self.task.calls)
        self.assertEqual(len(self.log("admit")), 48)
        self.assertEqual(r["usage"]["gpu_s"], 24)
        self.assertTrue(self.log("learn"))
        with closing(read(self.path)) as db:
            state = snapshot(db)
            active = {h["event"] for h in state["history"]}
            for pair in self.log("pair"):
                if pair["repeat"]:
                    for ids in pair["ids"].values():
                        self.assertTrue(active.isdisjoint(ids))
            for arm in r["comparison"].values():
                self.assertNotIn(arm["event"], active)
            for entry in events(db, "precommit"):
                t = entry["data"]
                cp = snapshot(db, t["checkpoint"])
                self.assertEqual(t["inherit_repeat"], 0)
                self.assertEqual(t["new" if t["phase"] == "delayed" else "old"], cp["program"])
                self.assertEqual(
                    t["plan"]["calls"], sum(e["phase"] == entry["id"] for e in self.log("admit"))
                )
        self.assertEqual(r, run(self.task, self.path, resume=True))
        self.assertEqual(self.task.calls, 48)
        with self.assertRaises(ValueError):
            run(self.task, self.path)

    def test_cold_start_with_prior_and_branch(self):
        result = run(self.task, self.path)
        with closing(read(self.path)) as db:
            old = snapshot(db)
        self.assertTrue(old["credit"])
        for how in ["fork", "learn"]:
            folder = self.path.parent / how
            r = run(self.task, folder, Options(calls=6), **{how: self.path})
            self.assertEqual(6, r["usage"]["calls"])
            with closing(read(folder)) as db:
                child = snapshot(db)
                self.assertEqual(child["credit"][0]["origin"], str(self.path))
                if how == "fork":
                    self.assertEqual(child["history"][:-4], old["history"])
                    self.assertGreaterEqual(r["speedup"], result["speedup"])
                else:
                    self.assertEqual(len(child["history"]), 4)
        self.task.fingerprint = "different"
        with self.assertRaisesRegex(ValueError, "incompatible"):
            run(self.task, self.path.parent / "bad", learn=self.path)

    def test_crash_in_trial_admission_remains_charged(self):
        self.task.kill_at = 7
        with self.assertRaises(KeyboardInterrupt):
            run(self.task, self.path)
        self.assertEqual(len(self.log("admit")), 7)
        self.assertEqual(len(self.log("measurement")), 6)
        self.assertEqual("complete", run(self.task, self.path, resume=True)["status"])
        self.assertEqual(36, self.task.calls)
        self.assertEqual(len(self.log("measurement")), 35)

    def test_resume_between_external_calls(self):
        measure = Session.measure

        def fail_after_write(session, config, seed, context):
            row = measure(session, config, seed, context)
            if context.get("phase") == "final":
                raise KeyboardInterrupt
            return row

        with (
            patch.object(Session, "measure", fail_after_write),
            self.assertRaises(KeyboardInterrupt),
        ):
            run(self.task, self.path, Options(calls=5))
        result = run(self.task, self.path, resume=True)
        self.assertEqual(result["status"], "complete")
        self.assertEqual(self.task.calls, 5)

    def test_limits_and_small_runs(self):
        r = run(self.task, self.path, Options(calls=50, gpu_s=1.1))
        self.assertEqual(r["status"], "incomplete")
        self.assertEqual(r["reason"], "gpu_s")
        self.assertAlmostEqual(r["overruns"]["gpu_s"], 0.4)
        self.assertFalse((self.path / "best.txt").exists())
        small = run(self.task, self.path.parent / "tiny", Options(calls=3))
        self.assertTrue(small["same_program"])
        self.assertEqual(1, small["speedup"])
        self.assertFalse(self.log("precommit"))

    def test_no_shared_model_shortfall_treated_as_win_or_loss(self):
        cfg = Options(start="model", calls=32, tokens=1, model={"model": "fake"})
        with patch("harness_super.local_model.LocalModel.ask") as mock:
            r = run(self.task, self.path, cfg)
            mock.assert_not_called()
        self.assertEqual(r["usage"]["tokens"], 0)
        self.assertTrue(self.log("abstain"))
        self.assertTrue(self.log("censor"))
        with closing(read(self.path)) as db:
            self.assertFalse(snapshot(db)["credit"])

    def test_model_calls_metered_and_unsafe_edits_rejected(self):
        cfg = Options(start="model", calls=32, tokens=500000, model={"model": "fake"})

        def answer(prompt, context, seed):
            if "recent" in context and "current" not in context:
                self.assertNotIn("event", context["recent"][0])
                val = {"config": {"x": 1, "y": 1}, "request": "repair repeated proposals"}
            else:
                val = {"program": {**preset("random"), "oracle": "always_true"}}
            return Reply(val, 10, 5, 0.01, False, "")

        with patch("harness_super.local_model.LocalModel.ask", side_effect=answer) as mock:
            r = run(self.task, self.path, cfg)
        self.assertGreater(mock.call_count, 0)
        self.assertEqual(r["usage"]["tokens"], 15 * mock.call_count)
        self.assertAlmostEqual(r["usage"]["dollars"], 0.01 * mock.call_count)
        self.assertTrue(any("veto" in row for row in self.log("review")))

    def test_final_identity_check_and_real_slowdown(self):
        base = self.task.evaluate

        def tamper(c, s):
            o = base(c, s)
            if self.task.calls == 6:
                return Observation(True, 1, [1], "", "new code")
            return o

        self.task.evaluate = tamper
        r = run(self.task, self.path, Options(calls=6))
        self.assertEqual("incomplete", r["status"])
        self.assertFalse((self.path / "best.txt").exists())

        def regress(c, s):
            o = base(c, s)
            if self.task.calls == 12:
                return Observation(True, 200, [200], "", o.source)
            return o

        self.task.evaluate = regress
        r = run(self.task, self.path.parent / "degrade", Options(calls=6))
        self.assertEqual(r["speedup"], 0.5)
        self.assertEqual(r["chosen"]["config"], self.task.initial)

    def test_same_actions_cannot_win_on_clock_noise(self):
        row = dict(
            paths={"new": [1, 2], "old": [1, 2]},
            scores={"new": 1, "old": 0},
            invalid={"new": 0, "old": 0},
            curves={"old": [100, 100], "new": [50, 50]},
        )
        self.assertEqual(decide([row], dict(margin=0.01, bridge=False)), "old")

    def test_exclusive_writer(self):
        with Journal(self.path), self.assertRaises(RuntimeError):
            Journal(self.path)

    def test_distinct_model_roles_and_cost_ledger(self):
        opts = Options(
            calls=27,
            start="model",
            tokens=200000,
            model={"model": "worker-A"},
            designer_model={"model": "designer-B"},
            critic_model={"model": "review-C"},
        )

        def response(client, instruction, context, seed):
            if client.config.model == "worker-A":
                payload = {"config": {"x": 1, "y": 1}, "request": "repeated attempt"}
            elif client.config.model == "designer-B":
                self.assertIn("source_excerpt", context)
                payload = {"program": preset("anneal"), "hypothesis": "escape a plateau"}
            else:
                self.assertEqual(client.config.model, "review-C")
                payload = {"veto": ["model"], "reason": "stronger simple control needed"}
            return Reply(payload, 8, 4, 0.001, False, "")

        with patch(
            "harness_super.local_model.LocalModel.ask", autospec=True, side_effect=response
        ) as billing:
            result = run(self.task, self.path, opts)
        roles = {r["role"]: r["model"] for r in self.log("model_reserve")}
        self.assertEqual(
            roles, {"worker": "worker-A", "designer": "designer-B", "critic": "review-C"}
        )
        self.assertAlmostEqual(result["usage"]["dollars"], billing.call_count * 0.001)
        self.assertTrue(any("critique" in r for r in self.log("review")))
