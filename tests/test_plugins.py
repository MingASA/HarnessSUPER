import tempfile
import unittest
from contextlib import closing
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock, patch

from examples.plug_in import maximin
from harness_super import Options, plugins, run
from harness_super.journal import events, read
from harness_super.sql_task import make_sql


class PluginTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(plugins._REGISTRY, clear=True))
        self.task = SimpleNamespace(
            name="toy", space={"x": [0, 1], "y": [2, 3]}, evaluate=Mock(), fingerprint="hidden"
        )
        self.base = {"x": 0, "y": 2}
        self.history = [
            {
                "event": 41,
                "artifact": "secret",
                "config": self.base,
                "us": 55,
                "valid": True,
                "noise": 0,
                "extra": object(),
            }
        ]

    def invoke(self):
        return plugins.call("plugin:test", self.task, self.history, self.base, 17)

    def test_explicit_versioned_registration(self):
        self.assertFalse(plugins.names())
        with self.assertRaisesRegex(ValueError, "unregistered"):
            self.invoke()
        for name in ("", "plugin:name", "module.name", "../file"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                plugins.register(name, maximin, "1")
        with self.assertRaises(ValueError):
            plugins.register("bad", "import.module", "1")
        with self.assertRaises(ValueError):
            plugins.register("bad", maximin, " ")
        plugins.register("test", maximin, "v1")
        plugins.register("alt", maximin, "2")
        with self.assertRaisesRegex(ValueError, "already registered"):
            plugins.register("test", maximin, "v2")
        self.assertEqual(
            list(plugins.versions().items()), [("plugin:alt", "2"), ("plugin:test", "v1")]
        )
        plugins.names().clear()
        plugins.versions().clear()
        self.assertEqual(plugins.names(), {"plugin:test", "plugin:alt"})

    def test_passes_only_detached_observations_without_event_identifiers(self):
        saved = deepcopy((self.task.space, self.base))
        answer = {"x": 1, "y": 3}

        def inspect(view, rows, base, seed):
            self.assertEqual(view, {"name": self.task.name, "space": self.task.space})
            self.assertEqual(rows, [{"config": self.base, "valid": True, "us": 55, "noise": 0}])
            self.assertEqual(seed, 17)
            view["space"]["x"].clear()
            rows[0]["config"]["x"] = 9
            self.assertEqual(base, self.base)
            base["y"] = 9
            return answer

        plugins.register("test", inspect, "1")
        result = self.invoke()
        self.assertEqual(result, answer)
        answer.clear()
        self.assertEqual(result, {"x": 1, "y": 3})
        self.assertEqual(saved, (self.task.space, self.base))
        self.assertEqual(self.history[0]["config"], self.base)
        self.task.evaluate.assert_not_called()

    def test_output_checked_against_original_space(self):
        def propose(view, rows, base, seed):
            view["space"]["x"].append(999)
            return answer

        plugins.register("test", propose, "1")
        for answer in (
            None,
            {},
            [0, 2],
            {"x": 999, "y": 2},
            {"x": False, "y": 3},
            {"x": 1.0, "y": 3},
            {**self.base, "us": 1},
        ):
            with self.subTest(answer=answer), self.assertRaises(ValueError):
                self.invoke()

    def test_non_finite_input_rejected_before_callback(self):
        callback = Mock()
        plugins.register("test", callback, "1")
        self.history[0]["us"] = float("nan")
        with self.assertRaises(ValueError):
            self.invoke()
        callback.assert_not_called()

    def test_maximin_avoids_all_previously_measured_points(self):
        plugins.register("test", maximin, "1")
        self.assertEqual(self.invoke(), {"x": 1, "y": 3})
        for _ in range(3):
            choice = self.invoke()
            self.assertNotIn(choice, [row["config"] for row in self.history])
            self.history.append({"config": choice, "valid": False, "us": None})

    def test_registered_worker_runs_through_sql_oracle(self):
        plugins.register("maximin", maximin, "1.0")
        program = {
            "nodes": [{"op": "plugin:maximin", "count": 1, "parent": -1}],
            "window": 8,
            "score": 0,
            "prompt": "",
        }
        options = Options(mode="fixed", calls=5, program=program)
        with tempfile.TemporaryDirectory() as root:
            result = run(make_sql(), root, options)
            self.assertEqual(result["status"], "complete")
            self.assertEqual(result["usage"]["calls"], options.calls)
            with closing(read(root)) as db:
                work = [e["data"] for e in events(db, "admit") if e["data"]["phase"] == "ordinary"]
            self.assertEqual(len(work), 2)
            self.assertEqual(work[0]["trace"]["messages"][0]["op"], "plugin:maximin")
            self.assertTrue(all(v != 0 for v in work[0]["config"].values()))
            # A new process may have loaded a different implementation.
            with patch.dict(plugins._REGISTRY, clear=True):
                plugins.register("maximin", maximin, "2.0")
                with self.assertRaises(ValueError):
                    run(make_sql(), root, resume=True)
